# -*- coding: UTF-8 -*-

""" FullRankRunner
A drop-in replacement of BaseRunner for the Top-k recommendation task.

1. Full-ranking evaluation: every ground-truth item is ranked against all the items except the user's
   clicked ones, which is the same protocol as `--test_all 1`. The difference is that the scores are
   obtained with one `score_all()` matmul per user chunk instead of gathering [n_users, n_items] feed
   dicts, so the evaluation is cheap enough to run on CPU after every epoch.
2. The sampled-candidate metrics (ReChorus default: 1 positive + 99 negatives) are computed on the same
   checkpoint from the same score matrix, so one run reports both protocols.
3. fit() slices epoch-level arrays to build batches instead of calling `_get_feed_dict()` instance by
   instance. The batches follow the same distribution as the per-instance pipeline.
"""

import torch
import logging
import numpy as np
from typing import Dict
from torch.utils.data import DataLoader

from utils import utils
from helpers.BaseRunner import BaseRunner
from models.BaseModel import BaseModel, GeneralModel


class FullRankRunner(BaseRunner):
	@staticmethod
	def parse_runner_args(parser):
		parser = BaseRunner.parse_runner_args(parser)
		parser.add_argument('--main_protocol', type=str, default='full',
							help="Protocol of the dev metric used for model selection and early stop: 'full' or 'sampled'")
		parser.add_argument('--also_sampled', type=int, default=1,
							help='Whether to report the sampled-candidate metrics together with the full-ranking ones')
		parser.add_argument('--fast_eval', type=int, default=1,
							help='Use model.score_all() for evaluation when the model provides it')
		parser.add_argument('--fast_fit', type=int, default=1,
							help='Build training batches from epoch-level arrays when the dataset supports it')
		parser.add_argument('--eval_chunk', type=int, default=2048,
							help='Number of users scored at a time in the evaluation')
		parser.add_argument('--fused_adam', type=int, default=1,
							help='Use the fused implementation of Adam, which gives the same update with fewer kernels')
		return parser

	def __init__(self, args):
		super().__init__(args)
		self.fused_adam = args.fused_adam
		self.main_protocol = args.main_protocol
		self.also_sampled = args.also_sampled
		self.fast_eval = args.fast_eval
		self.fast_fit = args.fast_fit
		self.eval_chunk = args.eval_chunk
		if self.main_protocol not in ['full', 'sampled']:
			raise ValueError('Undefined evaluation protocol: {}.'.format(self.main_protocol))
		self.protocols = ['full', 'samp'] if self.main_protocol == 'full' else ['samp', 'full']
		if not self.also_sampled:
			self.protocols = self.protocols[:1]
		# The keys returned by evaluate() are prefixed with the protocol, e.g. full_NDCG@5 and samp_NDCG@5
		prefix = 'samp' if self.main_protocol == 'sampled' else 'full'
		self.main_metric = '{}_{}'.format(prefix, self.main_metric)
		self._clicked_csr = None  # clicked item sets of all users (train + dev + test), built lazily

	"""
	Evaluation
	"""
	def _get_clicked_csr(self, corpus):
		if self._clicked_csr is None:
			n_users = corpus.n_users
			sizes, lists = list(), list()
			for u in range(n_users):
				clicked = corpus.train_clicked_set.get(u, set()) | corpus.residual_clicked_set.get(u, set())
				sizes.append(len(clicked))
				lists.append(list(clicked))
			indptr = np.zeros(n_users + 1, dtype=np.int64)
			indptr[1:] = np.cumsum(np.array(sizes, dtype=np.int64))
			self._clicked_csr = (indptr, np.concatenate(lists).astype(np.int64) if lists else np.zeros(0, dtype=np.int64))
		return self._clicked_csr

	def _full_rank(self, dataset, users: np.ndarray, targets: np.ndarray) -> np.ndarray:
		"""
		Rank of every ground-truth item among all the items.
		Equivalent to BaseRunner.predict with test_all=1 followed by evaluate_method:
		the padding item 0 and the user's clicked items (including the ground truth itself) are excluded.
		"""
		model, indptr, indices = dataset.model, *self._get_clicked_csr(dataset.corpus)
		gt_rank = np.zeros(len(users), dtype=np.int64)
		for s in range(0, len(users), self.eval_chunk):
			u, t = users[s:s + self.eval_chunk], targets[s:s + self.eval_chunk]
			scores = model.score_all(torch.from_numpy(u).to(model.device))  # [chunk, n_items]
			rows = torch.arange(len(u))
			gt_score = scores[rows, torch.from_numpy(t).to(model.device)].clone()
			# ↓ mask the clicked items with -inf; the slicing of every user is cheap since a user clicks few items
			ptr = indptr[u]
			deg = indptr[u + 1] - ptr
			clicked_cols = np.concatenate([indices[ptr[b]:ptr[b] + deg[b]] for b in range(len(u)) if deg[b] > 0])
			clicked_rows = np.repeat(np.arange(len(u)), deg)
			scores[torch.from_numpy(clicked_rows), torch.from_numpy(clicked_cols)] = -np.inf
			scores[:, 0] = -np.inf
			gt_rank[s:s + self.eval_chunk] = ((scores >= gt_score[:, None]).sum(dim=1) + 1).cpu().numpy()
		return gt_rank

	@staticmethod
	def _metrics_from_rank(gt_rank: np.ndarray, topks: list, metrics: list) -> Dict[str, float]:
		# Same formulas as BaseRunner.evaluate_method (the ground truth counts itself, ties included)
		evaluations = dict()
		for k in topks:
			hit = (gt_rank <= k)
			for metric in metrics:
				key = '{}@{}'.format(metric, k)
				if metric == 'HR':
					evaluations[key] = hit.mean()
				elif metric == 'NDCG':
					evaluations[key] = (hit / np.log2(gt_rank + 1)).mean()
				else:
					raise ValueError('Undefined evaluation metric: {}.'.format(metric))
		return evaluations

	def _sampled_predictions(self, dataset, users: np.ndarray, targets: np.ndarray, neg_items: np.ndarray) -> np.ndarray:
		# [n, 1 + n_neg] scores with the ground truth in the first column, same as BaseRunner.predict with test_all=0
		model = dataset.model
		predictions = np.zeros((len(users), 1 + neg_items.shape[1]), dtype=np.float32)
		for s in range(0, len(users), self.eval_chunk):
			e = min(s + self.eval_chunk, len(users))
			scores = model.score_all(torch.from_numpy(users[s:e]).to(model.device))
			rows = torch.arange(e - s)
			predictions[s:e, 0] = scores[rows, torch.from_numpy(targets[s:e]).to(model.device)].cpu().numpy()
			predictions[s:e, 1:] = scores[rows[:, None], torch.from_numpy(neg_items[s:e]).to(model.device)].cpu().numpy()
		return predictions

	def evaluate(self, dataset: BaseModel.Dataset, topks: list, metrics: list) -> Dict[str, float]:
		model = dataset.model
		if not (self.fast_eval and hasattr(model, 'score_all')):
			# Fallback to the standard pipeline; the protocol is decided by test_all of the dataset
			result = super().evaluate(dataset, topks, metrics)
			prefix = 'full' if getattr(model, 'test_all', 0) else 'samp'
			return {prefix + '_' + k: v for k, v in result.items()}
		model.eval()
		users = np.asarray(dataset.data['user_id'], dtype=np.int64)
		targets = np.asarray(dataset.data['item_id'], dtype=np.int64)
		has_neg = 'neg_items' in dataset.data
		neg_items = np.asarray(dataset.data['neg_items'], dtype=np.int64) if has_neg else None  # [n, n_neg]
		result = dict()
		if 'full' in self.protocols:
			gt_rank = self._full_rank(dataset, users, targets)
			for k, v in self._metrics_from_rank(gt_rank, topks, metrics).items():
				result['full_' + k] = v
		if 'samp' in self.protocols and has_neg:
			predictions = self._sampled_predictions(dataset, users, targets, neg_items)
			for k, v in self.evaluate_method(predictions, topks, metrics).items():
				result['samp_' + k] = v
		return result

	"""
	Training
	"""
	def _build_optimizer(self, model):
		# The fused implementation computes the same update as the default one (the parameters agree to 1e-6), but
		# takes one pass over the embedding tables instead of a dozen elementwise kernels, which matters on CPU.
		if self.optimizer_name == 'Adam' and self.fused_adam:
			logging.info('Optimizer: Adam (fused)')
			return torch.optim.Adam(model.customize_parameters(), lr=self.learning_rate, weight_decay=self.l2,
									fused=True)
		return super()._build_optimizer(model)

	@staticmethod
	def _epoch_arrays(dataset) -> dict:
		# Epoch-level arrays holding the same content as the per-instance feed dicts of GeneralModel.Dataset in the train phase
		data = dataset.data
		targets = np.asarray(data['item_id'], dtype=np.int64)
		neg_items = np.asarray(data['neg_items'], dtype=np.int64)  # (n, 0) when the model needs no negative items
		arrays = {
			'user_id': np.asarray(data['user_id'], dtype=np.int64),
			'item_id': np.concatenate([targets[:, None], neg_items], axis=1)
		}
		if 'pos_items' in data:
			arrays['pos_items'] = np.asarray(data['pos_items'], dtype=np.int64)
		return arrays

	@staticmethod
	def _fast_fit_ok(dataset) -> bool:
		# Only valid when the feed dicts contain nothing beyond the arrays of _epoch_arrays
		if getattr(dataset.model, 'fast_fit', False):
			return True
		return type(dataset)._get_feed_dict is GeneralModel.Dataset._get_feed_dict

	def fit(self, dataset: BaseModel.Dataset, epoch=-1) -> float:
		model = dataset.model
		if model.optimizer is None:
			model.optimizer = self._build_optimizer(model)
		dataset.actions_before_epoch()  # must sample before multi thread start

		arrays = None
		if self.fast_fit and self._fast_fit_ok(dataset):
			arrays = self._epoch_arrays(dataset)
		if arrays is None:
			loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers,
								collate_fn=dataset.collate_batch, pin_memory=self.pin_memory)
		else:
			n = len(arrays['user_id'])
			perm = np.random.permutation(n)
			loader = ({k: torch.from_numpy(np.ascontiguousarray(v[perm[s:s + self.batch_size]])) for k, v in arrays.items()}
					  for s in range(0, n, self.batch_size))

		model.train()
		loss_lst = list()
		for batch in loader:
			if 'batch_size' not in batch:
				batch['batch_size'], batch['phase'] = len(batch['user_id']), 'train'
			batch = utils.batch_to_gpu(batch, model.device)

			# The following is the same as BaseRunner.fit
			# randomly shuffle the items to avoid models remembering the first item being the target
			item_ids = batch['item_id']
			indices = torch.argsort(torch.rand(*item_ids.shape), dim=-1)
			batch['item_id'] = item_ids[torch.arange(item_ids.shape[0]).unsqueeze(-1), indices]

			model.optimizer.zero_grad()
			out_dict = model(batch)

			# shuffle the predictions back so that the prediction scores match the original order (first item is the target)
			prediction = out_dict['prediction']
			if len(prediction.shape) == 2:  # only for ranking tasks
				restored_prediction = torch.zeros(*prediction.shape).to(prediction.device)
				restored_prediction[torch.arange(item_ids.shape[0]).unsqueeze(-1), indices] = prediction
				out_dict['prediction'] = restored_prediction

			loss = model.loss(out_dict)
			loss.backward()
			model.optimizer.step()
			if hasattr(model, '_update_target'):  # BUIR updates its target networks after every step (as in BUIRRunner)
				model._update_target()
			loss_lst.append(loss.detach().cpu().data.numpy())
		return np.mean(loss_lst).item()
