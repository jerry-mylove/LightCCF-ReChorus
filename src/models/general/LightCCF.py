# -*- coding: UTF-8 -*-

""" LightCCF
Reference:
	"Unveiling Contrastive Learning's Capability of Neighborhood Aggregation for Collaborative Filtering"
	Zhang et al., SIGIR'2025.
CMD example:
	python main.py --model_name LightCCF --dataset Grocery_and_Gourmet_Food --path ../data \
	               --emb_size 64 --lr 1e-3 --l2 0 --batch_size 2048 --tau 0.25 --alpha 1.0
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.BaseModel import GeneralModel
from models.general.LightGCN import LightGCNBase
from utils.layers import BipartitePropagator


class LightCCF(GeneralModel):
	reader = 'BaseReader'
	runner = 'FullRankRunner'
	extra_log_args = ['emb_size', 'gcn', 'tau', 'alpha', 'na_mode', 'sym', 'fn_mask', 'n_pos', 'batch_size']
	fast_fit = True  # the training feed dicts only contain the arrays of FullRankRunner._epoch_arrays

	@staticmethod
	def parse_model_args(parser):
		parser.add_argument('--emb_size', type=int, default=64,
							help='Size of embedding vectors.')
		parser.add_argument('--gcn', type=int, default=0,
							help='Number of LightGCN layers in the encoder, 0 for the base encoder (MF) used in the paper.')
		parser.add_argument('--tau', type=float, default=0.25,
							help='Temperature of the neighborhood aggregation loss.')
		parser.add_argument('--alpha', type=float, default=1.0,
							help='Weight of the neighborhood aggregation loss.')
		parser.add_argument('--reg_lambda', type=float, default=1e-4,
							help='L2 regularization weight of the sampled embeddings (an explicit loss term, not the weight decay of the optimizer).')
		parser.add_argument('--na_mode', type=str, default='na',
							help="Contrastive objective: 'na' = LightCCF (user-item positives, other user-item pairs as negatives), "
								 "'ui' = CL-UI (user-item positives, in-batch items as negatives), "
								 "'ss' = CL-SS (a node and itself as positives), 'none' = BPR loss only.")
		parser.add_argument('--sym', type=int, default=0,
							help='[Extension] Also apply the neighborhood aggregation loss with the roles of users and items exchanged.')
		parser.add_argument('--fn_mask', type=int, default=0,
							help='[Extension] In-batch pairs that are training interactions no longer use the item similarity as a negative term.')
		parser.add_argument('--n_pos', type=int, default=1,
							help='[Extension] Number of interacted items aggregated for every user in one step.')
		parser.add_argument('--dense_adj', type=int, default=-1,
							help='Graph convolution with the dense user-item block (1), the sparse adjacency (0), or the cheaper one (-1).')
		return GeneralModel.parse_model_args(parser)

	@staticmethod
	def init_weights(m):
		# Xavier initialization, the same as the official implementation
		if isinstance(m, nn.Embedding):
			nn.init.xavier_uniform_(m.weight)

	def __init__(self, args, corpus):
		super().__init__(args, corpus)
		self.emb_size = args.emb_size
		self.gcn = args.gcn
		self.tau = args.tau
		self.alpha = args.alpha
		self.reg_lambda = args.reg_lambda
		self.na_mode = args.na_mode
		self.sym = args.sym
		self.fn_mask = args.fn_mask
		self.n_pos = args.n_pos
		if self.na_mode not in ['na', 'ui', 'ss', 'none']:
			raise ValueError('Undefined contrastive objective: {}.'.format(self.na_mode))
		self._define_params()
		self.apply(self.init_weights)

		self.propagator = None
		if self.gcn > 0:
			# The same normalized adjacency matrix as the LightGCN baseline
			norm_adj = LightGCNBase.build_adjmat(corpus.n_users, corpus.n_items, corpus.train_clicked_set)
			self.propagator = BipartitePropagator(self.user_num, norm_adj, args.dense_adj, self.device)
		self.csr_ptr = self.csr_idx = None
		if self.fn_mask:
			self._build_train_csr(corpus)

	def _define_params(self):
		self.u_embeddings = nn.Embedding(self.user_num, self.emb_size)  # base encoder E^(0)
		self.i_embeddings = nn.Embedding(self.item_num, self.emb_size)

	def _build_train_csr(self, corpus):
		# CSR of the training interaction matrix, used to locate in-batch false negatives in O(nnz) time
		sizes = [len(corpus.train_clicked_set.get(u, ())) for u in range(corpus.n_users)]
		ptr = np.zeros(corpus.n_users + 1, dtype=np.int64)
		ptr[1:] = np.cumsum(np.array(sizes, dtype=np.int64))
		idx = np.empty(int(ptr[-1]), dtype=np.int64)
		for u in range(corpus.n_users):
			idx[ptr[u]:ptr[u + 1]] = list(corpus.train_clicked_set.get(u, ()))
		self.csr_ptr, self.csr_idx = torch.from_numpy(ptr), torch.from_numpy(idx)

	def _final_embeddings(self):
		# E^(0) for the base encoder; mean of the layer-0..L embeddings after graph convolution, the same as the official code
		if self.gcn == 0:
			return self.u_embeddings.weight, self.i_embeddings.weight
		ego = torch.cat([self.u_embeddings.weight, self.i_embeddings.weight], dim=0)
		all_embeddings = [ego]
		for _ in range(self.gcn):
			ego = self.propagator(ego)
			all_embeddings.append(ego)
		embeddings = torch.stack(all_embeddings, dim=1).mean(dim=1)
		return torch.split(embeddings, [self.user_num, self.item_num])

	@torch.no_grad()
	def score_all(self, users):
		# scores over all the items, used by FullRankRunner ([len(users), n_items], column 0 is the padding item)
		u_all, i_all = self._final_embeddings()
		return torch.matmul(u_all[users], i_all.t())

	def forward(self, feed_dict):
		self.check_list = []
		user, items = feed_dict['user_id'], feed_dict['item_id']  # [batch_size], [batch_size, 1 + num_neg]
		u_w, i_w = self.u_embeddings(user), self.i_embeddings(items)  # base embeddings for the regularization
		u_all, i_all = self._final_embeddings()
		u_v, i_v = u_all[user], i_all[items]  # embeddings used for the ranking scores and the NA loss

		prediction = (u_v[:, None, :] * i_v).sum(dim=-1)  # [batch_size, -1]
		out_dict = {'prediction': prediction.view(feed_dict['batch_size'], -1)}

		if feed_dict['phase'] == 'train':
			pos_items = feed_dict['pos_items']  # [batch_size, n_pos]
			i_pos = i_all[pos_items]  # [batch_size, n_pos, d]
			out_dict.update({
				'na': self.na_loss(u_v, i_pos, user, pos_items),
				'reg': 0.5 * (u_w.norm(2).pow(2) + i_w.pow(2).sum()) / u_w.shape[0]
			})
		return out_dict

	def _fn_mask(self, users, items):
		"""
		Locate the training interactions inside a batch.
		:param users: [B] user ids of the batch
		:param items: [B * n_pos] item ids, item j belongs to instance j // n_pos
		:return: bool [B * n_pos, B], True at (j, b) iff (users[b], items[j]) is a training interaction,
				 excluding the positive pair of the instance itself (b == j // n_pos)
		"""
		B, M = users.shape[0], items.shape[0]
		K = M // B
		start, end = self.csr_ptr[users], self.csr_ptr[users + 1]
		deg = end - start
		total = int(deg.sum())
		mask = torch.zeros(M, B, dtype=torch.bool)
		if total == 0:
			return mask
		# 1) clicked items of every user in the batch: row b -> clicked item c
		row = torch.repeat_interleave(torch.arange(B), deg)
		inside = torch.arange(total) - torch.repeat_interleave(torch.cumsum(deg, 0) - deg, deg)
		clicked = self.csr_idx[torch.repeat_interleave(start, deg) + inside]
		# 2) columns j of the batch whose item is c, found with binary search on the sorted item array
		sorted_items, order = torch.sort(items)
		lo = torch.searchsorted(sorted_items, clicked, right=False)
		cnt = torch.searchsorted(sorted_items, clicked, right=True) - lo
		n = int(cnt.sum())
		if n == 0:
			return mask
		off = torch.cumsum(cnt, 0) - cnt
		col = order[torch.repeat_interleave(lo, cnt) + torch.arange(n) - torch.repeat_interleave(off, cnt)]
		mask[col, torch.repeat_interleave(row, cnt)] = True
		for k in range(K):  # exclude the pair of the instance itself
			mask[torch.arange(B) * K + k, torch.arange(B)] = False
		return mask

	def na_loss(self, u_v, i_pos, users, pos_ids):
		"""
		Contrastive objectives, all computed on L2-normalized embeddings.
		:param u_v: [batch_size, d] user embeddings
		:param i_pos: [batch_size, n_pos, d] interacted items of every user (the first one is the target of the BPR loss)
		:param users: [batch_size] user ids, used to locate false negatives
		:param pos_ids: [batch_size, n_pos] ids of the interacted items; the first column acts as the in-batch negative items
		"""
		B, K = i_pos.shape[0], i_pos.shape[1]
		if self.na_mode == 'none':
			return torch.zeros((), device=u_v.device)
		u_n = F.normalize(u_v, dim=-1)  # [B, d]
		i_n = F.normalize(i_pos, dim=-1)  # [B, K, d]
		i0_n = i_n[:, 0, :]  # [B, d]

		if self.na_mode == 'ss':
			# CL-SS, Eq.(9): positives are <u, u> and <i, i>, the self similarity of normalized embeddings is 1
			user_user = torch.matmul(u_n, u_n.t()) / self.tau
			item_item = torch.matmul(i0_n, i0_n.t()) / self.tau
			return torch.logsumexp(user_user, dim=1).mean() + torch.logsumexp(item_item, dim=1).mean() - 2 / self.tau

		mask = self._fn_mask(users, pos_ids.reshape(-1)) if self.fn_mask else None  # [B*K, B]
		pos_u = torch.bmm(i_n, u_n.unsqueeze(-1)).squeeze(-1) / self.tau  # [B, K] sim(u_a, i_ak) / tau
		# ----- user side: positive <u_a, i_ak>, negatives are the other user-item pairs <u_b, i_b> of the batch -----
		s_ui = torch.matmul(u_n, i0_n.t())  # [B, B] sim(u_a, i_b)
		if mask is not None:
			# A false negative keeps the user-user term only ('na'), or is removed from the denominator ('ui')
			s_ui = s_ui.masked_fill(mask[:B].t(), 0 if self.na_mode == 'na' else -float('inf'))
		logits = s_ui / self.tau
		if self.na_mode == 'na':
			# Eq.(13)-(14): the logit of the pair <u_b, i_b> is sim(u_a, i_b) + sim(u_a, u_b)
			logits = logits + torch.matmul(u_n, u_n.t()) / self.tau
		loss = (torch.logsumexp(logits, dim=1).unsqueeze(-1) - pos_u).mean()
		if not self.sym:
			return loss
		# ----- item side (extension): positive <i_ak, u_a>, negatives are the other user-item pairs <u_b, i_b> -----
		i_flat = i_n.reshape(B * K, -1)  # [B*K, d]
		logits_i = torch.matmul(i_flat, i0_n.t()) / self.tau  # [B*K, B] sim(i_ak, i_b)
		if self.na_mode == 'na':
			s_iu = torch.matmul(i_flat, u_n.t())  # [B*K, B] sim(i_ak, u_b)
			if mask is not None:
				s_iu = s_iu.masked_fill(mask, 0)
			logits_i = logits_i + s_iu / self.tau
		loss_i = (torch.logsumexp(logits_i, dim=1) - pos_u.reshape(-1)).mean()
		return 0.5 * (loss + loss_i)

	def loss(self, out_dict: dict) -> torch.Tensor:
		# L = L_BPR + alpha * L_NA + beta * ||E^(0)||^2, Eq.(16)
		return GeneralModel.loss(self, out_dict) + self.alpha * out_dict['na'] + self.reg_lambda * out_dict['reg']

	class Dataset(GeneralModel.Dataset):
		# The runner shuffles item_id inside every training batch, so the positive items of the NA loss are passed separately
		def _get_feed_dict(self, index):
			feed_dict = super()._get_feed_dict(index)
			if self.phase == 'train':
				feed_dict['pos_items'] = self.data['pos_items'][index]
			return feed_dict

		def _prepare_pos_items(self):
			# flattened clicked item lists of all the users, so that extra positive items are sampled in O(1) per instance
			sizes = [len(self.corpus.train_clicked_set.get(u, ())) for u in range(self.corpus.n_users)]
			self._ptr = np.zeros(self.corpus.n_users + 1, dtype=np.int64)
			self._ptr[1:] = np.cumsum(np.array(sizes, dtype=np.int64))
			self._flat_items = np.empty(int(self._ptr[-1]), dtype=np.int64)
			for u in range(self.corpus.n_users):
				self._flat_items[self._ptr[u]:self._ptr[u + 1]] = list(self.corpus.train_clicked_set.get(u, ()))

		def actions_before_epoch(self):
			super().actions_before_epoch()  # sample the negative items for the BPR loss
			targets = np.asarray(self.data['item_id'], dtype=np.int64)
			K = self.model.n_pos
			if K <= 1:
				self.data['pos_items'] = targets[:, None]
				return
			if not hasattr(self, '_flat_items'):
				self._prepare_pos_items()
			users = np.asarray(self.data['user_id'], dtype=np.int64)
			deg = self._ptr[users + 1] - self._ptr[users]
			r = (np.random.rand(len(users), K - 1) * deg[:, None]).astype(np.int64)
			extra = self._flat_items[self._ptr[users][:, None] + r]  # uniformly sampled interacted items
			self.data['pos_items'] = np.concatenate([targets[:, None], extra], axis=1)
