# -*- coding: UTF-8 -*-

""" SimGCL
Reference:
	"Are Graph Augmentations Necessary? Simple Graph Contrastive Learning for Collaborative Filtering"
	Yu et al., SIGIR'2022.
The model follows the implementation of the authors (Coder-Yu/SELFRec, model/graph/SimGCL.py): the uniform noise is
added to the unnormalized embeddings after every graph convolution layer, the final embedding is the mean of the
layer-1..L embeddings, and the InfoNCE loss is computed over the unique users and items of the batch.
CMD example:
	python main.py --model_name SimGCL --dataset Grocery_and_Gourmet_Food --path ../data \
	               --emb_size 64 --n_layers 3 --eps 0.1 --tau 0.2 --cl_weight 0.5 --batch_size 2048
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.BaseModel import GeneralModel
from models.general.LightGCN import LightGCNBase
from utils.layers import BipartitePropagator


class SimGCL(GeneralModel):
	reader = 'BaseReader'
	runner = 'FullRankRunner'
	extra_log_args = ['emb_size', 'n_layers', 'eps', 'tau', 'cl_weight', 'batch_size']
	fast_fit = True  # the training feed dicts only contain the arrays of FullRankRunner._epoch_arrays

	@staticmethod
	def parse_model_args(parser):
		parser.add_argument('--emb_size', type=int, default=64,
							help='Size of embedding vectors.')
		parser.add_argument('--n_layers', type=int, default=3,
							help='Number of graph convolution layers.')
		parser.add_argument('--eps', type=float, default=0.1,
							help='Scale of the uniform noise.')
		parser.add_argument('--tau', type=float, default=0.2,
							help='Temperature of InfoNCE.')
		parser.add_argument('--cl_weight', type=float, default=0.5,
							help='Weight of the contrastive loss (lambda in the paper).')
		parser.add_argument('--reg_lambda', type=float, default=1e-4,
							help='L2 regularization weight of the embeddings in the BPR loss (an explicit loss term).')
		parser.add_argument('--dense_adj', type=int, default=-1,
							help='Graph convolution with the dense user-item block (1), the sparse adjacency (0), or the cheaper one (-1).')
		return GeneralModel.parse_model_args(parser)

	def __init__(self, args, corpus):
		super().__init__(args, corpus)
		self.emb_size = args.emb_size
		self.n_layers = args.n_layers
		self.eps = args.eps
		self.tau = args.tau
		self.cl_weight = args.cl_weight
		self.reg_lambda = args.reg_lambda
		self._define_params()
		# The same normalized adjacency matrix as the LightGCN baseline
		norm_adj = LightGCNBase.build_adjmat(self.user_num, self.item_num, corpus.train_clicked_set)
		self.propagator = BipartitePropagator(self.user_num, norm_adj, args.dense_adj, self.device)

	def _define_params(self):
		self.u_embeddings = nn.Embedding(self.user_num, self.emb_size)
		self.i_embeddings = nn.Embedding(self.item_num, self.emb_size)
		nn.init.xavier_uniform_(self.u_embeddings.weight)
		nn.init.xavier_uniform_(self.i_embeddings.weight)

	def _propagate(self, perturbed=False):
		# mean of the layer-1..L embeddings; the layer-0 embeddings are not included, as in the official implementation
		ego = torch.cat([self.u_embeddings.weight, self.i_embeddings.weight], dim=0)
		all_embeddings = list()
		for _ in range(self.n_layers):
			ego = self.propagator(ego)
			if perturbed:
				# uniform noise of the paper: e' = e + sign(e) * (xi / ||xi||) * eps with xi ~ U(0, 1)^d
				ego = ego + torch.sign(ego) * F.normalize(torch.rand_like(ego), dim=-1) * self.eps
			all_embeddings.append(ego)
		return torch.stack(all_embeddings, dim=1).mean(dim=1)

	@staticmethod
	def infonce(view1, view2, tau):
		# -mean(log softmax of the positive pair) over the batch, i.e. the other nodes of the batch are the negatives
		view1, view2 = F.normalize(view1, dim=-1), F.normalize(view2, dim=-1)
		return -torch.diagonal(F.log_softmax(torch.matmul(view1, view2.t()) / tau, dim=1)).mean()

	@torch.no_grad()
	def score_all(self, users):
		# scores over all the items, used by FullRankRunner ([len(users), n_items], column 0 is the padding item)
		u_all, i_all = torch.split(self._propagate(), [self.user_num, self.item_num])
		return torch.matmul(u_all[users], i_all.t())

	def forward(self, feed_dict):
		self.check_list = []
		user, items = feed_dict['user_id'], feed_dict['item_id']  # [batch_size], [batch_size, 1 + num_neg]
		u_all, i_all = torch.split(self._propagate(), [self.user_num, self.item_num])
		u_v, i_v = u_all[user], i_all[items]

		prediction = (u_v[:, None, :] * i_v).sum(dim=-1)  # [batch_size, -1]
		out_dict = {'prediction': prediction.view(feed_dict['batch_size'], -1)}

		if feed_dict['phase'] == 'train':
			# The runner shuffles item_id inside the batch, so the target item is read from pos_items
			pos = feed_dict['pos_items'][:, 0]
			# Two perturbed views of the same node form the positive pair of InfoNCE
			u_v1, i_v1 = torch.split(self._propagate(perturbed=True), [self.user_num, self.item_num])
			u_v2, i_v2 = torch.split(self._propagate(perturbed=True), [self.user_num, self.item_num])
			user_idx, item_idx = torch.unique(user), torch.unique(pos)
			out_dict['cl'] = self.infonce(u_v1[user_idx], u_v2[user_idx], self.tau) + \
							 self.infonce(i_v1[item_idx], i_v2[item_idx], self.tau)
			out_dict['reg'] = (u_v.norm(2) + i_all[pos].norm(2)) / u_v.shape[0]
		return out_dict

	def loss(self, out_dict: dict) -> torch.Tensor:
		# L = L_BPR + cl_weight * (InfoNCE_users + InfoNCE_items) + reg_lambda * (||u||_2 + ||i_pos||_2) / batch_size
		return GeneralModel.loss(self, out_dict) + self.cl_weight * out_dict['cl'] + self.reg_lambda * out_dict['reg']

	class Dataset(GeneralModel.Dataset):
		# The runner shuffles item_id inside every training batch, so the positive item is passed separately
		def _get_feed_dict(self, index):
			feed_dict = super()._get_feed_dict(index)
			if self.phase == 'train':
				feed_dict['pos_items'] = self.data['pos_items'][index]
			return feed_dict

		def actions_before_epoch(self):
			super().actions_before_epoch()  # sample the negative items for the BPR loss
			self.data['pos_items'] = np.asarray(self.data['item_id'], dtype=np.int64)[:, None]
