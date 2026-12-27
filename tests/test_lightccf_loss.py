# -*- coding: UTF-8 -*-
"""
Check the contrastive objectives of LightCCF against the official implementation.

`official_neighbor_aggregate_loss` and `official_info_nce_loss` below are copied verbatim from
https://github.com/ZzYUuuu/LightCCF (utility/losses.py), the authors' implementation of
"Unveiling Contrastive Learning's Capability of Neighborhood Aggregation for Collaborative Filtering" (SIGIR'25).

The only difference between the two implementations is a smoothing term of the official code: it evaluates
-log(ratio + 1e-5) instead of -log(ratio). This script checks that
  * the loss values agree once the term is removed analytically, and
  * for every anchor a, the gradient of the official NA loss equals the gradient of Eq.(14) of the paper
    scaled by r_a / (r_a + 1e-5), where r_a is the softmax probability of the positive pair of a.

Usage (from the repository root):
    python tests/test_lightccf_loss.py
"""

import os
import sys
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from models.general.LightCCF import LightCCF  # noqa: E402

EPSILON = 10e-6  # the smoothing term of the official code


# ----------------------------------------------------------------------------- official code
def official_neighbor_aggregate_loss(embedding1, embedding2, tau):
    embedding1 = torch.nn.functional.normalize(embedding1)
    embedding2 = torch.nn.functional.normalize(embedding2)

    pos_score = (embedding1 * embedding2).sum(dim=-1)
    pos_score = torch.exp(pos_score / tau)

    total_score = torch.matmul(embedding1, embedding2.transpose(0, 1)) + torch.matmul(embedding1, embedding1.transpose(0, 1))
    total_score = torch.exp(total_score / tau).sum(dim=1)

    na_loss = -torch.log(pos_score / total_score + 10e-6)
    return torch.mean(na_loss)


def official_info_nce_loss(embedding1, embedding2, temperature):
    embedding1 = torch.nn.functional.normalize(embedding1)
    embedding2 = torch.nn.functional.normalize(embedding2)

    pos_score = (embedding1 * embedding2).sum(dim=-1)
    pos_score = torch.exp(pos_score / temperature)

    total_score = torch.matmul(embedding1, embedding2.transpose(0, 1))
    total_score = torch.exp(total_score / temperature).sum(dim=1)

    cl_loss = -torch.log(pos_score / total_score + 10e-6)
    return torch.mean(cl_loss)


# ----------------------------------------------------------------------------- helpers
def our_loss(user, item, tau, mode):
	""" the NA loss of our implementation for a batch of single-interaction users; mode: 'na' or 'ui' """
	model = object.__new__(LightCCF)  # the loss needs no parameters
	model.tau, model.na_mode, model.fn_mask, model.sym = tau, mode, 0, 0
	return model.na_loss(user, item[:, None, :], torch.arange(user.shape[0]), torch.zeros(user.shape[0], 1, dtype=torch.long))


def softmax_probability(user, item, tau, mode):
	""" ratio r_a of the positive pair of anchor a: exp(sim(u_a, i_a) / tau) divided by the sum of exp(logit_ab / tau)
		over the batch, with the negatives of the NA loss (other items plus the users themselves) or of the UI loss """
	u, i = F.normalize(user, dim=-1).double(), F.normalize(item, dim=-1).double()
	logits = torch.matmul(u, i.t())
	if mode == 'na':
		logits = logits + torch.matmul(u, u.t())
	logits = logits / tau
	return torch.exp((u * i).sum(dim=-1) / tau) / torch.exp(logits).sum(dim=1)


def smoothing_term(user, item, tau, mode):
	""" mean over the anchors of log(1 + eps / r_a), the amount by which -log(r + eps) is below -log(r) """
	r = softmax_probability(user, item, tau, mode)
	return torch.log(1 + EPSILON / r).mean().item()


def capture_last(function, operation):
	""" Call `function` while recording the outputs of `operation`; the last recorded output is returned.
		It is the per-anchor loss: the output of torch.logsumexp in our implementation (minus the positive pair, which
		the caller subtracts) and of torch.log in the official code (which negates it, hence the caller negates it). """
	recorded, original = list(), operation

	def recording(*args, **kwargs):
		out = original(*args, **kwargs)
		recorded.append(out)
		return out

	setattr(torch, operation.__name__, recording)
	try:
		function()
	finally:
		setattr(torch, operation.__name__, original)
	return recorded[-1]


# ----------------------------------------------------------------------------- checks
def check_values():
	""" loss values over batch sizes, temperatures and embedding scales """
	worst = 0.0
	for batch in (1, 7, 64, 512):
		for tau in (0.2, 0.25, 0.3):
			for scale in (0.01, 1.0, 10.0):  # small, unit and large embedding norms
				user, item = torch.randn(batch, 64) * scale, torch.randn(batch, 64) * scale
				for mode, official in (('na', official_neighbor_aggregate_loss), ('ui', official_info_nce_loss)):
					# the official value is lower than the exact objective by the mean of log(1 + eps / r_a)
					exact = official(user, item, tau).item() + smoothing_term(user, item, tau, mode)
					diff = abs(our_loss(user, item, tau, mode).item() - exact)
					assert diff < 1e-4 * max(1.0, exact), (batch, tau, scale, mode, exact, diff)  # float32 rounding
					worst = max(worst, diff)
	return worst


def check_gradients():
	""" per-anchor gradients in float64, so that the relation is exact up to rounding """
	torch.manual_seed(0)
	worst, smoothing = 0.0, 0.0
	for batch in (7, 64, 512):
		for tau in (0.2, 0.25, 0.3):
			user, item = torch.randn(batch, 64).double(), torch.randn(batch, 64).double()
			r = softmax_probability(user, item, tau, 'na')
			a, b = user.clone().requires_grad_(True), item.clone().requires_grad_(True)
			logsumexp_each = capture_last(lambda: our_loss(a, b, tau, 'na'), torch.logsumexp)  # [batch]
			pos_each = (F.normalize(a, dim=-1) * F.normalize(b, dim=-1)).sum(dim=-1) / tau
			ours_each = logsumexp_each - pos_each  # Eq.(14) of the paper, one value per anchor
			c, d = user.clone().requires_grad_(True), item.clone().requires_grad_(True)
			official_each = -capture_last(lambda: official_neighbor_aggregate_loss(c, d, tau), torch.log)
			for anchor in range(0, batch, max(batch // 8, 1)):  # up to eight anchors of every batch
				factor = r[anchor] / (r[anchor] + EPSILON)
				for ours_input, official_input in ((a, c), (b, d)):
					g_ours = torch.autograd.grad(ours_each[anchor], ours_input, retain_graph=True)[0]
					g_official = torch.autograd.grad(official_each[anchor], official_input, retain_graph=True)[0]
					scale = g_official.abs().max().item()
					worst = max(worst, (g_official - factor * g_ours).abs().max().item() / scale)
					smoothing = max(smoothing, (g_official - g_ours).abs().max().item() / scale)  # without the factor
					assert worst < 1e-9, (batch, tau, anchor, worst)
	return worst, smoothing


if __name__ == '__main__':
	torch.manual_seed(0)
	worst_value = check_values()
	worst_grad, smoothing = check_gradients()
	print('Loss values agree with the official implementation once its 1e-5 smoothing term is removed: '
		  'max |difference| = %.1e' % worst_value)
	print('Per-anchor gradients agree in float64: max relative |g_official - r/(r+1e-5) * g_ours| = %.1e '
		  '(%.1e without the factor, i.e. the smoothing term shrinks the official gradient by at most %.2f%%)'
		  % (worst_grad, smoothing, smoothing * 100))
