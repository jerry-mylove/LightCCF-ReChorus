# -*- coding: UTF-8 -*-
"""
Figures of the report. They are drawn from the results collected by collect_results.py and written to
results/figures/. A figure is skipped (with a message) when the experiments it needs are not finished yet.

Usage:
  python scripts/collect_results.py && python scripts/plot_results.py
"""

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_experiments as rx  # noqa: E402
import collect_results as cr  # noqa: E402
import argparse  # noqa: E402
DEFAULT_ARGS = argparse.Namespace(lightccf={}, lgcn={}, directau={}, simgcl={}, seeds={}, epoch_cap=0)

FIGURES = os.path.join(rx.RESULTS, 'figures')
COLORS = {'BPRMF': '#8c8c8c', 'BUIR': '#4c78a8', 'DirectAU': '#54a24b', 'LightGCN': '#e45756', 'SimGCL': '#b279a2',
		  'LightCCF': '#d62728'}
LABELS = {'BPRMF': 'BPRMF', 'BUIR': 'BUIR', 'DirectAU': 'DirectAU', 'LightGCN': 'LightGCN', 'SimGCL': 'SimGCL',
		  'LightCCF': 'LightCCF（复现）'}
DATASET_TITLE = {'Grocery': 'Amazon Grocery（稀疏，密度 0.095%）', 'ML-1M': 'MovieLens-1M（稠密，密度 4.4%）'}
SHORT_TITLE = {'Grocery': 'Amazon Grocery', 'ML-1M': 'MovieLens-1M'}
MODEL_ORDER = ['BPRMF', 'BUIR', 'LightGCN', 'SimGCL', 'DirectAU', 'LightCCF']
plt.rcParams.update({
	'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'], 'axes.unicode_minus': False,
	'font.size': 9, 'axes.titlesize': 9.5, 'axes.labelsize': 9, 'legend.fontsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
	'figure.dpi': 120, 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'axes.spines.top': False, 'axes.spines.right': False,
	'axes.grid': True, 'axes.grid.axis': 'y', 'grid.alpha': 0.25, 'grid.linestyle': ':',
})


def save(fig, name):
	os.makedirs(FIGURES, exist_ok=True)
	fig.savefig(os.path.join(FIGURES, name))
	plt.close(fig)
	print('wrote', os.path.join('results', 'figures', name))


def main_id(ds, model, seed=0):
	if model == 'LightCCF':
		return 'main_lightccf__%s__lightccf__%s__s%d' % (ds, cr.lightccf_tag(ds), seed)
	tag = rx.main_baseline(ds, model, cr.DEFAULT_ARGS)[0]
	return 'main_base_%s__%s__%s__%s__s%d' % (ds, ds, model.lower(), tag, seed)


def history(run_id):
	path = os.path.join(rx.RESULTS, 'histories', run_id + '.json')
	if not os.path.exists(path):
		return None
	with open(path, encoding='utf-8') as f:
		return json.load(f)['history']


# ============================================================================= figure 1: the method
def fig_method():
	fig, (left, right) = plt.subplots(1, 2, figsize=(9.2, 3.5), gridspec_kw={'width_ratios': [1.05, 1.25]})
	# ---- left: one training step of the NA loss, with three user-item pairs of a batch ----
	left.set_xlim(0, 1)
	left.set_ylim(0, 1)
	left.axis('off')
	left.set_title('(a) NA 损失的采样：以用户 $u_1$ 为锚点', loc='left')
	users, items = [0.14, 0.5, 0.86], [0.14, 0.5, 0.86]
	for k, y in enumerate(users):
		left.add_patch(Circle((0.16, y), 0.052, facecolor='#fde9c9' if k else '#f9b45a', edgecolor='#9c6500', lw=1.2, zorder=3))
		left.text(0.16, y, '$u_%d$' % (k + 1), ha='center', va='center', fontsize=9, zorder=4)
		left.add_patch(Rectangle((0.79, items[k] - 0.052), 0.104, 0.104, facecolor='#cfe2f3' if k else '#7fb3e0', edgecolor='#1f4e79', lw=1.2, zorder=3))
		left.text(0.842, items[k], '$i_%d$' % (k + 1), ha='center', va='center', fontsize=9, zorder=4)
		left.plot([0.214, 0.79], [y, items[k]], color='#2e7d32', lw=2.4 if k == 0 else 1.4, zorder=2, solid_capstyle='round')
	left.text(0.5, 0.965, '交互对（批内 3 个样本）', ha='center', va='center', fontsize=8.5, color='#555555')
	# the negative pairs of the anchor: the other user-item pairs of the batch
	for k, alpha in ((1, 1.0), (2, 0.45)):
		for target, kind in ((items[k], 'item'), (users[k], 'user')):
			x = 0.79 if kind == 'item' else 0.214
			left.add_patch(FancyArrowPatch((0.20, users[0] + 0.012), (x, target), arrowstyle='-|>', mutation_scale=11,
										   lw=1.3, color='#c62828', ls=(0, (4, 3)), alpha=alpha, shrinkA=9, shrinkB=10,
										   connectionstyle='arc3,rad=0.12' if kind == 'item' else 'arc3,rad=0.42', zorder=1))
	left.text(0.505, 0.325, '推远：$\\mathrm{sim}(u_1,i_2)+\\mathrm{sim}(u_1,u_2)$', ha='center', va='center', fontsize=8.2, color='#c62828')
	left.text(0.505, 0.075, '拉近：$\\mathrm{sim}(u_1,i_1)$', ha='center', va='center', fontsize=8.2, color='#2e7d32')
	left.text(0.5, -0.02, '锚点用户与批内其它“用户-物品对”互为负样本', ha='center', va='top', fontsize=8, color='#555555')

	# ---- right: the pipeline ----
	right.set_xlim(0, 1)
	right.set_ylim(0, 1)
	right.axis('off')
	right.set_title('(b) LightCCF 的训练流程（无图卷积）', loc='left')

	def box(x, y, w, h, text, facecolor):
		right.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.012,rounding_size=0.025', facecolor=facecolor,
										edgecolor='#555555', lw=0.9))
		right.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=8.3, linespacing=1.5)

	def arrow(x0, y0, x1, y1):
		right.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=10, lw=0.9, color='#555555'))

	box(0.27, 0.86, 0.46, 0.105, '用户、物品嵌入表  $E^{(0)}$（基础编码器）', '#eeeeee')
	box(0.03, 0.60, 0.44, 0.15, 'BPR 损失（主任务）\n$-\\log\\sigma(s(u,i)-s(u,j))$', '#e3f2fd')
	box(0.53, 0.585, 0.44, 0.18, 'NA 损失（邻域聚合）\n$-\\frac{s(u,i)}{\\tau}+\\log\\sum_{p} e^{z_p}$\n$z_p=(s(u,i_p)+s(u,u_p))/\\tau$', '#fdecea')
	box(0.20, 0.33, 0.60, 0.105, '$\\mathcal{L}=\\mathcal{L}_{BPR}+\\alpha\\,\\mathcal{L}_{NA}+\\beta\\Vert E^{(0)}\\Vert^2$', '#fff8e1')
	box(0.20, 0.09, 0.60, 0.105, '全量打分  $s(u,i)=\\mathbf{e}_u^{\\top}\\mathbf{e}_i$，复杂度 $O(3Bd+2B^2d)$', '#e8f5e9')
	arrow(0.36, 0.86, 0.27, 0.755)
	arrow(0.64, 0.86, 0.78, 0.77)
	arrow(0.27, 0.585, 0.40, 0.44)
	arrow(0.73, 0.585, 0.60, 0.44)
	arrow(0.5, 0.33, 0.5, 0.20)
	right.text(0.99, 0.50, '$s(\\cdot,\\cdot)$：余弦相似度', fontsize=7.4, color='#777777', ha='right')
	save(fig, 'fig1_method.png')


# ============================================================================= figure 2: main comparison
def fig_main(df):
	t = {ds: cr.table({m: cr.selection(df, ds, m) for m in MODEL_ORDER if len(cr.selection(df, ds, m))}, 'full')
		 for ds in cr.DATASETS}
	order = [m for m in MODEL_ORDER if all(m in t[ds].index for ds in cr.DATASETS)]
	fig, axes = plt.subplots(2, 2, figsize=(8.4, 4.9))
	for r, ds in enumerate(cr.DATASETS):
		for c, metric in enumerate(('NDCG@20', 'HR@20')):
			ax = axes[r, c]
			means = t[ds].loc[order, metric].values
			stds = t[ds].loc[order, metric + '_std'].values
			y = np.arange(len(order))
			ax.barh(y, means, xerr=stds, color=[COLORS[m] for m in order], height=0.62, capsize=2.5,
					error_kw={'lw': 0.9, 'ecolor': '#333333'})
			ax.set_yticks(y)
			ax.set_yticklabels([LABELS[m] for m in order])
			ax.invert_yaxis()
			for yi, v in zip(y, means):
				ax.text(v + stds[yi] + 0.0012, yi, '%.4f' % v, va='center', fontsize=7.6)
			name = 'NDCG@20' if metric == 'NDCG@20' else 'Recall@20'
			ax.set_title('%s — %s' % (DATASET_TITLE[ds], name), loc='left')
			ax.set_xlim(0, (means + stds).max() * 1.22)
			ax.grid(axis='x')
			ax.grid(False, axis='y')
			ax.tick_params(axis='y', length=0)
	fig.suptitle('全量排序协议下的测试结果（3 个随机种子，均值 ± 标准差）', fontsize=9.5, y=1.0)
	fig.tight_layout()
	save(fig, 'fig2_main.png')


# ============================================================================= figure 3: evaluation protocols
def fig_protocol(df):
	""" the framework's own protocol (99 sampled candidates, the sampled dev metric selects the model: validate_<ds> and
		protocol_<ds>) against the full ranking of the main comparison, both on the test set """
	fig, axes = plt.subplots(1, len(cr.DATASETS), figsize=(7.6, 2.9))
	axes = np.atleast_1d(axes)
	hatches = {'full': '', 'samp': '////'}
	for ax, ds in zip(axes, cr.DATASETS):
		full = cr.table({m: cr.selection(df, ds, m) for m in MODEL_ORDER if len(cr.selection(df, ds, m))}, 'full')
		samp = cr.table({m: cr.protocol_selection(df, ds, m) for m in MODEL_ORDER if len(cr.protocol_selection(df, ds, m))}, 'samp')
		mods = [m for m in MODEL_ORDER if m in full.index and m in samp.index]
		x = np.arange(len(mods))
		for i, (protocol, t) in enumerate((('full', full), ('samp', samp))):
			vals = np.array([t.loc[m, 'NDCG@20'] for m in mods])
			rel = vals / vals.max()
			bars = ax.bar(x + (i - 0.5) * 0.36, rel, width=0.34, color=[COLORS[m] for m in mods], alpha=0.95 if i == 0 else 0.55,
						  hatch=hatches[protocol], edgecolor='white', lw=0.6)
			for xi, v in zip(x + (i - 0.5) * 0.36, rel):
				ax.text(xi, v + 0.012, '%.2f' % v, ha='center', fontsize=7)
		ax.set_xticks(x)
		ax.set_xticklabels([LABELS[m].replace('（复现）', '') for m in mods])
		ax.set_ylim(0, 1.16)
		ax.set_ylabel('NDCG@20（相对该协议下的最优模型）')
		ax.set_title(DATASET_TITLE[ds], loc='left')
		bars = [Rectangle((0, 0), 1, 1, facecolor='#bbbbbb'), Rectangle((0, 0), 1, 1, facecolor='#bbbbbb', hatch='////', alpha=0.55)]
		fig.legend(bars, ['全量排序（候选集为全部物品）', '采样协议（1 正 + 99 负）'], loc='lower center', ncol=2, frameon=False,
				   fontsize=7.8, bbox_to_anchor=(0.5, -0.05))
	fig.suptitle('两种评估协议给出的模型强弱关系不一致', fontsize=9.5, y=1.03)
	fig.tight_layout()
	save(fig, 'fig3_protocol.png')


# ============================================================================= figure 4: training curves
def fig_curves():
	models = [m for m in ('BPRMF', 'DirectAU', 'LightGCN', 'SimGCL', 'LightCCF')]
	fig, axes = plt.subplots(2, len(cr.DATASETS), figsize=(8.2, 5.0))
	for c, ds in enumerate(cr.DATASETS):
		for model in models:
			h = history(main_id(ds, model, 0))
			if h is None or not h['epoch']:
				continue
			epoch = np.array(h['epoch'])
			full = np.array(h['dev']['full_NDCG@5'])
			samp = np.array(h['dev']['samp_NDCG@5'])
			axes[0, c].plot(epoch, full, color=COLORS[model], lw=1.5, label=LABELS[model])
			axes[1, c].plot(epoch, samp, color=COLORS[model], lw=1.5, label=LABELS[model])
			# the epoch that is selected by the main protocol (the full-ranking dev metric)
			k = int(np.argmax(full))
			axes[0, c].plot(epoch[k], full[k], 'o', color=COLORS[model], ms=4)
			axes[1, c].plot(epoch[k], samp[k], 'o', color=COLORS[model], ms=4)
		for r, ylab in enumerate(('验证集 NDCG@5\n全量排序（圆点为被选中的 epoch）', '验证集 NDCG@5\n采样协议（同一批运行）')):
			ax = axes[r, c]
			ax.set_xlabel('epoch')
			if c == 0:
				ax.set_ylabel(ylab)
			if r == 0:
				ax.set_title(DATASET_TITLE[ds], loc='left')
			ax.legend(frameon=False, fontsize=7.2)
	fig.tight_layout()
	save(fig, 'fig4_curves.png')


# ============================================================================= figure 5: hyperparameters
def fig_tune(df):
	tune = df[df['group'].str.startswith('tune_') & (df['model'] == 'LightCCF')]
	if not len(tune):
		print('skipped fig5_tune: no tuning runs')
		return
	fig, axes = plt.subplots(1, 3, figsize=(9.4, 2.75), gridspec_kw={'width_ratios': [1, 1, 1.05]})
	for ax, ds in zip(axes[:2], cr.DATASETS):
		part = tune[(tune['group'] == 'tune_' + ds) & (tune['batch_size'] == 512)]
		if not len(part):
			ax.axis('off')
			continue
		taus = sorted(part['tau'].unique())
		alphas = sorted(part['alpha'].unique())
		grid = np.full((len(alphas), len(taus)), np.nan)
		for _, r in part.iterrows():
			grid[alphas.index(r['alpha']), taus.index(r['tau'])] = r['dev_full_NDCG@5']
		cmap = matplotlib.colors.LinearSegmentedColormap.from_list('dev', ['#f7fbff', '#6baed6', '#08306b'])
		cmap.set_bad('#f0f0f0')
		image = ax.pcolormesh(grid, cmap=cmap, vmin=np.nanmin(grid), vmax=np.nanmax(grid), edgecolors='white', linewidth=1.5)
		for i in range(len(alphas)):
			for j in range(len(taus)):
				if not np.isnan(grid[i, j]):
					color = 'white' if (grid[i, j] - np.nanmin(grid)) > 0.6 * (np.nanmax(grid) - np.nanmin(grid)) else '#222222'
					ax.text(j + 0.5, i + 0.5, '%.4f' % grid[i, j], ha='center', va='center', fontsize=7.6, color=color)
				else:
					ax.text(j + 0.5, i + 0.5, '—', ha='center', va='center', fontsize=8, color='#999999')
		ax.set_xticks(np.arange(len(taus)) + 0.5)
		ax.set_xticklabels(['%.2f' % t for t in taus])
		ax.set_yticks(np.arange(len(alphas)) + 0.5)
		ax.set_yticklabels(['%g' % a for a in alphas])
		ax.set_xlabel('温度 $\\tau$')
		ax.set_ylabel('NA 损失权重 $\\alpha$')
		ax.set_title('%s：batch=512 的 dev NDCG@5' % ('Grocery' if ds == 'Grocery' else 'ML-1M'), loc='left')
		ax.grid(False)
		ax.invert_yaxis()
		fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03).ax.tick_params(labelsize=7)
	ax = axes[2]
	marks = ['o', 's', '^']
	for k, (metric, label) in enumerate((('dev_full_NDCG@5', 'dev NDCG@5'), ('test_full_NDCG@5', 'test NDCG@5'), ('test_full_NDCG@20', 'test NDCG@20'))):
		for ds, ls in (('Grocery', '-'), ('ML-1M', '--')):
			part = tune[(tune['group'] == 'tune_' + ds) & (tune['alpha'] == 1) & (np.isclose(tune['tau'], 0.3))]
			part = part.sort_values('batch_size')
			if len(part):
				ax.plot(part['batch_size'], part[metric], marker=marks[k], ls=ls, lw=1.2, ms=4.5,
						color=COLORS['BUIR'] if ds == 'Grocery' else COLORS['DirectAU'],
						label='%s，%s' % ('Grocery' if ds == 'Grocery' else 'ML-1M', label))
	ax.set_xscale('log', base=2)
	ax.set_xticks([512, 1024, 2048])
	ax.set_xticklabels(['512', '1024', '2048'])
	ax.set_xlabel('batch size（ML-1M 只跑了 512）')
	ax.set_title('batch size 的影响（$\\tau$=0.3，$\\alpha$=1）', loc='left')
	ax.legend(frameon=False, fontsize=6.8, ncol=1)
	fig.tight_layout()
	save(fig, 'fig5_tune.png')


# ============================================================================= figure 6: ablations
def fig_ablation(df):
	fig, axes = plt.subplots(2, 2, figsize=(8.6, 5.3))
	bar_colors = ['#8c8c8c', '#b0b0b0', '#d0d0d0', '#4c78a8', '#d62728']
	for r, ds in enumerate(cr.DATASETS):
		main_runs = cr.selection(df, ds, 'LightCCF')
		ax = axes[r, 0]
		if len(main_runs):
			# the contrastive variants use the weight selected for the NA loss on this dataset, and CL-SS also a smaller one
			names = [('BPR only', '仅 BPR', 'none'), ('CL-SS', 'CL-SS α=%g' % cr.rx.main_config(ds, DEFAULT_ARGS)[2], 'ss'),
					 ('CL-SS a0.1', 'CL-SS α=0.1', 'ss_a0.1'), ('CL-UI', 'CL-UI', 'ui')]
			abl = df[df['group'] == 'ablation_mode_' + ds]
			members = [(label, abl[abl['tag'] == tag]) for _, label, tag in names] + [('LightCCF（NA）', main_runs)]
			members = [(k, f) for k, f in members if len(f)]
			t = cr.table(dict(members), 'full')
			x = np.arange(len(members))
			vals = [t.loc[k, 'NDCG@20'] for k, _ in members]
			stds = [t.loc[k, 'NDCG@20_std'] for k, _ in members]
			ax.bar(x, vals, yerr=stds, color=bar_colors[:len(x) - 1] + ['#d62728'], capsize=2.5, width=0.62,
				   error_kw={'lw': 0.9})
			for xi, v in zip(x, vals):
				ax.text(xi, v * 1.04 + 0.001, '%.4f' % v, ha='center', fontsize=7.4)
			ax.set_xticks(x)
			ax.set_xticklabels([k for k, _ in members], fontsize=7.8)
			ax.set_ylabel('测试 NDCG@20（全量排序）')
			ax.set_ylim(0, max(vals) * 1.2)
			ax.set_title('%s — 对比目标的选择' % DATASET_TITLE[ds], loc='left')
		ax = axes[r, 1]
		g = df[df['group'] == 'ablation_gcn_' + ds]
		if len(g):
			batch = int(g['batch_size'].mode().iloc[0])
			layers = [k for k in (0, 1, 2, 3) if len(g[(g['gcn'] == k) & (g['batch_size'] == batch)])]
			t = cr.table({k: g[(g['gcn'] == k) & (g['batch_size'] == batch)] for k in layers}, 'full')
			means = [t.loc[k, 'NDCG@20'] for k in layers]
			stds = [t.loc[k, 'NDCG@20_std'] for k in layers]
			xs = list(layers)
			if 0 not in layers and len(main_runs) and int(main_runs['batch_size'].mode().iloc[0]) == batch:
				# the 0-layer encoder is the main configuration itself; show it as the reference point
				tm = cr.table({0: main_runs}, 'full')
				xs = [0] + xs
				means = [tm.loc[0, 'NDCG@20']] + means
				stds = [tm.loc[0, 'NDCG@20_std']] + stds
			ax.errorbar(xs, means, yerr=stds, marker='o', lw=1.4, capsize=3, color='#d62728')
			for k, v in zip(xs, means):
				ax.text(k, v * 1.05 + 0.001, '%.4f' % v, ha='center', fontsize=7.4)
			ax.set_xticks(xs)
			ax.set_xlabel('LightGCN 编码器的层数')
			ax.set_ylabel('测试 NDCG@20（全量排序）')
			ax.set_ylim(0, max(means) * 1.25)
			ax.set_title('%s — 是否叠加图卷积（batch=%d）' % (DATASET_TITLE[ds], batch), loc='left')
		else:
			ax.axis('off')
	fig.tight_layout()
	save(fig, 'fig6_ablation.png')


# ============================================================================= figure 7: extensions
def fig_extension(df):
	parts = [(ds, cr.selection(df, ds, 'LightCCF'), df[df['group'] == 'extension_' + ds]) for ds in cr.DATASETS]
	parts = [(ds, m, e) for ds, m, e in parts if len(m)]
	if not parts:
		print('skipped fig7_extension: no extension runs')
		return
	names = ['LightCCF', '+对称 NA（sym）', '+假负样本屏蔽（fnmask）', '+2 个正样本', '+4 个正样本', '+三者合并']
	tags = [None, 'sym', 'fnmask', 'npos2', 'npos4', 'all']
	fig, axes = plt.subplots(1, len(parts), figsize=(3.9 * len(parts), 3.0), squeeze=False)
	for ax, (ds, main_runs, ext) in zip(axes[0], parts):
		members = [(n, main_runs if t is None else ext[ext['tag'] == t]) for n, t in zip(names, tags)]
		members = [(n, f) for n, f in members if len(f)]
		t = cr.table(dict(members), 'full')
		x = np.arange(len(members))
		vals = np.array([t.loc[n, 'NDCG@20'] for n, _ in members])
		stds = np.array([t.loc[n, 'NDCG@20_std'] for n, _ in members])
		colors = ['#d62728'] + ['#f4a582'] * (len(x) - 1)
		ax.bar(x, vals, yerr=stds, color=colors, capsize=2.5, width=0.62, error_kw={'lw': 0.9})
		for xi, v in zip(x, vals):
			ax.text(xi, v + 0.0008, '%.4f' % v, ha='center', fontsize=7.4)
		ax.axhline(vals[0], color='#d62728', lw=0.8, ls=':', zorder=0)
		ax.set_xticks(x)
		ax.set_xticklabels([n for n, _ in members], rotation=16, ha='right', fontsize=7.6)
		ax.set_ylabel('测试 NDCG@20（全量排序）')
		low = (vals - stds).min()
		ax.set_ylim(max(0, low * 0.94), (vals + stds).max() * 1.035)
		ax.set_title(DATASET_TITLE[ds], loc='left')
	fig.suptitle('在 LightCCF 上叠加的三项改进（3 个随机种子，均值 ± 标准差；纵轴未从 0 开始）', fontsize=9, y=1.04)
	fig.tight_layout()
	save(fig, 'fig7_extension.png')


# ============================================================================= figure 8: efficiency
def fig_efficiency():
	path = os.path.join(rx.RESULTS, 'table_efficiency.csv')
	if not os.path.exists(path):
		print('skipped fig8_efficiency: no benchmark (scripts/benchmark_efficiency.py)')
		return
	eff = pd.read_csv(path)
	epochs = pd.read_csv(os.path.join(rx.RESULTS, 'table_epochs.csv')).set_index(['dataset', 'model'])
	models = [m for m in MODEL_ORDER if m in set(eff['model'])]
	fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.9), gridspec_kw={'width_ratios': [1.15, 1.15, 1.0]})
	for ax, key, title, ylab, log in ((axes[0], 'train_s_epoch', '每个 epoch 的训练时间', '秒 / epoch', True),
									  (axes[1], 'eval_s_epoch', '每次全量评估的时间', '秒 / 次', True)):
		x = np.arange(len(models))
		for i, ds in enumerate(cr.DATASETS):
			part = eff[eff['dataset'] == ds].set_index('model').reindex(models)
			vals = part[key].values
			ax.bar(x + (i - 0.5) * 0.36, vals, width=0.34, color=[COLORS[m] for m in models], alpha=1.0 if i == 0 else 0.5,
				   hatch='' if i == 0 else '////', edgecolor='white', lw=0.6)
			for xi, v in zip(x + (i - 0.5) * 0.36, vals):
				if not np.isnan(v):
					ax.text(xi, v * 1.08, ('%.0f' % v if v >= 10 else '%.2g' % v), ha='center', fontsize=6.8)
		if log:
			ax.set_yscale('log')
		ax.set_xticks(x)
		ax.set_xticklabels(models, rotation=20, ha='right')
		ax.set_ylabel(ylab)
		ax.set_title(title, loc='left')
		ax.legend(['Grocery', 'ML-1M'], frameon=False, fontsize=7.4)
		ax.grid(axis='y')
		ax.grid(False, axis='x')
	ax = axes[2]
	x = np.arange(len(models))
	for i, ds in enumerate(cr.DATASETS):
		part = eff[eff['dataset'] == ds].set_index('model').reindex(models)
		vals = []
		for m in models:
			e = epochs.loc[(ds, m)] if (ds, m) in epochs.index else None
			vals.append(np.nan if e is None or np.isnan(part.loc[m, 'train_s_epoch'])
						else part.loc[m, 'train_s_epoch'] * e['best_epoch'] + part.loc[m, 'eval_s_epoch'] * e['n_epochs'])
		vals = np.array(vals) / 60.0
		ax.bar(x + (i - 0.5) * 0.36, vals, width=0.34, color=[COLORS[m] for m in models], alpha=1.0 if i == 0 else 0.5,
			   hatch='' if i == 0 else '////', edgecolor='white', lw=0.6)
		for xi, v in zip(x + (i - 0.5) * 0.36, vals):
			if not np.isnan(v):
				ax.text(xi, v * 1.08, '%.1f' % v, ha='center', fontsize=6.8)
		ax.set_yscale('log')
	ax.set_xticks(x)
	ax.set_xticklabels(models, rotation=20, ha='right')
	ax.set_ylabel('分钟（对数坐标）')
	ax.set_title('训练到最优 epoch 的总时间', loc='left')
	ax.legend(['Grocery', 'ML-1M'], frameon=False, fontsize=7.4)
	ax.grid(axis='y')
	ax.grid(False, axis='x')
	fig.suptitle('单核效率基准（一个进程独占一个 P 核，单线程）', fontsize=9.5, y=1.03)
	fig.tight_layout()
	save(fig, 'fig8_efficiency.png')


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument('--only', nargs='*', default=[], help='Draw only these figures, e.g. --only main curves')
	args = parser.parse_args()
	df = cr.load_runs()
	wanted = lambda name: not args.only or name in args.only
	if wanted('method'):
		fig_method()
	if wanted('main'):
		fig_main(df)
	if wanted('protocol'):
		fig_protocol(df)
	if wanted('curves'):
		fig_curves()
	if wanted('tune'):
		fig_tune(df)
	if wanted('ablation'):
		fig_ablation(df)
	if wanted('extension'):
		fig_extension(df)
	if wanted('efficiency'):
		fig_efficiency()


if __name__ == '__main__':
	main()
