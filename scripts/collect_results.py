# -*- coding: UTF-8 -*-
"""
Collect the experiment results.
It reads every results/runs_*.csv written by run_experiments.py (one row per run), aggregates them over the random
seeds (mean +- std) and writes the tables to results/table_*.csv together with a readable digest, results/summary.md.

Usage:
  python scripts/collect_results.py
"""

import os
import sys
import glob
import json
import socket
import argparse
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_experiments as rx  # noqa: E402  (the configurations of the main comparison)

ROOT, RESULTS = rx.ROOT, rx.RESULTS
DATASETS = ['Grocery', 'ML-1M']
BASELINES = ['BPRMF', 'BUIR', 'DirectAU', 'LightGCN', 'SimGCL']
METRICS = ['NDCG@5', 'NDCG@10', 'NDCG@20', 'HR@5', 'HR@10', 'HR@20']
# HR@5 and NDCG@5 that the framework itself reports under its own protocol (99 sampled candidates per case): on Grocery
# the demo results of ReChorus 2.0 (docs/demo_scripts_results/README.md), on ML-1M Table 4 of the ReChorus paper
# (软件学报, 2022, 33(4)), which has neither LightGCN nor DirectAU
PUBLISHED = {
	'Grocery': {'BPRMF': (0.3549, 0.2486), 'LightGCN': (0.3705, 0.2564), 'BUIR': (0.3701, 0.2567), 'DirectAU': (0.3911, 0.2779)},
	'ML-1M': {'BPRMF': (0.5103, 0.3544), 'BUIR': (0.4429, 0.3001)},
}
DEFAULT_ARGS = argparse.Namespace(lightccf={}, lgcn={}, directau={}, simgcl={}, seeds={}, epoch_cap=0)
LOCAL_HOST = socket.gethostname()  # the machine of the efficiency measurements; rows without a host ran here as well


def load_runs():
	frames = list()
	for path in sorted(glob.glob(os.path.join(RESULTS, 'runs_*.csv'))):
		frames.append(pd.read_csv(path, encoding='utf-8'))
	if not frames:
		raise SystemExit('No results/runs_*.csv found.')
	df = pd.concat(frames, ignore_index=True)
	df = df[df['status'] == 'ok'].copy()
	df = df.drop_duplicates('id', keep='last')
	for col in [c for c in df.columns if '@' in c or c.startswith(('train_s', 'eval_s', 'wall_s', 'best_epoch', 'n_epochs'))]:
		df[col] = pd.to_numeric(df[col], errors='coerce')
	for key, col in [('--tau', 'tau'), ('--alpha', 'alpha'), ('--na_mode', 'na_mode'), ('--sym', 'sym'), ('--fn_mask', 'fn_mask'),
					('--n_pos', 'n_pos'), ('--gcn', 'gcn'), ('--batch_size', 'batch_size'), ('--n_layers', 'n_layers'),
					('--lr', 'lr'), ('--gamma', 'gamma'), ('--cl_weight', 'cl_weight'), ('--main_protocol', 'main_protocol')]:
		df[col] = df['args'].astype(str).apply(lambda a: value_of(a, key))
		if col != 'na_mode' and col != 'main_protocol':
			df[col] = pd.to_numeric(df[col], errors='coerce')
	return df


def value_of(args, key):
	tokens = str(args).split()
	return tokens[tokens.index(key) + 1] if key in tokens else np.nan


def lightccf_tag(ds):
	batch, tau, alpha = rx.main_config(ds, DEFAULT_ARGS)
	return 'b%s_t%s_a%s' % (batch, tau, rx.number(alpha))


def simgcl_tags(ds):
	""" the tags a SimGCL run of the main comparison can carry on a dataset: on ML-1M the learning rate comes from the
		finished probes of tune_simgcl_ML-1M when the run starts (resolve_simgcl_ml1m), so every candidate is accepted """
	if ds != 'ML-1M':
		return [rx.main_baseline(ds, 'SimGCL', DEFAULT_ARGS)[0]]
	tags = []
	for batch, layers, cl_weight, lr in rx.TUNE['simgcl_ml1m'] + [rx.SIMGCL_MAIN[ds]]:
		tag = rx.simgcl_tag(batch, layers, cl_weight, lr)
		if tag not in tags:
			tags.append(tag)
	return tags


def selection(df, ds, model):
	""" rows of the main comparison for one model on one dataset: the configuration that actually ran when there are
		finished runs (one tag per model and dataset), otherwise the planned one; empty when nothing of it ran """
	if model == 'LightCCF':
		frame = df[(df['group'] == 'main_lightccf') & (df['dataset'] == ds) & (df['tag'] == lightccf_tag(ds))]
	else:
		planned = simgcl_tags(ds) if model == 'SimGCL' else [rx.main_baseline(ds, model, DEFAULT_ARGS)[0]]
		frame = df[(df['group'] == 'main_base_' + ds) & (df['dataset'] == ds) & (df['model'] == model)]
		used = frame[frame['tag'].isin(planned)]
		frame = frame[frame['tag'].isin(list(used['tag'].unique()))] if len(used) else frame.iloc[:0]
	return frame


def protocol_selection(df, ds, model):
	""" rows of a model on a dataset under the framework's own protocol (validate_<ds> or protocol_<ds>: 99 sampled
		candidates per case, the sampled dev metric selects the model), with the configuration of the main comparison
		(the tags there carry the suffix _samp) """
	used = selection(df, ds, model)
	tags = list(used['tag'].unique()) if len(used) else None
	frame = df[df['group'].isin(['validate_' + ds, 'protocol_' + ds]) & (df['dataset'] == ds) & (df['model'] == model)]
	return frame[frame['tag'].str.replace('_samp$', '', regex=True).isin(tags)] if tags else frame


def main_members(df, ds, protocol):
	""" [(model, rows)] of the main comparison on a dataset under a protocol """
	if protocol == 'samp':  # the framework's own protocol selects the model by its sampled dev metric
		found = [(m, protocol_selection(df, ds, m)) for m in BASELINES + ['LightCCF']]
	else:
		found = [(m, selection(df, ds, m)) for m in BASELINES + ['LightCCF']]
	return [(m, f) for m, f in found if len(f)]


def local_cpu(frame):
	""" the rows that ran on the processor of this machine (the others carry another host or a GPU) """
	host = frame['host'] if 'host' in frame else pd.Series(None, index=frame.index, dtype=object)
	device = frame['device'] if 'device' in frame else pd.Series(None, index=frame.index, dtype=object)
	unknown = lambda s: s.isna() | (s.astype(str) == '')  # noqa: E731  (rows written before the columns existed)
	return frame[(unknown(host) | (host == LOCAL_HOST)) & (unknown(device) | (device == 'cpu'))]


def validate_table(df, ds):
	""" the framework's protocol against the numbers the framework itself reports (None without finished runs) """
	rows = list()
	for model, (hr, ndcg) in PUBLISHED[ds].items():
		f = protocol_selection(df, ds, model)
		if len(f):
			rows.append(dict(model=model, n=len(f), HR5=f['test_samp_HR@5'].mean(), HR5_std=f['test_samp_HR@5'].std(),
							  HR5_published=hr, NDCG5=f['test_samp_NDCG@5'].mean(), NDCG5_std=f['test_samp_NDCG@5'].std(),
							  NDCG5_published=ndcg))
	return pd.DataFrame(rows).set_index('model') if rows else None


def aggregate(frame, protocol, metrics=METRICS):
	""" mean, std and number of seeds of the test metrics over the runs of `frame` """
	row = dict(n=len(frame))
	for metric in metrics:
		values = frame['test_%s_%s' % (protocol, metric)].dropna().astype(float).values
		row[metric] = values.mean() if len(values) else np.nan
		row[metric + '_std'] = values.std(ddof=1) if len(values) > 1 else 0.0
	return row


def table(frame_by_name, protocol, metrics=METRICS):
	cols = ['n'] + [m for metric in metrics for m in (metric, metric + '_std')]
	if not frame_by_name:  # nothing finished yet
		return pd.DataFrame(columns=cols)
	return pd.DataFrame({name: aggregate(frame, protocol, metrics) for name, frame in frame_by_name.items()}).T[cols]


def cell(t, name, metric):
	if name not in t.index or pd.isna(t.loc[name, metric]):
		return '—'
	return '%.4f ± %.4f' % (t.loc[name, metric], t.loc[name, metric + '_std'])


def show(t, metrics, names=None):
	lines = ['| 模型 | 种子数 | ' + ' | '.join(metrics) + ' |', '|---|---|' + '---|' * len(metrics)]
	for name in (names or t.index):
		n = '' if name not in t.index else int(t.loc[name, 'n'])
		lines.append('| %s | %s | ' % (name, n) + ' | '.join(cell(t, name, m) for m in metrics) + ' |')
	return '\n'.join(lines)


def paired_p(ours, theirs, column):
	""" p-value of a paired t-test over the common seeds (NaN with fewer than two common seeds) """
	a = ours.set_index('seed')[column]
	b = theirs.set_index('seed')[column]
	common = a.index.intersection(b.index)
	if len(common) < 2:
		return np.nan, None
	diff = (a[common] - b[common]).values
	return stats.ttest_rel(a[common].values, b[common].values).pvalue, diff


def main():
	df = load_runs()
	os.makedirs(RESULTS, exist_ok=True)
	df.to_csv(os.path.join(RESULTS, 'all_runs.csv'), index=False, encoding='utf-8-sig')
	out = ['# 实验结果汇总（由 scripts/collect_results.py 自动生成）\n', '共 %d 个成功完成的运行。\n' % len(df)]

	# ---------------- main comparison ----------------
	for ds in DATASETS:
		for protocol in ('full', 'samp'):
			parts = dict(main_members(df, ds, protocol))
			if not parts:
				continue
			t = table(parts, protocol)
			t.to_csv(os.path.join(RESULTS, 'table_main_%s_%s.csv' % (ds, protocol)), encoding='utf-8-sig')
			out.append('\n## 主对比：%s，%s\n' % (ds, '全量排序' if protocol == 'full' else 'ReChorus 原生协议：99 个采样负样本，按采样 dev 指标选模型'))
			out.append(show(t, METRICS))
			if 'LightCCF' in t.index and len(t.index) > 1:
				for metric in METRICS:
					base = t.drop(index='LightCCF')[metric]
					out.append('- %s：LightCCF %.4f，最强基线 %s %.4f，相对变化 %+.1f%%' % (
						metric, t.loc['LightCCF', metric], base.idxmax(), base.max(), (t.loc['LightCCF', metric] / base.max() - 1) * 100))
				tests = list()
				for m in t.index.drop('LightCCF'):
					p, diff = paired_p(parts['LightCCF'], parts[m], 'test_%s_NDCG@20' % protocol)
					if not np.isnan(p):
						tests.append('%s（逐种子差值 %s，p=%.3f）' % (m, ', '.join('%+.4f' % d for d in diff), p))
				if tests:
					out.append('- 配对 t 检验（NDCG@20，相同随机种子）：' + '；'.join(tests))

	# ---------------- the framework's own protocol against the numbers the framework reports ----------------
	for ds in DATASETS:
		t = validate_table(df, ds)
		if t is None:
			continue
		t.to_csv(os.path.join(RESULTS, 'table_validate_%s.csv' % ds), encoding='utf-8-sig')
		out.append('\n## 流水线验证：%s，ReChorus 原生协议（采样候选、按采样 dev 指标选模型）\n' % ds)
		out.append('| 模型 | 种子数 | HR@5（本文） | HR@5（框架报告） | NDCG@5（本文） | NDCG@5（框架报告） |')
		out.append('|---|---|---|---|---|---|')
		for name, r in t.iterrows():
			out.append('| %s | %d | %.4f ± %.4f | %.4f | %.4f ± %.4f | %.4f |' % (
				name, r.n, r.HR5, r.HR5_std, r.HR5_published, r.NDCG5, r.NDCG5_std, r.NDCG5_published))

	# ---------------- tuning ----------------
	def tune_table(title, frame, keys, name):
		if not len(frame):
			return None
		cols = keys + ['best_epoch', 'dev_full_NDCG@5', 'dev_full_NDCG@20', 'test_full_NDCG@5', 'test_full_NDCG@20',
					   'test_full_HR@20', 'test_samp_NDCG@5']
		t = frame.groupby(keys, dropna=False).agg(
			seeds=('id', 'count'), best_epoch=('best_epoch', 'mean'), **{c: (c, 'mean') for c in cols if '@' in c}
		).reset_index().sort_values('dev_full_NDCG@5', ascending=False)
		t.to_csv(os.path.join(RESULTS, 'table_tune_%s.csv' % name), index=False, encoding='utf-8-sig')
		out.append('\n## %s\n' % title)
		out.append('| ' + ' | '.join(keys) + ' | 种子数 | 最优 epoch | dev NDCG@5 | dev NDCG@20 | test NDCG@5 | test NDCG@20 | test HR@20 |')
		out.append('|' + '---|' * (len(keys) + 7))
		for _, r in t.iterrows():
			out.append('| ' + ' | '.join('%g' % r[k] for k in keys) + ' | %d | %.0f | %.4f | %.4f | %.4f | %.4f | %.4f |' % (
				r.seeds, r.best_epoch, r['dev_full_NDCG@5'], r['dev_full_NDCG@20'], r['test_full_NDCG@5'],
				r['test_full_NDCG@20'], r['test_full_HR@20']))
		return t

	tune = df[df['group'].str.startswith('tune_')]
	for ds in DATASETS:
		tune_table('LightCCF 超参数（%s，单种子，按 dev 全量 NDCG@5 排序）' % ds, tune[(tune['group'] == 'tune_' + ds) & (tune['model'] == 'LightCCF')],
				   ['batch_size', 'tau', 'alpha'], 'lightccf_%s' % ds)
	lgcn = df[(df['model'] == 'LightGCN') & (df['dataset'] == 'ML-1M')]
	tune_table('LightGCN 在 ML-1M 上的 batch 与学习率', lgcn, ['batch_size', 'lr'], 'lgcn_ML-1M')
	dau = df[(df['model'] == 'DirectAU') & (df['dataset'] == 'ML-1M') & (df['group'] != 'validate_Grocery')]
	tune_table('DirectAU 在 ML-1M 上的 batch 与 gamma', dau, ['batch_size', 'gamma'], 'directau_ML-1M')
	sgcl = df[(df['model'] == 'SimGCL') & (df['group'].isin(['tune_simgcl_Grocery', 'tune_simgcl_ML-1M']))]
	tune_table('SimGCL 的层数、对比损失权重与学习率（Grocery 全部；ML-1M 只比较学习率）', sgcl, ['batch_size', 'n_layers', 'cl_weight', 'lr'], 'simgcl')

	# ---------------- ablations and extensions ----------------
	for protocol in ('full',):
		for ds in DATASETS:
			main_runs = selection(df, ds, 'LightCCF')
			if not len(main_runs):
				continue
			abl = df[(df['group'] == 'ablation_mode_' + ds)]
			members = [('仅 BPR（无对比损失）', abl[abl['na_mode'] == 'none']), ('CL-SS（α=%g）' % rx.main_config(ds, DEFAULT_ARGS)[2], abl[abl['tag'] == 'ss']),
					   ('CL-SS（α=0.1）', abl[abl['tag'] == 'ss_a0.1']), ('CL-UI', abl[abl['na_mode'] == 'ui']),
					   ('LightCCF（NA）', main_runs)]
			t = table(dict((k, f) for k, f in members if len(f)), protocol)
			if len(t):
				t.to_csv(os.path.join(RESULTS, 'table_ablation_mode_%s.csv' % ds), encoding='utf-8-sig')
				out.append('\n## 对比目标消融（%s，全量排序）\n' % ds)
				out.append(show(t, METRICS))
			g = df[(df['group'] == 'ablation_gcn_' + ds)]
			members = [('LightCCF-%d 层（batch %d）' % (k, b), g[(g['gcn'] == k) & (g['batch_size'] == b)])
					   for k in (0, 1, 2, 3) for b in sorted(g['batch_size'].unique())]
			members += [('LightCCF-0 层（主配置 batch %d）' % rx.main_config(ds, DEFAULT_ARGS)[0], main_runs)]
			t = table(dict((k, f) for k, f in members if len(f)), protocol)
			if len(t):
				t.to_csv(os.path.join(RESULTS, 'table_ablation_gcn_%s.csv' % ds), encoding='utf-8-sig')
				out.append('\n## GCN 层数消融（%s，全量排序）\n' % ds)
				out.append(show(t, ['NDCG@5', 'NDCG@10', 'NDCG@20', 'HR@5', 'HR@10', 'HR@20']))
			e = df[(df['group'] == 'extension_' + ds)]
			members = [('LightCCF', main_runs)] + [('+ %s' % tag, e[e['tag'] == tag]) for tag, _ in rx.EXTENSIONS]
			t = table(dict((k, f) for k, f in members if len(f)), protocol)
			if len(t):
				t.to_csv(os.path.join(RESULTS, 'table_extension_%s.csv' % ds), encoding='utf-8-sig')
				out.append('\n## 扩展实验（%s，全量排序）\n' % ds)
				out.append(show(t, METRICS))

	# ---------------- epochs and running time observed in the runs (the machine was shared by parallel runs) ----------------
	rows = list()
	for ds in DATASETS:
		for model in BASELINES + ['LightCCF']:
			f = selection(df, ds, model)
			if len(f):
				rows.append(dict(dataset=ds, model=model, seeds=len(f), batch_size=f['batch_size'].iloc[0],
								  best_epoch=f['best_epoch'].median(), n_epochs=f['n_epochs'].median()))
	if rows:
		t = pd.DataFrame(rows).set_index(['dataset', 'model'])
		t.to_csv(os.path.join(RESULTS, 'table_epochs.csv'), encoding='utf-8-sig')
		out.append('\n## 收敛轮数（各随机种子的中位数）\n')
		out.append(t.to_markdown(floatfmt='.0f'))

	with open(os.path.join(RESULTS, 'summary.md'), 'w', encoding='utf-8') as f:
		f.write('\n'.join(out) + '\n')
	print('\n'.join(out))
	export_report_json(df)


def export_report_json(df):
	""" everything the text of the report quotes, in one json file (NaN becomes null) """
	def records(t):
		def one(v):
			if pd.isna(v):
				return None
			if isinstance(v, (float, np.floating)):
				return round(float(v), 6)
			return int(v) if isinstance(v, (int, np.integer)) else v  # numpy numbers have no json form

		return {str(name): {k: one(v) for k, v in row.items()} for name, row in t.iterrows()}

	data = dict(runs=int(len(df)), config=dict(), main=dict(), ablation_mode=dict(), ablation_gcn=dict(), extension=dict(),
				tune=dict(), epochs=list(), paired=dict())
	for ds in DATASETS:
		data['config'][ds] = dict()
		batch, tau, alpha = rx.main_config(ds, DEFAULT_ARGS)
		data['config'][ds]['LightCCF'] = dict(batch_size=batch, tau=tau, alpha=alpha)
		for model in BASELINES:
			if model == 'SimGCL':
				# the configuration that ran; before the first finished run the planned one
				f = selection(df, ds, model)
				tags = list(f['tag'].unique()) if len(f) else simgcl_tags(ds)
				members_ = [(batch, layers, cl_weight, lr) for batch, layers, cl_weight, lr in
							rx.TUNE['simgcl'] + rx.TUNE['simgcl_ml1m'] + [rx.SIMGCL_MAIN[ds]] if rx.simgcl_tag(batch, layers, cl_weight, lr) == tags[0]]
				batch, layers, cl_weight, lr = members_[0] if members_ else rx.SIMGCL_MAIN[ds]
				data['config'][ds][model] = dict(batch_size=batch, n_layers=layers, cl_weight=cl_weight, lr=lr)
			elif model == 'LightGCN':
				data['config'][ds][model] = dict(zip(('batch_size', 'lr'), rx.LGCN_MAIN[ds]))
			elif model == 'DirectAU':
				data['config'][ds][model] = dict(zip(('batch_size', 'gamma'), rx.DIRECTAU_MAIN[ds]))
			else:
				data['config'][ds][model] = dict(batch_size=256, lr=1e-3, l2=1e-6)
		data['main'][ds] = dict()
		for protocol in ('full', 'samp'):
			data['main'][ds][protocol] = records(table(dict(main_members(df, ds, protocol)), protocol))
		data['paired'][ds] = dict()  # paired t-tests of LightCCF against every baseline, test NDCG@20 of the full protocol
		for model in BASELINES:
			p, diff = paired_p(selection(df, ds, 'LightCCF'), selection(df, ds, model), 'test_full_NDCG@20')
			data['paired'][ds][model] = dict(p=None if p is None or np.isnan(p) else round(float(p), 4),
											 diffs=None if diff is None else [round(float(x), 4) for x in diff])
		main_runs = selection(df, ds, 'LightCCF')
		abl = df[df['group'] == 'ablation_mode_' + ds]
		members = [('BPR only', abl[abl['na_mode'] == 'none']), ('CL-SS', abl[abl['tag'] == 'ss']), ('CL-SS a0.1', abl[abl['tag'] == 'ss_a0.1']),
				   ('CL-UI', abl[abl['na_mode'] == 'ui']), ('LightCCF', main_runs)]
		data['ablation_mode'][ds] = records(table(dict((k, f) for k, f in members if len(f)), 'full'))
		g = df[df['group'] == 'ablation_gcn_' + ds]
		members = [('gcn%d b%d' % (k, int(b)), g[(g['gcn'] == k) & (g['batch_size'] == b)])
				   for k in (0, 1, 2, 3) for b in sorted(g['batch_size'].dropna().unique())]
		members += [('gcn0 b%d (main)' % rx.main_config(ds, DEFAULT_ARGS)[0], main_runs)]
		data['ablation_gcn'][ds] = records(table(dict((k, f) for k, f in members if len(f)), 'full'))
		e = df[df['group'] == 'extension_' + ds]
		members = [('LightCCF', main_runs)] + [(tag, e[e['tag'] == tag]) for tag, _ in rx.EXTENSIONS]
		data['extension'][ds] = records(table(dict((k, f) for k, f in members if len(f)), 'full'))
		tune = df[(df['group'] == 'tune_' + ds) & (df['model'] == 'LightCCF')]
		data['tune'][ds] = [{k: (None if pd.isna(v) else float(v) if isinstance(v, (float, np.floating)) else v) for k, v in row.items()}
							for _, row in tune[['batch_size', 'tau', 'alpha', 'dev_full_NDCG@5', 'test_full_NDCG@20']].sort_values(
								['batch_size', 'tau', 'alpha']).iterrows()]
		for ds_ in DATASETS:
			for model, group in (('LightGCN', 'tune_lgcn_ML-1M'), ('DirectAU', 'tune_directau_ML-1M'),
								('SimGCL', 'tune_simgcl_Grocery'), ('SimGCL', 'tune_simgcl_ML-1M')):
				if (ds_ == 'Grocery') != group.endswith('Grocery'):
					continue
				part = df[df['group'] == group]
				key = group
				data['tune'][key] = [{k: (None if pd.isna(v) else float(v) if isinstance(v, (float, np.floating)) else v) for k, v in row.items()}
									 for _, row in part[['batch_size', 'lr', 'gamma', 'n_layers', 'cl_weight', 'dev_full_NDCG@5',
														 'test_full_NDCG@20']].sort_values('dev_full_NDCG@5', ascending=False).iterrows()]
	for ds in DATASETS:
		for model in BASELINES + ['LightCCF']:
			f = local_cpu(selection(df, ds, model))  # the running times belong together with the efficiency table
			if len(f):
				data['epochs'].append(dict(dataset=ds, model=model, seeds=int(len(f)), batch_size=int(f['batch_size'].iloc[0]),
										   best_epoch=float(f['best_epoch'].median()), n_epochs=float(f['n_epochs'].median()),
										   train_s_epoch=float(f['train_s_epoch'].median()), wall_s=float(f['wall_s'].median())))
	path = os.path.join(RESULTS, 'table_efficiency.csv')
	data['efficiency'] = pd.read_csv(path).to_dict('records') if os.path.exists(path) else None
	data['validate'] = dict()
	for ds in DATASETS:
		t = validate_table(df, ds)
		if t is not None:
			data['validate'][ds] = records(t)
	# the epoch each protocol would select (the best dev NDCG@5 of seed 0 of the main comparison)
	data['curves'] = dict()
	for ds in DATASETS:
		data['curves'][ds] = dict()
		for model in BASELINES + ['LightCCF']:
			f = selection(df, ds, model)
			f = f[f['seed'] == 0] if len(f) else f
			path = os.path.join(RESULTS, 'histories', f['id'].iloc[0] + '.json') if len(f) else ''
			if not path or not os.path.exists(path):
				continue
			with open(path, encoding='utf-8') as fh:
				history = json.load(fh)['history']
			row = dict(n_epochs=len(history['epoch']))
			for key, name in (('full_NDCG@5', 'full'), ('samp_NDCG@5', 'samp')):
				values = history['dev'].get(key)
				if values:
					row[name] = int(history['epoch'][int(np.argmax(values))])
			data['curves'][ds][model] = row
	def plain(value):  # NaN (a missing value) has no json form: write null
		if isinstance(value, dict):
			return dict((k, plain(v)) for k, v in value.items())
		if isinstance(value, (list, tuple)):
			return [plain(v) for v in value]
		if isinstance(value, (float, np.floating)) and np.isnan(value):
			return None
		return value
	with open(os.path.join(RESULTS, 'report_data.json'), 'w', encoding='utf-8') as f:
		json.dump(plain(data), f, ensure_ascii=False, indent=1)
	print('wrote results/report_data.json')


if __name__ == '__main__':
	main()
