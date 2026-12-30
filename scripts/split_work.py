# -*- coding: UTF-8 -*-
"""
Split the unfinished experiments into two job files by estimated cost (default 6.5 : 3.5), so that two machines can
run them at the same time. Each job file is run with:  python scripts/run_experiments.py --jobs <file>
The larger part takes the long runs and the runs that wait for a tuning group, the smaller part gets the rest.

Usage:
  python scripts/split_work.py [--ratio 6.5,3.5] [--names part65,part35]
"""

import os
import sys
import json
import argparse
import collections
import statistics

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_experiments as rx  # noqa: E402  (the experiment plan and its cost model)

NO_ARGS = argparse.Namespace(lightccf={}, lgcn={}, directau={}, simgcl={}, seeds={}, epoch_cap=0)
# No SimGCL run on ML-1M has finished yet, so its factor is estimated: a step of the two-layer model takes 1.3..1.5 s
# on the reference machine at batch 2048 (the three propagations of the million-interaction graph dominate) against
# 0.24 s in the cost model, i.e. 5.6 times; like LightGCN on ML-1M the runs stop early after about a quarter of the
# epochs. The other factors below come from the measured wall times of the finished runs.
SIMGCL_ML1M_FACTOR = 1.5


def calibration(specs):
	""" measured wall time / estimate of the cost model, per model and dataset, over the finished runs """
	ratio = collections.defaultdict(list)
	for run_id, row in rx.load_all_rows().items():
		try:
			wall = float(row.get('wall_s') or 0)
		except ValueError:
			continue
		if row.get('status') == 'ok' and wall > 0 and run_id in specs:
			ratio[(row['model'], row['dataset'])].append(wall / rx.est_cost(specs[run_id]))
	factors = {k: statistics.median(v) for k, v in ratio.items()}
	by_model = collections.defaultdict(list)
	for (model, ds), f in factors.items():
		by_model[model].append(f)
	return factors, {m: statistics.median(v) for m, v in by_model.items()}


def cost(spec, factors, by_model, partial, epochs):
	""" estimated single-core seconds of a run on the reference machine """
	if spec['id'] in partial:  # a run that was already going on: its measured seconds per epoch times the usual number
		return partial[spec['id']] * expected_epochs(spec, epochs)  # epochs: (by depth, by pair)
	estimate = rx.est_cost(spec)
	key = (spec['model'], spec['dataset'])
	if key == ('SimGCL', 'ML-1M'):
		return estimate * SIMGCL_ML1M_FACTOR
	return estimate * factors.get(key, by_model.get(spec['model'], 1.0))


def depth(spec):
	""" number of propagation layers of a run, 0 without a graph encoder """
	args = spec['args']
	for key in ('--gcn', '--n_layers'):
		if key in args:
			return int(args[args.index(key) + 1])
	return 3 if spec['model'] in ('LightGCN', 'SimGCL') else 0


def epochs_of_finished_runs(specs):
	""" the usual number of epochs of the finished runs by (model, dataset, layers) and by (model, dataset); and the
		measured seconds per epoch of the unfinished runs whose log already holds several epochs """
	depths, pairs, seconds = collections.defaultdict(list), collections.defaultdict(list), dict()
	rows = rx.load_all_rows()
	for run_id, row in rows.items():
		try:
			best, n = float(row.get('best_epoch') or 0), float(row.get('n_epochs') or 0)
		except ValueError:
			continue
		if row.get('status') == 'ok' and 0 < best <= n and run_id in specs:
			depths[(row['model'], row['dataset'], depth(specs[run_id]))].append(n)
			pairs[(row['model'], row['dataset'])].append(n)
	for run_id, spec in specs.items():
		log = os.path.join(rx.RESULTS, 'raw', run_id + '.log')
		if run_id in rows or not os.path.exists(log) or rx.is_finished(run_id):
			continue
		with open(log, encoding='utf-8', errors='replace') as f:
			_, history = rx.parse_log(f.read())
		if len(history['epoch']) >= 3:  # the first epoch includes the start-up of the process
			seconds[run_id] = statistics.median([t + e for t, e in zip(history['train_s'], history['eval_s'])][1:])
	return ({k: statistics.median(v) for k, v in depths.items()}, {k: statistics.median(v) for k, v in pairs.items()},
			seconds)


def expected_epochs(spec, epochs):
	""" the usual number of epochs of runs with this model on this dataset, by the finished runs (without them: a
		quarter of the maximum, where the early stop usually comes) """
	by_depth, by_pair = epochs
	key = (spec['model'], spec['dataset'], depth(spec))
	if key in by_depth:
		return by_depth[key]
	if key[:2] in by_pair:
		return by_pair[key[:2]]
	if '--epoch' in spec['args']:
		return int(spec['args'][spec['args'].index('--epoch') + 1]) * 0.25
	return rx.BASE_EPOCH.get(spec['model'], 300) * 0.25


def hours(seconds):
	return '%.1f h' % (seconds / 3600)


def main():
	parser = argparse.ArgumentParser(description='Split the unfinished experiments into two job files')
	parser.add_argument('--ratio', default='6.5,3.5', help='Shares of the two parts by estimated cost')
	parser.add_argument('--names', default='part65,part35', help='Names of the job files: results/jobs_<name>.json')
	args = parser.parse_args()
	ratio = [float(x) for x in args.ratio.split(',')]
	names = args.names.split(',')
	assert len(ratio) == len(names) == 2, 'two parts for now'

	specs = sum(rx.build_groups(NO_ARGS).values(), [])
	by_id = {s['id']: s for s in specs}
	remaining = [s for s in specs if not rx.is_finished(s['id'])]
	factors, by_model = calibration(by_id)
	by_depth, by_pair, partial = epochs_of_finished_runs(by_id)
	epochs = by_depth, by_pair
	cost_of = lambda s: cost(s, factors, by_model, partial, epochs)  # noqa: E731
	print('%d runs in the plan, %d finished, %d to do (%d with a partial log)' % (
		len(specs), len(specs) - len(remaining), len(remaining), len(partial)))

	# the runs whose configuration is selected from the probes of tune_simgcl_ML-1M stay together with the probes
	chain_ids = {s['id'] for s in remaining if s['group'] == 'tune_simgcl_ML-1M' or s.get('after') == 'tune_simgcl_ML-1M'}
	chain = dict(specs=[s for s in remaining if s['id'] in chain_ids], fixed=0)
	chain['cost'] = sum(cost_of(s) for s in chain['specs'])
	items = [chain] + [dict(specs=[s], cost=cost_of(s)) for s in remaining if s['id'] not in chain_ids]
	total = sum(i['cost'] for i in items)
	target = ratio[0] / sum(ratio) * total
	large, small = [chain], []
	for item in sorted(items[1:], key=lambda i: -i['cost']):
		# the long runs go to the large part while it has room; what does not fit any more goes to the small one
		(large if sum(i['cost'] for i in large) + item['cost'] <= target else small).append(item)

	# a swap brings the share of the large part closer to its target when the last items did not fill its room
	def improve():
		room = target - sum(i['cost'] for i in large)
		best = None
		for b in sorted(small, key=lambda i: i['cost']):
			for a in sorted(large[1:], key=lambda i: i['cost']):
				change = a['cost'] - b['cost']  # > 0 when the large part gives away more than it takes
				if abs(room + change) < abs(room) - 60 and (best is None or abs(room + change) < best[0]):
					best = (abs(room + change), a, b)
		if best:
			large.remove(best[1])
			large.append(best[2])
			small.remove(best[2])
			small.append(best[1])
			return True
		return False

	while improve():
		pass

	for name, part in zip(names, (large, small)):
		jobs = [dict(s, out='runs_%s.csv' % name) for item in part for s in item['specs']]
		path = os.path.join(rx.RESULTS, 'jobs_%s.json' % name)
		with open(path, 'w', encoding='utf-8') as f:
			json.dump(jobs, f, indent=1)
		load = sum(i['cost'] for i in part)
		longest = max([i['cost'] for i in part if len(i['specs']) == 1] or [0])
		counts = collections.Counter('%s/%s' % (s['dataset'], s['model']) for item in part for s in item['specs'])
		print('\n%s: %d runs, %s of %s (%.0f%%), longest single run %s -> %s' % (
			name, len(jobs), hours(load), hours(total), 100 * load / total, hours(longest), os.path.relpath(path, rx.ROOT)))
		print('  ' + ', '.join('%s %d' % kv for kv in sorted(counts.items())))
	print('\nrun them with:  python scripts/run_experiments.py --jobs results/jobs_<name>.json')


if __name__ == '__main__':
	main()
