# -*- coding: UTF-8 -*-
"""
Efficiency benchmark: the training time of one epoch and the time of one evaluation of every model of the
main comparison, measured alone (one process, one logical CPU of a performance core, one BLAS thread).
The other experiments must be finished, otherwise the numbers are distorted; the script refuses to start
while other runs of main.py are active (override with --force).

Every model runs for --epochs epochs with its configuration of the main comparison (hyperparameters included).
The first epoch is dropped: it contains the lazy initialization of the thread pools and of the BLAS kernels.

Usage:
  python scripts/benchmark_efficiency.py                 # both datasets, 3 epochs, logical CPU 0
  python scripts/benchmark_efficiency.py --datasets Grocery --cpu 2 --epochs 5
Output: results/table_efficiency.csv, the logs are in results/raw/bench_*.log
"""

import os
import sys
import csv
import glob
import time
import json
import argparse
import subprocess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_experiments as rx  # noqa: E402

MODELS = ['BPRMF', 'BUIR', 'DirectAU', 'LightGCN', 'SimGCL', 'LightCCF']


def running_runs():
	""" command lines of the main.py processes that are currently running on this machine """
	if os.name != 'nt':
		return []
	out = subprocess.run(['powershell', '-NoProfile', '-Command',
						  "[Console]::OutputEncoding = [Text.Encoding]::UTF8; "
						  "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
						  "ForEach-Object { $_.CommandLine }"], capture_output=True, text=True,
						 encoding='utf-8', errors='replace').stdout
	return [line for line in out.splitlines() if 'main.py' in line and '--model_name' in line]


def main_specs(config, datasets, models, epochs):
	""" the runs of the main comparison (seed 0) with the epoch budget replaced by the benchmark's """
	specs = []
	for spec in sum(rx.build_groups(config).values(), []):
		if spec['seed'] != 0 or not spec['group'].startswith(('main_base_', 'main_lightccf')):
			continue
		if spec['dataset'] not in datasets or spec['model'] not in models:
			continue
		if spec.get('resolve'):  # SimGCL on ML-1M: the learning rate comes from the finished tuning probes
			spec = rx.RESOLVERS[spec['resolve']](dict(spec))
			for key in ('after', 'resolve'):
				spec.pop(key, None)
		spec = dict(spec, args=list(spec['args']))
		if '--epoch' in spec['args']:
			spec['args'][spec['args'].index('--epoch') + 1] = str(epochs)
		else:
			spec['args'] += ['--epoch', str(epochs)]
		specs.append(spec)
	order = list(rx.DATASETS)
	return sorted(specs, key=lambda s: (order.index(s['dataset']), MODELS.index(s['model'])))


def benchmark(spec, cpu):
	log = os.path.join(rx.RESULTS, 'raw', 'bench_%s_%s__s0.log' % (spec['group'], spec['dataset']))
	os.makedirs(os.path.dirname(log), exist_ok=True)
	cmd = [sys.executable, 'main.py', '--model_name', spec['model'], '--dataset', rx.DATASETS[spec['dataset']],
		   '--random_seed', '0', '--log_file', '../log/bench_%s_%s.txt' % (spec['group'], spec['dataset']),
		   '--model_path', '../model/bench_%s_%s.pt' % (spec['group'], spec['dataset'])] + rx.COMMON + spec['args']
	env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', KMP_BLOCKTIME='0', PYTHONUTF8='1',
			  PYTHONIOENCODING='utf-8', TQDM_DISABLE='1')
	print('%-8s %-9s %s' % (spec['dataset'], spec['model'], ' '.join(spec['args'])), flush=True)
	start = time.time()
	with open(log, 'wb') as f:
		process = subprocess.Popen(cmd, cwd=rx.SRC, stdout=f, stderr=subprocess.STDOUT, env=env)
		rx.pin_to_cpu(process, cpu)
		code = process.wait()
	model_path = os.path.join(rx.SRC, 'model', 'bench_%s_%s.pt' % (spec['group'], spec['dataset']))
	if os.path.exists(model_path):
		os.remove(model_path)
	with open(log, encoding='utf-8', errors='replace') as f:
		res, history = rx.parse_log(f.read())
	if code != 0 or res.get('n_epochs', 0) < 2:
		raise SystemExit('The benchmark run failed or is too short, see %s' % log)
	row = dict(dataset=spec['dataset'], model=spec['model'], batch_size=spec['args'][spec['args'].index('--batch_size') + 1],
			   train_s_epoch=round(res['train_s_epoch'], 3), eval_s_epoch=round(res['eval_s_epoch'], 3),
			   wall_s=round(time.time() - start, 1), epochs=res['n_epochs'], cpu=cpu)
	print('   train %.2f s / epoch, evaluation %.2f s / epoch, wall %.0f s' % (
		row['train_s_epoch'], row['eval_s_epoch'], row['wall_s']), flush=True)
	return row, history


def main():
	parser = argparse.ArgumentParser(description='Time the models of the main comparison on one CPU core')
	parser.add_argument('--datasets', nargs='*', default=list(rx.DATASETS))
	parser.add_argument('--models', nargs='*', default=MODELS)
	parser.add_argument('--epochs', type=int, default=3, help='Epochs per run (the first one is dropped)')
	parser.add_argument('--cpu', type=int, default=0, help='Logical CPU the benchmark process is pinned to')
	parser.add_argument('--force', action='store_true', help='Run even if other experiments are active')
	parser.add_argument('--lightccf', nargs='*', default=[])
	parser.add_argument('--lgcn', nargs='*', default=[])
	parser.add_argument('--directau', nargs='*', default=[])
	parser.add_argument('--simgcl', nargs='*', default=[])
	args = parser.parse_args()
	if args.epochs < 2:
		raise SystemExit('--epochs must be at least 2')
	# the configuration of the main comparison, read from the constants of run_experiments.py unless given here
	xa = argparse.Namespace(lightccf={}, lgcn={}, directau={}, simgcl={}, seeds={}, epoch_cap=0)
	xa.lightccf = {ds: (int(b), t, a) for ds, (b, t, a) in rx.parse_settings(args.lightccf, float, 3).items()}
	xa.lgcn = {ds: (int(b), lr) for ds, (b, lr) in rx.parse_settings(args.lgcn, float, 2).items()}
	xa.directau = {ds: (int(b), g) for ds, (b, g) in rx.parse_settings(args.directau, float, 2).items()}
	xa.simgcl = {ds: (int(b), int(l), c, lr) for ds, (b, l, c, lr) in rx.parse_settings(args.simgcl, float, 4).items()}
	active = [line for line in running_runs() if 'bench_' not in line]
	if active and not args.force:
		raise SystemExit('%d other runs of main.py are active, the timing would be distorted (use --force to override)' % len(active))
	specs = main_specs(xa, args.datasets, args.models, args.epochs)
	print('%d runs on logical CPU %d, %d epochs each' % (len(specs), args.cpu, args.epochs), flush=True)
	rows = list()
	for spec in specs:
		row, history = benchmark(spec, args.cpu)
		rows.append(row)
		with open(os.path.join(rx.RESULTS, 'histories', 'bench_%s_%s__s0.json' % (spec['group'], spec['dataset'])), 'w',
				  encoding='utf-8') as f:
			json.dump(dict(spec, history=history), f)
		with open(os.path.join(rx.RESULTS, 'table_efficiency.csv'), 'w', newline='', encoding='utf-8-sig') as f:
			writer = csv.DictWriter(f, fieldnames=list(rows[0]))
			writer.writeheader()
			writer.writerows(rows)


if __name__ == '__main__':
	main()
