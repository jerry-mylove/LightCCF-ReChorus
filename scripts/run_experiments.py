# -*- coding: UTF-8 -*-
"""
Experiment driver (CPU only).
It runs the ReChorus jobs of the selected groups in parallel and parses their logs into a csv file.
A finished run (its log already contains the final test result) is skipped, so the driver can be re-launched after an
interruption, and jobs can be handed to a running driver with --enqueue.

Every run is a single-threaded process pinned to one logical CPU. The i5-12600KF of the experiments has 6 P-cores
(logical CPUs 0-11) and 4 E-cores (logical CPUs 12-15); one E-core is about three times slower than one P-core for
these workloads, and hyper-threading brings little, so the default pool is the six P-cores plus the four E-cores.

Examples:
  python scripts/run_experiments.py --list
  python scripts/run_experiments.py --groups tune_Grocery main_base_Grocery --out runs_a.csv
  python scripts/run_experiments.py --groups main_lightccf ablation_mode_Grocery --lightccf Grocery=512,0.3,1
  python scripts/run_experiments.py --groups ablation_gcn_ML-1M --seeds ablation_gcn=0 --enqueue --out runs_c.csv
"""

import os
import re
import csv
import sys
import json
import glob
import time
import ctypes
import argparse
import threading
import subprocess
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC, RESULTS = os.path.join(ROOT, 'src'), os.path.join(ROOT, 'results')
QUEUE = os.path.join(RESULTS, '_queue')
QUEUE_DONE = os.path.join(RESULTS, '_queue_done')  # the job files a driver has already picked up
LOCKS = os.path.join(RESULTS, '_locks')  # one lock file per running experiment, see claim()
DATASETS = {'Grocery': 'Grocery_and_Gourmet_Food', 'ML-1M': 'ml-1m'}
INTERACTIONS = {'Grocery': 121892, 'ML-1M': 988129}  # training records, used by the cost estimate
SEEDS = [0, 1, 2]
# gpu='' forces CPU; num_workers=0 avoids re-spawning DataLoader processes on Windows at every epoch
COMMON = ['--path', '../data', '--gpu', '', '--num_workers', '0', '--save_final_results', '0', '--topk', '5,10,20']
# The upstream models use BaseRunner by default, FullRankRunner is selected from the command line
FULL_RUNNER = ['--runner', 'helpers.FullRankRunner.FullRankRunner']
# Learning rate and weight decay of the framework's built-in baselines follow docs/demo_scripts_results/Topk_Amazon.sh
BASELINES = {
	'BPRMF': ['--emb_size', '64', '--lr', '1e-3', '--l2', '1e-6'],
	'LightGCN': ['--emb_size', '64', '--n_layers', '3', '--lr', '1e-3', '--l2', '1e-8'],
	'BUIR': ['--emb_size', '64', '--lr', '1e-3', '--l2', '1e-6'],
	'DirectAU': ['--emb_size', '64', '--lr', '1e-3', '--l2', '1e-5', '--gamma', '0.3'],
	'SimGCL': ['--emb_size', '64', '--n_layers', '3', '--eps', '0.1', '--tau', '0.2', '--cl_weight', '0.5'],
}
DEFAULT_LR = 1e-3
# Max epochs of the baselines. The non-graph baselines use the default batch size of the framework (256).
# Every step of a graph model propagates the whole graph, which costs about 0.12 s per step on the CPU whatever the
# batch size, so the graph models use large batches; their settings below were selected in the 'tune_*' groups
# (one seed, by the dev metric). ML-1M is eight times larger than Grocery, hence the larger batch of LightGCN there.
BASE_EPOCH = {'BPRMF': 500, 'BUIR': 500, 'DirectAU': 500, 'LightGCN': 400, 'SimGCL': 200}
LGCN_MAIN = {'Grocery': (2048, 1e-3), 'ML-1M': (8192, 1e-2)}  # batch size, learning rate
DIRECTAU_MAIN = {'Grocery': (256, 0.3), 'ML-1M': (512, 1.0)}  # batch size, gamma
SIMGCL_MAIN = {'Grocery': (2048, 2, 0.5, 1e-3), 'ML-1M': (2048, 2, 0.5, 1e-3)}  # batch size, layers, cl_weight, learning rate
# Selection rule for every model: the configuration with the best dev NDCG@5 of the single-seed 'tune' runs; configurations
# within 0.001 of it are treated as ties (the seed-to-seed spread of the dev metric is of this order) and the cheaper one is taken.
# (batch size, tau, alpha) of LightCCF on each dataset, overwritten by --lightccf
LIGHTCCF_MAIN = {'Grocery': (512, 0.3, 5.0), 'ML-1M': (512, 0.25, 1.0)}
# batch size of the runs with a LightGCN encoder in the layer ablation: the propagation cost is paid per step
GCN_BATCH = {'Grocery': 512, 'ML-1M': 2048}
# Configurations tried in the tuning groups (one seed, selected by the dev metric)
TUNE = {
	# batch size, tau, alpha of LightCCF; the paper searches tau in 0.20..0.30 and alpha in 0.1..10,
	# the official code runs with batches of 2048 and 4096, so the batch size is searched as well
	'lightccf': {
		'Grocery': [(512, t, a) for t in (0.2, 0.25, 0.3) for a in (1, 5)] + [(512, 0.3, 0.5), (512, 0.35, 1), (512, 0.4, 1)]
				   + [(b, 0.3, a) for b in (1024, 2048, 4096) for a in (1, 5)],
		'ML-1M': [(512, t, a) for t in (0.2, 0.25, 0.3, 0.35) for a in (1, 5)]
				 + [(b, 0.25, a) for b in (1024, 2048, 4096) for a in (1, 5)],
	},
	# batch size, learning rate of LightGCN with its large batches
	'lgcn': [(16384, 1e-3), (16384, 3e-3), (16384, 1e-2), (16384, 3e-2), (8192, 1e-2)],
	# batch size, gamma of DirectAU (the uniformity term is estimated from the pairs of a batch;
	# the DirectAU paper uses 2048 with gamma 1 on ML-1M and gamma 0.3 on sparse data)
	'directau': [(256, 0.3), (512, 0.3), (2048, 0.3), (512, 1.0), (2048, 1.0)],
	# batch size, layers, cl_weight, learning rate of SimGCL (SELFRec ships three layers with lambda 0.5 and lr 1e-3).
	# The contrastive term is scaled by 1 / tau = 5, so a smaller learning rate is tried as well
	'simgcl': [(2048, 2, 0.5, 1e-3), (2048, 3, 0.5, 1e-3), (2048, 3, 0.2, 1e-3), (2048, 3, 1.0, 1e-3),
			   (2048, 3, 0.5, 3e-4), (2048, 3, 0.5, 1e-4)],
}
EXTENSIONS = [('sym', ['--sym', '1']), ('fnmask', ['--fn_mask', '1']), ('npos2', ['--n_pos', '2']),
			  ('npos4', ['--n_pos', '4']), ('all', ['--sym', '1', '--fn_mask', '1', '--n_pos', '2'])]

# the runner logs 'Dev  After Training' with two spaces and 'Test After Training' with one;
# the loss can be negative (DirectAU with a large gamma), hence the optional minus sign
RE_EPOCH = re.compile(r'Epoch\s+(\d+)\s+loss=(-?[\d\.]+)\s+\[([\d\.]+) s\]\s+dev=\(([\w@:\.\d,]+)\)\s+\[([\d\.]+) s\]')
RE_RES = re.compile(r'(Dev|Test)\s+After Training: \(([\w@:\.\d,]+)\)')
RE_BEST = re.compile(r'Best Iter\(dev\)=\s*(\d+)')

lock = threading.Lock()


class CpuPool(object):
	""" Every run occupies one logical CPU of the pool while it is executed. """
	def __init__(self, cpus):
		self.free = list(cpus)
		self.condition = threading.Condition()

	def idle(self):
		""" number of free CPUs """
		with self.condition:
			return len(self.free)

	def acquire(self):
		with self.condition:
			while not self.free:
				self.condition.wait()
			return self.free.pop(0)

	def release(self, cpu):
		with self.condition:
			self.free.append(cpu)
			self.condition.notify_all()


def pin_to_cpu(process, cpu):
	""" Windows: restrict the process to one logical CPU, so that it is not moved between P-cores and E-cores """
	if os.name == 'nt':
		ctypes.windll.kernel32.SetProcessAffinityMask(int(process._handle), 1 << cpu)


def prevent_sleep():
	""" Windows: keep the system from going to sleep while the experiments run (the request ends with this process) """
	if os.name == 'nt':
		ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED


def number(value):
	return '%g' % value


# ----------------------------------------------------------------------------- command lines
def baseline(model, batch_size, epoch, lr=None, gamma=None, layers=None, cl_weight=None):
	args = list(BASELINES[model])
	for key, value in (('--lr', lr), ('--gamma', gamma), ('--n_layers', layers), ('--cl_weight', cl_weight)):
		if value is not None:
			if key in args:
				args[args.index(key) + 1] = str(value)
			else:
				args += [key, str(value)]
	args += ['--batch_size', str(batch_size), '--epoch', str(epoch)]
	return args if model == 'SimGCL' else args + FULL_RUNNER


def lightccf(batch_size, tau, alpha, extra=(), epoch=300):
	return ['--emb_size', '64', '--lr', '1e-3', '--l2', '0', '--batch_size', str(batch_size), '--tau', str(tau),
			'--alpha', number(alpha), '--epoch', str(epoch)] + list(extra)


def main_config(ds, args):
	return args.lightccf.get(ds, LIGHTCCF_MAIN[ds])


def main_baseline(ds, model, args):
	""" (tag, command line arguments) of a baseline in the main comparison """
	epoch = BASE_EPOCH[model]
	if model == 'LightGCN':
		batch, lr = args.lgcn.get(ds, LGCN_MAIN[ds])
		tag = 'b%d' % batch + ('' if lr == DEFAULT_LR else '_lr%s' % number(lr))
		return tag, baseline(model, batch, epoch, lr=lr)
	if model == 'DirectAU':
		batch, gamma = args.directau.get(ds, DIRECTAU_MAIN[ds])
		tag = 'b%d' % batch + ('' if gamma == 0.3 else '_g%s' % number(gamma))
		return tag, baseline(model, batch, epoch, gamma=gamma)
	if model == 'SimGCL':
		batch, layers, cl_weight, lr = args.simgcl.get(ds, SIMGCL_MAIN[ds])
		tag = 'b%d_l%d_c%s' % (batch, layers, number(cl_weight)) + ('' if lr == DEFAULT_LR else '_lr%s' % number(lr))
		return tag, baseline(model, batch, epoch, layers=layers, cl_weight=cl_weight, lr=lr)
	return 'b256', baseline(model, 256, epoch)


# ----------------------------------------------------------------------------- groups
def build_groups(args):
	groups = {}

	def add(group, dataset, model, tag, args_, seeds):
		for seed in seeds:
			groups.setdefault(group, []).append(dict(
				id='%s__%s__%s__%s__s%d' % (group, dataset, model.lower(), tag, seed),
				group=group, dataset=dataset, model=model, tag=tag, args=list(args_), seed=seed))

	def seeds_of(group):
		for key, seeds in args.seeds.items():  # e.g. --seeds ablation_gcn=0 extension=0,1
			if key in group:
				return seeds
		return SEEDS

	# ---- validation of the pipeline: the framework's own protocol (model selection by the sampled dev metric) ----
	for model in ('BPRMF', 'BUIR', 'DirectAU', 'LightGCN'):
		tag, args_ = main_baseline('Grocery', model, args)
		add('validate_Grocery', 'Grocery', model, tag + '_samp', args_ + ['--main_protocol', 'sampled'], SEEDS)

	# ---- tuning ----
	for ds, grid in TUNE['lightccf'].items():
		for batch, tau, alpha in grid:
			add('tune_' + ds, ds, 'LightCCF', 'b%d_t%s_a%s' % (batch, tau, number(alpha)), lightccf(batch, tau, alpha), [0])
	for batch, lr in TUNE['lgcn']:
		add('tune_lgcn_ML-1M', 'ML-1M', 'LightGCN', 'b%d_lr%s' % (batch, number(lr)), baseline('LightGCN', batch, 400, lr=lr), [0])
	for batch, gamma in TUNE['directau']:
		tag = 'b%d' % batch + ('' if gamma == 0.3 else '_g%s' % number(gamma))
		add('tune_directau_ML-1M', 'ML-1M', 'DirectAU', tag, baseline('DirectAU', batch, 500, gamma=gamma), [0])
	for batch, layers, cl_weight, lr in TUNE['simgcl']:  # tuned on Grocery only: on ML-1M one propagation costs 0.1 s
		tag = 'b%d_l%d_c%s' % (batch, layers, number(cl_weight)) + ('' if lr == DEFAULT_LR else '_lr%s' % number(lr))
		add('tune_simgcl_Grocery', 'Grocery', 'SimGCL', tag, baseline('SimGCL', batch, 200, layers=layers, cl_weight=cl_weight, lr=lr), [0])

	# ---- main comparison: the baselines of the framework ----
	for ds in DATASETS:
		for model in ('BPRMF', 'BUIR', 'DirectAU', 'LightGCN', 'SimGCL'):
			tag, args_ = main_baseline(ds, model, args)
			add('main_base_' + ds, ds, model, tag, args_, SEEDS)

	# ---- main comparison: LightCCF with the tuned hyperparameters ----
	for ds in DATASETS:
		batch, tau, alpha = main_config(ds, args)
		add('main_lightccf', ds, 'LightCCF', 'b%s_t%s_a%s' % (batch, tau, number(alpha)), lightccf(batch, tau, alpha), SEEDS)

	# ---- ablation: the contrastive objective (Section 3 of the paper) ----
	for ds in DATASETS:
		batch, tau, alpha = main_config(ds, args)
		for mode in ('none', 'ss', 'ui'):
			add('ablation_mode_' + ds, ds, 'LightCCF', mode, lightccf(batch, tau, alpha, ['--na_mode', mode]), seeds_of('ablation_mode_' + ds))
		# CL-SS with a smaller weight, to check that its result is not caused by the weight tuned for the NA loss
		add('ablation_mode_' + ds, ds, 'LightCCF', 'ss_a0.1', lightccf(batch, tau, 0.1, ['--na_mode', 'ss']), seeds_of('ablation_mode_' + ds))

	# ---- ablation: number of LightGCN layers in the encoder (Table 6 of the paper) ----
	for ds in DATASETS:
		_, tau, alpha = main_config(ds, args)
		for layer in (1, 2, 3):
			add('ablation_gcn_' + ds, ds, 'LightCCF', 'b%d_gcn%d' % (GCN_BATCH[ds], layer),
				lightccf(GCN_BATCH[ds], tau, alpha, ['--gcn', str(layer)]), seeds_of('ablation_gcn_' + ds))
		if GCN_BATCH[ds] != main_config(ds, args)[0]:
			# the layer-free reference at the batch size of the runs above, so that the layers are compared alone
			add('ablation_gcn_' + ds, ds, 'LightCCF', 'b%d_gcn0' % GCN_BATCH[ds],
				lightccf(GCN_BATCH[ds], tau, alpha, ['--gcn', '0']), seeds_of('ablation_gcn_' + ds))

	# ---- our extensions on top of LightCCF ----
	for ds in DATASETS:
		batch, tau, alpha = main_config(ds, args)
		for tag, extra in EXTENSIONS:
			add('extension_' + ds, ds, 'LightCCF', tag, lightccf(batch, tau, alpha, extra), seeds_of('extension_' + ds))
	if args.epoch_cap > 0:  # only for a quick test of the pipeline
		for spec in [s for specs_ in groups.values() for s in specs_]:
			spec['args'][spec['args'].index('--epoch') + 1] = str(args.epoch_cap)
	return groups


def est_cost(spec):
	""" rough cost of a run in single-core seconds, only used to start the long runs first """
	def arg(key, default=0.0):
		return float(spec['args'][spec['args'].index(key) + 1]) if key in spec['args'] else default
	steps = INTERACTIONS[spec['dataset']] / arg('--batch_size', 256)
	per_step = 0.002 if spec['dataset'] == 'ML-1M' else 0.004  # Adam and the small kernels
	if spec['model'] == 'LightCCF':
		per_step += 1e-8 * arg('--batch_size', 256) ** 2  # B x B similarity matrices
	if spec['model'] in ('LightGCN', 'SimGCL') or arg('--gcn') > 0:
		per_step += 0.12 * (3 if spec['model'] == 'SimGCL' else 1) * (arg('--gcn') or arg('--n_layers', 3)) / 3
	if spec['model'] == 'DirectAU':
		per_step += 4e-8 * arg('--batch_size', 256) ** 2  # pairwise distances of the uniformity term
	return steps * arg('--epoch') * per_step


# ----------------------------------------------------------------------------- logs
def parse_metrics(text):
	return {item.split(':')[0]: float(item.split(':')[1]) for item in text.split(',')}


def parse_log(text):
	row, history = dict(), {'epoch': [], 'loss': [], 'train_s': [], 'eval_s': [], 'dev': {}}
	for m in RE_EPOCH.finditer(text):
		history['epoch'].append(int(m.group(1)))
		history['loss'].append(float(m.group(2)))
		history['train_s'].append(float(m.group(3)))
		history['eval_s'].append(float(m.group(5)))
		for k, v in parse_metrics(m.group(4)).items():
			history['dev'].setdefault(k, []).append(v)
	for m in RE_RES.finditer(text):
		for k, v in parse_metrics(m.group(2)).items():
			row['%s_%s' % (m.group(1).lower(), k)] = v
	m = RE_BEST.search(text)
	if m:
		row['best_epoch'] = int(m.group(1))
	row['n_epochs'] = len(history['epoch'])
	# the first epoch includes the lazy initialization of the thread pools and the BLAS kernels
	row['train_s_epoch'] = sum(history['train_s'][1:]) / max(len(history['train_s']) - 1, 1)
	row['eval_s_epoch'] = sum(history['eval_s'][1:]) / max(len(history['eval_s']) - 1, 1)
	row['train_s_total'] = sum(history['train_s'])
	return row, history


def load_rows(path):
	rows = dict()
	if os.path.exists(path):
		with open(path, newline='', encoding='utf-8') as f:
			for r in csv.DictReader(f):
				rows[r['id']] = r
	return rows


def save_rows(path, rows):
	fields = ['id', 'group', 'dataset', 'model', 'tag', 'seed', 'status', 'batch_size', 'args', 'best_epoch', 'n_epochs',
			  'train_s_epoch', 'eval_s_epoch', 'train_s_total', 'wall_s', 'cpu']
	keys = set()
	for r in rows.values():
		keys.update(r.keys())
	fields += sorted(k for k in keys if k not in fields)
	with open(path, 'w', newline='', encoding='utf-8') as f:
		writer = csv.DictWriter(f, fieldnames=fields)
		writer.writeheader()
		for r in rows.values():
			writer.writerow({k: r.get(k, '') for k in fields})


def process_alive(pid):
	""" Windows: whether the process with this id still runs """
	if os.name != 'nt' or not pid:
		return False
	handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
	if not handle:
		return False
	code = ctypes.c_ulong()
	ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
	ctypes.windll.kernel32.CloseHandle(handle)
	return code.value == 259  # STILL_ACTIVE


def claim(run_id, retries=3):
	""" Several drivers may work on the same job list. The first one that creates the lock file of a run executes it;
		the others leave the run alone. The lock holds the id of the experiment process (or of the driver before the process
		starts); a lock whose process no longer exists is stale and is removed. """
	os.makedirs(LOCKS, exist_ok=True)
	path = os.path.join(LOCKS, run_id + '.lock')
	try:
		fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
		os.write(fd, str(os.getpid()).encode())  # the driver's own id until the experiment process exists
		os.close(fd)
		return path
	except FileExistsError:
		pass
	if retries <= 0:
		return None
	time.sleep(1)
	try:
		with open(path) as f:
			pid = int(f.read().strip() or 0)
	except (OSError, ValueError):
		pid = 0  # being created by another driver at this moment
	if pid and not process_alive(pid):
		os.remove(path)  # stale
	elif pid:
		return None
	return claim(run_id, retries - 1)


def run_one(spec, out_path, pool):
	log = os.path.join(RESULTS, 'raw', spec['id'] + '.log')
	model_path = os.path.join(SRC, 'model', spec['id'] + '.pt')
	os.makedirs(os.path.dirname(log), exist_ok=True)
	if os.path.exists(log):
		with open(log, encoding='utf-8', errors='replace') as f:
			text = f.read()
		if 'Test After Training:' in text:
			return spec['id'], 'done before'
	lock = claim(spec['id'])
	if lock is None:
		return spec['id'], 'running in another driver'
	cmd = [sys.executable, 'main.py', '--model_name', spec['model'], '--dataset', DATASETS[spec['dataset']],
		   '--random_seed', str(spec['seed']), '--log_file', '../log/%s.txt' % spec['id'],
		   '--model_path', '../model/%s.pt' % spec['id']] + COMMON + spec['args']
	# one BLAS thread per run; idle BLAS threads sleep at once, otherwise concurrent runs slow each other down
	env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', KMP_BLOCKTIME='0',
			  PYTHONUTF8='1', PYTHONIOENCODING='utf-8', TQDM_DISABLE='1')
	cpu = pool.acquire()
	start = time.time()
	try:
		with open(log, 'wb') as f:
			process = subprocess.Popen(cmd, cwd=SRC, stdout=f, stderr=subprocess.STDOUT, env=env)
			with open(lock, 'w') as f:
				f.write(str(process.pid))
			pin_to_cpu(process, cpu)
			code = process.wait()
	finally:
		pool.release(cpu)
		if os.path.exists(lock):
			os.remove(lock)
	wall = time.time() - start
	if os.path.exists(model_path):
		os.remove(model_path)  # checkpoints are not kept
	with open(log, encoding='utf-8', errors='replace') as f:
		text = f.read()
	res, history = parse_log(text)
	status = 'ok' if code == 0 and 'test_full_NDCG@5' in res else 'FAILED'
	args_ = spec['args']
	row = dict(id=spec['id'], group=spec['group'], dataset=spec['dataset'], model=spec['model'], tag=spec['tag'],
			   seed=spec['seed'], status=status, args=' '.join(args_), wall_s=round(wall, 1), cpu=cpu,
			   batch_size=args_[args_.index('--batch_size') + 1] if '--batch_size' in args_ else '')
	row.update(res)
	os.makedirs(os.path.join(RESULTS, 'histories'), exist_ok=True)
	with open(os.path.join(RESULTS, 'histories', spec['id'] + '.json'), 'w', encoding='utf-8') as f:
		json.dump(dict(spec, history=history), f)
	with lock:
		rows = load_rows(out_path)
		rows[spec['id']] = row
		save_rows(out_path, rows)
	return spec['id'], ('ok %.0f s on cpu %d, best epoch %s, test full NDCG@5 %.4f' % (
		wall, cpu, res.get('best_epoch', '?'), res.get('test_full_NDCG@5', float('nan')))
		if status == 'ok' else 'FAILED, see ' + log)


# ----------------------------------------------------------------------------- driver
def priority(spec):
	""" the tuning runs first (they are short and the other configurations depend on them), then the long runs first """
	return (0 if spec['group'].startswith('tune') else 1, -est_cost(spec))


def serve(executor, initial_specs, pool, out_path):
	""" Run the initial jobs, then keep picking up the job files of results/_queue until everything is done.
		Finished runs (their logs contain the final result) are skipped, so this also resumes after an interruption. """
	pending, loaded, running, seen = sorted(initial_specs, key=priority), set(), {}, set()
	seen.update(s['id'] for s in pending)
	total, start, finished = len(pending), time.time(), 0
	while True:
		for path in sorted(glob.glob(os.path.join(QUEUE, '*.json'))):  # jobs handed over later
			if path in loaded:
				continue
			with open(path, encoding='utf-8') as f:
				batch = json.load(f)
			if batch.get('out') != os.path.basename(out_path):
				continue  # addressed to the driver whose --out was given to the enqueue call
			loaded.add(path)
			# archive the file, so that a driver started later does not run these jobs a second time
			os.makedirs(QUEUE_DONE, exist_ok=True)
			os.replace(path, os.path.join(QUEUE_DONE, os.path.basename(path)))
			jobs = [s for s in batch['specs'] if s['id'] not in seen]
			for spec in jobs:
				spec['out'] = batch['out']
			pending += sorted(jobs, key=priority)
			seen.update(s['id'] for s in jobs)
			total += len(jobs)
			print('queued %s: %d new runs' % (os.path.basename(path), len(jobs)), flush=True)
		while pending and pool.idle() > 0:
			spec = pending.pop(0)
			future = executor.submit(run_one, spec, os.path.join(RESULTS, spec.get('out', out_path)), pool)
			running[future] = spec
		if not running:
			if not pending:
				break
			time.sleep(1)
			continue
		done, _ = wait(list(running), timeout=5, return_when=FIRST_COMPLETED)
		for future in done:
			spec = running.pop(future)
			finished += 1
			try:
				run_id, status = future.result()
			except Exception as e:
				run_id, status = spec['id'], 'EXCEPTION %r' % e
			print('[%d/%d %.0f min] %s -> %s' % (finished, total, (time.time() - start) / 60, run_id, status), flush=True)


def parse_seeds(values):
	seeds = {}
	for item in values:
		key, numbers_ = item.split('=')
		seeds[key] = [int(x) for x in numbers_.split(',')]
	return seeds


def parse_settings(values, cast, size):
	""" 'ML-1M=8192,0.01' -> {'ML-1M': (8192, 0.01)} """
	settings = {}
	for item in values:
		key, numbers_ = item.split('=')
		values_ = tuple(cast(x) for x in numbers_.split(','))
		assert len(values_) == size, item
		settings[key] = values_ if size > 1 else values_[0]
	return settings


def main():
	parser = argparse.ArgumentParser(description='Run the experiments in parallel')
	parser.add_argument('--groups', nargs='*', default=[], help='Groups to run, see --list')
	parser.add_argument('--only', nargs='*', default=[], help='Keep only the runs whose id contains one of these substrings')
	parser.add_argument('--exclude', nargs='*', default=[], help='Drop the runs whose id contains one of these substrings')
	parser.add_argument('--lightccf', nargs='*', default=[], help='Per dataset: Grocery=512,0.3,1 (batch, tau, alpha)')
	parser.add_argument('--lgcn', nargs='*', default=[], help='LightGCN per dataset: ML-1M=8192,0.01 (batch, learning rate)')
	parser.add_argument('--directau', nargs='*', default=[], help='DirectAU per dataset: ML-1M=512,0.3 (batch, gamma)')
	parser.add_argument('--simgcl', nargs='*', default=[], help='SimGCL per dataset: Grocery=2048,3,0.5,0.001 (batch, layers, cl_weight, lr)')
	parser.add_argument('--seeds', nargs='*', default=[], help='Seeds of the groups whose name contains the key: ablation_gcn=0')
	parser.add_argument('--cpus', default='0,2,4,6,8,10,12,13,14,15',
						help='Logical CPUs the runs are pinned to, one run per CPU (empty for no pinning)')
	parser.add_argument('--slots', type=int, default=4, help='Concurrent runs when --cpus is empty')
	parser.add_argument('--out', default='runs.csv', help='Output csv file name in results/')
	parser.add_argument('--enqueue', action='store_true',
						help='Do not run: write the selected jobs to results/_queue/ for a driver that is already running')
	parser.add_argument('--epoch_cap', type=int, default=0, help='[Test only] overwrite the max epochs of every run')
	parser.add_argument('--list', action='store_true', help='Print the groups and the number of runs')
	args = parser.parse_args()

	args.lightccf = {ds: (int(b), t, a) for ds, (b, t, a) in parse_settings(args.lightccf, float, 3).items()}
	args.lgcn = {ds: (int(b), lr) for ds, (b, lr) in parse_settings(args.lgcn, float, 2).items()}
	args.directau = {ds: (int(b), g) for ds, (b, g) in parse_settings(args.directau, float, 2).items()}
	args.simgcl = {ds: (int(b), int(l), c, lr) for ds, (b, l, c, lr) in parse_settings(args.simgcl, float, 4).items()}
	args.seeds = parse_seeds(args.seeds)
	groups = build_groups(args)
	if args.list:
		for name, specs_ in groups.items():
			print('%-24s %3d runs   e.g. %s' % (name, len(specs_), specs_[0]['id']))
		return
	unknown = [g for g in args.groups if g not in groups]
	if unknown:
		raise SystemExit('Unknown groups: %s' % unknown)
	specs = [s for g in args.groups for s in groups[g]]
	if args.only:
		specs = [s for s in specs if any(x in s['id'] for x in args.only)]
	if args.exclude:
		specs = [s for s in specs if not any(x in s['id'] for x in args.exclude)]
	if args.enqueue:
		os.makedirs(QUEUE, exist_ok=True)
		path = os.path.join(QUEUE, '%s_%s.json' % (time.strftime('%m%d_%H%M%S'), os.path.splitext(args.out)[0]))
		with open(path, 'w', encoding='utf-8') as f:
			json.dump(dict(out=args.out, groups=args.groups, specs=specs), f, indent=1)
		print('%d runs written to %s' % (len(specs), path))
		return
	cpus = [int(c) for c in args.cpus.split(',') if c != '']
	pool = CpuPool(cpus) if cpus else CpuPool(range(args.slots))
	print('%d runs on %d CPUs (%s), estimated %.0f core-hours, output: %s' % (
		len(specs), len(pool.free), args.cpus or 'not pinned', sum(est_cost(s) for s in specs) / 3600, args.out), flush=True)
	prevent_sleep()
	with ThreadPoolExecutor(max(len(pool.free), 1)) as executor:
		serve(executor, specs, pool, args.out)


if __name__ == '__main__':
	main()
