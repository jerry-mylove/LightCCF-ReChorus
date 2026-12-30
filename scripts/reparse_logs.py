# -*- coding: UTF-8 -*-
"""
Re-read the raw logs whose rows are missing or incomplete (for example the log parser of an older version of the
driver did not handle negative losses, or a driver was stopped while its experiment processes kept running) and
rewrite their rows and history files.

Usage:
  python scripts/reparse_logs.py            # every incomplete row of results/runs_*.csv
  python scripts/reparse_logs.py <id> ...   # only these runs
  python scripts/reparse_logs.py --all      # also the finished logs of the experiment groups that have no row
"""

import os
import sys
import json
import glob
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_experiments as rx  # noqa: E402


def incomplete(row):
	""" a row without the final result, or one written by the log parser of an older version of the driver (it missed
		the epochs with a negative loss, so the best epoch lies beyond the number of epochs it counted) """
	try:
		best, n = float(row.get('best_epoch') or 0), int(float(row.get('n_epochs') or 0))
		return row.get('status') != 'ok' or n == 0 or best > n
	except ValueError:
		return True


def main():
	wanted = set(a for a in sys.argv[1:] if not a.startswith('--'))
	fixed = 0
	known = set()
	for path in sorted(glob.glob(os.path.join(rx.RESULTS, 'runs_*.csv'))):
		known.update(rx.load_rows(path))
	if '--all' in sys.argv:  # finished logs without a row (the experiment groups with their selected configurations)
		args = argparse.Namespace(lightccf={}, lgcn={}, directau={}, simgcl={}, seeds={}, epoch_cap=0)
		imported_path = os.path.join(rx.RESULTS, 'runs_imported.csv')
		rows = rx.load_rows(imported_path)  # keep the rows imported by earlier calls
		for spec in sum(rx.build_groups(args).values(), []):
			run_id = spec['id']
			log = os.path.join(rx.RESULTS, 'raw', run_id + '.log')
			if run_id in known or not os.path.exists(log):
				continue
			with open(log, encoding='utf-8', errors='replace') as f:
				text = f.read()
			res, history = rx.parse_log(text) if 'Test After Training:' in text else (dict(), dict())
			if not res or int(res.get('n_epochs') or 0) == 0:
				continue
			args_ = spec['args']
			# the wall time is reconstructed from the epochs (loading the data and the final test are not included)
			row = dict(id=run_id, group=spec['group'], dataset=spec['dataset'], model=spec['model'], tag=spec['tag'],
					   seed=spec['seed'], status='ok', args=' '.join(args_), cpu='',
					   wall_s=round(sum(history['train_s']) + sum(history['eval_s']), 1),
					   batch_size=args_[args_.index('--batch_size') + 1] if '--batch_size' in args_ else '')
			row.update(res)
			rows[run_id] = row
			with open(os.path.join(rx.RESULTS, 'histories', run_id + '.json'), 'w', encoding='utf-8') as f:
				json.dump(dict(spec, history=history), f)
			print('imported %s: %d epochs, best epoch %s, test full NDCG@5 %.4f' % (
				run_id, res['n_epochs'], res['best_epoch'], res['test_full_NDCG@5']))
			fixed += 1
		if rows:
			rx.save_rows(imported_path, rows)
	for path in sorted(glob.glob(os.path.join(rx.RESULTS, 'runs_*.csv'))):
		rows = rx.load_rows(path)
		changed = False
		for run_id, row in rows.items():
			if run_id not in wanted and (wanted or not incomplete(row)):
				continue
			log = os.path.join(rx.RESULTS, 'raw', run_id + '.log')
			if not os.path.exists(log):
				continue
			with open(log, encoding='utf-8', errors='replace') as f:
				text = f.read()
			if 'Test After Training:' not in text:
				continue
			res, history = rx.parse_log(text)
			if not res or int(res.get('n_epochs') or 0) == 0:
				continue
			row.update(res)
			row['status'] = 'ok'
			history_path = os.path.join(rx.RESULTS, 'histories', run_id + '.json')
			record = dict(id=run_id)
			if os.path.exists(history_path):  # keep the specification stored with the history
				with open(history_path, encoding='utf-8') as f:
					record.update(json.load(f))
			record['history'] = history
			with open(history_path, 'w', encoding='utf-8') as f:
				json.dump(record, f)
			print('fixed %s: %d epochs, best epoch %s, test full NDCG@5 %.4f' % (
				run_id, res['n_epochs'], res['best_epoch'], res['test_full_NDCG@5']))
			changed = True
			fixed += 1
		if changed:
			rx.save_rows(path, rows)
	print('%d rows rewritten' % fixed)


if __name__ == '__main__':
	main()
