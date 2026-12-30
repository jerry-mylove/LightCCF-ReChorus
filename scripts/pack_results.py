# -*- coding: UTF-8 -*-
"""
Pack the results of this machine (the raw logs, the histories and the csv files of the runs) into one archive, so that
they can be copied to the machine that collects the results.

Usage:
  python scripts/pack_results.py            # writes results_to_return.zip next to the repository
"""

import os
import sys
import glob
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(os.path.dirname(ROOT), 'results_to_return.zip')


def main():
	files = list()
	for pattern in ('raw/*.log', 'histories/*.json', 'runs_*.csv'):
		files += [p for p in glob.glob(os.path.join(ROOT, 'results', pattern)) if os.path.getsize(p) > 0]
	if not files:
		raise SystemExit('no results yet in %s' % os.path.join(ROOT, 'results'))
	with zipfile.ZipFile(OUT, 'w', zipfile.ZIP_DEFLATED) as z:
		for path in sorted(files):
			z.write(path, os.path.relpath(path, ROOT))
	print('wrote %s: %d logs, %d histories, %d csv files (%.1f MB)' % (
		OUT, sum(p.endswith('.log') for p in files), sum(p.endswith('.json') for p in files),
		sum(p.endswith('.csv') for p in files), os.path.getsize(OUT) / 1e6))
	print('copy it to the other machine and unpack it into the LightCCF-ReChorus folder there (the paths inside start'
		  ' with results/)')


if __name__ == '__main__':
	main()
