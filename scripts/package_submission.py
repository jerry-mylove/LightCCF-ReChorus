# -*- coding: UTF-8 -*-
"""
Build the submission archive: <output dir>/期末作业-4-汪骏宇-童海波.zip containing the report and the code
(the repository without caches, model checkpoints, logs and the .git folder).

Usage:
  python scripts/package_submission.py --report <path to the docx> [--out <directory>]
"""

import os
import sys
import argparse
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXCLUDED_DIRS = {'.git', '__pycache__', 'log', 'model', '_queue', '_queue_done'}
EXCLUDED_EXT = ('.pyc', '.pkl')
NAME = '期末作业-4-汪骏宇-童海波'


def include(rel):
	parts = rel.split(os.sep)
	if any(p in EXCLUDED_DIRS for p in parts):
		return False
	return not rel.endswith(EXCLUDED_EXT)


def main():
	parser = argparse.ArgumentParser(description='Zip the report and the code for the submission')
	parser.add_argument('--report', required=True, help='The .docx report')
	parser.add_argument('--out', default=os.path.dirname(ROOT), help='Directory the archive is written to')
	parser.add_argument('--name', default=NAME, help='Name of the archive (without .zip)')
	args = parser.parse_args()
	if not os.path.exists(args.report):
		raise SystemExit('report not found: %s' % args.report)
	path = os.path.join(args.out, args.name + '.zip')
	count, size = 0, 0
	with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
		z.write(args.report, os.path.join(args.name, os.path.basename(args.report)))
		for base, dirs, files in os.walk(ROOT):
			dirs[:] = sorted(d for d in dirs if d not in EXCLUDED_DIRS)
			for name in sorted(files):
				rel = os.path.relpath(os.path.join(base, name), ROOT)
				if include(rel):
					z.write(os.path.join(base, name), os.path.join(args.name, 'LightCCF-ReChorus', rel))
					count += 1
					size += os.path.getsize(os.path.join(base, name))
	print('wrote %s: %d files, %.1f MB uncompressed' % (path, count + 1, size / 1e6))


if __name__ == '__main__':
	main()
