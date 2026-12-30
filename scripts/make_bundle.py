# -*- coding: UTF-8 -*-
"""
Build an archive that runs a job file of scripts/split_work.py on another machine: the framework, the two datasets
(the pickles are left out, they are rebuilt from the csv files at the first run), the scripts and the job file.

Usage:
  python scripts/make_bundle.py --jobs results/jobs_part35.json --name part35 [--out <directory>]
"""

import os
import sys
import json
import argparse
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = ('Grocery_and_Gourmet_Food', 'ml-1m')

START_BAT = r'''@echo off
cd /d "%~dp0"
python --version >nul 2>nul
if errorlevel 1 (
  echo 没有找到 Python。请先安装 Python 3.10 或更高版本，安装时勾选 "Add python.exe to PATH"。
  pause
  exit /b 1
)
python -c "import torch, pandas, scipy, sklearn, tqdm, yaml, tabulate" 2>nul
if errorlevel 1 (
  echo 正在安装依赖，只需要这一次...
  python -m pip install -r requirements.txt
)
python -c "import torch, pandas, scipy, sklearn, tqdm, yaml, tabulate" 2>nul
if errorlevel 1 (
  echo 依赖没有装全，请把上面的错误信息发回来。
  pause
  exit /b 1
)
echo 开始运行。中断后再次双击会从没跑完的地方接着跑。
python scripts\run_experiments.py --jobs jobs.json --out runs.csv %*
pause
'''

START_SH = '''#!/bin/sh
cd "$(dirname "$0")" || exit 1
if ! python3 -c 'import torch, pandas, scipy, sklearn, tqdm, yaml, tabulate' 2>/dev/null; then
	echo "installing the dependencies (once)..."
	python3 -m pip install -r requirements.txt
fi
echo "starting; run this script again after an interruption to continue"
python3 scripts/run_experiments.py --jobs jobs.json --out runs.csv "$@"
'''

RETURN_BAT = r'''@echo off
cd /d "%~dp0"
python scripts\pack_results.py
pause
'''

README = '''# 在另一台电脑上运行（{name} 部分，{count} 个实验）

这一包是期末作业实验的一部分。原电脑上已经跑完的实验不在这里，这里只需要跑 `jobs.json` 里的 {count} 个。

## 步骤

1. 把整个文件夹放到一个**纯英文、没有空格**的路径下，例如 `D:\\LightCCF-{name}`。
2. 需要 Python 3.10 或更高版本。
   - Windows：双击 `start.bat`。第一次会自动安装依赖（需要联网，几分钟）。
   - Linux / macOS：`sh start.sh`。
3. 它会同时运行多个实验，把处理器的所有核心用满。总共约 {hours} 个核·小时。
   - 核心少或内存小于 16 GB：用 `start.bat --slots 8`（或 `--slots 4`）限制同时运行的个数。
   - 有 NVIDIA 显卡：`start.bat --gpu 0`。显卡模式没有在原电脑上验证过；报错就去掉这个参数。
4. 中途关机或关窗口都没关系：再双击一次 `start.bat`，已经跑完的实验会自动跳过。
5. 全部跑完后（窗口里显示 `[{count}/{count} ...]`），双击 `return-results.bat`（Linux：`python3 scripts/pack_results.py`），
   把生成的 `results_to_return.zip` 拷回原电脑。
6. 以后随时可以回传，不必等全部跑完：`回传.bat` 只打包已经跑完的。

## 目录

```
LightCCF-{name}/
├─ start.bat / start.sh      启动
├─ return-results.bat       打包结果
├─ README-read-me.md        说明
├─ jobs.json                要跑的实验清单
├─ requirements.txt
├─ src/                     ReChorus 框架 + LightCCF 模型
├─ scripts/                 运行、打包、暂停脚本
└─ data/                    Amazon Grocery 与 MovieLens-1M
```

`python scripts\\pause_experiments.py pause` 挂起全部实验（要用电脑做别的事的时候），
`resume` 继续，`status` 看状态。
'''


def main():
	parser = argparse.ArgumentParser(description='Pack a job file for another machine')
	parser.add_argument('--jobs', required=True, help='Job file of scripts/split_work.py')
	parser.add_argument('--name', default='', help='Name of the archive: LightCCF-<name>.zip (default: from the job file)')
	parser.add_argument('--hours', type=float, default=0, help='Estimated core-hours, printed by split_work.py (for the readme)')
	parser.add_argument('--out', default=os.path.dirname(ROOT), help='Output directory')
	args = parser.parse_args()
	name = args.name or os.path.splitext(os.path.basename(args.jobs))[0].replace('jobs_', '')
	with open(args.jobs, encoding='utf-8') as f:
		jobs = json.load(f)
	path = os.path.join(args.out, 'LightCCF-%s.zip' % name)
	prefix = 'LightCCF-%s/' % name
	count = 0
	with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
		for folder in ('src/log', 'src/model', 'results/raw', 'results/histories'):  # the framework writes into them
			z.writestr(prefix + folder + '/', '')
		for base, dirs, files in os.walk(ROOT):
			dirs[:] = sorted(d for d in dirs if d not in ('.git', '__pycache__', 'model', 'log', 'results', 'docs', 'node_modules'))
			for file in sorted(files):
				rel = os.path.relpath(os.path.join(base, file), ROOT).replace(os.sep, '/')
				keep = (rel.startswith('src/') and rel.endswith('.py')) \
					or (rel.startswith('data/') and rel.endswith('.csv') and rel.split('/')[1] in DATA) \
					or rel in ('requirements.txt', 'README.md', 'scripts/run_experiments.py', 'scripts/pack_results.py',
							   'scripts/pause_experiments.py')
				if keep:
					z.write(os.path.join(base, file), prefix + rel)
					count += 1
		z.writestr(prefix + 'jobs.json', json.dumps(jobs, indent=1))
		z.writestr(prefix + 'start.bat', START_BAT.replace('\n', '\r\n').encode('gbk'))
		z.writestr(prefix + 'start.sh', START_SH)
		z.writestr(prefix + 'return-results.bat', RETURN_BAT.replace('\n', '\r\n').encode('gbk'))
		z.writestr(prefix + 'README-read-me.md', README.format(name=name, count=len(jobs), hours=args.hours or '?'))
	print('wrote %s: %d files, %d jobs, %.1f MB' % (path, count + 4, len(jobs), os.path.getsize(path) / 1e6))


if __name__ == '__main__':
	main()
