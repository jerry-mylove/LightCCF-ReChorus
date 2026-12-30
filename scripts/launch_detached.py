# -*- coding: UTF-8 -*-
"""
Start the experiment driver in a process that does not belong to the current shell session, and turn the
turbo boost back on when the driver has exited (scripts/power_mode.py off is meant for the time of the runs only).

The driver is created through WMI (Win32_Process.Create), so closing this terminal does not kill the experiments.
A driver that is already running is left alone: this script never starts a second one, it only removes the
lock files of dead processes (what is left over after a crash).

Usage:
    python scripts/launch_detached.py <name> -- <arguments of scripts/run_experiments.py>
    e.g. python scripts/launch_detached.py local3 -- --jobs results/jobs_local3.json --cpus 12,13,14,15 --start-delay 20 --out runs_local3.csv
The console output goes to results/_driver_<name>.out
"""
import glob
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = r'G:\tmp\lccf_launch.ps1'  # must not contain non-ASCII characters
os.makedirs(os.path.dirname(SCRIPT), exist_ok=True)

name, driver_args = sys.argv[1], sys.argv[2:]
while driver_args and driver_args[0] == '--':
	driver_args.pop(0)

# a driver that is already running keeps its runs: two drivers on one list would only duplicate work
running = subprocess.run(['powershell', '-NoProfile', '-Command',
	"@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.CommandLine -like '*run_experiments.py*' }).Count"],
	capture_output=True).stdout.decode('gbk', 'replace').strip()
if running not in ('', '0'):
	raise SystemExit('a driver is already running (%s process(es)); nothing started' % running)

# the locks of processes that no longer exist (a crash leaves them behind) are removed, the others are kept
removed = 0
for path in glob.glob(os.path.join(ROOT, 'results', '_locks', '*.lock')):
	try:
		with open(path) as f:
			pid = int(f.read().strip() or 0)
	except (OSError, ValueError):
		pid = 0
	alive = subprocess.run(['tasklist', '/FI', 'PID eq %d' % pid, '/NH'], capture_output=True).stdout.decode('gbk', 'replace') if pid else ''
	if pid == 0 or ('%d' % pid) not in alive.split():
		os.remove(path)
		removed += 1

# paths are joined with os.path.join so that the backslashes are real characters and not escape sequences
driver_py = os.path.join('scripts', 'run_experiments.py')
power_py = os.path.join('scripts', 'power_mode.py')
driver_out = os.path.join('results', '_driver_%s.out' % name)
variables = {key: os.environ[key] for key in
			 ('APPDATA', 'LOCALAPPDATA', 'USERPROFILE', 'TEMP', 'TMP', 'PATH', 'SystemRoot', 'ComSpec') if key in os.environ}
variables.update(PYTHONUTF8='1', PYTHONUNBUFFERED='1', TQDM_DISABLE='1', PYTHONIOENCODING='utf-8')
command = 'cmd.exe /d /c ' + ' && '.join('set "%s=%s"' % item for item in variables.items())
# the boost mode is restored after the driver, whether it ended normally or not (a crash needs scripts/power_mode.py on by hand)
command += ' && cd /d "%s" && ("%s" "%s" %s > "%s" 2>&1 & "%s" "%s" on >> "%s" 2>&1)' % (
	ROOT, sys.executable, driver_py, ' '.join(driver_args), driver_out, sys.executable, power_py, driver_out)

powershell = "\r\n".join([
	"$command = '%s'" % command.replace("'", "''"),
	"$startup = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ ShowWindow = [uint16]0 }",
	"$result = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments "
	"@{ CommandLine = $command; ProcessStartupInformation = $startup }",
	"Write-Output ('pid=' + $result.ProcessId + ' return=' + $result.ReturnValue)",
])
with open(SCRIPT, 'w', encoding='utf-8-sig') as f:
	f.write(powershell)
out = subprocess.run(['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', SCRIPT], capture_output=True)
print('stale locks removed: %d; driver started: %s' % (removed, out.stdout.decode('gbk', 'replace').strip() or out.stderr.decode('gbk', 'replace').strip()))
print('output: results/_driver_%s.out  (the boost mode is restored when the driver has exited)' % name)
