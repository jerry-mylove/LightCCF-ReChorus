# -*- coding: UTF-8 -*-
"""
Pause and resume the experiments without losing anything: the processes are suspended (NtSuspendProcess), so they
use no processor time and continue where they stopped once they are resumed. In between the machine can be used
for something else, e.g. a game.

Usage:
  python scripts/pause_experiments.py pause      # suspend the drivers and their experiments
  python scripts/pause_experiments.py resume     # continue them (they keep the idle priority)
  python scripts/pause_experiments.py status
  python scripts/pause_experiments.py watch      # pause now and resume by itself once the processor has been
                                                # less than 12 % busy for 15 minutes (options: --idle --minutes
                                                # --max-hours; --foreground runs the watcher in this console)
"""

import os
import sys
import json
import time
import base64
import ctypes
import argparse
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MARKER = os.path.join(ROOT, 'results', '_paused.json')  # start time of every suspended process, see identity()
LOG = os.path.join(ROOT, 'results', '_pause_watch.out')

if os.name == 'nt':
	_k32, _nt = ctypes.windll.kernel32, ctypes.windll.ntdll
	_k32.OpenProcess.restype = ctypes.c_void_p
	_k32.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
	_k32.CloseHandle.argtypes = [ctypes.c_void_p]
	_k32.GetProcessTimes.argtypes = [ctypes.c_void_p] + [ctypes.POINTER(ctypes.c_ulonglong)] * 4
	_k32.GetSystemTimes.argtypes = [ctypes.POINTER(ctypes.c_ulonglong)] * 3
	_k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
	_k32.SetProcessWorkingSetSize.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
	_k32.SetProcessWorkingSetSize.restype = ctypes.c_int
	_nt.NtSuspendProcess.argtypes = [ctypes.c_void_p]
	_nt.NtResumeProcess.argtypes = [ctypes.c_void_p]
ACCESS = 0x0800 | 0x0200 | 0x1000 | 0x0100  # suspend/resume, set information, query limited information, set quota
IDLE_PRIORITY_CLASS = 0x40
QUERY = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.CommandLine -like "
		 "'*run_experiments.py*' -or ($_.CommandLine -like '*main.py*' -and $_.CommandLine -like '*--model_name*') }"
		 " | ForEach-Object { $_.ProcessId }")


def experiment_pids():
	out = subprocess.run(['powershell', '-NoProfile', '-Command', QUERY], capture_output=True, text=True).stdout
	return [int(x) for x in out.split()]


def identity(pid):
	""" start time of the process, to notice a reused process id """
	handle = _k32.OpenProcess(0x1000, False, pid)
	if not handle:
		return None
	created, exit_, kernel, user = (ctypes.c_ulonglong() for _ in range(4))  # none of them may be NULL
	ok = _k32.GetProcessTimes(handle, ctypes.byref(created), ctypes.byref(exit_), ctypes.byref(kernel), ctypes.byref(user))
	_k32.CloseHandle(handle)
	return created.value if ok else None


def apply(pid, action):
	handle = _k32.OpenProcess(ACCESS, False, pid)
	if not handle:
		return False
	try:
		action(handle)
	finally:
		_k32.CloseHandle(handle)
	return True


def load():
	if os.path.exists(MARKER):
		with open(MARKER, encoding='utf-8') as f:
			return json.load(f)
	return {'paused_at': None, 'processes': {}}


def save(state):
	with open(MARKER, 'w', encoding='utf-8') as f:
		json.dump(state, f, indent=1)


def pause():
	""" suspend every experiment process that is not suspended yet """
	state, count = load(), 0
	for pid in experiment_pids():
		created = identity(pid)
		if created is None or str(pid) in state['processes']:
			continue
		# idle priority: the foreground programs always come first once the experiments run again
		if apply(pid, lambda h: (_k32.SetPriorityClass(h, IDLE_PRIORITY_CLASS), _nt.NtSuspendProcess(h))):
			state['processes'][str(pid)] = created
			count += 1
	state['paused_at'] = state['paused_at'] or time.strftime('%Y-%m-%d %H:%M:%S')
	save(state)
	print('suspended %d processes at %s (%d in total)' % (count, time.strftime('%H:%M:%S'), len(state['processes'])),
		  flush=True)
	trim(state)


def trim(state):
	""" the memory of the suspended processes is not needed until they go on: their pages are written to the page
		file at once (SetProcessWorkingSetSize with -1), so other programs get the memory without waiting for a shortage """
	freed = 0
	for pid, created in state['processes'].items():
		if identity(int(pid)) == created:
			freed += apply(int(pid), lambda h: _k32.SetProcessWorkingSetSize(h, -1, -1) and 1)
	print('memory of %d processes released to the page file' % freed, flush=True)


def resume():
	state, count = load(), 0
	for pid, created in state['processes'].items():
		if identity(int(pid)) == created:  # the same process, its id was not reused meanwhile
			count += apply(int(pid), _nt.NtResumeProcess)
	if os.path.exists(MARKER):
		os.remove(MARKER)
	print('resumed %d processes at %s' % (count, time.strftime('%H:%M:%S')), flush=True)


def status():
	state, pids = load(), experiment_pids()
	print('%d experiment processes, %d of them suspended (paused at %s)' % (
		len(pids), sum(1 for p in pids if str(p) in state['processes']), state['paused_at']))


def system_times():
	idle, kernel, user = (ctypes.c_ulonglong() for _ in range(3))
	_k32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user))
	return idle.value, kernel.value, user.value


def utilization(before, after):
	""" share of the processor time between two samples that was not idle (the kernel time includes the idle time) """
	busy = (after[1] - before[1]) + (after[2] - before[2])
	return 1 - (after[0] - before[0]) / busy if busy else 0.0


def watch(idle, minutes, max_hours, poll=60):
	pause()
	low, start, last, samples = [], time.time(), system_times(), 0
	while True:
		time.sleep(poll)
		now, samples = system_times(), samples + 1
		low.append(utilization(last, now))
		last = now
		low = low[-minutes:]
		print('%s  processor %.1f %% busy' % (time.strftime('%H:%M:%S'), 100 * low[-1]), flush=True)
		if samples % 5 == 0:
			pause()  # processes started meanwhile (a driver launched by a waiting script) are suspended as well
		if (len(low) == minutes and max(low) < idle / 100) or time.time() - start > max_hours * 3600:
			print('the machine has been free of load for %d minutes (or the limit of %.0f hours is over)' % (
				minutes, max_hours), flush=True)
			resume()
			break


def start_detached(arguments):
	""" run the watcher in a process created through WMI, so it does not belong to the current shell session """
	variables = {key: os.environ[key] for key in
				 ('APPDATA', 'LOCALAPPDATA', 'USERPROFILE', 'TEMP', 'TMP', 'PATH', 'SystemRoot', 'ComSpec')
				 if key in os.environ}  # a WMI-created process does not inherit the environment
	variables.update(PYTHONUTF8='1', PYTHONUNBUFFERED='1')
	command = 'cmd.exe /d /c ' + ' && '.join('set "%s=%s"' % item for item in variables.items())
	command += ' && cd /d "%s" && "%s" scripts\\pause_experiments.py %s > "%s" 2>&1' % (
		ROOT, sys.executable, ' '.join(arguments), LOG)
	powershell = "\r\n".join([
		"$command = '%s'" % command.replace("'", "''"),
		"$startup = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ ShowWindow = [uint16]0 }",
		"$result = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments "
		"@{ CommandLine = $command; ProcessStartupInformation = $startup }",
		"Write-Output ('pid=' + $result.ProcessId + ' return=' + $result.ReturnValue)",
	])
	# the script goes over the command line in base 64, so the Chinese characters of the path need no file
	encoded = base64.b64encode(powershell.encode('utf-16-le')).decode('ascii')
	assert len(encoded) < 30000, 'environment too long for the command line'
	out = subprocess.run(['powershell', '-NoProfile', '-EncodedCommand', encoded], capture_output=True, text=True,
						 encoding='utf-8', errors='replace')
	return out.stdout.strip()


def main():
	parser = argparse.ArgumentParser(description='Pause and resume the experiment processes')
	parser.add_argument('command', choices=['pause', 'resume', 'status', 'watch'])
	parser.add_argument('--idle', type=float, default=12, help='[watch] resume once every sample is below this share')
	parser.add_argument('--minutes', type=int, default=15, help='[watch] number of one-minute samples that must be quiet')
	parser.add_argument('--max-hours', type=float, default=12, help='[watch] resume at the latest after this time')
	parser.add_argument('--foreground', action='store_true', help='[watch] do not start a detached process')
	args = parser.parse_args()
	if os.name != 'nt':
		raise SystemExit('Windows only')
	if args.command == 'pause':
		pause()
	elif args.command == 'resume':
		resume()
	elif args.command == 'status':
		status()
	elif args.foreground:
		watch(args.idle, args.minutes, args.max_hours)
	else:
		print(start_detached(['watch', '--idle', str(args.idle), '--minutes', str(args.minutes),
							  '--max-hours', str(args.max_hours), '--foreground']))
		time.sleep(8)
		print(open(LOG, encoding='utf-8', errors='replace').read() if os.path.exists(LOG) else 'no output yet: ' + LOG)


if __name__ == '__main__':
	main()
