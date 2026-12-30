# -*- coding: UTF-8 -*-
"""
Turn the turbo boost of the processor off and on again (the power plan setting "processor performance boost mode").
With the boost off the cores run at their base frequency: about a third less power, about 18 % slower per core. Meant
for a machine whose power supply or cooling cannot carry every core at full load.

Usage (Windows):
  python scripts/power_mode.py off      # no turbo boost: every core at its base frequency
  python scripts/power_mode.py on       # back to the value Windows gives the active power plan
  python scripts/power_mode.py status
"""

import os
import sys
import winreg
import subprocess
import time

SUBGROUP, SETTING = 'SUB_PROCESSOR', 'PERFBOOSTMODE'
DISABLED = 0


def default_index():
	""" the value Windows gives the balanced plan (the active plan here), 2 = aggressive """
	path = (r'SYSTEM\CurrentControlSet\Control\Power\PowerSettings\54533251-82be-4824-96c1-47b60b740d00'
			r'\be337238-0d82-4146-a960-4f3749d470c7\DefaultPowerSchemeValues\381b4222-f694-41f0-9685-ff5bb260df2e')
	try:
		with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
			return int(winreg.QueryValueEx(key, 'ACSettingIndex')[0])
	except OSError:
		return 2


def powercfg(*args):
	""" run powercfg; right after another change it answers "value out of range" (exit code 1), which is only transient """
	result = subprocess.run(['powercfg'] + ['/' + a for a in args], capture_output=True)
	if result.returncode != 0:
		raise OSError('powercfg %s: %s' % (args[0], (result.stdout + result.stderr).decode('gbk', 'replace').strip()))
	return result.stdout.decode('gbk', 'replace')


def status():
	text = powercfg('qh', 'SCHEME_CURRENT', SUBGROUP, SETTING)
	values = [int(line.split('0x')[-1], 16) for line in text.splitlines() if '0x' in line and '设置索引' in line or 'Setting Index' in line]
	return values  # [ac, dc]


def set_mode(ac, dc):
	""" set both indexes of the active scheme, read them back and repeat with growing pauses until both have the
		wanted value: for some seconds after a change powercfg answers "value out of range" to every new change.
		No "setactive" afterwards, it restores an older value now and then """
	for attempt, pause in enumerate((0, 10, 20, 40, 60)):
		time.sleep(pause)
		try:
			powercfg('setacvalueindex', 'SCHEME_CURRENT', SUBGROUP, SETTING, str(ac))
			powercfg('setdcvalueindex', 'SCHEME_CURRENT', SUBGROUP, SETTING, str(dc))
		except OSError as error:
			if attempt == 4:
				raise
			continue
		time.sleep(2)
		if status() == [ac, dc]:
			return
	raise RuntimeError('could not set the boost mode to %s (powercfg keeps refusing), it is %s now' % ((ac, dc), status()))


def main():
	if os.name != 'nt':
		raise SystemExit('Windows only')
	command = sys.argv[1] if len(sys.argv) > 1 else 'status'
	if command == 'status':
		print('boost mode (ac, dc): %s  (0 = disabled)' % status())
		return
	before = status()
	target = (DISABLED, DISABLED) if command == 'off' else (default_index(),) * 2
	set_mode(*target)
	print('boost mode (ac, dc): %s -> %s%s' % (before, status(), '' if command == 'off' else '  (turbo boost on again)'))


if __name__ == '__main__':
	main()
