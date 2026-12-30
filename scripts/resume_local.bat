@echo off
rem After a crash: double-click. Removes the lock files of dead processes and starts the short runs of this machine
rem on the four efficiency cores (the machine crashed under the load of the performance cores).
cd /d "%~dp0.."
python scripts\launch_detached.py local3 -- --jobs results/jobs_local_ml1m_graph.json --cpus 0,2,4,6,8,10 --start-delay 20 --out runs_local3.csv
pause
