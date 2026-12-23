@echo off
chcp 65001 >nul
cd /d "%~dp0"
call run_v4.cmd --run-script v5_stream.py --source 0 --seconds 20 --interval 0.5
pause
