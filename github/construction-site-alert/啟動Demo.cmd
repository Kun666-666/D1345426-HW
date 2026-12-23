@echo off
call "%~dp0run_v4.cmd" %*
set "status=%errorlevel%"
if not "%status%"=="0" pause
exit /b %status%
