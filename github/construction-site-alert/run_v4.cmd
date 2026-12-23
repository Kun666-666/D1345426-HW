@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -c "import sys; sys.exit(sys.version_info[:2]!=(3,12) or sys.maxsize<=2**32)" >nul 2>nul
  if not errorlevel 1 goto local
)
if exist ".v4-env\Scripts\python.exe" (
  ".v4-env\Scripts\python.exe" -c "import sys; sys.exit(sys.version_info[:2]!=(3,12) or sys.maxsize<=2**32)" >nul 2>nul
  if not errorlevel 1 goto spare
)
if exist "%APPDATA%\uv\python\cpython-3.12-windows-x86_64-none\python.exe" (
  "%APPDATA%\uv\python\cpython-3.12-windows-x86_64-none\python.exe" -c "import sys; sys.exit(sys.version_info[:2]!=(3,12) or sys.maxsize<=2**32)" >nul 2>nul
  if not errorlevel 1 goto uv312
)
python -c "import sys; sys.exit(sys.version_info[:2]!=(3,12) or sys.maxsize<=2**32)" >nul 2>nul
if not errorlevel 1 goto active
py -3.12 -c "import sys; sys.exit(sys.maxsize<=2**32)" >nul 2>nul
if not errorlevel 1 goto launcher
echo Please install 64-bit Python 3.12 for Windows. Include the Python launcher or add Python to PATH.
exit /b 1
:local
".venv\Scripts\python.exe" -X utf8 start_v4.py %*
exit /b %errorlevel%
:spare
".v4-env\Scripts\python.exe" -X utf8 start_v4.py %*
exit /b %errorlevel%
:active
python -X utf8 start_v4.py %*
exit /b %errorlevel%
:launcher
py -3.12 -X utf8 start_v4.py %*
exit /b %errorlevel%

:uv312
"%APPDATA%\uv\python\cpython-3.12-windows-x86_64-none\python.exe" -X utf8 start_v4.py %*
exit /b %errorlevel%
