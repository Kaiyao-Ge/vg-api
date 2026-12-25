@echo off
setlocal
set "PYTHONDONTWRITEBYTECODE=1"
rem VG_PYTHON can point to any Python 3.10+ interpreter.
if not defined VG_PYTHON if exist "%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" set "VG_PYTHON=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if not defined VG_PYTHON set "VG_PYTHON=python"
if /i "%~1"=="--test" (
    "%VG_PYTHON%" "%~dp0vg.py" test
) else (
    "%VG_PYTHON%" "%~dp0demo.py" %*
)
exit /b %errorlevel%
