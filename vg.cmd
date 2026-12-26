@echo off
setlocal
if not defined VG_PYTHON if exist "%~dp0python\python.exe" set "VG_PYTHON=%~dp0python\python.exe"
if not defined VG_PYTHON if exist "%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" set "VG_PYTHON=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if not defined VG_PYTHON set "VG_PYTHON=python"
"%VG_PYTHON%" -B "%~dp0vg.py" %*
exit /b %errorlevel%
