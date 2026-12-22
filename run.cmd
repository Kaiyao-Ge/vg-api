@echo off
setlocal
set "PYTHONDONTWRITEBYTECODE=1"
rem VG_PYTHON can point to any Python 3.10+ interpreter.
if not defined VG_PYTHON if exist "%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" set "VG_PYTHON=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if not defined VG_PYTHON set "VG_PYTHON=python"
if /i "%~1"=="--test" (
    if not defined VG_TEST_VULKAN set "VG_TEST_VULKAN=RTX"
    set "VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation"
    set "VK_LAYER_VALIDATE_SYNC=1"
    "%VG_PYTHON%" -m unittest discover -bv -s "%~dp0tests" -t "%~dp0."
) else (
    "%VG_PYTHON%" "%~dp0demo.py" %*
)
exit /b %errorlevel%
