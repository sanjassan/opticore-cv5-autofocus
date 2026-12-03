@echo off
chcp 65001 >nul
cd /d "%~dp0..\host"
set PY=%USERPROFILE%\anaconda3\python.exe
if not exist "%PY%" set PY=python
"%PY%" -m pip install -q pyserial
echo Microscope Control over USB: http://127.0.0.1:8000   (close this window to stop)
"%PY%" scope_bridge.py --open
pause
