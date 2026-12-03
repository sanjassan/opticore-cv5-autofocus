@echo off
chcp 65001 >nul
rem Interactive axis-direction check. Moves each axis ~100 full steps — stay at the machine.
cd /d "%~dp0..\.."
set PY=%USERPROFILE%\anaconda3\python.exe
if not exist "%PY%" set PY=python
"%PY%" "%~dp0..\host\findport.py" > "%TEMP%\cv5port.txt"
set /p PORT=<"%TEMP%\cv5port.txt"
"%PY%" -c "import mega_controller as m; m._is_valid_serial_path=lambda p: bool(p); import runpy, sys; sys.argv=['diag_us_axes.py','%PORT%']; runpy.run_path('diag_us_axes.py', run_name='__main__')"
pause
