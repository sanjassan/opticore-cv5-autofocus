@echo off
chcp 65001 >nul
setlocal
set ROOT=%~dp0..
set LOG=%~dp0build_log.txt
if exist "%~dp0BUILD_DONE.txt" del "%~dp0BUILD_DONE.txt"
set PY=%USERPROFILE%\anaconda3\python.exe
if not exist "%PY%" set PY=python
echo ===== build %date% %time% ===== > "%LOG%"
echo [1/4] Installing PlatformIO + pyserial ...
"%PY%" -m pip install --upgrade platformio pyserial >> "%LOG%" 2>&1
echo [2/4] Compiling CV5-compatible firmware ...
cd /d "%ROOT%\firmware"
"%PY%" -m platformio run >> "%LOG%" 2>&1
if errorlevel 1 (echo BUILD FAILED >> "%LOG%" & echo BUILD FAILED - see build_log.txt & goto end)
echo BUILD OK >> "%LOG%"
echo [3/4] Flashing ESP32 ...
"%PY%" "%ROOT%\host\findport.py" > "%~dp0port.txt"
set /p PORT=<"%~dp0port.txt"
echo PORT=%PORT% >> "%LOG%"
if "%PORT%"=="" (echo NO PORT >> "%LOG%" & echo ESP32 not found & goto end)
"%PY%" -m platformio run -t upload --upload-port %PORT% >> "%LOG%" 2>&1
if errorlevel 1 (echo FLASH FAILED >> "%LOG%" & echo FLASH FAILED - see build_log.txt & goto end)
echo FLASH OK >> "%LOG%"
echo [4/4] CV5 link test (no motor motion) ...
timeout /t 3 >nul
"%PY%" "%ROOT%\test\test_cv5_link.py" >> "%LOG%" 2>&1
:end
echo ===== end %date% %time% ===== >> "%LOG%"
echo done > "%~dp0BUILD_DONE.txt"
echo Finished.
timeout /t 15
