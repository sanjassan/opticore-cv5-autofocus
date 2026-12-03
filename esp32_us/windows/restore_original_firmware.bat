@echo off
chcp 65001 >nul
rem Writes back the ORIGINAL US firmware backup read from the board on 2026-12-04
rem (bootloader + partition table + nvs + otadata + app0, 0x000000-0x0FFFFF).
rem Usage: restore_original_firmware.bat [path\to\part0.bin]
set PY=%USERPROFILE%\anaconda3\python.exe
if not exist "%PY%" set PY=python
set BIN=%~1
if "%BIN%"=="" set BIN=%USERPROFILE%\Documents\Arduino\esp32_dump\part0.bin
"%PY%" "%~dp0..\host\findport.py" > "%TEMP%\cv5port.txt"
set /p PORT=<"%TEMP%\cv5port.txt"
echo Restoring %BIN% to %PORT% ...
"%PY%" -m esptool --chip esp32 -p %PORT% -b 115200 write-flash 0x0 "%BIN%"
pause
