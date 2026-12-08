# 美國 ESP32 原廠韌體備份（2026-12-04 從板子讀出）

| 檔案 | 內容 |
|---|---|
| `original_flash_0x000000-0x0FFFFF.bin` | flash 0x000000–0x0FFFFF：bootloader、分割表、nvs、otadata、app0（原廠程式，約 805 KB）。SHA-256 `d696731a2883a23faaf43ab5703831d0d845751740ba9c9ca0be91963fcb94a3` |
| `original_web_ui.html` | 從 app0 抽出的原廠網頁（Microscope Control），和 KevinCKHo repo 的 `firmware/src/main.cpp` 逐字元相同 |

## 板子資訊（esptool）
- ESP32-D0WD-V3（rev 3.1），雙核 240 MHz，40 MHz 晶振，4 MB flash（廠商 0x5e，device 0x4016）
- MAC 14:33:5c:30:36:74
- USB-UART：Silicon Labs CP2102（10C4:EA60），Windows 需要另外裝 CP210x 驅動
- 原廠韌體：Arduino-ESP32 2.0.x（ESP-IDF v4.4.7），2024-03-05 編譯，跑在 app0
- 沒有 flash 加密；SPIFFS 分區是空的；NVS 裡只有 AP 模式設定

## 分割表（Arduino 預設）
nvs 0x9000（20K）、otadata 0xE000（8K）、app0 0x10000（1280K）、app1 0x150000（1280K）、spiffs 0x290000（1408K）、coredump 0x3F0000（64K）

## 還原
```
# Windows
esp32_us\windows\restore_original_firmware.bat
# Linux / Jetson
python3 -m esptool --chip esp32 -p /dev/ttyUSB0 -b 115200 write-flash 0x0 esp32_us/backup/original_flash_0x000000-0x0FFFFF.bin
```
0x100000–0x1FFFFF（app0 尾端空白區、app1 前半）在 460800 和 230400 baud 下都固定在 0x12A000 中斷，沒有讀到。
這段不影響原廠程式的執行，所以只備份 0–1 MB。
