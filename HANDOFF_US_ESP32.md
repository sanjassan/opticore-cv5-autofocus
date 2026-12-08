# 交接：美國 ESP32 馬達板 × 台灣 CV5（2026-12-04 ～ 12-09 工作階段）

> 給接手的 Claude Code session：先讀完這份，再讀 `esp32_us/README.md`。
> 程式碼和備份都在 GitHub `sanjassan/opticore-cv5-autofocus` 的 **`us-esp32` 分支**：
> `git clone -b us-esp32 https://github.com/sanjassan/opticore-cv5-autofocus.git`
> 第 4 節的 Windows 路徑（`C:\Users\user\Documents\Arduino\`）是第一次工作時那台筆電上的位置，其他裝置只需要這個 repo。

---

## 1. 目標

1. **（已完成）** 讀出美國 SemiScan 顯微鏡平台的 ESP32 馬達控制器韌體並分析。
2. **（已完成）** 不用 WiFi，改用 USB 控制同一個網頁介面；WiFi 保留。
3. **（程式完成，尚未燒錄）** 讓台灣的 CV5 程式（repo `sanjassan/opticore-cv5-autofocus`：`main.py`、`mega_controller.py`、自動對焦）**不改 Python** 就能控制美國的 ESP32 板。
4. **（最終目標）** 整套搬到 Jetson Orin，直接在 Jetson 上開控制介面。台灣的 `wafer.hunghung.xyz` operator 介面暫時不用。

---

## 2. 目前狀態（2026-12-09 確認）

| 項目 | 狀態 |
|---|---|
| 板子上的韌體 | **12/04 燒的「WiFi + USB」版**（`ESP32-Stepper-System2-USB`），**還不是 CV5 相容版** |
| CV5 相容韌體 | 已寫好，模擬測試 22/22 通過，**尚未燒錄、尚未在真機上轉過馬達** |
| 合併的 repo | **GitHub `sanjassan/opticore-cv5-autofocus` 的 `us-esp32` 分支**（已推送，從 `main` 的 `8488487` 分出）。筆電上的本機副本：`Documents\Arduino\opticore-cv5-autofocus-us\` |
| git 雜訊（只在筆電的本機副本） | `git status` 顯示 237 個檔案變動，全部是 Windows 磁碟的權限位元差異（0 行）。請設定 `git config core.filemode false`；要和 GitHub 同步時用 `git fetch origin && git reset --hard origin/us-esp32`（本機沒有其他未推送的修改） |
| 軸向 / 限位 | **尚未實機確認** |
| 原廠韌體備份 | repo 裡的 `esp32_us/backup/original_flash_0x000000-0x0FFFFF.bin`（0x000000–0x0FFFFF，完整可還原，SHA-256 寫在同資料夾的 README）。筆電上也有一份 `Documents\Arduino\esp32_dump\part0.bin` |

---

## 3. 硬體事實

- **晶片**：ESP32-D0WD-V3 rev 3.1，4 MB flash，MAC `14:33:5c:30:36:74`
- **USB-UART**：Silicon Labs **CP2102**，VID:PID `10C4:EA60`，在這台筆電上是 **COM15**
  - 驅動是使用者手動從 silabs.com 下載安裝的。COM3、COM4 是藍牙虛擬埠，不要用。
- **原始碼**：`github.com/KevinCKHo/ESP32-Stepper-Motor-Breakout-Board` 的 `firmware/src/main.cpp`（Pre-release V6）
  - 和板子上讀出的韌體逐字元相同（內嵌 HTML 的 MD5 一致）
- **WiFi AP**：`ESP32-Stepper-System2` / `12345678`，網頁在 `http://192.168.4.1/`
- **驅動晶片**：Pololu **MP6500**。PCB 上 MS1/MS2 沒有接線，依晶片內部下拉**推斷為全步（200 步/圈）**，未實測。
- **其他**：DHT11 接 GPIO21，超過 40 °C 會過熱鎖定；RGB 燈 R/G/B = 16/17/4。

| 馬達 | STEP / DIR | 原版網頁標籤（滑桿 > 90 的方向） | 限位：+方向 / −方向 |
|---|---|---|---|
| M1 = X | 27 / 14 | Right（DIR = HIGH） | 35（Xmax）/ 34（Xmin） |
| M2 = Y | 25 / 26 | Up（DIR = **LOW**，原版就是反向） | 39（Ymax）/ 36（Ymin） |
| M3 = Z | 19 / 18 | Forward（DIR = HIGH） | 22（Zmax）/ 23（Zmin） |
| M4 = A | 32 / 33 | Forward | 無限位；原版網頁預設停用 |

- 限位開關是低電位觸發（接 GND）。
- 原版程式的註解說 Y、Z 都有反向，**實際只有 Y 反向**。
- Y 標成 Up/Down、Z 標成 Forward/Backward，實體方向還沒確認。

---

## 4. 檔案地圖

### repo（任何裝置）
- `HANDOFF_US_ESP32.md`：本文件
- `diag_us_axes.py`：軸向和限位確認工具（互動式，**會轉馬達**）
- `esp32_us/`：韌體、USB 網頁橋接、測試、Windows 批次檔、`backup/`（原廠韌體和板子資訊）

### 第一次工作的 Windows 筆電（`C:\Users\user\Documents\Arduino\`）

| 路徑 | 內容 |
|---|---|
| `esp32_dump\` | 讀出的 flash：`part0.bin`（0–1 MB，**還原用**）、`part2.bin`、`part3.bin`、`flash_full.bin`（0x100000–0x1FFFFF 讀不到，補成 0xFF，**不可直接燒回**）、`analysis\`（index.html、app0.bin、nvs.bin、spiffs.bin）、各種讀取 log、`cv5_us_merged.tgz` |
| `ESP32-Stepper-System2-USB\` | 12/04 燒進板子的「WiFi + USB」版（PlatformIO 專案、`host\scope_bridge.py`、bat 檔、`build_log.txt`）。**已被下一列取代** |
| **`opticore-cv5-autofocus-us\`** | **主要工作目錄**：台灣 CV5 repo 加上 `esp32_us\`、`diag_us_axes.py`（分支 `us-esp32`） |
| `semiscan_jetson\` | 早期用 WiFi HTTP 控制的 Python 客戶端（`scope_client.py`），**已過時** |
| `read_*.bat`、`install_cp210x.bat`、`diag_usb.bat`、`findport.py`、`drivers\` | 讀取韌體和診斷時用的一次性腳本，可以忽略 |

### `opticore-cv5-autofocus-us\esp32_us\`

- `firmware\platformio.ini`、`firmware\src\main.cpp`：**CV5 相容韌體**
- `host\scope_bridge.py`、`host\web\index.html`：USB 網頁橋接，透過序列埠提供原版網頁，用 `JSON` 指令取狀態
- `test\run_protocol_test.sh`、`test\test_cv5_protocol.py`、`test\mock\`：Linux 上的協定模擬測試
- `test\test_cv5_link.py`：真機連線測試，**不會轉馬達**
- `windows\`：`build_and_flash.bat`、`diag_us_axes.bat`、`run_usb_ui.bat`、`restore_original_firmware.bat`（預設還原 `backup\` 裡的檔案）
- `backup\`：原廠韌體 0–1 MB、原廠網頁、板子資訊和分割表
- `README.md`：使用說明（中文）

---

## 5. CV5 相容韌體設計（`esp32_us/firmware/src/main.cpp`）

### 軸對應

| CV5 軸 | 實體馬達 |
|---|---|
| V5（左右） | X |
| V4（前後）、V6 | Y |
| V1（粗調）、V2（細調）、V3（平台升降） | Z（美國只有一顆對焦馬達） |
| V7 | A |

- CV5 的 FWD 對應實體 +方向，除非設了 `INVERT <馬達> 1`。

### Z 軸共用規則

- Z 正在轉時，另一個 Z 別名送**同方向**的 FWD/REV 會**併入**目前的動作，維持原速度。
  CV5 的 SyncZ 會依序送 `FWD V2`、`FWD V3`，所以 Z 會以 V2 的速度轉。
- 任何一個 Z 別名送 `STOP` 都會讓 Z 停下。
- `STEP` 一律接手。

### 步進引擎

- 硬體計時器中斷，每 20 µs 一次（`timerBegin(0,80)` + `timerAlarmWrite(20)`，Arduino-ESP32 2.x API）。
- 用 `GPIO.out_w1ts` / `out1_w1ts` 直接寫暫存器；步數精確計算。
- 原版的 LEDC 已拿掉。
- `SPD` 是半週期 µs（和 Mega 相同）。
- 下限 `MIN_HALF_US = 500`，也就是最快 1000 步/秒，等於原版網頁的最大速度。

### 限位

- 在中斷裡檢查，去彈跳 3 個 tick。
- 只擋往已觸發那一側的移動。
- 回報 `EVENT LIMIT <GPIO> <軸>`；往已觸發方向下指令會回 `ERR LIMIT ACTIVE <軸>`。
- `LIMITS ON/OFF` 可以切換。

### 急停 / 過熱

- 回報 `EVENT ESTOP WEB|THERM`，全部停止。
- 解除前所有移動指令回 `ERR ESTOP ACTIVE <軸>`。

### DHT11

讀取時會短暫關中斷，所以閒置時每 1 秒讀一次，有馬達在轉時每 10 秒讀一次。

### 指令

| 類別 | 指令 |
|---|---|
| Mega 相容 | `FWD/REV/STOP <軸>`、`SPD <軸> <µs>`、`STEP <軸> <n>`、`STATUS`、`INIT`、`STOPALL`／`STOP ALL`、`VERSION`、`MPU ...`（回覆不支援）、`LIGHT ...`（對應 RGB 燈）、`MODE ...`（固定 REMOTE）、`LIMITS ON/OFF` |
| 板子設定（存 NVS，namespace `cv5`） | `CFG`、`INVERT <X|Y|Z|A> <0|1>`、`SCALE <X|Y|Z|A> <0.1–100>`（CV5 的 SPD 乘這個倍數）、`STATUSX`（V6、V7、`STATUS BOARD ...`：限位、溫濕度、急停） |
| USB 網頁橋接用 | `PING`、`JSON`、`MOVE <m> <v>`、`ESTOP 0|1`、`M4 0|1`、`LED 0|1`、`STOP`（不帶參數 = 全停） |

- 開機訊息：`OK MOTOR-BOARD READY VER:ESP32-CV5-2026-12-04`

### ⚠️ 重要限制：STATUS 必須剛好 6 行

CV5 的 `status()` 只讀「MODE + V1～V5」共 6 行。多回的行會殘留到下一個指令的回應裡，造成錯位（這個 bug 已修正）。
**不要在 `STATUS` 加行，額外資訊放在 `STATUSX`。**

### 原版網頁

HTML 一字未改，網址路徑和回應也和原版相同。網頁滑桿和 CV5 指令共用同一個步進引擎。

---

## 6. 測試

- **協定模擬（不需要硬體，Linux 需要 g++ 和 pyserial）**：`esp32_us/test/run_protocol_test.sh`
  - 把同一份 `main.cpp` 搭配 `test/mock/` 的假 Arduino 環境編成 Linux 程式，接在 pty 上，再用 CV5 原版的 `mega_controller.py` 測 22 項。
  - 12/04 的結果：**22/22 通過**，連跑兩次相同。
  - 測試會寫 `/tmp/steps.txt`（各 STEP 腳位的脈衝數）並讀 `/tmp/limits.txt`（模擬按下限位開關）。
- **Windows 上的限制**：`mega_controller.py` 用 `os.path.exists()` 判斷序列埠，**只能在 Linux 上自動偵測**。
  `test_cv5_link.py` 和 `windows\diag_us_axes.bat` 只在測試裡把 `_is_valid_serial_path` 改成接受 COMx，**沒有改 repo 的原始碼**。
- **USB 網頁橋接**：已在真機（USB 版韌體）上測過：`/status` 讀到 21 °C / 34 %，LED 切換正常。

---

## 7. 建置與燒錄的注意事項

- **必須用 PlatformIO `espressif32@6.7.0`**（Arduino-ESP32 2.0.16 / IDF 4.4.7，和原廠韌體相同）。
  使用者 Arduino IDE 裡的 core 是 **3.3.9**，計時器和 LEDC 的 API 不相容，**不能用 Arduino IDE 編譯**。
- 在 Windows 上建置：`build_and_flash.bat` 會用 `%USERPROFILE%\anaconda3\python.exe -m platformio`。
  工具鏈已經下載在 `C:\Users\user\.platformio`；第一次建置花了約 5.5 分鐘。
- 雲端容器連不到 PlatformIO 套件庫（被白名單擋），**只能在使用者電腦上編譯**。
- **esptool**：460800 baud 讀 flash 會在 0x12a000 附近斷線；寫入用 115200（`platformio.ini` 已經設定）。
  0x100000–0x1FFFFF 一直讀不到（app0 尾端空白區和 app1 前半），不影響運作。
- **還原原廠韌體**：`windows\restore_original_firmware.bat`（Windows），或在 Linux / Jetson 上執行
  `python3 -m esptool --chip esp32 -p /dev/ttyUSB0 -b 115200 write-flash 0x0 esp32_us/backup/original_flash_0x000000-0x0FFFFF.bin`。

---

## 8. 這個環境的操作限制（給下一個 session）

- `device_bash` 是使用者電腦上的 **Linux VM**，碰不到 Windows 的 COM 埠或 USB。所有接觸硬體的動作都要在 Windows 上跑。
- 電腦操控權限：檔案總管、命令提示字元、終端機只能「點擊」，Chrome 只能「看」。
  之前的做法是：在 Linux VM 裡把 `.bat` 寫進已連接的資料夾，使用者同意後，在檔案總管雙擊執行，結果寫進 log 檔再讀回來。
- Claude in Chrome 打不開 `http://127.0.0.1:8000`（本機網址），所以 USB 網頁是用 Python 的 HTTP 測試驗證的。
- Silabs 驅動用腳本下載會被網站擋掉。**不要用偽造 User-Agent 繞過**，那次被系統拒絕了，最後是使用者手動下載。
- 板子會轉動實體平台。**移動測試一定要使用者在機台旁才做**；`diag_us_axes.py` 每次只動約 100 步。

---

## 9. 接下來要做的事（依順序）

1. **關掉** 12/04 開的 USB 網頁橋接視窗（如果還開著），它會佔住 COM15。
2. **燒錄 CV5 韌體**：`esp32_us\windows\build_and_flash.bat`。
   結果在 `esp32_us\windows\build_log.txt`，最後會跑 `test_cv5_link.py`（不轉馬達），預期 8/8 通過。
3. **確認軸向（使用者要在場）**：`esp32_us\windows\diag_us_axes.bat`。
   逐軸看 FWD 方向是否和台灣同一軸相同，不同就寫入 `INVERT`；再逐一按 6 個限位開關確認對應。
   - 台灣參考：V5 FWD = 往右；V4 FWD = 往前；V3 FWD = 平台往下（依 `mega.ino` 的按鈕程式，請使用者再確認）。
4. **校正 Z 的移動量**：台灣 V2 是 3200 步/圈，美國推斷是全步 200 步/圈，加上旋鈕機構未知。
   用 `SCALE Z <倍數>` 讓 CV5 自動對焦（時間制：`align/af/controller.py` 的 `COARSE_SPEED=2200`、`FINE_SPEED=9000` µs）在美國的移動距離接近台灣。**不要改 Python**。
5. **搬到 Jetson**：`sudo usermod -aG dialout $USER`，再執行 `./run_cv5.sh`。CV5 在 Linux 上會自動偵測 CP210x。
   燒錄可以在 Jetson 上用 `cd esp32_us/firmware && pio run -t upload --upload-port /dev/ttyUSB0`。
6. 實機確認後，把有用的結果（INVERT / SCALE 的最終值、實測方向、µm/步）補進 `esp32_us/README.md` 和本文件，再推回 `us-esp32`。
   要不要合併進 `main`，由使用者決定。

---

## 10. 尚未確定 / 待確認

- M4（A 軸、GPIO 32/33）實際接什麼。美國只有一個 Z 旋鈕，M4 可能沒用到。
- MP6500 是否真的是全步：MS1/MS2 浮接靠內部下拉，可以量一圈的步數確認。
- Y 的「Up/Down」、Z 的「Forward/Backward」實際對應哪個物理方向。
- 美國 Z 旋鈕每步的移動距離（µm/步），決定 `SCALE Z` 要設多少。
- CV5 開序列埠時 DTR/RTS 可能讓 ESP32 重開機。CV5 本身會等 1.2 秒，模擬中沒問題，**真機尚未驗證**。

---

## 11. 在其他裝置接手

```bash
git clone -b us-esp32 https://github.com/sanjassan/opticore-cv5-autofocus.git
cd opticore-cv5-autofocus
# 不需要硬體的協定測試（Linux，需要 g++ 和 pyserial）
esp32_us/test/run_protocol_test.sh
# Jetson 接上 ESP32 之後
sudo usermod -aG dialout $USER                                      # 執行後要重新登入
pip3 install platformio pyserial
cd esp32_us/firmware && pio run -t upload --upload-port /dev/ttyUSB0 && cd ../..
python3 esp32_us/test/test_cv5_link.py                              # 不轉馬達
python3 diag_us_axes.py                                             # 會轉馬達，人要在機台旁
./run_cv5.sh
```

## 12. 相關連結

- 美國板子原始碼：https://github.com/KevinCKHo/ESP32-Stepper-Motor-Breakout-Board
- 台灣 CV5：https://github.com/sanjassan/opticore-cv5-autofocus（本機合併版分支 `us-esp32`）
- Silabs CP210x 驅動：https://www.silabs.com/developers/usb-to-uart-bridge-vcp-drivers
