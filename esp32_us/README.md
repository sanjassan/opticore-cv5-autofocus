# 美國 ESP32 馬達板 × CV5（us-esp32 分支）

讓台灣的 CV5 程式（`main.py`、`mega_controller.py`、自動對焦）**不改 Python 程式碼**，
直接控制美國實驗室的 ESP32 四軸馬達板（Microscope Stage Mover）。

ESP32 韌體實作了台灣 Arduino Mega 的序列埠協定，CV5 會把它認成「馬達板」。
原本的 Wi-Fi 網頁控制（熱點 `ESP32-Stepper-System2` / `12345678`，`http://192.168.4.1/`）完整保留。

## 硬體對應

| CV5 軸 | 台灣用途 | 美國馬達 | 美國板子 STEP/DIR | 限位（+方向 / −方向） |
|---|---|---|---|---|
| **V5** | 水平 X 左右 | **X**（Motor 1） | GPIO 27 / 14 | 35 / 34 |
| **V4** | 水平 Y 前後 | **Y**（Motor 2） | GPIO 25 / 26 | 39 / 36 |
| **V1 / V2 / V3** | Z 粗調 / Z 細調 / 平台升降 | **Z**（Motor 3，美國只有一顆對焦馬達） | GPIO 19 / 18 | 22 / 23 |
| V6 | V4 輔助 | Y | 同上 | 同上 |
| V7 | 備用 | A（Motor 4） | GPIO 32 / 33 | 無 |

- 驅動器 Pololu MP6500，PCB 上 MS1/MS2 沒接，推斷是**全步**（200 步/圈），這點依晶片規格推斷，未實測。
  台灣 V2 是 3200 步/圈，所以同樣的 `STEP N` 在美國動得比較多（見下方 SCALE）。
- 多個虛擬軸共用 Z 馬達的規則：Z 正在轉的時候，另一個 Z 別名送同方向的 FWD/REV 會**併入**目前的動作，維持原速度。
  所以 CV5 的 SyncZ（`FWD V2` + `FWD V3`）會以 V2 的速度轉 Z。任何一個 Z 別名送 `STOP` 都會讓 Z 停下；`STEP` 一律接手。

## 和台灣 Mega 相同的指令（CV5 直接用）

`FWD/REV/STOP <軸>`、`SPD <軸> <半週期µs>`、`STEP <軸> <步數>`、`STATUS`（回 `MODE` 加 V1～V5，共 6 行，和 Mega 相同）、
`INIT`、`STOPALL`、`VERSION`、`MPU ...`（回覆不支援，和 Mega 相同）、`LIGHT ...`（對應到板上 RGB 燈）、
`MODE ...`（固定回 REMOTE）、`LIMITS ON/OFF`。

事件格式：`EVENT DONE V2`、`EVENT LIMIT 22 V3`、`EVENT ESTOP WEB|THERM`，開機訊息 `OK MOTOR-BOARD READY VER:ESP32-CV5-...`。

## 美國板子才有的差異

- **限位開關（每軸兩個）**：在硬體中斷裡每 20 µs 檢查。只擋「往已觸發那一側」的動作，可以往反方向退開。
  觸發時回報 `EVENT LIMIT <GPIO> <軸>`；往已觸發的方向下指令會回 `ERR LIMIT ACTIVE <軸>`。`LIMITS OFF` 可以暫時關閉。
- **速度上限**：最快 1000 步/秒（半週期 500 µs，和原版網頁滑桿的最快速度相同）。`SPD` 設得比 500 小時會自動限速。
- **網頁急停 / 過熱（>40 °C）**：全部停止並回報 `EVENT ESTOP`，解除前所有移動指令回 `ERR ESTOP ACTIVE`。
- **板子設定（存在 ESP32 flash，重開機不會消失）**：
  - `INVERT <X|Y|Z|A> <0|1>`：CV5 的 FWD 對應實體反方向。用 `diag_us_axes.py` 設最方便。
  - `SCALE <X|Y|Z|A> <倍數>`：CV5 送來的 SPD 乘上這個倍數，讓對焦的移動量接近台灣。
    例如美國 Z 每步走的距離是台灣 V2 的 16 倍時，可以設 `SCALE Z 16`。
  - `CFG`：顯示目前設定；`STATUSX`：顯示 V6、V7、限位開關、溫濕度。
- **USB 網頁**（不用 Wi-Fi）：`PING`、`JSON`、`MOVE`、`ESTOP`、`M4`、`LED`，給 `host/scope_bridge.py` 用。

## 使用步驟

1. **燒錄韌體**：Windows 雙擊 `windows\build_and_flash.bat`；Jetson 執行
   `cd esp32_us/firmware && pio run -t upload --upload-port /dev/ttyUSB0`。
2. **確認軸向（第一次必做）**：`python3 diag_us_axes.py /dev/ttyUSB0`，逐軸確認方向並檢查 6 個限位開關。
3. **執行 CV5**：照原本的 `./run_cv5.sh`。CV5 會自動偵測序列埠（CP210x 已在它的 VID 清單裡）。
4. **（選用）USB 網頁**：先關掉 CV5，再執行 `python3 esp32_us/host/scope_bridge.py --port /dev/ttyUSB0`，
   打開 http://127.0.0.1:8000 。同一時間只能有一個程式開序列埠；Wi-Fi 網頁則隨時都能用。

## 自動對焦要在美國現場調的參數

CV5 的自動對焦是「時間制」：`SPD` 加上 `FWD`，等 `run_s` 秒後 `STOP`，參數在 `align/af/controller.py`。
美國只有一顆全步 Z 馬達，每步的移動量和台灣不同。建議先**不改 Python**，用 `SCALE Z` 調整：
讓 `COARSE_SPEED=2200` 在美國每次移動的距離和台灣差不多，`FINE_SPEED=9000` 也會跟著等比例變慢。
如果 SCALE 乘完後的半週期小於 500 µs，會被限速在 1000 步/秒。

## 測試（不需要硬體）

`esp32_us/test/run_protocol_test.sh`：把**同一份韌體原始碼**用模擬的 Arduino 環境編成 Linux 程式，
接在虛擬序列埠上，再用 CV5 原版的 `mega_controller.py` 測 22 項：
精確步數、DONE/LIMIT/ESTOP 事件、SyncZ、限位、INVERT/SCALE、STATUS 行數、USB 網頁指令等。

## 還原原本的美國韌體

`windows\restore_original_firmware.bat` 會把 2026-12-04 從板子讀出的原廠韌體（`esp32_us/backup/`，說明見該資料夾的 README）寫回去。
