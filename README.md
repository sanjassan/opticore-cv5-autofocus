# CV Microscope App (Jetson Orin) — 使用說明

> **美國 ESP32 馬達板（us-esp32 分支）**：本程式可直接控制美國實驗室的 ESP32 四軸馬達板，
> 韌體、軸向對應與設定步驟見 [`esp32_us/README.md`](esp32_us/README.md)，軸向確認工具為 `diag_us_axes.py`。

本專案是一個在 **Jetson Orin（Linux）** 上執行的顯微鏡預覽 + 馬達控制 + 自動對焦（Autofocus）GUI 程式。

---

## 需求

- **OS**：Linux（Jetson Orin）
- **Python**：建議 `python3`
- **硬體（選用）**
  - USB 顯微鏡（UVC，相機出現在 `/dev/video*`）
  - 序列馬達控制板（例如 `/dev/ttyACM0`）

---

## 安裝

### 1) 系統套件（GUI / 相機工具）

```bash
sudo apt update
sudo apt install -y python3-tk v4l-utils
```

> 如果你沒有 sudo 權限，請請管理員協助安裝上述套件。

### 2) Python 套件

```bash
pip3 install --user opencv-python pillow pyserial
```

---

## 執行

### 主程式（GUI）

```bash
python3 /home/user/Downloads/CV/main.py
```

### 強制不連馬達（模擬模式）

```bash
USE_REAL_MOTOR=0 python3 /home/user/Downloads/CV/main.py
```

---

## 相機確認（建議先做）

### 檢查是否有偵測到相機

```bash
ls -l /dev/video*
v4l2-ctl --list-devices
```

若沒有 `/dev/video0` 之類，通常是顯微鏡未被系統辨識或供電不足。

---

## 馬達連線與測試

### 1) 連線參數

在 `main.py` 內：

- `SERIAL_PORT = "/dev/ttyACM0"`
- `BAUDRATE = 115200`

### 2) 權限（常見）

若你開啟序列埠遇到權限問題：

```bash
sudo usermod -aG dialout $USER
```

完成後需登出/重開機，讓群組生效。

### 3) 快速測試軸向（不開 GUI）

```bash
python3 /home/user/Downloads/CV/diag_motor_axes.py
```

> 會依序測 `H2 / V2 / V1 / H1`，並印出控制板回覆。

---

## GUI 操作（簡要）

### Camera

- **Rescan**：重新掃描相機
- **Connect camera / Disconnect**：連線/斷線

### Capture / Record

- **Snapshot**：截圖（存到 `captures/`）
- **Start recording / Stop recording**：錄影（存到 `captures/`）

### Autofocus (Z)

- **Start autofocus / Stop autofocus**
  - 自動對焦會先做 coarse scan 再 fine tune
  - 已加入「穩定停止」邏輯：接近最佳時會自動停止

### Manual

手動按鈕會送馬達指令（目前採「連續轉動一段時間」的模式，與 `test_motor.py` 相同）。

---

## 延遲量測（Jetson Orin 影像管線延遲）

程式會在終端機印出類似：

```text
[LATENCY] motor_stop->score_change ~ XXX.X ms (motor_active YYY.Y ms, ref=..., now=...)
```

- **你要看的延遲時間**：`motor_stop->score_change` 後面的 `XXX.X ms`
- **馬達轉動時間**：`motor_active`（毫秒）

建議做法：

1. 開 GUI
2. 連上相機
3. 用 **Manual** 按鈕讓馬達動一次
4. 看終端機的 `[LATENCY]` 輸出

可調整參數（在 `autofocus_controller.py` 上方）：

- `LATENCY_SCORE_DELTA`：越大越不容易被雜訊觸發
- `SETTLE_SECONDS`：馬達動完等待畫面穩定秒數

---

## 輸出檔案位置

所有截圖/錄影輸出於：

- `captures/`

---

## 常見問題排除

### 1) 啟動就報錯（UI 建構錯誤）

請貼出終端機的 traceback（完整錯誤），通常是 UI 文字/變數或依賴未安裝。

### 2) 相機掃得到但連不上

常見原因：被其他程式佔用、權限、或 OpenCV backend 行為差異。

請提供：

```bash
ls -l /dev/video*
v4l2-ctl --list-devices
```

### 3) 馬達有回覆 OK，但機構不動或只能單向

這通常是**硬體/驅動/機構**問題（DIR 線、Enable、電流設定、齒輪打滑、負載過大）。

你可以先用最小測試確認韌體是否接受正反轉：

```bash
python3 - <<'PY'
from motor_api import MultiMotorController
import time
mc = MultiMotorController('/dev/ttyACM0'); mc.connect()
try:
    mc.set_speed('V2', 1200)
    mc.forward('V2'); time.sleep(2); mc.stop('V2')
    print(mc.status())
    time.sleep(1)
    mc.reverse('V2'); time.sleep(2); mc.stop('V2')
    print(mc.status())
finally:
    mc.disconnect()
PY
```

---

## 檔案快速索引

- `main.py`：入口
- `microscope_ui.py`：Tkinter UI
- `camera_core.py`：相機掃描/擷取/截圖/錄影/對焦分數
- `motor_api.py`：序列馬達控制 API（含 `run_for()`）
- `autofocus_controller.py`：自動對焦邏輯（含延遲量測）
- `diag_motor_axes.py`：馬達軸診斷工具

