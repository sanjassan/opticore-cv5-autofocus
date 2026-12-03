# OptiCore Lab — CV5 自動對焦／馬達控制介面（1011 版）

顯微鏡預覽 + 步進馬達控制 + 自動對焦的桌面程式（Python / Tk）。
來源：spark `~/下載/1011_CV5_AF_ui`（commit 9c0c41f，私有 repo `wafer_CV` 分支 `af/1011-ui` 的快照）。

## 在別台電腦跑起來

需求：Linux（Ubuntu / Jetson / DGX Spark 都可）、Python 3.10+、USB 顯微鏡（`/dev/video*`）、Arduino Mega 馬達板。

```bash
git clone https://github.com/sanjassan/opticore-cv5-autofocus.git
cd opticore-cv5-autofocus
sudo apt install -y python3-tk python3-venv v4l-utils
python3 -m venv .venv
.venv/bin/pip install numpy opencv-python pillow pyserial
sudo usermod -aG dialout $USER   # 序列埠權限，做完要登出再登入
./run_cv5.sh
```

`run_cv5.sh` 會優先用資料夾裡的 `.venv`。

## 硬體

- Spark → Arduino Mega（韌體 `mega/mega.ino`，115200）→ DM542 → 步進馬達
- 序列埠自動偵測，狀態列會顯示「馬達板／感測器板」是否連上
- 軸對應（見 `HANDOFF.md` §8）：V1 Z 粗調、V2 Z 細調（對焦細掃）、V3 平台升降（對焦粗掃）、V4/V5 水平 Y/X

## 沒有包含的東西

- **模型權重**（`models/` 底下的 `.pth` / `.onnx`）：沒有權重時偵測功能顯示未就緒，對焦與馬達控制不受影響
- 對焦 log、截圖、Arduino IDE 安裝檔

## 自動對焦演算法

介面下拉選單預設 `hybridhz4f`，程式在 `align/af/smart7.py`；調整歷程見 `CHANGELOG.md`。
