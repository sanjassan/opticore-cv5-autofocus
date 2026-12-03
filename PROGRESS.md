# Microscope Visual Servo System — Development Progress

> Last updated: 2026-05-31

---

## Motor Hardware Reference

| UI Axis | Label | Motor Type   | Motor Role                                            | Keys | Steps/Rev | Pitch (travel/rev) |
|---------|-------|--------------|-------------------------------------------------------|------|-----------|--------------------|
| V1      | AD    | Nema 23 (57) | **Coarse Z — focus knob** (fine condenser knob)       | A/D  | ~820      | TBD (uncalibrated) |
| V2      | JL    | Nema 17 (42) | **Fine Z — micro-adjust knob**                        | J/L  | ~3200     | ~0.2 mm (200 µm)   |
| V3      | FH    | Nema 17 (42) | **Platform drive screw** (Z stage vertical lead screw)| F/H  | ~820      | ~1.0 mm            |
| V4      | WS    | TBD          | **Horizontal — Front/Back** (Y-axis stage)            | W/S  | TBD       | TBD                |
| V5      | IK    | TBD          | **Horizontal — Left/Right** (X-axis stage)            | I/K  | TBD       | TBD                |

> **Note (2026-05-30 correction):** V1 (AD) is the coarse Z knob on the microscope (Nema 23).
> FH (V3) is the platform drive screw, NOT the fine-tune knob.
> JL (V2) is the fine focus knob (Nema 17, 3200 steps/turn).

---

## Version History

### v0.7 — Sync Z 行程紀錄 / 鍵盤熱鍵擴充 / 距離單位動態切換（2026-05-31）

- **V1 校正數據重設**：V1 步進馬達 (AD) 校正數值尚未測定，於設定檔及網頁版重置為 `None`（暫顯示 steps 步數，不套用 V3 的 1.0mm/820steps 換算）。
- **同步 Z 運轉行程紀錄**：當開始紀錄行程時，使用鍵盤或界面按鈕進行 Sync Z (V2 + V3) 同步轉動，將會同時精準計算並累積 V2 與 V3 的移動步數。
- **Sync Z 速度精確對齊與不同步數紀錄**：
  - 為了實現「同時移動相同物理距離」，依據 V2（0.0625 µm/步）與 V3（1.2195 µm/步）的步距關係，V2 的物理移動頻率需為 V3 的 19.512 倍。
  - 同步運轉時，V2（細調）將以 UI 設定速度（如 800 µs）運作，V3（粗調螺桿）則自動依比例降速（脈衝延時乘以 19.512 倍，如 15610 µs）。
  - 行程結束時，兩顆馬達會累積出不同的步數（V2 的步數為 V3 的 19.512 倍），但換算出來的物理距離（mm/µm）會完美一致，解決兩者步數相同但位移不等的問題。
- **新增 Sync Z 鍵盤熱鍵**：
  - 鍵盤按下 `Z` 鍵：Sync Z FWD (同步正轉，按住執行，放開停止)
  - 鍵盤按下 `X` 鍵：Sync Z REV (同步反轉，按住執行，放開停止)
  - 此熱鍵配置已同步部署於本機 Tkinter 界面及網頁版 UI。
- **動態距離單位切換**：
  - 行程換算距離不再強制使用微米 (µm) 顯示。
  - 當移動距離 >= 0.1 mm 時，顯示單位自動切換為毫米 (mm，保留三位小數，如 `+0.200 mm`)。
  - 當移動距離 < 0.1 mm 時，顯示單位自動切換為微米 (µm，保留一位小數，如 `+50.0 µm`)。
- **相機日誌清理與退出崩潰修復**：
  - 於 `camera_core.py` 引入 `OPENCV_LOG_LEVEL = OFF` 環境變數設定，全面屏蔽 OpenCV 在啟動掃描時輸出的無效調試與警告日誌，使終端機輸出極致乾淨。
  - 修復程式關閉時的記憶體段錯誤（Segmentation fault）。在調用 `release()` 關閉相機前，先等待背景擷取執行緒自然結束（設定 150ms 阻斷同步），完美解決 OpenCV 底層多執行緒資源競態引起的崩潰問題。
- **側邊欄佈局緊湊化與高度遮擋優化**：
  - 調整側邊欄按鈕排版，將「Rescan」與「Connect」按鈕、「Snap」與「Record」按鈕由原先的垂直堆疊改為水平並排（side-by-side）。
  - 大幅節省約 70px 的垂直空間，搭配 `960x720` 的啟動視窗尺寸，保證在馬達控制面板展開時，側邊欄最底部的「Live Stats」數據絕對不會被遮擋或截斷。
- **V2 反向間隙補償（Backlash Compensation）**：
  - 介面中新增「V2 Backlash」補償輸入框（預設 0 步，可自由設定如 2500 步）。
  - 當 V2（微調軸，包含 Sync Z 運作）改變轉動方向時，程式會以最快脈衝速度（300 µs 延時）快速多轉設定的步數來抵消齒輪空轉間隙，使齒輪瞬間嚙合，完美消除反向起步時 2 秒的物理遲滯。
- **視窗標題列新增結束按鈕**：
  - 於標題列右上角新增紅色 [Quit App] 結束程式按鈕，按下即可安全釋放相機與馬達資源並正常退出程式。
- **馬達名稱顯示與同步 Z 按鈕重排**：
  - 因縮小字體後空間釋放，為 V1-V5 馬達與各軸角色新增為「Motor Name」獨立欄位。
  - 將原本位於錄製控制區的「Sync Z」FWD/REV 啟動按鈕及 Stop Sync 停止按鈕，向下搬移並插入在 V2 與 V3 控制列正下方（作為第 4 列），並配有鍵盤熱鍵 `Z / X` 提示，大幅提升操控直覺度。

### v0.1 — Initial Prototype
- Basic Tkinter window with camera canvas.
- Single motor axis (H2 / V1) with FWD/REV buttons.
- Autofocus (variance of Laplacian) with coarse-search + fine-tune state machine.
- Snapshot and video recording to `captures/`.

### v0.2 — Multi-Axis Motor Controls
- Expanded motor API to support 5 axes: V1, V2, V3, V4, V5.
- Added Step REV / Step FWD / Continuous Jog controls for each axis.
- Added keyboard hotkeys:
  - V1: A / D
  - V2: J / L
  - V3: F / H
  - V4: W / S
  - V5: I / K
- Fixed Linux/X11 keyboard auto-repeat issue by using a 50 ms release debounce timer.

### v0.3 — Layout Improvements
- Moved camera canvas to top-left (was full-width).
- Added sidebar for camera controls and stats.
- Moved motor panel to bottom area.
- Moved "Hide Motor Panel" and "Open Output Folder" to the title bar so they are never clipped.
- Added "Confirm Settings" button to release keyboard focus from input fields.

### v0.4 — Travel Range Recording Feature
- Added Start/Stop travel recording buttons.
- Step accumulators per axis (Count: +N display on each motor row).
- On stop: shows dialog with accumulated steps and optional JSON export to `captures/`.

### v0.6 — 網頁版本 / UI 精簡 / 畫面比例修正（2026-05-30）

- **移除連續轉動按鈕**：界面上刪除 Cont REV / STOP / Cont FWD 按鈕；鍵盤長按功能保留（放開即停）。
- **步進按鈕文字縮短**：原 "◀ Step REV" 改為只顯示 "◀"，"Step FWD ▶" 改為 "▶"。
- **隱藏馬達名稱**：每列不再顯示馬達型號與功能說明，只保留鍵盤提示（如 A/D）。
- **右側顯示實際移動距離**：記錄中依校正數據換算並即時顯示距離：
  - V1：820 步/圈 ÷ 1.0 mm → 每步 ≈ 1.22 µm（顯示 mm 或 µm）
  - V2：3200 步/圈 ÷ 0.2 mm → 每步 ≈ 0.0625 µm（顯示 µm）
  - V3：820 步/圈 ÷ 1.0 mm → 每步 ≈ 1.22 µm（顯示 mm 或 µm）
  - V4 / V5：待確認，暫顯示步數。
- **攝影機畫面比例修正**：Canvas 改用 Frame+place 方式，配合 Configure 事件動態計算寬高，確保顯示比例與實際攝影機一致，不因填滿空間而拉寬。
- **網頁版本建立**（`web/web_server.py` + `web/templates/index.html`）：
  - 使用 Flask 3.x，MJPEG 串流攝影機畫面至瀏覽器（`/video_feed`）。
  - 支援馬達步進（`/api/motor`）、同步 Z 測試（`/api/sync_z`）、行程記錄（`/api/record_steps`）。
  - 鍵盤熱鍵與 Tkinter 版本相同，使用 `keydown` / `keyup` 事件（`event.repeat` 防重複）。
  - 純暗色系 UI，無需外部 CDN，可在無網路的 Jetson 本機或同網段裝置使用。
  - 延遲評估：本機使用 <10 ms；同網段 LAN 約 20–80 ms；手動操控可接受，自動對焦建議仍在 Tkinter 執行。

### v0.5 — Autofocus Axis Calibration & UI Cleanup (2026-05-30)
- **Corrected** autofocus axis mapping:
  - `COARSE_AXIS = "V3"` (FH — platform drive screw, 820 steps/rev, 1.0 mm/rev)
  - `FINE_AXIS = "V2"` (JL — fine focus knob, 3200 steps/rev, 0.2 mm/rev)
- Adjusted `COARSE_SPEED = 1800` and `COARSE_STEPS = 5` for smaller incremental movements (~0.17 mm/step at 1800 µs delay).
- Removed all Chinese characters from UI visible text (English-only interface).
- Added motor role annotations on each axis row.
- Added **Sync Z Test** button — runs V2 (JL) and V3 (FH) simultaneously to verify mechanical coupling.
- Assigned motor-type notes in the UI: "NEMA 23" for V1, "NEMA 17" for V2/V3, "TBD" for V4/V5.

---

## Current Status: ✅ Functional

| Feature                               | Status       | Notes                                  |
|---------------------------------------|--------------|----------------------------------------|
| Camera live preview                   | ✅ Done       | Adaptive canvas; 640×480 default       |
| Snapshot / video recording            | ✅ Done       | Saved to `captures/`                   |
| Manual motor control (5 axes)         | ✅ Done       | Step + Continuous jog                  |
| Keyboard hotkeys for all 5 axes       | ✅ Done       | Hold-to-run, release-to-stop           |
| Autofocus (coarse + fine state machine)| ✅ Done      | V3=coarse, V2=fine                     |
| Travel range recording & JSON export  | ✅ Done       | Per-axis step accumulation             |
| Hide/Show motor panel                 | ✅ Done       | Toggle in title bar                    |
| Sync Z Test button                    | ✅ Done       | Simultaneous V2 + V3 jog              |
| English-only UI                       | ✅ Done       | No Chinese in visible text             |

---

## Roadmap / Pending Development

### Hardware (Physical Installation Required)
- [ ] **Limit switches for each axis**: Install microswitches at both ends of each axis travel range.
  - V1 (AD coarse Z): upper + lower limit
  - V2 (JL fine Z): upper + lower limit
  - V3 (FH drive screw): upper + lower limit
  - V4 (WS front/back): front + rear limit
  - V5 (IK left/right): left + right limit
- [ ] **Level sensor / Inclinometer**: Install a digital inclinometer or IMU (e.g. MPU-6050) to measure and report stage tilt.
- [ ] **X/Y Stage horizontal motors (V4, V5)**: Confirm motor model (likely Nema 17 or 23) and steps/rev for precise XY displacement.

### Software — Near Term
- [ ] **Homing routine**: After installing limit switches, implement an auto-home sequence:
  1. Move each axis toward the limit switch until triggered.
  2. Record position as axis zero.
  3. Pre-set soft limits from the recorded JSON travel ranges.
- [ ] **Soft limits**: Use the step accumulator JSON exports to define max travel per axis and reject commands beyond bounds.
- [ ] **Level compensation**: Read inclination sensor and apply correction offsets to V4/V5 to automatically level the stage.
- [ ] **XY Position calibration**: Determine µm/step ratio for V4 and V5 using a calibration slide or micrometer.

### Software — Mid Term
- [ ] **Autofocus with platform drive (V3)**: Currently autofocus only uses V2 (fine) after coarse V3 scan. Consider integrating V3 as a faster initial sweep tool.
- [ ] **Focus map / Z-stack**: Move stage in Z (V2/V3) by fixed increments and capture images to create depth stacks.
- [ ] **XY scan pattern**: Move V4 + V5 in a raster pattern for automated multi-area imaging.

### Software — Long Term / Web Version
- [ ] **Web-based UI (Flask / FastAPI + WebSocket)**:
  - Replace Tkinter with a browser-based interface.
  - Camera feed delivered via MJPEG stream or WebRTC.
  - Motor commands over WebSocket.
  - **Latency trade-off**: A web UI introduces ~20–100 ms extra latency vs Tkinter (network + browser rendering), but it offers better accessibility, mobile support, and richer styling.
  - Recommended: Run the web server locally on the Jetson Orin; access from any device on the LAN.
- [ ] **REST API for motor control**: Expose `GET /motor/step` and `POST /motor/jog` endpoints for scriptable control.
- [ ] **Automated alignment pipeline**: Combine autofocus + XY scan + level correction into a single "Auto Align" workflow triggered by one button.

---

## Known Issues

| Issue                           | Workaround / Notes                               |
|---------------------------------|--------------------------------------------------|
| V4 / V5 motor specs not confirmed | Placeholder NEMA TBD — update once hardware confirmed |
| Autofocus can oscillate on noisy frames | Increase `STABLE_COUNT` or `PLATEAU_EPS` in `autofocus_controller.py` |
| Keyboard repeat stutter on X11  | Fixed via 50 ms debounce — verify on target OS  |
| Web version latency             | Acceptable for manual control (~50–100 ms); may need local WebSocket optimization for real-time AF feedback |
