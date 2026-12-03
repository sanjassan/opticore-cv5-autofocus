# Project Handoff Notes (for the next engineer)

This document is a **handoff-focused** supplement to `README.md`. It captures the **current behavior**, **known constraints**, and **where to change what**.

---

## 1) What this project is

Tkinter GUI app for:

- Live microscope preview (USB camera)
- Snapshot / recording to `captures/`
- Motor control over serial (`/dev/ttyACM0`)
- Autofocus using a focus score (variance of Laplacian)

Main entry: `main.py`

---

## 2) Current “known-good” assumptions

### Camera

- USB camera is visible as `/dev/video*`
- UI camera scan lists sources as `/dev/videoX` and also indices (`"0"`, `"1"`) as fallback.
- OpenCV backends can be noisy on Jetson; warnings like `cap_v4l` / `obsensor_*` may appear during scan.

### Motor

- Motor controller firmware responds to commands:
  - `SPD <AXIS> <delay_us>`
  - `FWD <AXIS>` / `REV <AXIS>`
  - `STOP <AXIS>`
  - `STATUS`
- **We intentionally use a continuous-run pattern** (same as the original `test_motor.py` idea):
  - `SPD -> FWD/REV -> sleep(seconds) -> STOP`
  - Implemented as `MultiMotorController.run_for()`

Why: on the target setup, short discrete steps were unreliable / “didn’t move”.

---

## 3) File map and responsibilities

- `main.py`
  - App startup
  - Tries to connect motor **on Linux by default**
  - Environment override: `USE_REAL_MOTOR=0` forces simulation

- `microscope_ui.py`
  - Tkinter UI
  - Calls `CameraManager.start(...)`
  - Every frame:
    - `af.tick_focus(stats["focus"])`
    - `af.update(stats["focus"])`

- `camera_core.py`
  - Camera scan/open, snapshot/record, focus score computation
  - Focus score: variance of Laplacian

- `motor_api.py`
  - Serial protocol wrapper
  - Key helper: `run_for(axis, seconds, delay_us=..., forward=True)`

- `autofocus_controller.py`
  - Coarse scan + fine tune state machine
  - Stops based on “stable near best” logic (to avoid endless motion)
  - Has optional latency logging: `[LATENCY] ...`

---

## 4) Autofocus logic (high level)

### Focus score

- Computed per frame in `camera_core.compute_focus_score(frame)`
- Higher ≈ sharper (usually)

### State machine

- `COARSE_SEARCH`
  - Move forward per step and record score at each position
  - Track best score/position
  - Early-stop coarse scan if it detects a sustained downhill (prevents scanning far past peak)
  - Rewind to best position, then enter `FINE_TUNE`

- `FINE_TUNE`
  - Uses “relative to best score” logic
  - If score stays within a plateau band for `STABLE_COUNT` frames → stop

### Key tunables (top of `autofocus_controller.py`)

- Motor timing
  - `STEP_TIME`, `MIN_RUN_SECONDS`
  - `FORWARD_MOVE_SCALE` (currently 0.8)

- Stabilization / stop behavior
  - `SETTLE_SECONDS` (wait after motor move)
  - `IMPROVE_EPS`, `PLATEAU_EPS`, `STABLE_COUNT`
  - `MAX_FINE_ITER`, `MAX_AF_SECONDS`
  - Coarse early stop: `COARSE_DROP_*`

If AF “never stops”, increase plateau conditions (e.g. bigger `PLATEAU_EPS`, smaller `STABLE_COUNT`).

---

## 5) Latency measurement (Jetson pipeline delay)

Goal: estimate how long after a motor move the **image/focus score** “responds”.

Mechanism:

- Before each motor move, controller captures a reference focus score (`ref`).
- After motor stop, it waits `SETTLE_SECONDS` and then looks for the first time
  \(|focus - ref| >= LATENCY_SCORE_DELTA\).
- Prints:

```text
[LATENCY] motor_stop->score_change ~ XXX.X ms (motor_active YYY.Y ms, ref=..., now=...)
```

Notes:

- Prefer measuring latency using **manual moves** (press buttons), not during long AF “stable” phases.
- `LATENCY_SCORE_DELTA` should be high enough not to trigger on noise.

---

## 6) Known issues / constraints

### “Motor only turns one direction”

If firmware status shows `DIR` changes but physical motion stays one-way:

- Likely hardware (DIR line wiring, driver config, one-way clutch in mechanics)
- Software cannot fix real direction if the driver/hardware is wired wrong

### “Motor spins but can’t drive microscope knob”

Not a software issue:

- Gear mesh, coupling, friction wheel pressure, torque/current limits, etc.

### OpenCV scan warnings

Scan may emit many warnings while probing indices. This is noisy but not fatal.

---

## 7) Quick verification checklist

### Camera

```bash
ls -l /dev/video*
python3 /home/user/Downloads/CV/main.py
```

Connect camera in UI and confirm live preview.

### Motor (without UI)

```bash
python3 /home/user/Downloads/CV/diag_motor_axes.py
```

### UI + Motor

```bash
python3 /home/user/Downloads/CV/main.py
```

Press Manual FWD/REV and check `[SEND]/[RECV]` logs.

---

## 8) Motor Axis Mapping

| UI Axis | Label | Motor Type   | Role                                | Steps/Rev | Travel/Rev |
|---------|-------|--------------|-------------------------------------|-----------|------------|
| V1      | AD    | NEMA 23 (57) | **Coarse Z focus knob**             | ~820      | ~1.0 mm    |
| V2      | JL    | NEMA 17 (42) | **Fine Z focus knob**               | ~3200     | ~0.2 mm    |
| V3      | FH    | NEMA 17 (42) | **Platform drive screw (vertical)** | ~820      | ~1.0 mm    |
| V4      | WS    | TBD          | Horizontal Y (Front/Back)           | TBD       | TBD        |
| V5      | IK    | TBD          | Horizontal X (Left/Right)           | TBD       | TBD        |

Autofocus constants in `autofocus_controller.py`:
- `COARSE_AXIS = "V3"` — platform drive screw used for initial Z sweep
- `FINE_AXIS   = "V2"` — fine focus knob used for precision tuning

Update those constants if axis wiring changes. Keep `run_for()` style motion unless firmware supports reliable stepping.

For full development progress, version history, and roadmap, see `PROGRESS.md`.
