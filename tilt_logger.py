"""
tilt_logger.py — 紀錄 MPU 傾斜，供 V1 大馬達運轉時分析平台抬起並修正 V3。

感測器裝在平台側邊時，左右傾斜對應 Roll（非 Pitch）。
機構：右側 V1 大旋鈕、左側 V3 升降平台。
"""

import csv
import datetime
import os
import time

# 側裝 MPU：左右傾 = Roll；若改裝在正面可用 "pitch"
TILT_AXIS = "roll"


class TiltRecorder:
    FIELDS = [
        "timestamp", "elapsed_s",
        "AX", "AY", "AZ", "PITCH", "ROLL", "TEMP",
        "d_pitch", "d_roll", "d_ax", "d_ay", "d_az",
        "V1", "V2", "V3", "V4", "V5",
    ]

    def __init__(self, output_dir: str = "captures"):
        self.output_dir = output_dir
        self.baseline: dict = {}
        self._baseline_buf: list = []
        self.baseline_ready = False
        self.recording = False
        self._path = ""
        self._file = None
        self._writer = None
        self._t0 = 0.0
        self._motor = {ax: False for ax in ("V1", "V2", "V3", "V4", "V5")}
        self._v1_log: list = []
        self.stats = {
            "max_abs_dpitch": 0.0,
            "max_abs_droll": 0.0,
            "sum_dpitch": 0.0,
            "sum_droll": 0.0,
            "n": 0,
        }

    def start(self) -> str:
        os.makedirs(self.output_dir, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self._path = os.path.join(self.output_dir, f"tilt_log_{ts}.csv")
        self._file = open(self._path, "w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=self.FIELDS)
        self._writer.writeheader()
        self._file.flush()
        self._t0 = time.time()
        self.recording = True
        self.baseline_ready = False
        self._baseline_buf.clear()
        self._v1_log.clear()
        return self._path

    def set_motor(self, axis: str, active: bool):
        if axis not in self._motor:
            return
        was_v1 = self._motor["V1"]
        self._motor[axis] = active
        if axis == "V1":
            if active and not was_v1:
                self._v1_log = []
            elif was_v1 and not active:
                pass  # caller may call analyze_v1_session()

    def feed(self, mpu: dict) -> dict | None:
        if not self.recording or not mpu:
            return None

        if not self.baseline_ready:
            self._baseline_buf.append(dict(mpu))
            if len(self._baseline_buf) < 10:
                return None
            keys = ("PITCH", "ROLL", "AX", "AY", "AZ")
            self.baseline = {
                k: sum(s.get(k, 0.0) for s in self._baseline_buf) / len(self._baseline_buf)
                for k in keys
            }
            self.baseline_ready = True
            return {"d_pitch": 0.0, "d_roll": 0.0, "d_ax": 0.0, "d_ay": 0.0, "d_az": 0.0}

        dp = mpu.get("PITCH", 0.0) - self.baseline.get("PITCH", 0.0)
        dr = mpu.get("ROLL", 0.0) - self.baseline.get("ROLL", 0.0)
        dax = mpu.get("AX", 0.0) - self.baseline.get("AX", 0.0)
        day = mpu.get("AY", 0.0) - self.baseline.get("AY", 0.0)
        daz = mpu.get("AZ", 0.0) - self.baseline.get("AZ", 0.0)
        elapsed = time.time() - self._t0

        self.stats["max_abs_dpitch"] = max(self.stats["max_abs_dpitch"], abs(dp))
        self.stats["max_abs_droll"] = max(self.stats["max_abs_droll"], abs(dr))
        self.stats["sum_dpitch"] += dp
        self.stats["sum_droll"] += dr
        self.stats["n"] += 1

        if self._motor["V1"]:
            self._v1_log.append({
                "elapsed": elapsed, "dp": dp, "dr": dr,
                "dax": dax, "day": day, "daz": daz,
            })

        row = {
            "timestamp": datetime.datetime.now().isoformat(timespec="milliseconds"),
            "elapsed_s": f"{elapsed:.3f}",
            "AX": mpu.get("AX", ""),
            "AY": mpu.get("AY", ""),
            "AZ": mpu.get("AZ", ""),
            "PITCH": mpu.get("PITCH", ""),
            "ROLL": mpu.get("ROLL", ""),
            "TEMP": mpu.get("TEMP", ""),
            "d_pitch": f"{dp:.3f}",
            "d_roll": f"{dr:.3f}",
            "d_ax": f"{dax:.3f}",
            "d_ay": f"{day:.3f}",
            "d_az": f"{daz:.3f}",
            "V1": int(self._motor["V1"]),
            "V2": int(self._motor["V2"]),
            "V3": int(self._motor["V3"]),
            "V4": int(self._motor["V4"]),
            "V5": int(self._motor["V5"]),
        }
        self._writer.writerow(row)
        self._file.flush()
        return {"d_pitch": dp, "d_roll": dr, "d_ax": dax, "d_ay": day, "d_az": daz}

    @staticmethod
    def _v3_direction_for_tilt(delta: float) -> str:
        """依 Roll 偏差建議 V3：左側(V3)偏低→上抬，右側(V1)偏低→下壓。"""
        if delta < 0:
            return "上抬（V3 FWD / F / 搖桿上）"
        if delta > 0:
            return "下壓（V3 REV / H / 搖桿下）"
        return "維持"

    @staticmethod
    def _filter_outliers(samples: list, key: str, jump_limit: float = 12.0) -> list:
        """排除單次突跳過大的雜訊點（MPU 讀取錯誤）。"""
        if not samples:
            return []
        clean = [samples[0]]
        for s in samples[1:]:
            if abs(s[key] - clean[-1][key]) <= jump_limit:
                clean.append(s)
        return clean

    def analyze_v1_session(self) -> str:
        """分析最近一次 V1 運轉期間的左右傾斜（Roll），給出 V3 補強建議。"""
        key = "dr" if TILT_AXIS == "roll" else "dp"
        axis = "Roll（左右）" if TILT_AXIS == "roll" else "Pitch（前後）"
        log = self._filter_outliers(self._v1_log, key)
        if len(log) < 3:
            return "V1 傾斜：樣本不足（請按住 V1 至少 1 秒）"

        peak = max(abs(s[key]) for s in log)
        avg = sum(s[key] for s in log) / len(log)
        direction = self._v3_direction_for_tilt(avg)

        spike = 0.0
        spike_t = 0.0
        for i in range(1, len(log)):
            j = abs(log[i][key] - log[i - 1][key])
            if j > spike:
                spike = j
                spike_t = log[i]["elapsed"]

        if peak < 0.5:
            return f"V1 傾斜：{axis} 變化小（{peak:.2f}°），平台大致水平"

        tilt_word = "左側(V3)偏低" if avg < 0 else "右側(V1)偏高" if avg > 0 else "水平"
        extra_steps = max(int(round(peak / 0.1 * 50)), 20)

        return (
            f"⚠️ V1 時 {axis} 最大 {peak:.2f}°（@{spike_t:.1f}s 突跳 {spike:.2f}°），"
            f"{tilt_word}（平均 {avg:+.2f}°）"
            f" → V3 宜{direction}，約 +{extra_steps} 步"
        )

    @staticmethod
    def analyze_csv(path: str) -> str:
        """從 CSV 檔分析 V1 期間角度突變。"""
        if not path or not os.path.isfile(path):
            return "找不到傾斜紀錄檔"
        raw = []
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("V1") == "1":
                    raw.append(row)
        if len(raw) < 3:
            return "CSV 中 V1 運轉樣本不足"

        def fval(r, k):
            try:
                return float(r[k])
            except (ValueError, KeyError):
                return 0.0

        key = "dr" if TILT_AXIS == "roll" else "dp"
        axis = "Roll（左右）" if TILT_AXIS == "roll" else "Pitch（前後）"
        samples = [{"dp": fval(r, "d_pitch"), "dr": fval(r, "d_roll")} for r in raw]
        clean = TiltRecorder._filter_outliers(samples, key)
        if len(clean) < 2:
            clean = samples

        peak = max(abs(s[key]) for s in clean)
        avg = sum(s[key] for s in clean) / len(clean)
        spike = max(
            abs(clean[i][key] - clean[i - 1][key]) for i in range(1, len(clean))
        )
        extra = max(int(round(peak / 0.1 * 50)), 20)
        v3_hint = TiltRecorder._v3_direction_for_tilt(avg)
        tilt_word = "左側(V3)偏低" if avg < 0 else "右側(V1)偏高" if avg > 0 else "水平"

        return (
            f"CSV：V1 時 {axis} 最大 {peak:.2f}°（突跳 {spike:.2f}°），"
            f"{tilt_word}（平均 {avg:+.2f}°）→ V3 宜{v3_hint} ~{extra} 步"
        )

    def bias_summary(self) -> str:
        if not self.baseline_ready or self.stats["n"] == 0:
            return "傾斜紀錄：建立基準中…"
        avg_dp = self.stats["sum_dpitch"] / self.stats["n"]
        avg_dr = self.stats["sum_droll"] / self.stats["n"]
        if abs(avg_dr) >= 0.3:
            lr = f"左右：{'右側(V1)偏高' if avg_dr > 0 else '左側(V3)偏低'} ({avg_dr:+.2f}°)"
        else:
            lr = "左右：大致水平"
        return (
            f"傾斜 ΔRoll:{self.stats['max_abs_droll']:.2f}° "
            f"ΔPitch:{self.stats['max_abs_dpitch']:.2f}° | {lr}"
        )

    def close(self):
        self.recording = False
        if self._file:
            self._file.close()
            self._file = None

    @property
    def path(self) -> str:
        return self._path
