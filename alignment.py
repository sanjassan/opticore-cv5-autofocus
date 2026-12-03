"""
alignment.py  ─  晶圓對位(每次放片重建座標,讓歪斜也能掃到指定 die / NMOS)
═══════════════════════════════════════════════════════════════════════════════
角色分工(務必分清楚):
  • 機器常數(量一次,放在 grid_calib JSON):
        sx, sy = X/Y 馬達的 µm/step   ← 由校正 GUI 的 a、b + pitch 解出
        backlash_x, backlash_y       ← 背隙步數
  • 每次放片要重建(這支負責):
        θ(晶圓旋轉)、原點、基底向量 a、b(都用馬達步表示)

為什麼每次重建:a、b 含著傾斜 θ,而傾斜每放一次都不同。
但 sx、sy 是機器固有、不變,所以每次放片只要量「一條列」(例如 L4→L5→L6)得到 a,
再用 sx、sy + 已知 pitch 把 b「算」出來,不必每次都手動量兩個方向。

核心關係:
    任一 die(格座標 u,v) 的馬達位置 = 原點 + u·a + v·b
    其中 u = 行(col)差、v = 列(row)差(見 die_map.grid_uv)

移動到目標時要做「背隙補償」:某軸一旦反向,前 backlash 步是空走,需多走補回。
"""

from __future__ import annotations
import math
import json
from dataclasses import dataclass, field

try:
    import die_map
except Exception:
    die_map = None


# ── 由「量到的一條列向量 a」+ 機器常數,重建完整基底 ───────────────────────────
def theta_from_a(a, sx, sy):
    """由行向量 a=(ax,ay) 步 與每軸 µm/step,算晶圓旋轉角 θ(度)。"""
    ax, ay = a
    return math.degrees(math.atan2(ay * sy, ax * sx))


def basis_from_row(a_steps, sx, sy, pitch_x_um, pitch_y_um):
    """
    輸入:量到的行向量 a(步)、機器 µm/step、實際 pitch(µm)。
    輸出:dict(a, b, theta_deg) — b 由正交假設 + sx,sy 算出(垂直於 a)。
        a 直接採用實測(該次放片的真值)。
        b 物理上垂直 a、長度 pitch_y:physical_b = pitch_y·(-sinθ, cosθ)
          再換回步:bx = phys_bx/sx, by = phys_by/sy
    """
    ax, ay = a_steps
    theta = math.radians(theta_from_a(a_steps, sx, sy))
    bx = (-pitch_y_um * math.sin(theta)) / sx
    by = (pitch_y_um * math.cos(theta)) / sy
    return {"a": (float(ax), float(ay)), "b": (bx, by),
            "theta_deg": math.degrees(theta)}


def average_row_vectors(*vectors):
    """多段相鄰量測(L4→L5、L5→L6 …)取平均,壓低背隙/手動誤差。"""
    n = len(vectors)
    sx = sum(v[0] for v in vectors) / n
    sy = sum(v[1] for v in vectors) / n
    return (sx, sy)


# ── 格座標 ↔ 馬達步 ──────────────────────────────────────────────────────────
@dataclass
class WaferFrame:
    """一次放片的座標系:原點(某 die 的格座標)+ 基底向量 a、b(步)。"""
    a: tuple          # 行+1 的馬達步向量 (ax, ay)
    b: tuple          # 列+1 的馬達步向量 (bx, by)
    origin_label: str = "I5"   # 哪顆 die 當 (0,0)(純記帳)
    sx: float | None = None    # µm/step（選填,給 µm 換算)
    sy: float | None = None
    backlash: dict = field(default_factory=lambda: {"X": 0, "Y": 0})

    def _uv(self, label_or_uv):
        """接受 die 標籤字串(用 die_map)或 (u,v)。回傳相對原點的 (u,v)。"""
        if isinstance(label_or_uv, tuple):
            return label_or_uv
        if die_map is None:
            raise RuntimeError("die_map 不可用,請改傳 (u,v)")
        row, col = label_or_uv[0], int(label_or_uv[1:])
        ou, ov = die_map.grid_uv(*self._origin_rc())
        u, v = die_map.grid_uv(row, col)
        return (u - ou, v - ov)

    def _origin_rc(self):
        return (self.origin_label[0], int(self.origin_label[1:]))

    def die_steps(self, label_or_uv):
        """目標 die 相對「原點 die」的馬達步座標 (X_steps, Y_steps)。"""
        u, v = self._uv(label_or_uv)
        ax, ay = self.a
        bx, by = self.b
        return (u * ax + v * bx, u * ay + v * by)

    def path_steps(self, from_label, to_label):
        """從 from die 移到 to die 需走的馬達步向量 (dX, dY)。"""
        fx, fy = self.die_steps(from_label)
        tx, ty = self.die_steps(to_label)
        return (tx - fx, ty - fy)


# ── 背隙補償的移動規劃 ────────────────────────────────────────────────────────
def compensate_axis(d_steps, last_dir, backlash):
    """
    單軸:把「想要的位移步數 d_steps」轉成「實際要送的指令」。
    某軸一旦相對 last_dir 反向,前 backlash 步是空走 → 指令多送 backlash 步補回。
    回傳 (cmd_steps, forward, new_dir)。d_steps=0 時不動。
    """
    if d_steps == 0:
        return (0, None, last_dir)
    forward = d_steps > 0
    newdir = 1 if forward else -1
    cmd = abs(int(round(d_steps)))
    if last_dir != 0 and newdir != last_dir:
        cmd += int(backlash)   # 反向 → 補背隙
    return (cmd, forward, newdir)


def plan_move(dx, dy, last_dir, backlash):
    """
    規劃一次 (dx, dy) 步移動(含背隙補償)。
    last_dir = {"X":+1/-1/0, "Y":...};backlash = {"X":n,"Y":n}
    回傳 (cmds, new_last_dir):cmds = [(axis, cmd_steps, forward), ...]
    """
    cmds = []
    nd = dict(last_dir)
    for axis, d in (("X", dx), ("Y", dy)):
        cmd, fwd, ndir = compensate_axis(d, last_dir.get(axis, 0), backlash.get(axis, 0))
        nd[axis] = ndir
        if cmd > 0:
            cmds.append((axis, cmd, fwd))
    return cmds, nd


# ── 存取 grid_calib JSON ─────────────────────────────────────────────────────
def load_machine_constants(path):
    """讀校正 GUI 存的 grid_calib_*.json,取 sx、sy、背隙。"""
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return {
        "sx": d.get("x_um_per_step"),
        "sy": d.get("y_um_per_step"),
        "backlash": {"X": d.get("backlash_x_steps") or 0,
                     "Y": d.get("backlash_y_steps") or 0},
        "pitch_x_mm": d.get("die_pitch_x_mm"),
        "pitch_y_mm": d.get("die_pitch_y_mm"),
    }


def build_frame_from_alignment(row_vectors, sx, sy, pitch_x_mm, pitch_y_mm,
                               origin_label="I5", backlash=None):
    """
    放片對位主入口:
      row_vectors = [(dx,dy), ...] 量到的相鄰行向量(如 L4→L5、L5→L6)
      → 平均成 a → 由 sx,sy + pitch 算 b → 回 WaferFrame。
    """
    a = average_row_vectors(*row_vectors)
    basis = basis_from_row(a, sx, sy, pitch_x_mm * 1000.0, pitch_y_mm * 1000.0)
    return WaferFrame(a=basis["a"], b=basis["b"], origin_label=origin_label,
                      sx=sx, sy=sy, backlash=backlash or {"X": 0, "Y": 0}), basis["theta_deg"]


# ── 自我測試 ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # 合成:機器 sx=66.7、sy=350 µm/step;晶圓轉 12°;pitch 8/7mm
    sx, sy = 66.7, 350.0
    th = math.radians(12.0)
    px_um, py_um = 8000.0, 7000.0
    # 真實的行向量 a(步)= pitch_x 沿 (cosθ,sinθ) 換成步
    ax = px_um * math.cos(th) / sx
    ay = px_um * math.sin(th) / sy
    a_true = (ax, ay)
    # 模擬量到兩段(含一點雜訊),平均
    rowvecs = [(round(ax) + 1, round(ay)), (round(ax) - 1, round(ay) + 1)]
    frame, theta = build_frame_from_alignment(rowvecs, sx, sy, 8.0, 7.0,
                                              origin_label="L4",
                                              backlash={"X": 60, "Y": 60})
    print(f"回推 θ ≈ {theta:.2f}° (真值 12.0)")
    print(f"a = ({frame.a[0]:.1f},{frame.a[1]:.1f})  b = ({frame.b[0]:.1f},{frame.b[1]:.1f})")

    if die_map is not None:
        print("\n從 L4 到各 die 要走的馬達步(含補背隙前的純向量):")
        for tgt in ["L5", "L6", "L4", "K4", "M4"]:
            try:
                dx, dy = frame.path_steps("L4", tgt)
                cmds, _ = plan_move(dx, dy, {"X": 1, "Y": 1}, frame.backlash)
                print(f"  L4→{tgt}: 向量=({dx:.0f},{dy:.0f}) 步  指令(含補償)={cmds}")
            except Exception as e:
                print(f"  L4→{tgt}: {e}")
