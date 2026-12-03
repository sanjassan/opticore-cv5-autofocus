"""ROI 影像位移量測 — 多演算法備援（phase / Hanning / 光流 / 特徵點）。"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from align.config import SETTINGS
from align.roi import crop_center_roi

_SHIFT_METHODS_DEFAULT = ("phase_hann", "phase", "flow", "orb")


@dataclass
class ShiftEstimate:
    dx: float
    dy: float
    response: float
    method: str

    def axis_delta(self, axis: str) -> float:
        swap = bool(SETTINGS.get("axis_swap"))
        if axis == "X":
            return float(self.dy if swap else self.dx)
        return float(self.dx if swap else self.dy)


def patch_texture_metrics(gray: np.ndarray) -> tuple[float, float, float]:
    """與 compute_focus_score 相同：lap_var + 0.15×tenengrad（低對比 wafer 較準）。"""
    try:
        import cv2
    except ImportError:
        return 0.0, 0.0, 0.0
    g = np.asarray(gray)
    if g.size == 0:
        return 0.0, 0.0, 0.0
    if g.dtype != np.uint8:
        g = np.clip(g, 0, 255).astype(np.uint8)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    lap = float(cv2.Laplacian(g, cv2.CV_64F).var())
    gf = g.astype(np.float64)
    gx = cv2.Sobel(gf, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gf, cv2.CV_64F, 0, 1, ksize=3)
    ten = float((gx * gx + gy * gy).mean())
    return lap, ten, lap + 0.15 * ten


def texture_precheck_passes(
    meta: dict,
    *,
    focus_score: float | None = None,
) -> tuple[bool, str]:
    """判斷 patch 是否適合位移量測。"""
    lap = float(meta.get("lap_var") or 0.0)
    tex = float(meta.get("texture_score") or 0.0)
    min_lap = float(SETTINGS.get("center_phase_min_lap_var", 8.0))
    min_tex = float(SETTINGS.get("center_probe_min_texture_score", 30.0))
    if lap >= min_lap:
        return True, f"lap_var={lap:.1f}"
    if tex >= min_tex:
        return True, f"texture_score={tex:.1f}"
    if focus_score is not None and float(focus_score) >= 200.0 and tex >= min_tex * 0.6:
        return True, f"focus={focus_score:.0f} texture={tex:.1f}"
    return False, f"lap={lap:.1f} texture={tex:.1f}"


def find_best_texture_patch(
    gray: np.ndarray,
    *,
    patch: int = 192,
    stride: int = 48,
) -> tuple[int, int, int, int, float, float, float]:
    """在灰階圖內滑動視窗，找 texture_score 最高的 patch。"""
    try:
        import cv2
    except ImportError:
        return 0, 0, 0, 0, 0.0, 0.0, 0.0
    h, w = gray.shape[:2]
    patch = max(32, min(int(patch), w, h))
    stride = max(16, min(int(stride), patch // 2))
    best_score = -1.0
    best = (0, 0, patch, patch)
    best_lap = 0.0
    best_ten = 0.0
    y_max = max(1, h - patch + 1)
    x_max = max(1, w - patch + 1)
    for y0 in range(0, y_max, stride):
        for x0 in range(0, x_max, stride):
            sub = gray[y0:y0 + patch, x0:x0 + patch]
            if sub.shape[0] < 32 or sub.shape[1] < 32:
                continue
            lap, ten, combined = patch_texture_metrics(sub)
            if combined > best_score:
                best_score = combined
                best_lap, best_ten = lap, ten
                best = (x0, y0, x0 + patch, y0 + patch)
    x0, y0, x1, y1 = best
    return x0, y0, x1, y1, best_lap, best_ten, best_score


def select_shift_patch_rect(frame_bgr) -> tuple[tuple[int, int, int, int], float, dict]:
    """選定探針位移量測用的固定 patch（全畫面座標）。"""
    try:
        import cv2
    except ImportError:
        return (0, 0, 0, 0), 0.0, {"error": "no cv2"}
    if frame_bgr is None or frame_bgr.size == 0:
        return (0, 0, 0, 0), 0.0, {"error": "no frame"}

    patch_sz = int(SETTINGS.get("center_probe_patch_size", 192))
    stride = int(SETTINGS.get("center_probe_patch_stride", 48))
    adaptive = bool(SETTINGS.get("center_probe_adaptive_patch", True))
    search_full = bool(SETTINGS.get("center_probe_search_full_frame", True))

    candidates: list[tuple[np.ndarray, int, int, str]] = []
    crop, cx0, cy0 = crop_center_roi(frame_bgr)
    if crop is not None and crop.size > 0:
        candidates.append((crop, int(cx0), int(cy0), "yellow_roi"))
    if search_full:
        candidates.append((frame_bgr, 0, 0, "full_frame"))

    best_rect = (0, 0, 0, 0)
    best_tex = -1.0
    best_lap = 0.0
    best_ten = 0.0
    best_src = "center"
    best_local = (0, 0, 0, 0)

    for img, ox, oy, src in candidates:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        if adaptive:
            lx0, ly0, lx1, ly1, lap, ten, tex = find_best_texture_patch(
                gray, patch=patch_sz, stride=stride)
        else:
            half = min(patch_sz // 2, w // 4, h // 4)
            cx, cy = w // 2, h // 2
            lx0 = max(0, cx - half)
            ly0 = max(0, cy - half)
            lx1 = min(w, cx + half)
            ly1 = min(h, cy + half)
            sub = gray[ly0:ly1, lx0:lx1]
            lap, ten, tex = patch_texture_metrics(sub) if sub.size else (0.0, 0.0, 0.0)
        if tex > best_tex:
            best_tex = tex
            best_lap, best_ten = lap, ten
            best_src = src
            best_local = (lx0, ly0, lx1, ly1)
            best_rect = (lx0 + ox, ly0 + oy, lx1 + ox, ly1 + oy)

    meta = {
        "source": best_src,
        "adaptive": adaptive,
        "lap_var": round(best_lap, 2),
        "tenengrad": round(best_ten, 2),
        "texture_score": round(best_tex, 2),
        "patch": list(best_rect),
        "local_patch": list(best_local),
    }
    return best_rect, float(best_tex), meta


def gray_patch_from_rect(frame_bgr, rect: tuple[int, int, int, int]) -> np.ndarray | None:
    try:
        import cv2
    except ImportError:
        return None
    if frame_bgr is None:
        return None
    x0, y0, x1, y1 = (int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3]))
    h, w = frame_bgr.shape[:2]
    x0 = max(0, min(w - 1, x0))
    y0 = max(0, min(h - 1, y0))
    x1 = max(x0 + 1, min(w, x1))
    y1 = max(y0 + 1, min(h, y1))
    crop = frame_bgr[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    return cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)


def roi_gray(frame_bgr, patch_rect: tuple[int, int, int, int] | None = None) -> np.ndarray | None:
    if patch_rect is not None:
        return gray_patch_from_rect(frame_bgr, patch_rect)
    if frame_bgr is None:
        return None
    crop, _, _ = crop_center_roi(frame_bgr)
    if crop is None or crop.size == 0:
        return None
    try:
        import cv2
    except ImportError:
        return None
    return cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)


def _to_u8(gray: np.ndarray) -> np.ndarray:
    g = np.asarray(gray, dtype=np.float32)
    if g.max() <= 1.5:
        g = g * 255.0
    return np.clip(g, 0, 255).astype(np.uint8)


def shift_phase(prev: np.ndarray, cur: np.ndarray) -> ShiftEstimate | None:
    try:
        import cv2
    except ImportError:
        return None
    if prev is None or cur is None or prev.shape != cur.shape:
        return None
    try:
        (dx, dy), resp = cv2.phaseCorrelate(prev, cur)
    except cv2.error:
        return None
    return ShiftEstimate(float(dx), float(dy), float(resp), "phase")


def shift_phase_hann(prev: np.ndarray, cur: np.ndarray) -> ShiftEstimate | None:
    try:
        import cv2
    except ImportError:
        return None
    if prev is None or cur is None or prev.shape != cur.shape:
        return None
    h, w = prev.shape[:2]
    win = cv2.createHanningWindow((w, h), cv2.CV_32F)
    try:
        (dx, dy), resp = cv2.phaseCorrelate(prev, cur, win)
    except cv2.error:
        return None
    return ShiftEstimate(float(dx), float(dy), float(resp), "phase_hann")


def shift_flow(prev: np.ndarray, cur: np.ndarray) -> ShiftEstimate | None:
    """Farneback 光流中位數位移。"""
    try:
        import cv2
    except ImportError:
        return None
    if prev is None or cur is None or prev.shape != cur.shape:
        return None
    p8 = _to_u8(prev)
    c8 = _to_u8(cur)
    try:
        flow = cv2.calcOpticalFlowFarneback(
            p8, c8, None,
            pyr_scale=0.5, levels=3, winsize=21,
            iterations=3, poly_n=5, poly_sigma=1.1, flags=0,
        )
    except cv2.error:
        return None
    if flow is None:
        return None
    dx = float(np.median(flow[..., 0]))
    dy = float(np.median(flow[..., 1]))
    mag = float(np.hypot(dx, dy))
    resp = float(np.clip(mag / 8.0, 0.0, 1.0))
    return ShiftEstimate(dx, dy, resp, "flow")


def shift_orb(prev: np.ndarray, cur: np.ndarray) -> ShiftEstimate | None:
    """ORB 特徵匹配中位數位移。"""
    try:
        import cv2
    except ImportError:
        return None
    if prev is None or cur is None or prev.shape != cur.shape:
        return None
    p8 = _to_u8(prev)
    c8 = _to_u8(cur)
    orb = cv2.ORB_create(nfeatures=600, scaleFactor=1.2, nlevels=6)
    kp1, des1 = orb.detectAndCompute(p8, None)
    kp2, des2 = orb.detectAndCompute(c8, None)
    if des1 is None or des2 is None or len(kp1) < 8 or len(kp2) < 8:
        return None
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    try:
        pairs = bf.knnMatch(des1, des2, k=2)
    except cv2.error:
        return None
    good = []
    for pair in pairs:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < 0.75 * n.distance:
            good.append(m)
    if len(good) < 6:
        return None
    dxs, dys = [], []
    for m in good:
        x1, y1 = kp1[m.queryIdx].pt
        x2, y2 = kp2[m.trainIdx].pt
        dxs.append(x2 - x1)
        dys.append(y2 - y1)
    dx = float(np.median(dxs))
    dy = float(np.median(dys))
    resp = float(np.clip(len(good) / 80.0, 0.05, 1.0))
    return ShiftEstimate(dx, dy, resp, "orb")


_METHOD_FN = {
    "phase": shift_phase,
    "phase_hann": shift_phase_hann,
    "flow": shift_flow,
    "orb": shift_orb,
}


def enabled_shift_methods() -> list[str]:
    raw = SETTINGS.get("center_probe_shift_methods")
    if isinstance(raw, (list, tuple)) and raw:
        return [str(m) for m in raw if str(m) in _METHOD_FN]
    return list(_SHIFT_METHODS_DEFAULT)


def measure_shift_all(prev_gray: np.ndarray, cur_gray: np.ndarray) -> list[ShiftEstimate]:
    out: list[ShiftEstimate] = []
    for name in enabled_shift_methods():
        fn = _METHOD_FN.get(name)
        if fn is None:
            continue
        est = fn(prev_gray, cur_gray)
        if est is not None:
            out.append(est)
    return out


def fuse_shift_estimates(
    estimates: list[ShiftEstimate],
    *,
    axis: str,
    min_response: float | None = None,
) -> tuple[ShiftEstimate | None, list[dict]]:
    """融合多演算法：優先高信心且互相一致的群組。"""
    min_resp = float(min_response if min_response is not None
                     else SETTINGS.get("center_probe_min_shift_response", 0.06))
    details = [asdict(e) for e in estimates]
    if not estimates:
        return None, details

    viable = [e for e in estimates if e.response >= min_resp]
    if not viable:
        viable = estimates[:]

    agree_px = float(SETTINGS.get("center_probe_method_agree_px", 3.5))

    def _score(group: list[ShiftEstimate]) -> float:
        if not group:
            return -1.0
        resp = float(np.mean([g.response for g in group]))
        spread = float(np.std([g.axis_delta(axis) for g in group])) if len(group) > 1 else 0.0
        return resp * 4.0 - spread * 0.5 + len(group) * 0.15

    best_group: list[ShiftEstimate] = []
    best_score = -1.0
    for seed in viable:
        group = [seed]
        for other in viable:
            if other.method == seed.method:
                continue
            if abs(other.axis_delta(axis) - seed.axis_delta(axis)) <= agree_px:
                group.append(other)
        sc = _score(group)
        if sc > best_score:
            best_score = sc
            best_group = group

    if not best_group:
        best_group = [max(viable, key=lambda e: e.response)]

    dx = _median([e.dx for e in best_group])
    dy = _median([e.dy for e in best_group])
    resp = float(np.mean([e.response for e in best_group]))
    methods = "+".join(sorted({e.method for e in best_group}))
    fused = ShiftEstimate(dx, dy, resp, methods)
    for d in details:
        d["axis_delta"] = ShiftEstimate(
            d["dx"], d["dy"], d["response"], d["method"]).axis_delta(axis)
        d["in_fusion"] = d["method"] in {e.method for e in best_group}
    return fused, details


def measure_roi_shift(
    prev_frame,
    cur_frame,
    *,
    axis: str,
    patch_rect: tuple[int, int, int, int] | None = None,
) -> tuple[ShiftEstimate | None, list[dict]]:
    prev_g = roi_gray(prev_frame, patch_rect)
    cur_g = roi_gray(cur_frame, patch_rect)
    if prev_g is None or cur_g is None:
        return None, []
    if prev_g.shape != cur_g.shape:
        return None, []
    estimates = measure_shift_all(prev_g, cur_g)
    return fuse_shift_estimates(estimates, axis=axis)


def _median(vals: list[float]) -> float:
    if not vals:
        return 0.0
    return float(np.median(np.asarray(vals, dtype=np.float64)))
