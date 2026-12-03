"""Deskew 旋轉估計與 DeskewTracker。"""

import os

from align.config import SETTINGS, YELLOW_ROI_W, YELLOW_ROI_H, YELLOW_ROI_REF_W, YELLOW_ROI_REF_H, yellow_roi_rect
from align.roi import box_inside_roi_strict as _box_inside_roi_strict
from align.logging import det_log as _det_log
from align.centering import deskew_updates_paused

# models_config (optional)
try:
    import models_config as _MC
except ImportError:
    _MC = None

def _synthetic_corners_from_angle(bbox, angle_deg):
    """依 bbox 中心與校正角產生旋轉框四角(與 deskew 角一致供 overlay 顯示)。"""
    import cv2
    x1, y1, x2, y2 = (float(v) for v in bbox)
    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    w, h = max(2.0, x2 - x1), max(2.0, y2 - y1)
    box = cv2.boxPoints(((cx, cy), (w, h), float(angle_deg)))
    return [(float(p[0]), float(p[1])) for p in box]


def _pack_rotation_result(bbox, raw_angle_deg, corners, method: str):
    """統一回傳 (校正角, 四角, method);校正角與 deskew / overlay 文字一致。"""
    corr = deskew_correction_angle(raw_angle_deg, corners)
    if corr is None:
        return None
    if deskew_tilt_from_corners(corners) is None and bbox is not None:
        corners = _synthetic_corners_from_angle(bbox, corr)
    return (corr, corners, method)


def _draw_rotated_overlay(frame, rot_info, roi_off_x=0, roi_off_y=0, scale=1.0):
    """在 frame 上畫旋轉框 overlay。rot_info=(angle_deg, corners[, method])。"""
    if rot_info is None or frame is None:
        return
    import cv2
    import numpy as np
    angle_deg = rot_info[0]
    corners = rot_info[1]
    if corners is None:
        return
    pts = []
    for x, y in corners:
        px = int((x - roi_off_x) * scale)
        py = int((y - roi_off_y) * scale)
        pts.append([px, py])
    arr = np.array(pts, dtype=np.int32)
    cv2.polylines(frame, [arr], True, (0, 255, 255), 2, cv2.LINE_AA)
    cx = int(sum(p[0] for p in pts) / 4)
    cy = int(sum(p[1] for p in pts) / 4)
    cv2.putText(frame, f"{angle_deg:+.1f}deg",
                (max(0, cx - 30), max(12, cy - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)


def estimate_box_rotation(frame_bgr, bbox, method="minAreaRect"):
    """在 axis-aligned bbox 內估計旋轉角(度, CCW)與四角點。

    method: minAreaRect | hough | pca | projection
    回傳 (angle_deg, corners) 或 None。
    """
    import cv2
    import numpy as np
    if frame_bgr is None or bbox is None:
        return None
    x1, y1, x2, y2 = (int(round(v)) for v in bbox)
    fh, fw = frame_bgr.shape[:2]
    x1 = max(0, min(fw - 2, x1))
    y1 = max(0, min(fh - 2, y1))
    x2 = max(x1 + 2, min(fw, x2))
    y2 = max(y1 + 2, min(fh, y2))
    roi = frame_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return None
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(gray, 40, 120)
    pts = cv2.findNonZero(edges)
    if pts is None or len(pts) < 20:
        return None

    def _to_global(box_pts):
        return [(float(x1 + p[0]), float(y1 + p[1])) for p in box_pts.reshape(-1, 2)]

    if method == "minAreaRect":
        rect = cv2.minAreaRect(pts)
        angle = float(rect[2])
        w_r, h_r = rect[1]
        if w_r < h_r:
            angle += 90.0
        box = cv2.boxPoints(rect)
        corners_g = _to_global(box)
        return _pack_rotation_result((x1, y1, x2, y2), angle, corners_g, method)

    if method == "hough":
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=30,
                                minLineLength=max(10, (x2 - x1) // 6),
                                maxLineGap=8)
        if lines is None:
            return None
        angs = []
        for ln in lines[:, 0]:
            dx = ln[2] - ln[0]
            dy = ln[3] - ln[1]
            if dx * dx + dy * dy < 25:
                continue
            ha = normalize_deskew_angle(float(np.degrees(np.arctan2(dy, dx))))
            if abs(ha) <= 25.0:
                angs.append(ha)
        if not angs:
            return None
        angle = float(np.median(angs))
        rect = cv2.minAreaRect(pts)
        box = cv2.boxPoints(rect)
        return _pack_rotation_result((x1, y1, x2, y2), angle, _to_global(box), method)

    if method == "pca":
        data = pts.reshape(-1, 2).astype(np.float64)
        mean = data.mean(axis=0)
        cov = np.cov((data - mean).T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        v = eigvecs[:, int(np.argmax(eigvals))]
        angle = normalize_deskew_angle(float(np.degrees(np.arctan2(v[1], v[0]))))
        rect = cv2.minAreaRect(pts)
        box = cv2.boxPoints(rect)
        return _pack_rotation_result((x1, y1, x2, y2), angle, _to_global(box), method)

    if method == "projection":
        best_angle, best_var = 0.0, -1.0
        for a in np.arange(-12.0, 12.01, 1.0):
            M = cv2.getRotationMatrix2D((gray.shape[1] / 2, gray.shape[0] / 2), a, 1.0)
            rot = cv2.warpAffine(edges, M, (gray.shape[1], gray.shape[0]),
                                 flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
            proj = rot.sum(axis=0).astype(np.float64)
            var = float(proj.var())
            if var > best_var:
                best_var = var
                best_angle = float(a)
        for a in np.arange(best_angle - 2.0, best_angle + 2.01, 0.25):
            M = cv2.getRotationMatrix2D((gray.shape[1] / 2, gray.shape[0] / 2), a, 1.0)
            rot = cv2.warpAffine(edges, M, (gray.shape[1], gray.shape[0]),
                                 flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
            proj = rot.sum(axis=0).astype(np.float64)
            var = float(proj.var())
            if var > best_var:
                best_var = var
                best_angle = float(a)
        rect = cv2.minAreaRect(pts)
        box = cv2.boxPoints(rect)
        return _pack_rotation_result((x1, y1, x2, y2), best_angle, _to_global(box), method)

    return None


def estimate_deskew_weighted(frame_bgr, boxes, frame_w, frame_h):
    """從多類別偵測框加權估計 deskew 角;nmos/dienumber 權重最高。"""
    weights_cfg = SETTINGS.get("deskew_class_weights")
    if weights_cfg is None and _MC is not None:
        weights_cfg = dict(_MC.DESKEW_CLASS_WEIGHTS)
    if weights_cfg is None:
        weights_cfg = {"nmos": 3.0, "dienumber": 3.0,
                       "nmos_number": 1.0, "xerror": 1.0, "yerror": 1.0}
    allowed = SETTINGS.get("deskew_classes")
    if allowed is None and _MC is not None:
        allowed = list(_MC.DESKEW_CLASSES)
    if allowed is None:
        allowed = list(weights_cfg.keys())
    allowed_set = {str(a) for a in allowed}
    scored = []
    for (label, _cid, x1, y1, x2, y2, conf) in boxes:
        if str(label) not in allowed_set:
            continue
        if not _box_inside_roi_strict(x1, y1, x2, y2, frame_w, frame_h):
            continue
        bbox = (float(x1), float(y1), float(x2), float(y2))
        est = estimate_box_rotation_best(frame_bgr, bbox, label=str(label))
        if est is None:
            continue
        corr, corners, method = est
        area = max(1.0, (x2 - x1) * (y2 - y1))
        w = float(weights_cfg.get(str(label), 1.0))
        score = w * area * float(conf)
        scored.append((score, float(corr), corners, method, str(label)))
    if not scored:
        return None
    scored.sort(key=lambda t: -t[0])
    _score, corr, corners, method, label = scored[0]
    return (corr, corners, method, label)


def estimate_box_rotation_best(frame_bgr, bbox, label: str | None = None):
    """試多種 deskew 演算法;回傳 (校正角, corners, method)。僅限 DESKEW 類別。"""
    allowed = SETTINGS.get("deskew_classes")
    if allowed is None and _MC is not None:
        allowed = list(_MC.DESKEW_CLASSES)
    if allowed is None:
        allowed = ["nmos", "nmos_number", "xerror", "yerror", "dienumber"]
    if label is not None and str(label) not in [str(a) for a in allowed]:
        return None
    _prio = {"projection": 0, "hough": 1, "minAreaRect": 2, "pca": 3}
    candidates = []
    for m in ("projection", "hough", "minAreaRect", "pca"):
        try:
            r = estimate_box_rotation(frame_bgr, bbox, method=m)
            if r is None or len(r) < 3:
                continue
            corr, corners, method = r[0], r[1], r[2]
            if corr is None:
                continue
            has_tilt = deskew_tilt_from_corners(corners) is not None
            pr = _prio.get(method, 9) - (1 if has_tilt else 0)
            candidates.append((pr, abs(float(corr)), corr, corners, method))
        except Exception:
            pass
    if not candidates:
        return None
    candidates.sort(key=lambda t: (t[0], t[1]))
    _, _, corr, corners, m = candidates[0]
    return (corr, corners, m)


DESKEW_RECHECK_SECONDS = 60.0
DESKEW_ANGLE_TOLERANCE = 2.0   # 新舊角度差 < 此值(度)則不更新,保持原校正
DESKEW_MIN_SAMPLES = 6         # 累積 N 次偵測才首次鎖定(避免第一帧算錯就定死)
DESKEW_FORCE_UPDATE_DELTA = 2.5
DESKEW_SAMPLE_STABLE_SPREAD = 0.5  # 最近樣本 max-min < 此值才允許首次鎖定
DESKEW_OUTLIER_DEG = 2.5       # 與近期中位數差超過此值視為離群,不納入
DESKEW_UPDATE_ALPHA = 0.30     # 鎖定後更新用 EMA(越小越穩、越不易抖)


def normalize_deskew_angle(angle_deg: float) -> float:
    """轉成最小旋轉量 [-45, 45] 度,供整張畫面拉平。"""
    a = float(angle_deg)
    while a <= -90.0:
        a += 180.0
    while a > 90.0:
        a -= 180.0
    if a > 45.0:
        a -= 90.0
    elif a < -45.0:
        a += 90.0
    return a


def deskew_tilt_from_corners(corners) -> float | None:
    """由旋轉框四角求相對水平面的傾角(度)。軸對齊矩形回傳 None。"""
    import numpy as np
    if corners is None or len(corners) < 4:
        return None
    pts = np.array(corners, dtype=np.float64).reshape(4, 2)
    tilts = []
    for i in range(4):
        p1, p2 = pts[i], pts[(i + 1) % 4]
        dx = float(p2[0] - p1[0])
        dy = float(p2[1] - p1[1])
        length = (dx * dx + dy * dy) ** 0.5
        if length < 20.0:
            continue
        ang = float(np.degrees(np.arctan2(dy, dx)))
        while ang <= -90.0:
            ang += 180.0
        while ang > 90.0:
            ang -= 180.0
        if abs(ang) > 45.0:
            ang = ang - 90.0 if ang > 0 else ang + 90.0
        if abs(ang) < 0.3:
            continue
        tilts.append(ang)
    if not tilts:
        return None
    return float(sorted(tilts)[len(tilts) // 2])


def deskew_correction_angle(raw_angle_deg, corners=None) -> float | None:
    """整張畫面拉平用的旋轉角(OpenCV 正=逆時針)。優先四角,否則用估計角。"""
    from_corners = deskew_tilt_from_corners(corners)
    if from_corners is not None:
        return from_corners
    if raw_angle_deg is None:
        return None
    a = normalize_deskew_angle(float(raw_angle_deg))
    if abs(a) < 0.3:
        return None
    return a


def rotate_deskew_frame(frame_bgr, angle_deg, border=(0, 0, 0)):
    """依傾角旋轉整張畫面拉平。angle 為 OpenCV 旋轉角(正=逆時針)。"""
    import cv2
    if frame_bgr is None or angle_deg is None or abs(float(angle_deg)) < 0.05:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), float(angle_deg), 1.0)
    return cv2.warpAffine(
        frame_bgr, M, (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border,
    )


def deskew_map_point(x, y, frame_w, frame_h, angle_deg, crop_x0=0.0, crop_y0=0.0):
    """原圖座標 → 旋轉後裁切 ROI 內座標(與 deskew_yellow_region 一致)。"""
    import cv2
    import numpy as np
    M = cv2.getRotationMatrix2D((frame_w * 0.5, frame_h * 0.5), float(angle_deg), 1.0)
    pt = np.array([[[float(x), float(y)]]], dtype=np.float32)
    rx, ry = cv2.transform(pt, M)[0, 0]
    return float(rx - crop_x0), float(ry - crop_y0)


def deskew_map_aabb(x1, y1, x2, y2, frame_w, frame_h, angle_deg, crop_x0=0.0, crop_y0=0.0):
    """axis-aligned bbox 四角旋轉後再取外接矩形。"""
    pts = ((x1, y1), (x2, y1), (x2, y2), (x1, y2))
    mapped = [deskew_map_point(px, py, frame_w, frame_h, angle_deg, crop_x0, crop_y0)
              for px, py in pts]
    xs = [p[0] for p in mapped]
    ys = [p[1] for p in mapped]
    return min(xs), min(ys), max(xs), max(ys)


def deskew_yellow_region(frame_bgr, angle_deg,
                         roi_w=YELLOW_ROI_W, roi_h=YELLOW_ROI_H,
                         ref_w=None, ref_h=None):
    """旋轉後只取中央黃框 ROI,略過旋轉產生的黑邊。回傳 (crop, x0, y0) on rotated frame。"""
    if frame_bgr is None:
        return None, 0, 0
    ref_w = ref_w or (SETTINGS.get("roi_ref") or [YELLOW_ROI_REF_W, YELLOW_ROI_REF_H])[0]
    ref_h = ref_h or (SETTINGS.get("roi_ref") or [YELLOW_ROI_REF_W, YELLOW_ROI_REF_H])[1]
    rot = rotate_deskew_frame(frame_bgr, angle_deg)
    fh, fw = rot.shape[:2]
    x0, y0, rw, rh = yellow_roi_rect(fw, fh, int(roi_w), int(roi_h), int(ref_w), int(ref_h))
    return rot[y0:y0 + rh, x0:x0 + rw].copy(), x0, y0


class DeskewTracker:
    """從多次偵測累積旋轉角;可凍結鎖定(關閉 Auto update)。"""
    def __init__(self):
        self.locked_angle: float | None = None
        self._samples: list[float] = []
        self._last_recheck = 0.0
        self._last_method: str | None = None
        self.frozen: bool = False
        self.last_source: dict | None = None  # label/method/raw/corr/bbox

    def add_sample(self, angle_deg, method: str | None = None, corners=None, *,
                   source_label: str | None = None, source_bbox=None, raw_angle=None):
        if self.frozen:
            return
        if deskew_updates_paused():
            return
        if angle_deg is None and corners is None:
            return
        raw = float(raw_angle) if raw_angle is not None else (
            float(angle_deg) if angle_deg is not None else None)
        corr = deskew_correction_angle(angle_deg, corners)
        if corr is None:
            return
        corr = float(corr)
        if len(self._samples) >= 3:
            med = self._median_recent(6)
            if med is not None and abs(corr - med) > DESKEW_OUTLIER_DEG:
                _det_log(f"DESKEW reject outlier src={source_label} method={method} "
                         f"raw={raw} corr={corr:.2f} med={med:.2f}")
                return
        self._samples.append(corr)
        if len(self._samples) > 24:
            self._samples.pop(0)
        if method:
            self._last_method = method
        self.last_source = {
            "label": source_label, "method": method,
            "raw": raw, "corr": corr, "bbox": source_bbox,
        }
        _det_log(f"DESKEW sample src={source_label} method={method} "
                 f"raw={raw:.2f} corr={corr:.2f} locked={self.locked_angle}")
        self._maybe_update_locked()

    def peek_angle(self) -> float | None:
        """目前可用旋轉角(不凍結樣本更新)。"""
        if self.locked_angle is not None:
            return float(self.locked_angle)
        return self._median_recent()

    def lock_now(self, *, freeze: bool = True):
        """以目前樣本設定 locked_angle；freeze=True 時凍結(3c)。"""
        cand = self._median_recent()
        if cand is not None:
            self.locked_angle = cand
        elif self._samples:
            self.locked_angle = float(self._samples[-1])
        import time
        self._last_recheck = time.time()
        if freeze:
            self.frozen = True

    def unfreeze(self):
        self.frozen = False

    def _sample_spread(self, n: int = 6) -> float:
        if len(self._samples) < 2:
            return 999.0
        chunk = self._samples[-n:]
        return float(max(chunk) - min(chunk))

    def _median_recent(self, n: int = 8) -> float | None:
        if not self._samples:
            return None
        chunk = self._samples[-n:] if len(self._samples) >= 3 else list(self._samples)
        return float(sorted(chunk)[len(chunk) // 2])

    def _maybe_update_locked(self):
        import time
        now = time.time()
        if len(self._samples) < DESKEW_MIN_SAMPLES and self.locked_angle is None:
            return
        if (self.locked_angle is None
                and self._sample_spread() > DESKEW_SAMPLE_STABLE_SPREAD):
            return
        candidate = self._median_recent()
        if candidate is None:
            return
        if self.locked_angle is None:
            self.locked_angle = candidate
            self._last_recheck = now
            return
        if self.frozen:
            return
        delta = abs(candidate - self.locked_angle)
        if delta >= DESKEW_FORCE_UPDATE_DELTA:
            self.locked_angle = (
                (1.0 - DESKEW_UPDATE_ALPHA) * self.locked_angle
                + DESKEW_UPDATE_ALPHA * candidate)
            self._last_recheck = now
            return
        if now - self._last_recheck < DESKEW_RECHECK_SECONDS:
            return
        if delta >= DESKEW_ANGLE_TOLERANCE:
            self.locked_angle = (
                (1.0 - DESKEW_UPDATE_ALPHA) * self.locked_angle
                + DESKEW_UPDATE_ALPHA * candidate)
        self._last_recheck = now

    def reset(self):
        self.locked_angle = None
        self._samples.clear()
        self._last_recheck = 0.0
        self._last_method = None
        self.frozen = False
        self.last_source = None

