"""Deskew 黃框 view 座標 — 置中/顯示/量測共用。"""

from __future__ import annotations

from align.config import SETTINGS, yellow_roi_rect
from align.deskew import deskew_map_aabb, deskew_map_point, deskew_yellow_region, rotate_deskew_frame


def deskew_view_context(frame_bgr, angle_deg, *, crop_yellow: bool = True) -> dict | None:
    """建立 deskew view 座標系。
    crop_yellow=True(3a+3b): 旋轉後黃框裁切；False(僅3b): 整張旋轉畫面。"""
    if frame_bgr is None or angle_deg is None:
        return None
    roi_c = SETTINGS.get("roi_center") or [991, 557]
    roi_ref = SETTINGS.get("roi_ref") or [1920, 1080]
    fh, fw = frame_bgr.shape[:2]
    if crop_yellow:
        crop, crop_x0, crop_y0 = deskew_yellow_region(
            frame_bgr, float(angle_deg),
            int(roi_c[0]), int(roi_c[1]),
            int(roi_ref[0]), int(roi_ref[1]),
        )
        if crop is None:
            return None
        vh, vw = crop.shape[:2]
    else:
        crop = rotate_deskew_frame(frame_bgr, float(angle_deg))
        if crop is None:
            return None
        crop_x0, crop_y0 = 0.0, 0.0
        vh, vw = crop.shape[:2]
    return {
        "mode": "deskew",
        "angle": float(angle_deg),
        "frame_w": float(fw),
        "frame_h": float(fh),
        "crop_x0": float(crop_x0),
        "crop_y0": float(crop_y0),
        "view_w": float(vw),
        "view_h": float(vh),
        "crop_yellow": bool(crop_yellow),
    }


def _bbox_center(bbox) -> tuple[float, float]:
    x1, y1, x2, y2 = (float(v) for v in bbox)
    return (x1 + x2) * 0.5, (y1 + y2) * 0.5


def geom_offset_from_point(px, py, frame_bgr, ctx=None) -> tuple[float, float]:
    """影像點相對 view 中心偏移。"""
    if frame_bgr is None:
        return 0.0, 0.0
    px, py = float(px), float(py)
    if ctx and ctx.get("mode") == "deskew":
        mx, my = deskew_map_point(
            px, py,
            ctx["frame_w"], ctx["frame_h"],
            ctx["angle"], ctx["crop_x0"], ctx["crop_y0"],
        )
        return mx - ctx["view_w"] / 2.0, my - ctx["view_h"] / 2.0
    fh, fw = frame_bgr.shape[:2]
    return px - fw / 2.0, py - fh / 2.0


def bbox_clip_sides_roi(x1, y1, x2, y2, fw, fh, *, margin=None) -> set[str]:
    """ROI 座標下判斷框貼邊方向。"""
    m = int(margin if margin is not None else SETTINGS.get("clip_margin", 3))
    sides: set[str] = set()
    if x1 <= m and x2 < fw - m:
        sides.add("L")
    elif x2 >= fw - m and x1 > m:
        sides.add("R")
    if y1 <= m and y2 < fh - m:
        sides.add("T")
    elif y2 >= fh - m and y1 > m:
        sides.add("B")
    return sides


def anchor_center_offset(
    x1, y1, x2, y2, fw, fh, label: str = "",
) -> tuple[float, float]:
    """錨點框相對畫面中心的置中偏移（與偵測 overlay / 畫面十字同一邏輯）。
    貼邊或偏左大框時用可見邊啟發式,避免幾何中心誤導馬達。"""
    m = int(SETTINGS.get("clip_margin", 3))
    push = float(SETTINGS.get("clip_push_frac", 0.30))
    x1, y1, x2, y2 = float(x1), float(y1), float(x2), float(y2)
    fw, fh = float(fw), float(fh)
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    dx = cx - fw / 2.0
    dy = cy - fh / 2.0
    if x1 < fw * 0.52:
        edge_dx = (x1 + m * 8) - fw / 2.0
        dx = min(dx, edge_dx)
    if y1 < fh * 0.35 and cy < fh * 0.58:
        vis_cy = y1 + bh * 0.22
        dy = min(dy, vis_cy - fh / 2.0)
    clip_l = x1 <= m
    clip_r = x2 >= fw - m
    clip_t = y1 <= m
    clip_b = y2 >= fh - m
    clipped = ""
    if clip_l and not clip_r:
        dx = -push * fw
        clipped = "L"
    elif clip_r and not clip_l:
        dx = +push * fw
        clipped = "R"
    if clip_t and not clip_b:
        dy = -push * fh
        clipped += "T"
    elif clip_b and not clip_t:
        dy = +push * fh
        clipped += "B"
    ratio = bw / bh if bh > 0 else 0.0
    ratio_hw = bh / bw if bw > 0 else 0.0
    rf = float(SETTINGS.get("ratio_clip_frac", 0.0) or 0.0)
    near_l = x1 <= m * 3
    near_r = x2 >= fw - m * 3
    near_t = y1 <= m * 3
    near_b = y2 >= fh - m * 3
    if rf > 0 and not clipped:
        cr = SETTINGS.get("class_ratios") or {}
        rng = cr.get(label)
        if rng and ratio > 0 and ratio < float(rng[0]) * rf and (near_l or near_r):
            if near_r or cx >= fw / 2.0:
                dx = +push * fw
            else:
                dx = -push * fw
    if rf > 0 and not clipped and "T" not in clipped and "B" not in clipped:
        hr = (SETTINGS.get("class_ratios_hw") or {}).get(label)
        if hr and ratio_hw > 0 and ratio_hw < float(hr[0]) * rf and (near_t or near_b):
            if near_b or cy >= fh / 2.0:
                dy = +push * fh
            elif near_t or cy < fh / 2.0:
                dy = -push * fh
    return dx, dy


def probe_stable_center_roi(
    x1, y1, x2, y2, fw, fh, clip_sides: set[str], *, frac: float = 0.22,
) -> tuple[float, float]:
    """貼邊時用可見邊估算中心(與 aligner 置中邏輯一致)。"""
    bw = max(1.0, float(x2) - x1)
    bh = max(1.0, float(y2) - y1)
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    if "L" in clip_sides and "R" not in clip_sides:
        cx = x1 + bw * frac
    elif "R" in clip_sides and "L" not in clip_sides:
        cx = x2 - bw * frac
    if "T" in clip_sides and "B" not in clip_sides:
        cy = y2 - bh * frac
    elif "B" in clip_sides and "T" not in clip_sides:
        cy = y1 + bh * frac
    return cx, cy


class ProbeAnchorLock:
    """探針期間凍結參考點：貼邊側用可見邊錨定,框變長時中心不漂移。"""

    def __init__(self, bbox_full, frame_bgr, clip_sides: set[str] | None = None):
        from align.roi import crop_center_roi
        crop, self.roi_x0, self.roi_y0 = crop_center_roi(frame_bgr)
        crh, crw = crop.shape[:2]
        x1, y1, x2, y2 = (float(v) for v in bbox_full)
        rx1, ry1, rx2, ry2 = x1 - self.roi_x0, y1 - self.roi_y0, x2 - self.roi_x0, y2 - self.roi_y0
        sides = set(clip_sides or ())
        if not sides:
            sides = bbox_clip_sides_roi(rx1, ry1, rx2, ry2, crw, crh)
        self.clip_sides = frozenset(sides)
        scx, scy = probe_stable_center_roi(rx1, ry1, rx2, ry2, crw, crh, sides)
        # X：貼左用 x1 錨、貼右用 x2 錨；未貼邊用幾何中心 → 等效 x1 錨
        if "R" in sides and "L" not in sides:
            self._x_anchor = "x2"
            self.ox = scx - rx2
        else:
            self._x_anchor = "x1"
            self.ox = scx - rx1
        # Y：貼底用 y1 錨(可見上緣)；貼頂用 y2 錨(可見下緣)
        if "T" in sides and "B" not in sides:
            self._y_anchor = "y2"
            self.oy = scy - ry2
        else:
            self._y_anchor = "y1"
            self.oy = scy - ry1
        self.ref_bbox_roi = (rx1, ry1, rx2, ry2)

    def stable_point_full(self, bbox_full) -> tuple[float, float]:
        x1, y1, x2, y2 = (float(v) for v in bbox_full)
        rx1, ry1, rx2, ry2 = x1 - self.roi_x0, y1 - self.roi_y0, x2 - self.roi_x0, y2 - self.roi_y0
        ax = rx2 if self._x_anchor == "x2" else rx1
        ay = ry2 if self._y_anchor == "y2" else ry1
        return ax + self.ox + self.roi_x0, ay + self.oy + self.roi_y0

    def offset_in_view(self, bbox_full, frame_bgr, ctx=None) -> tuple[float, float]:
        px, py = self.stable_point_full(bbox_full)
        return geom_offset_from_point(px, py, frame_bgr, ctx)


def geom_offset_in_view(bbox, frame_bgr, ctx=None) -> tuple[float, float]:
    """框中心相對 view 中心偏移。無 ctx 時用全畫面中心。"""
    if bbox is None or frame_bgr is None:
        return 0.0, 0.0
    cx, cy = _bbox_center(bbox)
    if ctx and ctx.get("mode") == "deskew":
        mx, my = deskew_map_point(
            cx, cy,
            ctx["frame_w"], ctx["frame_h"],
            ctx["angle"], ctx["crop_x0"], ctx["crop_y0"],
        )
        return mx - ctx["view_w"] / 2.0, my - ctx["view_h"] / 2.0
    fh, fw = frame_bgr.shape[:2]
    return cx - fw / 2.0, cy - fh / 2.0


def view_offset_magnitude(bbox, frame_bgr, ctx=None) -> float:
    gdx, gdy = geom_offset_in_view(bbox, frame_bgr, ctx)
    return (gdx * gdx + gdy * gdy) ** 0.5


def map_bbox_to_view(bbox, ctx) -> tuple | None:
    """全畫面 bbox → deskew view 座標 AABB。"""
    if bbox is None or not ctx or ctx.get("mode") != "deskew":
        return bbox
    x1, y1, x2, y2 = (float(v) for v in bbox)
    return deskew_map_aabb(
        x1, y1, x2, y2,
        ctx["frame_w"], ctx["frame_h"],
        ctx["angle"], ctx["crop_x0"], ctx["crop_y0"],
    )


def map_boxes_to_view(boxes_g, ctx) -> list:
    """[(label,cid,x1,y1,x2,y2,conf), ...] 全畫面 → view。"""
    if not ctx or ctx.get("mode") != "deskew":
        return list(boxes_g)
    out = []
    for item in boxes_g:
        if len(item) < 7:
            continue
        lb, cid, x1, y1, x2, y2, cf = item[:7]
        nx1, ny1, nx2, ny2 = deskew_map_aabb(
            float(x1), float(y1), float(x2), float(y2),
            ctx["frame_w"], ctx["frame_h"],
            ctx["angle"], ctx["crop_x0"], ctx["crop_y0"],
        )
        out.append((lb, cid, nx1, ny1, nx2, ny2, cf))
    return out


def deskew_view_frame(frame_bgr, ctx) -> object | None:
    """依 ctx 取得 deskew 後顯示/量測用影像。"""
    if frame_bgr is None or not ctx or ctx.get("mode") != "deskew":
        return frame_bgr
    if not ctx.get("crop_yellow", True):
        return rotate_deskew_frame(frame_bgr, ctx["angle"])
    roi_c = SETTINGS.get("roi_center") or [991, 557]
    roi_ref = SETTINGS.get("roi_ref") or [1920, 1080]
    crop, _, _ = deskew_yellow_region(
        frame_bgr, ctx["angle"],
        int(roi_c[0]), int(roi_c[1]),
        int(roi_ref[0]), int(roi_ref[1]),
    )
    return crop
