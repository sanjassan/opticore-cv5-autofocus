"""畫面 overlay 繪圖工具(階段2 置中相關的純繪圖)。"""

import time as _time

CENTER_STATUS = {
    "active": False,
    "iter": 0,
    "max": 0,
    "dx": 0.0,
    "dy": 0.0,
    "label": "",
    "motor": "",
    "done_until": 0.0,
    "ok": False,
}


def center_status_set(**kw):
    CENTER_STATUS.update(kw)


def draw_center_status_banner(disp_bgr):
    import cv2
    fh, fw = disp_bgr.shape[:2]
    now = _time.time()
    if CENTER_STATUS.get("active"):
        it = CENTER_STATUS.get("iter", 0)
        mx = CENTER_STATUS.get("max", 0)
        dx = CENTER_STATUS.get("dx", 0.0)
        dy = CENTER_STATUS.get("dy", 0.0)
        motor = str(CENTER_STATUS.get("motor", "") or "").strip()
        if not motor:
            hints = center_motor_hints(dx, dy, tol_px=5.0)
            motor = " ".join(hints) if hints else "hold"
        txt = (f"CENTER {it}/{mx}  motor {motor}  "
               f"off=({dx:+.0f},{dy:+.0f})px")
        col = (0, 180, 255)
    elif now < float(CENTER_STATUS.get("done_until", 0.0)):
        if CENTER_STATUS.get("ok"):
            txt = "CENTER DONE  (centered)"
            col = (0, 220, 0)
        else:
            txt = "CENTER STOPPED  (not centered - press again)"
            col = (0, 160, 255)
    else:
        return
    cv2.rectangle(disp_bgr, (0, 0), (fw, 30), (0, 0, 0), -1)
    cv2.putText(disp_bgr, txt, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)


def _center_motor_signs():
    """與 Aligner._center_signs 相同：僅採用有量測的 daemon 探針 sign。"""
    from align.config import SETTINGS
    from align.aligner import Aligner
    return Aligner._center_signs()


def center_motor_hints(dx_px, dy_px, tol_px=5.0):
    """依實際置中馬達邏輯（axis_swap + center_cal sign）產生 V4±/V5± 提示。"""
    from align.config import SETTINGS
    sign_x, sign_y = _center_motor_signs()
    swap = bool(SETTINGS.get("axis_swap"))
    off_mx = float(dy_px) if swap else float(dx_px)
    off_my = float(dx_px) if swap else float(dy_px)
    steps_x = sign_x * off_mx
    steps_y = sign_y * off_my
    mx_ax = "V4" if swap else "V5"
    my_ax = "V5" if swap else "V4"
    hints = []
    if steps_x > tol_px:
        hints.append(f"{mx_ax}+")
    elif steps_x < -tol_px:
        hints.append(f"{mx_ax}-")
    if steps_y > tol_px:
        hints.append(f"{my_ax}+")
    elif steps_y < -tol_px:
        hints.append(f"{my_ax}-")
    return hints


def draw_center_guide(disp_bgr, dx_px, dy_px, cx, cy, *, tol_px=5.0, label=None,
                      obj_cx=None, obj_cy=None, draw_frame_cross=True):
    import cv2
    fh, fw = disp_bgr.shape[:2]
    cs = max(10, min(fw, fh) // 40)
    if draw_frame_cross:
        cv2.line(disp_bgr, (cx - cs, cy), (cx + cs, cy), (255, 200, 0), 1, cv2.LINE_AA)
        cv2.line(disp_bgr, (cx, cy - cs), (cx, cy + cs), (255, 200, 0), 1, cv2.LINE_AA)
    if obj_cx is not None and obj_cy is not None:
        ocx, ocy = int(obj_cx), int(obj_cy)
        cv2.line(disp_bgr, (ocx - cs, ocy), (ocx + cs, ocy), (255, 0, 255), 2, cv2.LINE_AA)
        cv2.line(disp_bgr, (ocx, ocy - cs), (ocx, ocy + cs), (255, 0, 255), 2, cv2.LINE_AA)
        cv2.line(disp_bgr, (ocx, ocy), (cx, cy), (140, 140, 140), 1, cv2.LINE_AA)
        dx_px = float(ocx - cx)
        dy_px = float(ocy - cy)
    tag = str(label or "")
    clipped = "[clip-" in tag or "[hint-" in tag
    if abs(dx_px) < tol_px and abs(dy_px) < tol_px:
        cv2.circle(disp_bgr, (cx, cy), 10, (0, 220, 0), 2, cv2.LINE_AA)
        cv2.putText(disp_bgr, "CENTER OK", (max(4, cx - 46), min(fh - 8, cy + 28)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 0), 1, cv2.LINE_AA)
        return
    # 箭頭指向置中方向（與 offset 相反），與實際馬達修正一致
    mx = int(-dx_px * 0.35)
    my = int(-dy_px * 0.35)
    col = (0, 200, 255) if clipped else (0, 255, 255)
    ax0, ay0 = (int(obj_cx), int(obj_cy)) if obj_cx is not None else (cx, cy)
    cv2.arrowedLine(disp_bgr, (ax0, ay0), (ax0 + mx, ay0 + my),
                    col, 2, tipLength=0.35, line_type=cv2.LINE_AA)
    hints = center_motor_hints(dx_px, dy_px, tol_px)
    if clipped:
        txt = "Auto-center: " + " ".join(hints) + " (edge clip)"
    else:
        txt = "Auto-center: " + " ".join(hints)
    cv2.putText(disp_bgr, txt, (8, fh - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                col, 1, cv2.LINE_AA)
