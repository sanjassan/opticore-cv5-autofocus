"""顯微鏡主畫面渲染(從 microscope_ui._render 抽出)。"""


def render_camera_frame(app, frame, stats):
    """繪製相機畫面、deskew、偵測 overlay 到 app.canvas。回傳是否成功繪製。"""
    from align.config import SETTINGS, sync_roi_for_frame, yellow_roi_rect
    from wafer_align import deskew_yellow_region

    try:
        import cv2
        from PIL import Image, ImageTk
        src = frame
        frame = src.copy() if src is not None else frame
        orig_fh, orig_fw = frame.shape[:2]

        panel = getattr(app, "_wa_panel", None)
        if panel is not None and (
            getattr(panel, "_live_match", False)
            or getattr(panel, "_det_state", None) == "running"
        ):
            from wafer_align import SETTINGS as _SET
            if _SET.get("deskew_auto_angle", True):
                ov0 = getattr(panel, "_match_overlay", None)
                if ov0 is None and getattr(app, "_overlay_hold", None) is not None:
                    ov0 = app._overlay_hold
                app._feed_deskew_from_overlay(ov0)

        deskew_ang = app._deskew.peek_angle() if app._show_deskew else None

        if orig_fw > 0 and orig_fh > 0:
            sync_roi_for_frame(orig_fw, orig_fh)
            new_asp = orig_fw / orig_fh
            if abs(new_asp - app._cam_aspect) > 0.01 and not app._show_deskew:
                app._cam_aspect = new_asp
                app._cam_frame.event_generate("<Configure>")

        roi_c = SETTINGS.get("roi_center") or [991, 557]
        roi_ref = SETTINGS.get("roi_ref") or [1920, 1080]
        roi_x0, roi_y0, roi_rw, roi_rh = yellow_roi_rect(
            orig_fw, orig_fh, roi_c[0], roi_c[1], roi_ref[0], roi_ref[1])
        roi_off_x, roi_off_y = 0, 0
        pre_deskew_fw, pre_deskew_fh = orig_fw, orig_fh
        deskew_crop_x, deskew_crop_y = 0, 0

        if deskew_ang is not None:
            # 3b: 旋轉後取黃框區域(與偵測 overlay 座標系一致)
            frame, roi_x0, roi_y0 = deskew_yellow_region(
                frame, deskew_ang, roi_c[0], roi_c[1], roi_ref[0], roi_ref[1])
            if frame is None:
                deskew_ang = None
            else:
                roi_off_x, roi_off_y = roi_x0, roi_y0
                deskew_crop_x, deskew_crop_y = roi_x0, roi_y0
                roi_rw, roi_rh = frame.shape[1], frame.shape[0]
                if app._show_deskew and app._cam_aspect > 0:
                    app._cam_aspect = frame.shape[1] / max(1, frame.shape[0])
        elif app._show_roi_only:
            frame = frame[roi_y0:roi_y0 + roi_rh, roi_x0:roi_x0 + roi_rw].copy()
            roi_off_x, roi_off_y = roi_x0, roi_y0
        fh, fw = frame.shape[:2]

        cw = app.canvas.winfo_width()
        ch = app.canvas.winfo_height()
        if cw < 2 or ch < 2:
            return False

        import time as _time
        meas = getattr(app, "_measure_overlay", None)
        meas_active = (
            meas is not None
            and _time.time() < float(getattr(app, "_measure_overlay_until", 0))
        )

        scale = min(cw / fw, ch / fh)
        tw = max(1, int(fw * scale))
        th = max(1, int(fh * scale))
        if tw != fw or th != fh:
            frame = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)
        pad_x0 = pad_y0 = 0
        if tw < cw or th < ch:
            import numpy as np
            pad = np.full((ch, cw, 3), 15, dtype=np.uint8)
            pad_x0 = (cw - tw) // 2
            pad_y0 = (ch - th) // 2
            pad[pad_y0:pad_y0 + th, pad_x0:pad_x0 + tw] = frame
            frame = pad

        ccx, ccy = cw // 2, ch // 2
        cv2.line(frame, (ccx - 22, ccy), (ccx + 22, ccy), (0, 220, 255), 1, cv2.LINE_AA)
        cv2.line(frame, (ccx, ccy - 22), (ccx, ccy + 22), (0, 220, 255), 1, cv2.LINE_AA)
        cv2.circle(frame, (ccx, ccy), 4, (0, 220, 255), 1, cv2.LINE_AA)

        if not app._show_roi_only and not deskew_ang:
            sx = tw / orig_fw
            sy = th / orig_fh
            disp_roi_x0 = pad_x0 + int(roi_x0 * sx)
            disp_roi_y0 = pad_y0 + int(roi_y0 * sy)
            disp_roi_x1 = pad_x0 + int((roi_x0 + roi_rw) * sx)
            disp_roi_y1 = pad_y0 + int((roi_y0 + roi_rh) * sy)
            cv2.rectangle(frame, (disp_roi_x0, disp_roi_y0),
                          (disp_roi_x1, disp_roi_y1), (0, 220, 255), 2)
            cv2.putText(frame, f"ROI {roi_rw}x{roi_rh}",
                        (max(4, disp_roi_x0 + 4), max(16, disp_roi_y0 + 16)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1, cv2.LINE_AA)
        elif deskew_ang is not None and not app._show_roi_only:
            cv2.putText(frame, f"deskew {deskew_ang:+.1f} deg",
                        (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 1, cv2.LINE_AA)

        panel = getattr(app, "_wa_panel", None)
        draw_overlay = False
        if panel is not None:
            det_running = getattr(panel, "_det_state", None) == "running"
            draw_overlay = bool(getattr(panel, "_live_match", False)) or det_running
        if draw_overlay:
            ov = getattr(panel, "_match_overlay", None)
            import time as _time
            from align.overlay import CENTER_STATUS
            hold_secs = 3.0 if CENTER_STATUS.get("active") else 1.2
            if ov is not None:
                app._overlay_hold = ov
                app._overlay_hold_until = _time.time() + hold_secs
            elif _time.time() < getattr(app, "_overlay_hold_until", 0):
                ov = app._overlay_hold
            if ov is not None:
                _draw_detection_overlay(
                    app, frame, ov, deskew_ang, pre_deskew_fw, pre_deskew_fh,
                    deskew_crop_x, deskew_crop_y, roi_off_x, roi_off_y,
                    roi_x0, roi_y0, roi_rw, roi_rh, fw, fh, tw, ccx, ccy,
                    pad_x0, pad_y0)

        if meas_active:
            mh, mw = meas.shape[:2]
            if mw > 0 and mh > 0:
                if mw != fw or mh != fh:
                    meas = cv2.resize(meas, (fw, fh), interpolation=cv2.INTER_AREA)
                meas_disp = cv2.resize(meas, (tw, th), interpolation=cv2.INTER_AREA)
                y0, y1 = pad_y0, pad_y0 + th
                x0, x1 = pad_x0, pad_x0 + tw
                roi = frame[y0:y1, x0:x1]
                if roi.shape[:2] == meas_disp.shape[:2]:
                    frame[y0:y1, x0:x1] = cv2.addWeighted(
                        roi, 0.45, meas_disp, 0.55, 0)

        try:
            from align.overlay import draw_center_status_banner
            draw_center_status_banner(frame)
        except Exception:
            pass

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        if app._canvas_image_id is None:
            app._canvas_image_id = app.canvas.create_image(
                cw // 2, ch // 2, anchor="center", image=photo)
        else:
            app.canvas.coords(app._canvas_image_id, cw // 2, ch // 2)
            app.canvas.itemconfig(app._canvas_image_id, image=photo)
        app.canvas.image = photo
        return True
    except Exception as e:
        try:
            from align.logging import ui_log
            ui_log(f"[render] error: {e}")
        except Exception:
            pass
        return False


def _draw_detection_overlay(app, frame, ov, deskew_ang, pre_fw, pre_fh,
                            crop_x, crop_y, roi_off_x, roi_off_y,
                            roi_x0, roi_y0, roi_rw, roi_rh, fw, fh, tw, ccx, ccy,
                            pad_x0=0, pad_y0=0):
    import cv2
    import numpy as np
    from wafer_align import (
        _unpack_overlay, _display_label, deskew_map_point, deskew_map_aabb,
        draw_center_guide, anchor_centered_for_sub_overlay, SETTINGS as _SET,
        _draw_rotated_overlay, CENTER_STATUS,
    )
    try:
        import models_config as _mc
        overlay_ok = set(_mc.OVERLAY_CLASSES)
    except Exception:
        overlay_ok = {"nmos", "nmos_number", "xerror", "yerror", "dienumber"}

    parts = _unpack_overlay(ov)
    if parts is None:
        return
    dx_px, dy_px, score, label, bbox, sub_boxes, rot = parts
    show_subs = False
    col = (0, 255, 100) if score >= 0.25 else (0, 80, 200)
    disp_scale = tw / fw
    disp_lbl = _display_label(label)
    obj_cx = obj_cy = None
    guide_dx = dx_px * disp_scale
    guide_dy = dy_px * disp_scale
    if bbox is not None:
        ctx = None
        if deskew_ang is not None:
            ctx = {
                "mode": "deskew",
                "angle": float(deskew_ang),
                "frame_w": float(pre_fw),
                "frame_h": float(pre_fh),
                "crop_x0": float(crop_x),
                "crop_y0": float(crop_y),
                "view_w": float(fw),
                "view_h": float(fh),
            }
        if ctx is not None:
            bcx = (bbox[0] + bbox[2]) * 0.5
            bcy = (bbox[1] + bbox[3]) * 0.5
            mx, my = deskew_map_point(
                bcx, bcy, pre_fw, pre_fh, deskew_ang, crop_x, crop_y)
            obj_cx = pad_x0 + int(mx * disp_scale)
            obj_cy = pad_y0 + int(my * disp_scale)
        else:
            bcx = (bbox[0] + bbox[2]) * 0.5 - roi_off_x
            bcy = (bbox[1] + bbox[3]) * 0.5 - roi_off_y
            obj_cx = pad_x0 + int(bcx * disp_scale)
            obj_cy = pad_y0 + int(bcy * disp_scale)
        guide_dx = float(obj_cx - ccx)
        guide_dy = float(obj_cy - ccy)
    import time as _t
    _center_ok = (
        CENTER_STATUS.get("ok")
        or _t.time() < float(CENTER_STATUS.get("done_until", 0.0))
    )
    show_subs = bool(sub_boxes) and (
        _center_ok
        or anchor_centered_for_sub_overlay(guide_dx, guide_dy, label, tol_px=45.0)
    )
    draw_box = True
    out_of_roi = False
    if bbox is not None and deskew_ang is None:
        bcx = (bbox[0] + bbox[2]) * 0.5
        bcy = (bbox[1] + bbox[3]) * 0.5
        if not (roi_x0 <= bcx <= roi_x0 + roi_rw and roi_y0 <= bcy <= roi_y0 + roi_rh):
            out_of_roi = True
    box_col = col if not out_of_roi else (0, 180, 255)
    box_th = 2 if not out_of_roi else 1
    if bbox is None:
        th = frame.shape[0]
        cx_d = tw // 2 + int(dx_px * disp_scale)
        cy_d = th // 2 + int(dy_px * disp_scale)
        half = max(20, int(90 * disp_scale))
        cv2.rectangle(frame, (cx_d - half, cy_d - half), (cx_d + half, cy_d + half), col, 2)
        cv2.putText(frame, f"{label} {score:.2f}", (max(0, cx_d - half), max(12, cy_d - half - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    elif deskew_ang is not None:
        bx1, by1, bx2, by2 = deskew_map_aabb(
            bbox[0], bbox[1], bbox[2], bbox[3], pre_fw, pre_fh, deskew_ang, crop_x, crop_y)
        px1 = pad_x0 + int(bx1 * disp_scale)
        py1 = pad_y0 + int(by1 * disp_scale)
        px2 = pad_x0 + int(bx2 * disp_scale)
        py2 = pad_y0 + int(by2 * disp_scale)
        cv2.rectangle(frame, (px1, py1), (px2, py2), box_col, box_th)
        cv2.putText(frame, f"{disp_lbl} {score:.2f}", (max(0, px1), max(12, py1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_col, 1, cv2.LINE_AA)
        if rot is not None and rot[1] is not None and app._show_deskew:
            rpts = []
            for cx, cy in rot[1]:
                tx, ty = deskew_map_point(cx, cy, pre_fw, pre_fh, deskew_ang, crop_x, crop_y)
                rpts.append([pad_x0 + int(tx * disp_scale), pad_y0 + int(ty * disp_scale)])
            cv2.polylines(frame, [np.array(rpts, dtype=np.int32)], True, (0, 255, 255), 2, cv2.LINE_AA)
            rcx = int(sum(p[0] for p in rpts) / 4)
            rcy = int(sum(p[1] for p in rpts) / 4)
            r_ang = (deskew_ang if _SET.get("deskew_freeze_display") and deskew_ang is not None
                     else (rot[0] if rot[0] is not None else deskew_ang))
            cv2.putText(frame, f"{r_ang:+.1f}deg", (max(0, rcx - 30), max(12, rcy - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
        for sx1, sy1, sx2, sy2, sl, scf in (sub_boxes or ()):
            if not show_subs:
                continue
            sbx1, sby1, sbx2, sby2 = deskew_map_aabb(
                sx1, sy1, sx2, sy2, pre_fw, pre_fh, deskew_ang, crop_x, crop_y)
            cv2.rectangle(frame,
                          (pad_x0 + int(sbx1 * disp_scale), pad_y0 + int(sby1 * disp_scale)),
                          (pad_x0 + int(sbx2 * disp_scale), pad_y0 + int(sby2 * disp_scale)),
                          (255, 200, 0), 1)
    else:
        bx1 = pad_x0 + int((bbox[0] - roi_off_x) * disp_scale)
        by1 = pad_y0 + int((bbox[1] - roi_off_y) * disp_scale)
        bx2 = pad_x0 + int((bbox[2] - roi_off_x) * disp_scale)
        by2 = pad_y0 + int((bbox[3] - roi_off_y) * disp_scale)
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), box_col, box_th)
        cv2.putText(frame, f"{disp_lbl} {score:.2f}", (max(0, bx1), max(12, by1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_col, 1, cv2.LINE_AA)
        if rot is not None and app._show_deskew:
            _draw_rotated_overlay(frame, rot, roi_off_x, roi_off_y, disp_scale)
        for sx1, sy1, sx2, sy2, sl, scf in (sub_boxes or ()):
            if not show_subs or sl not in overlay_ok:
                continue
            cv2.rectangle(frame,
                          (pad_x0 + int((sx1 - roi_off_x) * disp_scale),
                           pad_y0 + int((sy1 - roi_off_y) * disp_scale)),
                          (pad_x0 + int((sx2 - roi_off_x) * disp_scale),
                           pad_y0 + int((sy2 - roi_off_y) * disp_scale)),
                          (255, 200, 0), 1)
    draw_center_guide(frame, guide_dx, guide_dy, ccx, ccy, label=label,
                      obj_cx=obj_cx, obj_cy=obj_cy, draw_frame_cross=False)
