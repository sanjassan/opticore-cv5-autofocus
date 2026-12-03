"""Anchor 追蹤 (ByteTrack / IoU)。"""

from align.logging import det_log as _det_log

class AnchorByteTracker:
    """ByteTrack 錨點追蹤(Kalman + 高低分關聯);需 pip install cjm-byte-track。"""
    IOU_MIN = 0.18

    def __init__(self):
        self.track_id = 0
        self._last_tid: int | None = None
        self._last_label: str | None = None
        self._bt = None
        try:
            from cjm_byte_track.core import BYTETracker
            self._bt = BYTETracker(
                track_thresh=0.22, track_buffer=30,
                match_thresh=0.75, frame_rate=15)
            _det_log("TRACK ByteTrack ready")
        except Exception as e:
            _det_log(f"TRACK ByteTrack unavailable ({e}) — fallback IoU")

    def reset(self):
        self._last_tid = None
        self._last_label = None
        if self._bt is not None:
            try:
                from cjm_byte_track.core import BYTETracker
                self._bt = BYTETracker(
                    track_thresh=0.22, track_buffer=30,
                    match_thresh=0.75, frame_rate=15)
            except Exception:
                pass

    @staticmethod
    def _iou(a, b) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0:
            return 0.0
        area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
        area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
        return inter / (area_a + area_b - inter)

    def pick(self, candidates: list, fw: int, fh: int) -> tuple | None:
        """candidates: [(area, x1,y1,x2,y2, conf, label), ...]"""
        if not candidates:
            return None
        if self._bt is None:
            return AnchorIoUTracker().pick(candidates)
        import numpy as np
        dets = np.array(
            [[c[1], c[2], c[3], c[4], c[5]] for c in candidates],
            dtype=np.float32)
        if dets.size == 0:
            return None
        try:
            online = self._bt.update(dets, img_info=(int(fh), int(fw)),
                                     img_size=(int(fh), int(fw)))
        except Exception as e:
            _det_log(f"TRACK ByteTrack error {e}")
            return AnchorIoUTracker().pick(candidates)
        if not online:
            return None
        scored = []
        for tr in online:
            tlbr = tr.tlbr
            tid = int(tr.track_id)
            bb = (float(tlbr[0]), float(tlbr[1]), float(tlbr[2]), float(tlbr[3]))
            best_c = None
            best_iou = 0.0
            for c in candidates:
                iou = self._iou(bb, tuple(c[1:5]))
                if iou > best_iou:
                    best_iou = iou
                    best_c = c
            if best_c is None or best_iou < self.IOU_MIN:
                continue
            bonus = 1.25 if self._last_tid is not None and tid == self._last_tid else 1.0
            if self._last_label and best_c[6] == self._last_label:
                bonus *= 1.1
            scored.append((best_iou * bonus, tid, best_c))
        if not scored:
            best = max(candidates, key=lambda t: t[0])
            self.track_id += 1
            self._last_tid = self.track_id
            self._last_label = best[6]
            _det_log(f"TRACK new id={self.track_id} {best[6]} (no BT match)")
            return best
        scored.sort(key=lambda t: (-t[2][0], -t[0]))
        _, tid, best = scored[0]
        if self._last_tid is not None and tid != self._last_tid:
            _det_log(f"TRACK ByteTrack id={tid} was={self._last_tid} {best[6]}")
        self.track_id = tid
        self._last_tid = tid
        self._last_label = best[6]
        return best

    def annotate_pick(self, pick, fw: int, fh: int, candidates=None) -> None:
        """選框已定為最大 nmos；僅同步 ByteTrack id 供 [id=N] 顯示。"""
        if self._bt is None or pick is None:
            return
        import numpy as np
        cands = candidates if candidates else [pick]
        dets = np.array(
            [[c[1], c[2], c[3], c[4], c[5]] for c in cands],
            dtype=np.float32)
        if dets.size == 0:
            return
        try:
            online = self._bt.update(dets, img_info=(int(fh), int(fw)),
                                     img_size=(int(fh), int(fw)))
        except Exception as e:
            _det_log(f"TRACK annotate error {e}")
            return
        if not online:
            return
        bb = tuple(float(v) for v in pick[1:5])
        best_tid, best_iou = None, 0.0
        for tr in online:
            tlbr = tr.tlbr
            tbb = (float(tlbr[0]), float(tlbr[1]), float(tlbr[2]), float(tlbr[3]))
            iou = self._iou(bb, tbb)
            if iou > best_iou:
                best_iou, best_tid = iou, int(tr.track_id)
        if best_tid is None or best_iou < self.IOU_MIN:
            return
        label = pick[6]
        if self._last_tid is not None and best_tid != self._last_tid:
            _det_log(f"TRACK annotate id={best_tid} was={self._last_tid} {label}")
        self.track_id = best_tid
        self._last_tid = best_tid
        self._last_label = label


class AnchorIoUTracker:
    """輕量 IoU 追蹤(概念同 ByteTrack 的 ID 維持,但無卡爾曼/無額外套件)。
    每幀在 nmos/dienumber 候選中,優先選與上一幀重疊最高者,避免馬達移動後跳到隔壁 die。"""
    IOU_MIN = 0.22
    LOST_MAX = 10

    def __init__(self):
        self.track_id = 0
        self._bbox: tuple[float, float, float, float] | None = None
        self._label: str | None = None
        self._lost = 0

    @staticmethod
    def _iou(a, b) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0:
            return 0.0
        area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
        area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
        return inter / (area_a + area_b - inter)

    def reset(self):
        self._bbox = None
        self._label = None
        self._lost = 0

    def pick(self, candidates: list) -> tuple | None:
        """candidates: [(area, x1,y1,x2,y2, conf, label), ...]"""
        if not candidates:
            self._lost += 1
            if self._lost > self.LOST_MAX:
                self.reset()
            return None
        if self._bbox is None:
            best = max(candidates, key=lambda t: t[0])
            self.track_id += 1
            self._bbox = tuple(best[1:5])
            self._label = best[6]
            self._lost = 0
            _det_log(f"TRACK new id={self.track_id} {best[6]} area={best[0]:.0f}")
            return best
        scored = []
        for c in candidates:
            bb = tuple(c[1:5])
            iou = self._iou(self._bbox, bb)
            bonus = 1.0 if (self._label is None or c[6] == self._label) else 0.65
            scored.append((iou * bonus, iou, c))
        area_max = max(c[0] for c in candidates)
        scored.sort(key=lambda t: (-t[2][0], -t[0]))
        best_iou_s, iou, best = scored[0]
        if iou >= self.IOU_MIN or best[0] >= area_max * 0.92:
            self._bbox = tuple(best[1:5])
            self._label = best[6]
            self._lost = 0
            if iou < self.IOU_MIN:
                _det_log(f"TRACK id={self.track_id} keep by area (iou={iou:.2f}) {best[6]}")
            return best
        self._lost += 1
        if self._lost <= 2:
            _det_log(f"TRACK id={self.track_id} low iou={iou:.2f} lost={self._lost} — hold")
            return None
        best = max(candidates, key=lambda t: t[0])
        self.track_id += 1
        self._bbox = tuple(best[1:5])
        self._label = best[6]
        self._lost = 0
        _det_log(f"TRACK re-acquire id={self.track_id} {best[6]} (was iou={iou:.2f})")
        return best

    def annotate_pick(self, pick) -> None:
        if pick is None:
            return
        self._bbox = tuple(pick[1:5])
        self._label = pick[6]
        self._lost = 0

