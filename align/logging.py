"""偵測/置中/daemon 診斷日誌。"""

import datetime
import os
import time

_PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DET_LOG_DIR = os.path.join(_PKG_ROOT, "_detection_logs")
DAEMON_LOG_DIR = os.path.join(_PKG_ROOT, "_daemon_logs")
UI_LOG_DIR = os.path.join(_PKG_ROOT, "_ui_logs")
_SESSION_T0 = time.perf_counter()


def det_log(msg: str):
    try:
        os.makedirs(DET_LOG_DIR, exist_ok=True)
        ts = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
        with open(os.path.join(DET_LOG_DIR, "det_latest.log"), "a", encoding="utf-8") as f:
            f.write(f"{ts}  {msg}\n")
    except Exception:
        pass


def log_session_start(*, python: str = "", preload_mode: str = "", extra: str = ""):
    """每次啟動寫入分隔線與啟動資訊(含自 process 起的秒數)。"""
    try:
        os.makedirs(DET_LOG_DIR, exist_ok=True)
        now = datetime.datetime.now()
        elapsed = time.perf_counter() - _SESSION_T0
        path = os.path.join(DET_LOG_DIR, "det_latest.log")
        with open(path, "a", encoding="utf-8") as f:
            f.write(
                f"\n{'='*72}\n"
                f"{now.strftime('%Y-%m-%d %H:%M:%S')}  SESSION START  "
                f"bootstrap={elapsed:.3f}s  preload={preload_mode or '?'}\n"
            )
            if python:
                f.write(f"  python={python}\n")
            if extra:
                f.write(f"  {extra}\n")
    except Exception:
        pass


def daemon_log(msg: str):
    """cv5 model daemon 專用紀錄（含 center_cal 探針）。"""
    try:
        os.makedirs(DAEMON_LOG_DIR, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        with open(os.path.join(DAEMON_LOG_DIR, "daemon_latest.log"), "a", encoding="utf-8") as f:
            f.write(f"{ts}  {msg}\n")
    except Exception:
        pass


def combined_daemon_log(msg: str):
    """同時寫入 daemon 紀錄檔與 stdout。"""
    print(msg, flush=True)
    daemon_log(msg)


def daemon_session_start(*, pid: int = 0, extra: str = ""):
    try:
        os.makedirs(DAEMON_LOG_DIR, exist_ok=True)
        now = datetime.datetime.now()
        path = os.path.join(DAEMON_LOG_DIR, "daemon_latest.log")
        with open(path, "a", encoding="utf-8") as f:
            f.write(
                f"\n{'='*72}\n"
                f"{now.strftime('%Y-%m-%d %H:%M:%S')}  DAEMON START  pid={pid or os.getpid()}\n"
            )
            if extra:
                f.write(f"  {extra}\n")
    except Exception:
        pass


def ui_log(msg: str):
    """UI 按鈕/畫面模式操作紀錄（人讀）。"""
    try:
        os.makedirs(UI_LOG_DIR, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        with open(os.path.join(UI_LOG_DIR, "ui_latest.log"), "a", encoding="utf-8") as f:
            f.write(f"{ts}  {msg}\n")
    except Exception:
        pass


def ui_action(event: dict) -> None:
    """UI 操作 JSONL（一行一筆，含畫面狀態）。"""
    try:
        import json
        os.makedirs(UI_LOG_DIR, exist_ok=True)
        row = dict(event)
        row.setdefault("ts", datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        with open(os.path.join(UI_LOG_DIR, "ui_actions.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        btn = row.get("btn", "?")
        vm = row.get("view_mode", "?")
        ui_log(f"[{btn}] view={vm} deskew={row.get('show_deskew')} "
               f"roi_only={row.get('show_roi_only')} live={row.get('live_match')} "
               f"overlay={row.get('has_overlay')}")
    except Exception:
        pass
