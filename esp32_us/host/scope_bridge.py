#!/usr/bin/env python3
"""
USB bridge for ESP32-Stepper-System2 (Microscope Control).

Serves the SAME web UI as the ESP32 (web/index.html) on this computer and forwards
the API calls to the ESP32 over the USB serial port, so no Wi-Fi is needed.

    python scope_bridge.py                  # auto-detect port, http://127.0.0.1:8000
    python scope_bridge.py --port COM15     # Windows
    python3 scope_bridge.py --port /dev/ttyUSB0 --bind 0.0.0.0   # Jetson, reachable from LAN

HTTP API (identical to the ESP32 Wi-Fi API, so the page works unchanged):
    /move?m=1..4&v=0..180   /estop?active=0|1   /motor4?enable=0|1   /led?enable=0|1   /status
Extra:
    /bridge   -> JSON with serial port / connection state

Requires: pyserial   (pip install pyserial)
Firmware: esp32_us/firmware (answers "PING" with "PONG ESP32-Stepper-System2 ...", "JSON" with the /status JSON).
Note: only one program can open the serial port. Close the CV5 app before running this bridge
(the Wi-Fi web UI keeps working either way).
"""
import argparse
import json
import os
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import serial
import serial.tools.list_ports

HERE = os.path.dirname(os.path.abspath(__file__))
INDEX_HTML = os.path.join(HERE, "web", "index.html")
KNOWN_USB_VIDS = {0x10C4, 0x1A86, 0x0403, 0x303A}  # CP210x, CH34x, FTDI, Espressif native USB
EMPTY_STATUS = {"xm": False, "xx": False, "ym": False, "yx": False, "zm": False, "zx": False,
                "t": 0, "h": 0, "therm": False}


def find_port():
    for p in serial.tools.list_ports.comports():
        if p.vid in KNOWN_USB_VIDS:
            return p.device
    return None


class SerialLink:
    """Thread-safe request/response over the ESP32 USB serial port, with auto-reconnect."""

    def __init__(self, port, baud=115200, timeout=0.5):
        self.port_arg, self.baud, self.timeout = port, baud, timeout
        self.port = None
        self.ser = None
        self.lock = threading.Lock()
        self.last_error = ""

    # -- connection --
    def _open(self):
        port = self.port_arg or find_port()
        if not port:
            raise serial.SerialException("no ESP32 USB serial port found")
        s = serial.Serial()
        s.port, s.baudrate, s.timeout = port, self.baud, self.timeout
        # Keep DTR/RTS released so opening the port does not reset the ESP32
        s.dtr = False
        s.rts = False
        s.open()
        self.ser, self.port = s, port
        time.sleep(0.2)
        s.reset_input_buffer()
        # The board may still reboot on open on some systems: retry PING for ~4 s
        for _ in range(8):
            try:
                if self._xfer("PING").startswith("PONG"):
                    return
            except serial.SerialException:
                pass
            time.sleep(0.5)
            s.reset_input_buffer()
        self.close()
        raise serial.SerialException(
            f"{port}: no PONG - is the USB-enabled firmware flashed?")

    def close(self):
        try:
            if self.ser:
                self.ser.close()
        finally:
            self.ser = None

    def _xfer(self, line):
        self.ser.write((line + "\n").encode())
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            raw = self.ser.readline()
            if not raw:
                continue
            resp = raw.decode(errors="replace").strip()
            # skip boot/debug noise; accept only protocol replies
            if resp.startswith(("OK", "ERR", "PONG", "{")):
                return resp
        raise serial.SerialException(f"timeout waiting for reply to {line!r}")

    def command(self, line):
        with self.lock:
            try:
                if self.ser is None:
                    self._open()
                resp = self._xfer(line)
                self.last_error = ""
                return resp
            except (serial.SerialException, OSError) as e:
                self.last_error = str(e)
                self.close()
                raise


class Bridge:
    def __init__(self, link, poll_s=0.1):
        self.link = link
        self.status = dict(EMPTY_STATUS)
        self.connected = False
        self.poll_s = poll_s
        threading.Thread(target=self._poll, daemon=True).start()

    def _poll(self):
        while True:
            try:
                self.status = json.loads(self.link.command("JSON"))
                self.connected = True
            except Exception:
                self.connected = False
                time.sleep(1.0)  # back off while unplugged
            time.sleep(self.poll_s)

    def send(self, line):
        return self.link.command(line)


def make_handler(bridge):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # keep the console quiet (UI polls every 50 ms)
            pass

        def _reply(self, code, body, ctype="text/plain"):
            data = body.encode() if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _cmd(self, line):
            try:
                resp = bridge.send(line)
                self._reply(200 if resp.startswith("OK") else 400, resp)
            except Exception as e:
                self._reply(503, f"ESP32 not connected: {e}")

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if u.path in ("/", "/index.html"):
                with open(INDEX_HTML, "rb") as f:
                    self._reply(200, f.read(), "text/html; charset=utf-8")
            elif u.path == "/status":
                self._reply(200, json.dumps(bridge.status), "application/json")
            elif u.path == "/move" and "m" in q and "v" in q:
                self._cmd(f"MOVE {int(q['m'])} {int(q['v'])}")
            elif u.path == "/estop" and "active" in q:
                self._cmd(f"ESTOP {1 if q['active'] == '1' else 0}")
            elif u.path == "/motor4" and "enable" in q:
                self._cmd(f"M4 {1 if q['enable'] == '1' else 0}")
            elif u.path == "/led" and "enable" in q:
                self._cmd(f"LED {1 if q['enable'] == '1' else 0}")
            elif u.path == "/bridge":
                self._reply(200, json.dumps({"connected": bridge.connected,
                                             "port": bridge.link.port,
                                             "error": bridge.link.last_error}),
                            "application/json")
            else:
                self._reply(404, "Not found: " + u.path)

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", help="serial port (default: auto-detect CP210x/CH34x)")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--bind", default="127.0.0.1", help="use 0.0.0.0 to allow other computers")
    ap.add_argument("--http-port", type=int, default=8000)
    ap.add_argument("--open", action="store_true", help="open the UI in a browser")
    a = ap.parse_args()

    link = SerialLink(a.port, a.baud)
    bridge = Bridge(link)
    srv = ThreadingHTTPServer((a.bind, a.http_port), make_handler(bridge))
    url = f"http://{'127.0.0.1' if a.bind == '0.0.0.0' else a.bind}:{a.http_port}/"
    print(f"Microscope Control (USB) -> {url}   serial: {a.port or 'auto'} @ {a.baud}")
    if a.open:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            link.command("STOP")
        except Exception:
            pass
        srv.server_close()


if __name__ == "__main__":
    main()
