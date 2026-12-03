import serial
import threading
import time
import os

def find_arduino_port():
    try:
        import serial.tools.list_ports
        ports = serial.tools.list_ports.comports()
        ARDUINO_VIDS = {9025, 6790, 1027, 4292} # Arduino, CH340, FTDI, CP210x
        candidates = []
        for p in ports:
            if p.vid in ARDUINO_VIDS:
                candidates.append(p.device)
                continue
            desc = p.description.lower()
            dev = p.device.lower()
            if any(k in desc for k in ["arduino", "ch340", "usb serial", "usb-serial"]):
                candidates.append(p.device)
                continue
            if "ttyusb" in dev or "ttyacm" in dev:
                candidates.append(p.device)
                continue
        if candidates:
            return candidates[0]
    except Exception:
        pass
    return None


class MegaController:
    VALID_AXES = {"V1", "V2", "V3", "V4", "V5"}

    def __init__(self, port="auto", baudrate=115200, timeout=0.1):
        port_to_try = port
        if port_to_try == "auto" or not os.path.exists(port_to_try):
            detected = find_arduino_port()
            if detected:
                if port_to_try != detected:
                    print(f"[INFO] Auto-detected Arduino Mega on {detected} (configured: {port})")
                port_to_try = detected
            elif port_to_try == "auto":
                port_to_try = "/dev/ttyUSB0" # Fallback default

        print(f"[INFO] Connecting to Arduino Mega on {port_to_try}...")
        self.ser = serial.Serial(port_to_try, baudrate, timeout=timeout)
        time.sleep(3)

        self.running = True
        self.callbacks = []

        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

    def add_event_callback(self, callback):
        self.callbacks.append(callback)

    def _emit(self, event):
        for cb in self.callbacks:
            cb(event)

    def _reader(self):
        while self.running:
            if self.ser.in_waiting:
                line = self.ser.readline().decode(errors="ignore").strip()
                if line:
                    print("[RX]", line)
                    self._parse(line)
            time.sleep(0.005)

    def _parse(self, line):
        parts = line.split()

        if not parts:
            return

        if parts[0] == "ERR":
            self._emit({"type": "ERROR", "raw": line})
            return

        if parts[0] == "OK":
            self._emit({"type": "OK", "raw": line})
            return

        if parts[0] == "MODE":
            self._emit({"type": "MODE", "mode": parts[1], "raw": line})
            return

        if parts[0] == "STATUS":
            self._emit({"type": "STATUS", "raw": line})
            return

        if parts[0] == "MPU":
            self._emit({"type": "MPU", "raw": line})
            return

        if parts[0] == "EVENT":
            if parts[1] == "LIMIT":
                self._emit({
                    "type": "LIMIT",
                    "pin": int(parts[2]),
                    "axis": parts[3],
                    "raw": line
                })
            elif parts[1] == "DONE":
                self._emit({
                    "type": "DONE",
                    "axis": parts[2],
                    "raw": line
                })
            elif parts[1] == "MODE":
                self._emit({
                    "type": "MODE",
                    "mode": parts[2],
                    "raw": line
                })
            elif parts[1] == "ESTOP":
                self._emit({
                    "type": "ESTOP",
                    "source": parts[2],
                    "raw": line
                })

    def _check_axis(self, axis):
        if axis not in self.VALID_AXES:
            raise ValueError("axis must be V1~V5")

    def send(self, cmd):
        print("[TX]", cmd)
        self.ser.write((cmd + "\n").encode())
        self.ser.flush()

    def status(self):
        self.send("STATUS")

    def init(self):
        self.send("INIT")

    def stop_all(self):
        self.send("STOPALL")

    def forward(self, axis):
        self._check_axis(axis)
        self.send(f"FWD {axis}")

    def reverse(self, axis):
        self._check_axis(axis)
        self.send(f"REV {axis}")

    def stop(self, axis):
        self._check_axis(axis)
        self.send(f"STOP {axis}")

    def speed(self, axis, delay_us):
        self._check_axis(axis)
        if delay_us < 50:
            raise ValueError("delay_us must be >= 50")
        self.send(f"SPD {axis} {delay_us}")

    def step(self, axis, steps):
        self._check_axis(axis)
        if steps <= 0:
            raise ValueError("steps must be > 0")
        self.send(f"STEP {axis} {steps}")

    def mpu_on(self):
        self.send("MPU ON")

    def mpu_off(self):
        self.send("MPU OFF")

    def mpu_status(self):
        self.send("MPU STATUS")

    def close(self):
        self.running = False
        time.sleep(0.2)
        self.ser.close()


if __name__ == "__main__":
    mega = MegaController("auto")

    def on_event(event):
        print("EVENT =", event)

    mega.add_event_callback(on_event)

    mega.status()

    # A5 要切到 Remote 才能控制馬達
    mega.speed("V1", 300)
    mega.forward("V1")
    time.sleep(2)
    mega.stop("V1")

    mega.step("V4", 1000)

    mega.mpu_on()
    time.sleep(5)
    mega.mpu_off()

    mega.stop_all()
    mega.close()