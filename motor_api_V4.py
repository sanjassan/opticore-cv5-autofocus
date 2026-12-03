import serial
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


class MotorControllerError(Exception):
    pass


class MegaMotorController:
    VALID_AXES = {"V1", "V2", "V3", "V4", "V5", "V6", "V7"}

    def __init__(self, port="/dev/ttyUSB0", baudrate=115200, timeout=1.0):
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.ser = None

    def connect(self):
        port_to_try = self.port
        if port_to_try == "auto" or not os.path.exists(port_to_try):
            detected = find_arduino_port()
            if detected:
                if port_to_try != detected:
                    print(f"[INFO] Auto-detected Arduino Mega on {detected} (configured: {self.port})")
                port_to_try = detected
            elif port_to_try == "auto":
                port_to_try = "/dev/ttyUSB0" # Fallback default

        self.ser = serial.Serial(port_to_try, self.baudrate, timeout=self.timeout)
        time.sleep(3)
        self._drain()
        print(f"[INFO] Connected to Arduino Mega on {port_to_try}")

    def disconnect(self):
        if self.ser and self.ser.is_open:
            self.ser.close()
            print("[INFO] Disconnected")

    def _check_connected(self):
        if self.ser is None or not self.ser.is_open:
            raise MotorControllerError("Serial is not connected")

    def _check_axis(self, axis):
        if axis not in self.VALID_AXES:
            raise ValueError(f"Invalid axis: {axis}")

    def _drain(self):
        while self.ser.in_waiting:
            line = self.ser.readline().decode(errors="ignore").strip()
            if line:
                print("[BOOT]", line)

    def send_raw(self, cmd, timeout_sec=3):
        self._check_connected()

        print("[SEND]", cmd)
        self.ser.write((cmd + "\n").encode("utf-8"))
        self.ser.flush()

        lines = []
        deadline = time.time() + timeout_sec
        is_status_cmd = (cmd.strip().upper() == "STATUS")

        while time.time() < deadline:
            if self.ser.in_waiting:
                line = self.ser.readline().decode(errors="ignore").strip()
                if not line:
                    continue

                print("[RECV]", line)
                lines.append(line)

                if line.startswith("ERR"):
                    raise MotorControllerError(line)

                if not is_status_cmd:
                    if line.startswith("OK") or line.startswith("DONE"):
                        return lines
                else:
                    # STATUS command returns variable number of lines.
                    # Wait a tiny bit and return if no more bytes are incoming.
                    time.sleep(0.05)
                    if not self.ser.in_waiting and len(lines) >= 6:
                        return lines

        return lines

    def _send_expect_ok(self, cmd, timeout_sec=3):
        lines = self.send_raw(cmd, timeout_sec=timeout_sec)

        for line in lines:
            if line.startswith("ERR"):
                raise MotorControllerError(line)

        return lines

    # =========================
    # Basic
    # =========================
    def status(self):
        return self.send_raw("STATUS", timeout_sec=2)

    def init(self):
        return self._send_expect_ok("INIT")

    def stop_all(self):
        return self._send_expect_ok("STOPALL")

    # =========================
    # Direction control
    # =========================
    def forward(self, axis):
        self._check_axis(axis)
        return self._send_expect_ok(f"FWD {axis}")

    def reverse(self, axis):
        self._check_axis(axis)
        return self._send_expect_ok(f"REV {axis}")

    def stop(self, axis):
        self._check_axis(axis)
        return self._send_expect_ok(f"STOP {axis}")

    # =========================
    # Speed
    # V1/V2/V3/V7: >= 50
    # V4/V5/V6: Arduino accepts >= 500 but Unistep2 may not truly change runtime speed
    # =========================
    def set_speed(self, axis, value):
        self._check_axis(axis)

        if axis in {"V1", "V2", "V3", "V7"} and value < 50:
            raise ValueError("DM542 speed delay must be >= 50 us")

        if axis in {"V4", "V5", "V6"} and value < 500:
            raise ValueError("ULN2003 speed delay must be >= 500 us")

        return self._send_expect_ok(f"SPD {axis} {value}")

    # =========================
    # Step control
    # V1/V2/V3/V7: positive steps only in Arduino code
    # V4/V5/V6: can be positive or negative
    # =========================
    def step(self, axis, steps, forward=True):
        self._check_axis(axis)

        if steps <= 0:
            raise ValueError("steps must be > 0")

        if axis in {"V1", "V2", "V3", "V7"}:
            if forward:
                self.forward(axis)
            else:
                self.reverse(axis)
            return self._send_expect_ok(f"STEP {axis} {steps}")
        else:
            # For V4, V5, V6 (ULN2003), direction is handled by signing steps
            sign = 1 if forward else -1
            signed_steps = sign * steps
            return self._send_expect_ok(f"STEP {axis} {signed_steps}")

    def ramp_step(self, axis, steps, target_delay_us, ramp_steps=0, start_delay_us=None, forward=True):
        self._check_axis(axis)
        
        if axis in {"V1", "V2", "V3", "V7"} and target_delay_us < 50:
            raise ValueError("DM542 speed delay must be >= 50 us")
        if axis in {"V4", "V5", "V6"} and target_delay_us < 500:
            raise ValueError("ULN2003 speed delay must be >= 500 us")

        if ramp_steps <= 0:
            self.set_speed(axis, target_delay_us)
            return self.step(axis, steps, forward=forward)

        if start_delay_us is None:
            min_start = 1200 if axis in {"V4", "V5", "V6"} else 8000
            start_delay_us = min(target_delay_us * 4, min_start)

        ramp_steps = min(ramp_steps, steps // 2)

        ramp_intervals = max(4, ramp_steps // 50)
        for i in range(ramp_intervals):
            frac = (i + 1) / ramp_intervals
            delay = int(start_delay_us + (target_delay_us - start_delay_us) * frac)
            delay = max(delay, target_delay_us)
            partial = max(1, ramp_steps // ramp_intervals)
            self.set_speed(axis, delay)
            self.step(axis, partial, forward=forward)

        main_steps = steps - ramp_steps
        if main_steps > 0:
            self.set_speed(axis, target_delay_us)
            self.step(axis, main_steps, forward=forward)

    def run_for(self, axis, seconds, delay_us=None, forward=True):
        self._check_axis(axis)
        if delay_us is not None:
            self.set_speed(axis, delay_us)
        if forward:
            self.forward(axis)
        else:
            self.reverse(axis)
        time.sleep(max(float(seconds), 0.0))
        self.stop(axis)

    # =========================
    # Convenience
    # V4 and V6 sync behavior is handled inside Arduino:
    # FWD V4 or FWD V6 both move V4+V6
    # =========================
    def forward_v46(self):
        return self.forward("V4")

    def reverse_v46(self):
        return self.reverse("V4")

    def step_v46(self, steps):
        if steps == 0:
            raise ValueError("steps cannot be 0")
        return self.step("V4", steps)

    def stop_v46(self):
        return self.stop("V4")

    def wait_done(self, axes, timeout_sec=30):
        """
        axes: string or list, e.g. "V1" or ["V4", "V6"]
        """
        self._check_connected()

        if isinstance(axes, str):
            axes = [axes]

        targets = {f"DONE {axis}" for axis in axes}
        seen = set()

        deadline = time.time() + timeout_sec

        while time.time() < deadline:
            if self.ser.in_waiting:
                line = self.ser.readline().decode(errors="ignore").strip()
                if not line:
                    continue

                print("[RECV]", line)

                if line.startswith("ERR"):
                    raise MotorControllerError(line)

                if line in targets:
                    seen.add(line)

                if seen == targets:
                    return True

        raise MotorControllerError(f"Timeout waiting for {targets}, seen={seen}")


if __name__ == "__main__":
    mc = MegaMotorController("/dev/ttyACM0")

    try:
        mc.connect()

        # 查看模式與全部狀態
        mc.status()

        # 注意：A5 必須切到 REMOTE，除了 STATUS/STOPALL 之外，這些才會成功
        # mc.init()

        # DM542
        # mc.set_speed("V1", 500)
        # mc.forward("V1")
        # time.sleep(2)
        # mc.stop("V1")

        # V7
        # mc.set_speed("V7", 300)
        # mc.step("V7", 1000)
        # mc.wait_done("V7")

        # V4+V6 同步
        # mc.forward_v46()
        # mc.wait_done(["V4", "V6"])

        # V5 單獨
        # mc.step("V5", 2048)
        # mc.wait_done("V5")

        # 全停，任何模式都可用
        # mc.stop_all()

    finally:
        mc.disconnect()