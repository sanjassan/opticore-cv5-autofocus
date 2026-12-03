import serial
import time


class MotorControllerError(Exception):
    pass


class MultiMotorController:
    VALID_AXES = {"V1", "V2", "V3"}

    def __init__(self, port="/dev/ttyACM0", baudrate=115200, timeout=1.0):
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.ser = None

    def connect(self):
        self.ser = serial.Serial(self.port, self.baudrate, timeout=self.timeout)
        time.sleep(3)
        self._drain()
        print("[INFO] Arduino connected")

    def disconnect(self):
        if self.ser and self.ser.is_open:
            self.ser.close()
            print("[INFO] Arduino disconnected")

    def _check_connected(self):
        if self.ser is None or not self.ser.is_open:
            raise MotorControllerError("Arduino serial is not connected")

    def _check_axis(self, axis):
        if axis not in self.VALID_AXES:
            raise ValueError(f"Invalid axis: {axis}. Use V1, V2, or V3")

    def _drain(self):
        while self.ser.in_waiting:
            line = self.ser.readline().decode(errors="ignore").strip()
            if line:
                print("[BOOT]", line)

    def _send(self, cmd, expect_prefix="OK", timeout_sec=3):
        self._check_connected()

        print("[SEND]", cmd)
        self.ser.write((cmd + "\n").encode("utf-8"))
        self.ser.flush()

        deadline = time.time() + timeout_sec
        last_line = ""

        while time.time() < deadline:
            if self.ser.in_waiting:
                line = self.ser.readline().decode(errors="ignore").strip()
                if not line:
                    continue

                print("[RECV]", line)
                last_line = line

                if line.startswith("ERR"):
                    raise MotorControllerError(line)

                if expect_prefix is None:
                    return line

                if line.startswith(expect_prefix):
                    return line

        raise MotorControllerError(
            f"No valid response for command '{cmd}', last='{last_line}'"
        )

    # =====================
    # Basic commands
    # =====================
    def init_all(self):
        return self._send("INIT", expect_prefix="OK")

    def stop_all_v(self):
        return self._send("STOPV", expect_prefix="OK")

    def status(self, timeout_sec=2):
        self._check_connected()

        print("[SEND] STATUS")
        self.ser.write(b"STATUS\n")
        self.ser.flush()

        lines = []
        deadline = time.time() + timeout_sec

        while time.time() < deadline and len(lines) < 3:
            if self.ser.in_waiting:
                line = self.ser.readline().decode(errors="ignore").strip()
                if line:
                    print("[RECV]", line)

                    if line.startswith("ERR"):
                        raise MotorControllerError(line)

                    if line.startswith("STATUS"):
                        lines.append(line)

        return lines

    # =====================
    # Motor commands
    # =====================
    def set_speed(self, axis, delay_us):
        self._check_axis(axis)

        if delay_us < 50:
            raise ValueError("delay_us must be >= 50")

        return self._send(f"SPD {axis} {delay_us}", expect_prefix="OK")

    def forward(self, axis):
        self._check_axis(axis)
        return self._send(f"FWD {axis}", expect_prefix="OK")

    def reverse(self, axis):
        self._check_axis(axis)
        return self._send(f"REV {axis}", expect_prefix="OK")

    def stop(self, axis):
        self._check_axis(axis)
        return self._send(f"STOP {axis}", expect_prefix="OK")

    def step(self, axis, steps):
        self._check_axis(axis)

        if steps <= 0:
            raise ValueError("steps must be > 0")

        return self._send(f"STEP {axis} {steps}", expect_prefix="OK")

    def wait_done(self, axis, timeout_sec=30):
        self._check_axis(axis)
        self._check_connected()

        target_msg = f"DONE {axis}"
        deadline = time.time() + timeout_sec

        while time.time() < deadline:
            if self.ser.in_waiting:
                line = self.ser.readline().decode(errors="ignore").strip()
                if line:
                    print("[RECV]", line)

                    if line.startswith("ERR"):
                        raise MotorControllerError(line)

                    if line == target_msg:
                        return line

        raise MotorControllerError(f"Timeout waiting for {target_msg}")


# =====================
# Example usage
# =====================
if __name__ == "__main__":
    mc = VAxisController(port="/dev/ttyACM0")

    try:
        mc.connect()

        mc.init_all()
        mc.status()

        mc.set_speed("V1", 500)
        mc.forward("V1")
        time.sleep(2)
        mc.stop("V1")

        mc.set_speed("V2", 300)
        mc.reverse("V2")
        time.sleep(1)
        mc.stop("V2")

        mc.set_speed("V3", 500)
        mc.step("V3", 1000)
        mc.wait_done("V3")

        mc.status()

    finally:
        mc.disconnect()
