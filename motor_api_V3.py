import serial
import time


class MotorControllerError(Exception):
    pass


class MegaController:
    VALID_AXES = {
        "V1", "V2", "V3",
        "V4", "V5", "V6"
    }

    def __init__(
        self,
        port="/dev/ttyUSB0",
        baudrate=115200,
        timeout=1.0,
    ):
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.ser = None

    # =========================
    # connect
    # =========================
    def connect(self):

        self.ser = serial.Serial(
            self.port,
            self.baudrate,
            timeout=self.timeout
        )

        time.sleep(3)
        self._drain()

    def disconnect(self):

        if self.ser and self.ser.is_open:
            self.ser.close()

    def _drain(self):

        while self.ser.in_waiting:
            line = (
                self.ser.readline()
                .decode(errors="ignore")
                .strip()
            )

            if line:
                print("[BOOT]", line)

    # =========================
    # send
    # =========================
    def _send(
        self,
        cmd,
        expect_prefix=None,
        timeout_sec=3
    ):

        print("[SEND]", cmd)

        self.ser.write(
            (cmd + "\n").encode()
        )

        self.ser.flush()

        deadline = time.time() + timeout_sec

        lines = []

        while time.time() < deadline:

            if self.ser.in_waiting:

                line = (
                    self.ser.readline()
                    .decode(errors="ignore")
                    .strip()
                )

                if not line:
                    continue

                print("[RECV]", line)

                lines.append(line)

                if line.startswith("ERR"):
                    raise MotorControllerError(line)

                if (
                    expect_prefix
                    and line.startswith(expect_prefix)
                ):
                    return line

        return lines

    # =========================
    # validate
    # =========================
    def _check_axis(self, axis):

        if axis not in self.VALID_AXES:
            raise ValueError(
                f"Invalid axis: {axis}"
            )

    # =========================
    # basic
    # =========================
    def status(self):

        return self._send(
            "STATUS",
            timeout_sec=2
        )

    def init(self):

        return self._send(
            "INIT",
            expect_prefix="OK"
        )

    def stop_all(self):

        return self._send(
            "STOPALL",
            expect_prefix="OK"
        )

    # =========================
    # motion
    # =========================
    def forward(self, axis):

        self._check_axis(axis)

        return self._send(
            f"FWD {axis}",
            expect_prefix="OK"
        )

    def reverse(self, axis):

        self._check_axis(axis)

        return self._send(
            f"REV {axis}",
            expect_prefix="OK"
        )

    def stop(self, axis):

        self._check_axis(axis)

        return self._send(
            f"STOP {axis}",
            expect_prefix="OK"
        )

    # =========================
    # speed
    # =========================
    def set_speed(
        self,
        axis,
        value
    ):

        self._check_axis(axis)

        return self._send(
            f"SPD {axis} {value}",
            expect_prefix="OK"
        )

    # =========================
    # steps
    # =========================
    def step(
        self,
        axis,
        steps,
        forward=True
    ):

        self._check_axis(axis)
        if steps <= 0:
            raise ValueError("steps must be > 0")

        if forward:
            self.forward(axis)
        else:
            self.reverse(axis)

        return self._send(
            f"STEP {axis} {steps}",
            expect_prefix="OK"
        )

    def ramp_step(
        self,
        axis,
        steps,
        target_delay_us,
        ramp_steps=0,
        start_delay_us=None,
        forward=True
    ):
        self._check_axis(axis)
        if target_delay_us < 50:
            raise ValueError("target_delay_us must be >= 50")

        if ramp_steps <= 0:
            self.set_speed(axis, target_delay_us)
            return self.step(axis, steps, forward=forward)

        if start_delay_us is None:
            start_delay_us = min(target_delay_us * 4, 8000)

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

    def run_for(
        self,
        axis,
        seconds,
        delay_us=None,
        forward=True
    ):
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
# example
# =========================
if __name__ == "__main__":

    mc = MegaController(
        port="/dev/ttyACM0"
    )

    mc.connect()

    # 查狀態
    mc.status()

    # 初始化
    # mc.init()

    # V1 forward
    # mc.forward("V1")

    # V1 speed
    # mc.set_speed("V1", 300)

    # V1 step
    # mc.step("V1", 1000)

    # V4 一圈
    # mc.forward("V4")

    # V5 半圈
    # mc.step("V5", 2048)

    # V6 反轉一圈
    # mc.reverse("V6")

    # 停單軸
    # mc.stop("V4")

    # 全停
    # mc.stop_all()

    mc.disconnect()