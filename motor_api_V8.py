import serial
import threading
import time


class SerialDevice:
    def __init__(self, port, baudrate=115200, timeout=0.1, name="device"):
        self.port = port
        self.name = name
        self.ser = serial.Serial(port, baudrate, timeout=timeout)

        time.sleep(2)

        self.running = True
        self.callbacks = []

        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

    def add_callback(self, callback):
        self.callbacks.append(callback)

    def _emit(self, data):
        for cb in self.callbacks:
            cb(data)

    def _reader(self):
        while self.running:
            if self.ser.in_waiting:
                line = self.ser.readline().decode(errors="ignore").strip()

                if line:
                    print(f"[{self.name} RX]", line)
                    self._emit({
                        "source": self.name,
                        "raw": line
                    })

            time.sleep(0.005)

    def send(self, cmd):
        print(f"[{self.name} TX]", cmd)
        self.ser.write((cmd + "\n").encode("utf-8"))
        self.ser.flush()

    def close(self):
        self.running = False
        time.sleep(0.2)
        self.ser.close()


class MotorArduino:
    VALID_AXES = {"V1", "V2", "V3", "V4", "V5"}

    def __init__(self, port="/dev/ttyUSB0"):
        self.dev = SerialDevice(port, name="MOTOR")

    def add_callback(self, callback):
        self.dev.add_callback(callback)

    def _check_axis(self, axis):
        if axis not in self.VALID_AXES:
            raise ValueError("axis must be V1~V5")

    def status(self):
        self.dev.send("STATUS")

    def init(self):
        self.dev.send("INIT")

    def stop_all(self):
        self.dev.send("STOPALL")

    def forward(self, axis):
        self._check_axis(axis)
        self.dev.send(f"FWD {axis}")

    def reverse(self, axis):
        self._check_axis(axis)
        self.dev.send(f"REV {axis}")

    def stop(self, axis):
        self._check_axis(axis)
        self.dev.send(f"STOP {axis}")

    def speed(self, axis, delay_us):
        self._check_axis(axis)

        if delay_us < 50:
            raise ValueError("delay_us must be >= 50")

        self.dev.send(f"SPD {axis} {delay_us}")

    def step(self, axis, steps):
        self._check_axis(axis)

        if steps <= 0:
            raise ValueError("steps must be > 0")

        self.dev.send(f"STEP {axis} {steps}")

    def close(self):
        self.dev.close()


class MPUArduino:
    def __init__(self, port="/dev/ttyACM0"):
        self.dev = SerialDevice(port, name="MPU")

    def add_callback(self, callback):
        self.dev.add_callback(callback)

    def on(self):
        self.dev.send("MPU ON")

    def off(self):
        self.dev.send("MPU OFF")

    def status(self):
        self.dev.send("MPU STATUS")

    def close(self):
        self.dev.close()


# =========================
# Example
# =========================
if __name__ == "__main__":

    motor = MotorArduino("/dev/ttyUSB0")
    mpu = MPUArduino("/dev/ttyACM0")

    def handle_motor(data):
        line = data["raw"]

        if line.startswith("EVENT LIMIT"):
            print("馬達限位觸發:", line)

        elif line.startswith("EVENT DONE"):
            print("馬達完成:", line)

        elif line.startswith("ERR"):
            print("馬達錯誤:", line)

    def handle_mpu(data):
        line = data["raw"]

        if line.startswith("MPU "):
            print("MPU資料:", line)

    motor.add_callback(handle_motor)
    mpu.add_callback(handle_mpu)

    try:
        motor.status()
        mpu.status()

        # A5 必須切到 Remote，馬達指令才會動
        motor.speed("V1", 300)
        motor.forward("V1")
        time.sleep(2)
        motor.stop("V1")

        # 開啟 MPU 資料
        mpu.on()
        time.sleep(5)
        mpu.off()

        motor.stop_all()

    finally:
        motor.close()
        mpu.close()
