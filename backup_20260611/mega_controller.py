import serial
import time
import threading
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

class MegaController:
    VALID_AXES = {"V1", "V2", "V3", "V4", "V5", "V6", "V7"}

    def __init__(self, port="auto", baudrate=115200, timeout=1.0):
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        
        self.ser = None
        self._callbacks = []
        self._response_lines = []
        self._running = False

        # MPU hardware fault detected at startup (e.g. ERR MPU WAKE 4)
        self.mpu_hw_error: bool = False
        self.mpu_hw_error_msg: str = ""

        # Thread locks
        self._send_lock = threading.Lock()
        self._response_lock = threading.Lock()
        self._response_event = threading.Event()
        
        # Automatically connect on initialization (as used in V6)
        self.connect()

    def connect(self):
        if self.ser and self.ser.is_open:
            return
            
        port_to_try = self.port
        if port_to_try == "auto" or not os.path.exists(port_to_try):
            detected = find_arduino_port()
            if detected:
                if port_to_try != detected:
                    print(f"[INFO] Auto-detected Arduino Mega on {detected} (configured: {self.port})")
                port_to_try = detected
            elif port_to_try == "auto":
                port_to_try = "/dev/ttyUSB0" # Fallback default

        print(f"[INFO] Connecting to Arduino Mega on {port_to_try}...")
        try:
            self.ser = serial.Serial(port_to_try, self.baudrate, timeout=self.timeout)
            # Wait for Arduino bootloader reset
            time.sleep(3)
            self._running = True
            
            # Start background reader thread
            self._reader_thread = threading.Thread(target=self._read_loop, daemon=True)
            self._reader_thread.start()
            
            self._drain()
            print("[INFO] Connected successfully & Background reader started.")
        except Exception as e:
            raise MotorControllerError(f"Failed to connect to {port_to_try}: {e}")

    def close(self):
        """Close connection and stop reading thread."""
        self.disconnect()

    def disconnect(self):
        self._running = False
        if self.ser and self.ser.is_open:
            self.ser.close()
            print("[INFO] Serial connection closed.")
        self.ser = None

    def add_event_callback(self, callback):
        if callback not in self._callbacks:
            self._callbacks.append(callback)

    def remove_event_callback(self, callback):
        if callback in self._callbacks:
            self._callbacks.remove(callback)

    def _drain(self):
        # Allow background thread to read any initial buffer
        time.sleep(0.5)
        with self._response_lock:
            self._response_lines.clear()
            self._response_event.clear()

    def _read_loop(self):
        while self._running:
            try:
                if not self.ser or not self.ser.is_open:
                    time.sleep(0.1)
                    continue
                
                line_bytes = self.ser.readline()
                if not line_bytes:
                    continue
                
                line = line_bytes.decode(errors="ignore").strip()
                if not line:
                    continue
                
                print("[RECV]", line)

                # Detect MPU hardware fault at startup so UI can disable the toggle
                if line.startswith("ERR MPU"):
                    self.mpu_hw_error = True
                    self.mpu_hw_error_msg = line
                
                event = self._parse(line)
                
                # If parsed as an event, dispatch to callbacks
                if event:
                    for cb in self._callbacks:
                        try:
                            cb(event)
                        except Exception as e:
                            print(f"[ERROR] Callback execution failed: {e}")
                
                # Append to response lines for command synchronization (excluding async telemetry/event lines)
                is_async = line.startswith("MPU") or line.startswith("EVENT") or line.startswith("LIMIT") or line.startswith("DONE")
                if not is_async:
                    with self._response_lock:
                        self._response_lines.append(line)
                        self._response_event.set()
                    
            except Exception as e:
                if self._running:
                    print(f"[WARNING] Serial read loop error: {e}")
                break

    def _parse(self, line):
        parts = line.split()
        if not parts:
            return None

        event = None

        # 1. New V7 format (starting with "EVENT")
        if parts[0] == "EVENT" and len(parts) >= 3:
            sub = parts[1]
            if sub == "LIMIT" and len(parts) >= 4:
                # EVENT LIMIT <pin> <axis>
                event = {
                    "type": "LIMIT",
                    "pin": int(parts[2]),
                    "axis": parts[3],
                    "raw": line
                }
            elif sub == "DONE":
                # EVENT DONE <axis>
                event = {
                    "type": "DONE",
                    "axis": parts[2],
                    "raw": line
                }
            elif sub == "MODE":
                # EVENT MODE <mode>
                event = {
                    "type": "MODE",
                    "mode": parts[2],
                    "raw": line
                }
            elif sub == "ESTOP":
                # EVENT ESTOP <source>
                event = {
                    "type": "ESTOP",
                    "source": parts[2],
                    "raw": line
                }
        
        # 2. General parsing for other patterns
        elif parts[0] == "ERR" or parts[0] == "ERROR":
            msg = line.split(maxsplit=1)[1] if len(parts) > 1 else line
            event = {"type": "ERROR", "message": msg, "raw": line}
        
        elif parts[0] == "MODE" and len(parts) >= 2:
            event = {"type": "MODE", "mode": parts[1], "raw": line}
            
        elif parts[0] == "STATUS":
            event = {"type": "STATUS", "raw": line}
            
        elif parts[0] == "MPU":
            event = {"type": "MPU", "raw": line}
            
        elif parts[0] == "OK":
            event = {"type": "OK", "raw": line}

        # 3. Fallback support for old V6/V4 formats (without "EVENT" prefix)
        elif parts[0] == "LIMIT" and len(parts) >= 3:
            # LIMIT V1 13 or LIMIT 13 V1
            axis = None
            pin = None
            for p in parts[1:]:
                if p.upper() in self.VALID_AXES:
                    axis = p.upper()
                else:
                    pin = p
            if axis is None:
                axis = parts[1]
                pin = parts[2]
            event = {"type": "LIMIT", "axis": axis, "pin": pin, "raw": line}
            
        elif parts[0] == "DONE" and len(parts) >= 2:
            # DONE V4
            event = {"type": "DONE", "axis": parts[1], "raw": line}

        return event

    def _send_command(self, cmd, expect_prefix=None, timeout=3.0):
        if not self.ser or not self.ser.is_open:
            raise MotorControllerError("Serial is not connected")
            
        with self._send_lock:
            with self._response_lock:
                self._response_lines.clear()
                self._response_event.clear()
                
            print("[SEND]", cmd)
            self.ser.write((cmd + "\n").encode("utf-8"))
            self.ser.flush()
            
            deadline = time.time() + timeout
            while time.time() < deadline:
                remaining = deadline - time.time()
                if remaining <= 0:
                    break
                
                signaled = self._response_event.wait(timeout=remaining)
                if signaled:
                    with self._response_lock:
                        self._response_event.clear()
                        
                        # Special handling for STATUS which returns multiple lines
                        if cmd.strip().upper() == "STATUS":
                            if len(self._response_lines) >= 6:
                                time.sleep(0.1)
                                if self._response_event.is_set():
                                    self._response_event.clear()
                                    continue
                                return list(self._response_lines)
                        elif expect_prefix:
                            for line in self._response_lines:
                                if line.startswith(expect_prefix):
                                    return list(self._response_lines)
                                if line.startswith("ERR") or line.startswith("ERROR"):
                                    raise MotorControllerError(line)
                        else:
                            # Default: just return first available line
                            if self._response_lines:
                                return list(self._response_lines)
                                
            raise MotorControllerError(f"Timeout waiting for response to command: {cmd}")

    def _send_nowait(self, cmd: str):
        """Fire-and-forget: send command without waiting for a response.
        Used for real-time motion commands (FWD/REV/STOP/SPD) so they never
        block or timeout even when MPU telemetry is streaming continuously.
        """
        if not self.ser or not self.ser.is_open:
            raise MotorControllerError("Serial is not connected")
        print("[SEND]", cmd)
        with self._send_lock:
            self.ser.write((cmd + "\n").encode("utf-8"))
            self.ser.flush()

    def _check_axis(self, axis):
        if axis not in self.VALID_AXES:
            raise ValueError(f"Invalid axis: {axis}")

    # =========================
    # Basic API Methods
    # =========================
    def status(self):
        return self._send_command("STATUS", timeout=2.0)

    def init(self):
        return self._send_command("INIT", expect_prefix="OK")

    def stop_all(self):
        return self._send_command("STOPALL", expect_prefix="OK")

    # =========================
    # Motion Control Methods
    # (fire-and-forget — never block on MPU streaming)
    # =========================
    def forward(self, axis):
        self._check_axis(axis)
        self._send_nowait(f"FWD {axis}")

    def reverse(self, axis):
        self._check_axis(axis)
        self._send_nowait(f"REV {axis}")

    def stop(self, axis):
        self._check_axis(axis)
        self._send_nowait(f"STOP {axis}")

    def speed(self, axis, value):
        self._check_axis(axis)
        if axis in {"V1", "V2", "V3", "V7"} and value < 50:
            raise ValueError("DM542 speed delay must be >= 50 us")
        if axis in {"V4", "V5", "V6"} and value < 500:
            raise ValueError("ULN2003 speed delay must be >= 500 us")
        self._send_nowait(f"SPD {axis} {value}")

    # Backward compatibility helper
    def set_speed(self, axis, value):
        return self.speed(axis, value)

    def step(self, axis, steps, forward=True):
        self._check_axis(axis)
        if steps <= 0:
            raise ValueError("steps must be > 0")
        
        # Set direction first
        if forward:
            self.forward(axis)
        else:
            self.reverse(axis)
            
        # STEP command returns OK immediately; completion will be sent as DONE event asynchronously
        return self._send_command(f"STEP {axis} {steps}", expect_prefix="OK")

    # Additional motor API helpers for completeness
    def ramp_step(self, axis, steps, target_delay_us, ramp_steps=0, start_delay_us=None, forward=True):
        self._check_axis(axis)
        if ramp_steps <= 0:
            self.speed(axis, target_delay_us)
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
            self.speed(axis, delay)
            self.step(axis, partial, forward=forward)
            
        main_steps = steps - ramp_steps
        if main_steps > 0:
            self.speed(axis, target_delay_us)
            self.step(axis, main_steps, forward=forward)

    def run_for(self, axis, seconds, delay_us=None, forward=True):
        self._check_axis(axis)
        if delay_us is not None:
            self.speed(axis, delay_us)
        if forward:
            self.forward(axis)
        else:
            self.reverse(axis)
        time.sleep(max(float(seconds), 0.0))
        self.stop(axis)

    def mpu_on(self):
        return self._send_command("MPU ON", expect_prefix="OK")

    def mpu_off(self):
        return self._send_command("MPU OFF", expect_prefix="OK")

    def mpu_status(self):
        return self._send_command("MPU STATUS", expect_prefix="MPU")
