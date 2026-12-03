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

def _is_valid_serial_path(path: str) -> bool:
    return bool(path) and os.path.exists(path)

def _port_realpath(path: str) -> str:
    try:
        return os.path.realpath(path)
    except OSError:
        return path

def _startup_verbose() -> bool:
    return os.environ.get("MEGA_VERBOSE", "").strip() in {"1", "true", "True", "yes"}

def find_arduino_ports():
    """列出可用序列埠；優先 by-id，並以 realpath 去重（避免 ttyUSB 與 by-id 重複探測）。"""
    candidates = []
    seen_real: set[str] = set()

    def add(path: str) -> bool:
        if not _is_valid_serial_path(path):
            return False
        real = _port_realpath(path)
        if real in seen_real:
            return False
        seen_real.add(real)
        candidates.append(path)
        return True

    by_id_dir = "/dev/serial/by-id"
    if os.path.isdir(by_id_dir):
        for name in sorted(os.listdir(by_id_dir)):
            low = name.lower()
            if "bluetooth" in low:
                continue
            path = os.path.join(by_id_dir, name)
            if os.path.islink(path):
                add(path)

    try:
        import serial.tools.list_ports
        ARDUINO_VIDS = {9025, 6790, 1027, 4292}  # Arduino, CH340, FTDI, CP210x
        for p in serial.tools.list_ports.comports():
            dev = p.device
            low = dev.lower()
            if "ttys" in low:
                continue
            if p.vid in ARDUINO_VIDS:
                add(dev)
                continue
            desc = (p.description or "").lower()
            if any(k in desc for k in ["arduino", "ch340", "usb serial", "usb-serial"]):
                add(dev)
                continue
            if "ttyusb" in low or "ttyacm" in low:
                add(dev)
    except Exception:
        pass

    return candidates

class MotorControllerError(Exception):
    pass

class MegaController:
    VALID_AXES = {"V1", "V2", "V3", "V4", "V5", "V6", "V7"}
    LOG_MOTOR = "MOTOR"
    LOG_MPU = "MPU"

    def __init__(self, port="auto", baudrate=115200, timeout=1.0):
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        
        self.ser = None
        self.mpu_ser = None
        self.mpu_port = None
        self.motor_port = None
        self._callbacks = []
        self._response_lines = []
        self._mpu_response_lines = []
        self._running = False

        # MPU hardware fault detected at startup (e.g. ERR MPU WAKE 4)
        self.mpu_hw_error: bool = False
        self.mpu_hw_error_msg: str = ""

        # 軟體端加速度歸零偏移（韌體不支援 MPU ZERO 時使用）
        self._mpu_accel_offset = {"AX": 0.0, "AY": 0.0, "AZ": 0.0}
        self._mpu_zero_firmware = False
        self._mpu_zero_collecting = False
        self._mpu_zero_samples: list = []
        self._mpu_supports_zero = False
        self._mpu_stream_on = False
        self._control_mode = "UNKNOWN"
        self._control_mode_time = 0.0

        # Thread locks
        self._send_lock = threading.Lock()
        self._response_lock = threading.Lock()
        self._response_event = threading.Event()
        self._mpu_response_lock = threading.Lock()
        self._mpu_response_event = threading.Event()
        
        # Automatically connect on initialization (as used in V6)
        self.connect()

    def _log(self, board: str, message: str, direction: str = "RX"):
        """統一序列埠日誌格式：[MOTOR] / [MPU]，開頭可清楚分辨兩台 Arduino。"""
        if direction == "TX":
            print(f"[{board}] >> {message}")
        elif direction == "BOOT":
            print(f"[{board}-BOOT] {message}")
        else:
            print(f"[{board}] {message}")

    def _drain_boot_messages(self, ser, board: str, wait_sec: float = 1.0) -> list:
        """讀取開機訊息；收到資料後若短暫無新行則提前結束。"""
        verbose = _startup_verbose()
        deadline = time.time() + wait_sec
        lines = []
        idle_since = None
        while time.time() < deadline:
            if ser.in_waiting:
                line = ser.readline().decode(errors="ignore").strip()
                if line:
                    lines.append(line)
                    if verbose:
                        self._log(board, line, direction="BOOT")
                idle_since = None
            else:
                if lines:
                    if idle_since is None:
                        idle_since = time.time()
                    elif time.time() - idle_since >= 0.15:
                        break
                time.sleep(0.03)
        return lines

    @staticmethod
    def _mpu_zero_from_boot(lines: list) -> bool:
        for line in lines:
            up = line.upper()
            if "COMMANDS:" in up and "ZERO" in up:
                return True
        return False

    @staticmethod
    def _hint_board_from_path(port: str) -> str:
        """依 by-id 名稱推測板子類型（本專案：CH340=馬達 Mega，Arduino Uno=感測器）。"""
        low = port.lower()
        if "1a86" in low or "ch340" in low or "usb_serial" in low.replace("-", "_"):
            return "motor"
        if "arduino" in low and ("14101" in low or "arduino.cc" in low):
            return "mpu"
        return "unknown"

    def _read_available_lines(self, ser, max_lines: int = 32) -> list:
        lines = []
        for _ in range(max_lines):
            if not ser.in_waiting:
                break
            line = ser.readline().decode(errors="ignore").strip()
            if line:
                lines.append(line)
        return lines

    def _identify_board_from_lines(self, lines: list) -> str:
        text = " ".join(lines).upper()
        if ("MPU ARDUINO READY" in text or "MPU6050 CONNECTED" in text
                or "MPU-BOARD" in text or "BOARD STATUS SENSOR=MPU6050" in text):
            return "mpu"
        if ("MOTOR-BOARD" in text or "ERR MPU NOT SUPPORTED" in text
                or "STATUS V1" in text or "MODE REMOTE" in text or "MODE LOCAL" in text):
            return "motor"
        return "unknown"

    def _query_board_type(self, ser, port: str, boot_lines=None) -> tuple:
        """主動探測板子類型，回傳 (board_type, all_lines)。"""
        lines = list(boot_lines or [])
        board_type = self._identify_board_from_lines(lines)
        if board_type != "unknown":
            return board_type, lines

        ser.reset_input_buffer()
        ser.write(b"STATUS\n")
        ser.flush()
        time.sleep(0.35)
        status_lines = self._read_available_lines(ser)
        lines.extend(status_lines)
        board_type = self._identify_board_from_lines(lines)
        if board_type != "unknown":
            return board_type, lines

        ser.reset_input_buffer()
        ser.write(b"MPU STATUS\n")
        ser.flush()
        time.sleep(0.35)
        mpu_lines = self._read_available_lines(ser)
        lines.extend(mpu_lines)
        text = " ".join(mpu_lines).upper()
        if "MPU ON" in text or "MPU OFF" in text:
            return "mpu", lines
        if "ERR MPU NOT SUPPORTED" in text:
            return "motor", lines

        hint = self._hint_board_from_path(port)
        if hint != "unknown":
            return hint, lines
        return "unknown", lines

    def _probe_port(self, port: str) -> tuple:
        """探測單一序列埠，回傳 (board_type, boot_lines)。"""
        verbose = _startup_verbose()
        p_ser = serial.Serial(port, self.baudrate, timeout=0.5)
        try:
            boot_lines = self._drain_boot_messages(p_ser, f"PROBE:{port}", wait_sec=1.4)
            board_type, all_lines = self._query_board_type(p_ser, port, boot_lines)

            if board_type == "mpu":
                self._mpu_supports_zero = self._mpu_zero_from_boot(all_lines)

            if verbose:
                label = "馬達板" if board_type == "motor" else ("感測器板" if board_type == "mpu" else "未知")
                print(f"[INFO] {port} → {label} ({board_type})")
            return board_type, all_lines
        finally:
            p_ser.close()

    def _validate_motor_board(self, ser) -> bool:
        ser.reset_input_buffer()
        ser.write(b"STATUS\n")
        ser.flush()
        time.sleep(0.35)
        lines = self._read_available_lines(ser)
        text = " ".join(lines).upper()
        if "STATUS V1" in text or "MOTOR-BOARD" in text or "MODE " in text:
            return True
        if "MPU ARDUINO READY" in text or "MPU6050 CONNECTED" in text:
            return False
        return self._hint_board_from_path(getattr(ser, "port", "")) == "motor"

    def _validate_mpu_board(self, ser) -> bool:
        ser.reset_input_buffer()
        ser.write(b"MPU STATUS\n")
        ser.flush()
        time.sleep(0.35)
        lines = self._read_available_lines(ser)
        text = " ".join(lines).upper()
        if "MPU ON" in text or "MPU OFF" in text:
            return True
        if "ERR MPU NOT SUPPORTED" in text:
            return False
        return self._hint_board_from_path(getattr(ser, "port", "")) == "mpu"

    def _port_alive(self, ser) -> bool:
        if ser is None or not ser.is_open:
            return False
        port_path = getattr(ser, "port", None)
        return _is_valid_serial_path(port_path)

    def connect(self):
        if self._port_alive(self.ser):
            return
        if self.ser is not None:
            self.disconnect()

        candidates = find_arduino_ports()
        if _startup_verbose():
            print(f"[INFO] Serial ports: {candidates}")
        
        motor_port = None
        mpu_port = None
        
        explicit_motor_port = None
        if self.port != "auto" and os.path.exists(self.port):
            explicit_motor_port = self.port
            
        probed_motor = None
        probed_mpu = None
        
        for port in candidates:
            if explicit_motor_port and port == explicit_motor_port:
                continue
            if probed_motor and probed_mpu:
                break
            try:
                board_type, _ = self._probe_port(port)
                if board_type == "motor" and probed_motor is None:
                    probed_motor = port
                elif board_type == "mpu" and probed_mpu is None:
                    probed_mpu = port
                elif board_type == "unknown":
                    print(f"[WARNING] Unrecognized port {port}, skipped")
            except Exception as e:
                print(f"[WARNING] Failed to probe port {port}: {e}")

        # 若兩埠 hint 相反，自動對調（避免 CH340/Uno 認錯）
        if probed_motor and probed_mpu:
            h_m = self._hint_board_from_path(probed_motor)
            h_p = self._hint_board_from_path(probed_mpu)
            if h_m == "mpu" and h_p == "motor":
                probed_motor, probed_mpu = probed_mpu, probed_motor
                print("[INFO] Swapped motor/sensor port assignment by device name")

        if probed_motor or probed_mpu:
            parts = []
            if probed_motor:
                parts.append(f"motor={probed_motor}")
            if probed_mpu:
                parts.append(f"sensor={probed_mpu}")
            print(f"[INFO] Detected: {', '.join(parts)}")
                
        if explicit_motor_port:
            motor_port = explicit_motor_port
            mpu_port = probed_mpu if probed_mpu else probed_motor
        else:
            motor_port = probed_motor if probed_motor else (candidates[0] if candidates else None)
            mpu_port = probed_mpu
            
        if not motor_port and candidates:
            motor_port = candidates[0]

        if not motor_port:
            raise MotorControllerError(
                "No motor serial port found. Check USB cables (/dev/serial/by-id).")

        try:
            self.ser = serial.Serial(motor_port, self.baudrate, timeout=self.timeout)
            self.motor_port = motor_port
            self.port = motor_port
            self._drain_boot_messages(self.ser, self.LOG_MOTOR, wait_sec=1.2)
            if not self._validate_motor_board(self.ser) and mpu_port and mpu_port != motor_port:
                print("[WARNING] Motor port validation failed, trying sensor port swap…")
                self.ser.close()
                motor_port, mpu_port = mpu_port, motor_port
                self.ser = serial.Serial(motor_port, self.baudrate, timeout=self.timeout)
                self.motor_port = motor_port
                self.port = motor_port
                self._drain_boot_messages(self.ser, self.LOG_MOTOR, wait_sec=1.2)
                if not self._validate_motor_board(self.ser):
                    raise MotorControllerError(
                        f"Motor board validation failed: {motor_port} (no STATUS V1)")
            self._running = True
            
            self._reader_thread = threading.Thread(target=self._read_loop, daemon=True)
            self._reader_thread.start()
            
            self._drain()
            print(f"[INFO] Motor board connected ({motor_port})")
        except Exception as e:
            raise MotorControllerError(f"Failed to connect to Motor on {motor_port}: {e}")
            
        if mpu_port and mpu_port != motor_port:
            try:
                self.mpu_ser = serial.Serial(mpu_port, self.baudrate, timeout=self.timeout)
                self.mpu_port = mpu_port
                boot = self._drain_boot_messages(self.mpu_ser, self.LOG_MPU, wait_sec=1.2)
                if self._mpu_zero_from_boot(boot):
                    self._mpu_supports_zero = True
                if not self._validate_mpu_board(self.mpu_ser):
                    raise MotorControllerError(
                        f"Sensor board validation failed: {mpu_port} (no MPU STATUS)")
                self.mpu_hw_error = False
                self.mpu_hw_error_msg = ""
                self._mpu_reader_thread = threading.Thread(target=self._mpu_read_loop, daemon=True)
                self._mpu_reader_thread.start()
                print(f"[INFO] Sensor board connected ({mpu_port})")
                threading.Thread(target=self.mpu_zero_accel, daemon=True).start()
            except Exception as e:
                print(f"[WARNING] Failed to connect to MPU on {mpu_port}: {e}")
                self.mpu_hw_error = True
                self.mpu_hw_error_msg = f"Failed to connect to MPU Arduino: {e}"
        else:
            print("[INFO] No separate sensor Arduino detected.")
            self.mpu_hw_error = True
            self.mpu_hw_error_msg = "No separate MPU Arduino board detected."

    def close(self):
        """Close connection and stop reading thread."""
        self.disconnect()

    def disconnect(self):
        self._running = False
        if self.ser and self.ser.is_open:
            self.ser.close()
            print(f"[INFO] [{self.LOG_MOTOR}] 序列埠已關閉")
        self.ser = None
        
        if self.mpu_ser and self.mpu_ser.is_open:
            self.mpu_ser.close()
            print(f"[INFO] [{self.LOG_MPU}] 序列埠已關閉")
        self.mpu_ser = None

    def add_event_callback(self, callback):
        if callback not in self._callbacks:
            self._callbacks.append(callback)

    def remove_event_callback(self, callback):
        if callback in self._callbacks:
            self._callbacks.remove(callback)

    def _drain(self):
        time.sleep(0.5)
        with self._response_lock:
            self._response_lines.clear()
            self._response_event.clear()
        with self._mpu_response_lock:
            self._mpu_response_lines.clear()
            self._mpu_response_event.clear()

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
                
                self._log(self.LOG_MOTOR, line)

                if line.startswith("MODE "):
                    self._control_mode = line.split(maxsplit=1)[1].strip().upper()
                    self._control_mode_time = time.time()

                event = self._parse(line)
                
                if event:
                    for cb in self._callbacks:
                        try:
                            cb(event)
                        except Exception as e:
                            print(f"[ERROR] Callback execution failed: {e}")
                
                is_async = (line.startswith("MPU") and "=" in line) or line.startswith("EVENT") or line.startswith("LIMIT") or line.startswith("DONE")
                if not is_async:
                    with self._response_lock:
                        self._response_lines.append(line)
                        self._response_event.set()
                    
            except Exception as e:
                if self._running:
                    print(f"[WARNING] Serial read loop error: {e}")
                break

    def _mpu_read_loop(self):
        while self._running:
            try:
                if not self.mpu_ser or not self.mpu_ser.is_open:
                    time.sleep(0.1)
                    continue
                
                line_bytes = self.mpu_ser.readline()
                if not line_bytes:
                    continue
                
                line = line_bytes.decode(errors="ignore").strip()
                if not line:
                    continue
                
                self._log(self.LOG_MPU, line)

                if self._is_mpu_fatal_error(line):
                    self.mpu_hw_error = True
                    self.mpu_hw_error_msg = line
                elif (line.startswith("OK MPU READY")
                      or line.startswith("OK MPU6050 CONNECTED")
                      or line.startswith("OK MPU ARDUINO READY")):
                    self.mpu_hw_error = False
                    self.mpu_hw_error_msg = ""
                
                line = self._maybe_collect_zero_sample(line)
                event = self._parse(line)
                
                if event:
                    for cb in self._callbacks:
                        try:
                            cb(event)
                        except Exception as e:
                            print(f"[ERROR] Callback execution failed: {e}")
                
                is_async = (line.startswith("MPU") and "=" in line) or line.startswith("EVENT") or line.startswith("LIMIT") or line.startswith("DONE")
                if not is_async:
                    with self._mpu_response_lock:
                        self._mpu_response_lines.append(line)
                        self._mpu_response_event.set()
                    
            except Exception as e:
                if self._running:
                    print(f"[WARNING] MPU serial read loop error: {e}")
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

    def _parse_mpu_values(self, line: str) -> dict:
        data = {}
        for part in line.split()[1:]:
            if "=" in part:
                try:
                    k, v = part.split("=", 1)
                    data[k] = float(v)
                except ValueError:
                    pass
        return data

    def _apply_mpu_offsets(self, line: str) -> str:
        if self._mpu_zero_firmware or not line.startswith("MPU "):
            return line
        data = self._parse_mpu_values(line)
        if not data:
            return line
        for key in ("AX", "AY", "AZ"):
            if key in data:
                data[key] -= self._mpu_accel_offset.get(key, 0.0)
        parts = ["MPU"]
        for key in ("AX", "AY", "AZ", "GX", "GY", "GZ", "TEMP", "PITCH", "ROLL"):
            if key in data:
                decimals = 2 if key in ("TEMP", "PITCH", "ROLL") else 3
                parts.append(f"{key}={data[key]:.{decimals}f}")
        return " ".join(parts)

    def _maybe_collect_zero_sample(self, line: str) -> str:
        if not self._mpu_zero_collecting or not line.startswith("MPU "):
            return self._apply_mpu_offsets(line)
        data = self._parse_mpu_values(line)
        if data:
            self._mpu_zero_samples.append(data)
            if len(self._mpu_zero_samples) >= 5:
                self._finalize_software_zero()
                return self._apply_mpu_offsets(line)
        return line

    def _finalize_software_zero(self):
        n = len(self._mpu_zero_samples)
        if n == 0:
            self._mpu_zero_collecting = False
            return
        for key in ("AX", "AY", "AZ"):
            self._mpu_accel_offset[key] = sum(s.get(key, 0.0) for s in self._mpu_zero_samples) / n
        self._mpu_zero_collecting = False
        self._mpu_zero_samples = []
        print(
            f"[{self.LOG_MPU}] 加速度軟體歸零完成："
            f"AX={self._mpu_accel_offset['AX']:.3f} "
            f"AY={self._mpu_accel_offset['AY']:.3f} "
            f"AZ={self._mpu_accel_offset['AZ']:.3f}"
        )
        self._ensure_mpu_stream_on()

    def _ensure_mpu_stream_on(self):
        """歸零後維持 MPU 資料流，避免 UI 數值停住。"""
        if not self.mpu_ser or not self.mpu_ser.is_open:
            return
        if self._mpu_stream_on:
            return
        try:
            self.mpu_on()
            self._mpu_stream_on = True
        except Exception:
            pass

    def mpu_zero_accel(self):
        """啟動時將加速度感測器歸零（韌體支援才送 MPU ZERO，否則軟體取樣）。"""
        if not self.mpu_ser or not self.mpu_ser.is_open:
            return
        self._mpu_accel_offset = {"AX": 0.0, "AY": 0.0, "AZ": 0.0}
        self._mpu_zero_firmware = False
        self._mpu_zero_collecting = False
        self._mpu_zero_samples = []
        if self._mpu_supports_zero:
            try:
                lines = self._send_command("MPU ZERO", expect_prefix="OK", timeout=3.0)
                for line in lines:
                    if line.startswith("OK MPU ZERO"):
                        print(f"[{self.LOG_MPU}] 加速度韌體歸零完成")
                self._mpu_zero_firmware = True
                self._ensure_mpu_stream_on()
                return
            except MotorControllerError:
                self._mpu_supports_zero = False
        self._mpu_zero_collecting = True
        self._mpu_zero_samples = []
        try:
            self.mpu_on()
            self._mpu_stream_on = True
        except Exception as e:
            print(f"[{self.LOG_MPU}] 軟體歸零失敗：{e}")
            self._mpu_zero_collecting = False
            self._ensure_mpu_stream_on()

    @staticmethod
    def _is_mpu_fatal_error(line: str) -> bool:
        """I2C 偶發 READ/WRITE 錯誤不算硬體故障。"""
        up = line.upper()
        if "ERR MPU WRITE" in up or "ERR MPU READ" in up:
            return False
        return up.startswith("ERR MPU")

    def _note_control_mode(self, line: str):
        if line.startswith("MODE "):
            self._control_mode = line.split(maxsplit=1)[1].strip().upper()
            self._control_mode_time = time.time()

    def _send_command(self, cmd, expect_prefix=None, timeout=3.0):
        target_ser = self.ser
        is_mpu_cmd = cmd.strip().upper().startswith("MPU")
        if is_mpu_cmd and self.mpu_ser and self.mpu_ser.is_open:
            target_ser = self.mpu_ser

        if not target_ser or not target_ser.is_open:
            raise MotorControllerError("Serial is not connected")

        if target_ser == self.mpu_ser:
            with self._mpu_response_lock:
                self._mpu_response_lines.clear()
                self._mpu_response_event.clear()
            self._log(self.LOG_MPU, cmd, direction="TX")
        else:
            with self._response_lock:
                self._response_lines.clear()
                self._response_event.clear()
            self._log(self.LOG_MOTOR, cmd, direction="TX")

        with self._send_lock:
            target_ser.write((cmd + "\n").encode("utf-8"))
            target_ser.flush()

        deadline = time.time() + timeout
        while time.time() < deadline:
            remaining = deadline - time.time()
            if remaining <= 0:
                break

            if target_ser == self.mpu_ser:
                signaled = self._mpu_response_event.wait(timeout=remaining)
                if signaled:
                    with self._mpu_response_lock:
                        self._mpu_response_event.clear()
                        if expect_prefix:
                            for line in self._mpu_response_lines:
                                if line.startswith(expect_prefix):
                                    return list(self._mpu_response_lines)
                                if line.startswith("ERR") or line.startswith("ERROR"):
                                    raise MotorControllerError(line)
                        elif self._mpu_response_lines:
                            return list(self._mpu_response_lines)
            else:
                signaled = self._response_event.wait(timeout=remaining)
                if signaled:
                    with self._response_lock:
                        self._response_event.clear()
                        if cmd.strip().upper() == "STATUS":
                            for line in self._response_lines:
                                self._note_control_mode(line)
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
                        elif self._response_lines:
                            return list(self._response_lines)

        raise MotorControllerError(f"Timeout waiting for response to command: {cmd}")

    def _send_nowait(self, cmd: str):
        """Fire-and-forget: send command without waiting for a response.
        Used for real-time motion commands (FWD/REV/STOP/SPD) so they never
        block or timeout even when MPU telemetry is streaming continuously.
        """
        if not self.ser or not self.ser.is_open:
            raise MotorControllerError("Serial is not connected")
        self._log(self.LOG_MOTOR, cmd, direction="TX")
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

    def get_control_mode(self) -> str:
        """回傳 'LOCAL'、'REMOTE' 或 'UNKNOWN'（優先使用快取，避免 STATUS 阻塞馬達）。"""
        if self._control_mode != "UNKNOWN" and time.time() - self._control_mode_time < 30.0:
            return self._control_mode
        try:
            for line in self.status():
                if line.startswith("MODE "):
                    self._note_control_mode(line)
                    return self._control_mode
        except Exception:
            pass
        return self._control_mode

    def init(self):
        return self._send_command("INIT", expect_prefix="OK")

    def stop_all(self):
        return self._send_command("STOPALL", expect_prefix="OK")

    LIGHT_COLORS = {"RED", "YELLOW", "GREEN", "ALL", "OFF", "AUTO"}
    LIGHT_TOGGLE_COLORS = {"RED", "YELLOW", "GREEN", "BUZZER"}

    def light(self, color: str):
        """指示燈測試：color ∈ RED/YELLOW/GREEN/ALL/OFF/AUTO。
        RED/YELLOW/GREEN/ALL/OFF 為手動覆寫；AUTO 交還韌體自動狀態燈。
        Fire-and-forget，不阻塞馬達/MPU 串流。"""
        color = color.strip().upper()
        if color not in self.LIGHT_COLORS:
            raise ValueError(f"Invalid light color: {color}")
        self._send_nowait(f"LIGHT {color}")

    def light_toggle(self, color: str):
        """單顆指示燈/蜂鳴器反相（按一下亮、再按一下暗），各顆獨立、互不影響。
        color ∈ RED/YELLOW/GREEN/BUZZER。會進入手動覆寫，按『自動』可交還。"""
        color = color.strip().upper()
        if color not in self.LIGHT_TOGGLE_COLORS:
            raise ValueError(f"Invalid toggle color: {color}")
        self._send_nowait(f"LIGHT TOGGLE {color}")

    MODE_VALUES = {"REMOTE", "LOCAL", "AUTO"}

    def set_mode(self, mode: str):
        """軟體鎖定操作模式，避免 A4 實體開關接線不穩導致無法操控馬達。
        mode ∈ REMOTE（強制遠端/UI 可控）/ LOCAL（強制本地搖桿）/ AUTO（跟隨實體開關）。
        Fire-and-forget。"""
        mode = mode.strip().upper()
        if mode not in self.MODE_VALUES:
            raise ValueError(f"Invalid mode: {mode}")
        self._send_nowait(f"MODE {mode}")

    def set_limits(self, enabled: bool):
        """限位開關軟體總開關。接線不穩造成限位誤觸、馬達被反覆停住時可關閉。
        enabled=True 啟用（安全，預設）；False 停用（限位不再自動停馬達）。"""
        self._send_nowait("LIMITS ON" if enabled else "LIMITS OFF")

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
        # 全部軸都是各自接 DM542(V1=57框 NEMA23、V2~V5=42框 NEMA17),
        # 不是 ULN2003。原本對 V4/V5/V6 寫死 >=500us 只是當初照抄 ULN2003,已更正。
        # DM542 規格下限 50us;實務上 V4/V5 平台軸 600 就很快,常用 3000 以上更穩。
        if value < 50:
            raise ValueError("DM542 speed delay must be >= 50 us")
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
        self._mpu_stream_on = False
        return self._send_command("MPU OFF", expect_prefix="OK")

    def mpu_status(self):
        return self._send_command("MPU STATUS", expect_prefix="MPU")
