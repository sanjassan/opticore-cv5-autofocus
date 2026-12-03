#include <Wire.h>

// =========================
// MPU6050
// =========================
const int MPU_ADDR = 0x68;

bool mpuEnabled = false;
unsigned long lastMpuPrint = 0;
const unsigned long MPU_PRINT_INTERVAL = 500; // ms

// 連續失敗計數：超過上限自動關閉 MPU 串流，防止 I2C 掛死
int mpuFailCount = 0;
const int MPU_MAX_FAIL = 5;

// =========================
// V1~V5: DM542 / PUL DIR ENA
// =========================
struct DriverMotor {
  int pulPin;
  int dirPin;
  int enaPin;

  bool running;
  bool direction;      // true = FWD, false = REV
  int stepDelay;       // microseconds
  long targetSteps;    // -1 = continuous
  long stepCount;

  unsigned long lastStepTime;
  bool pulseState;
};

DriverMotor V1 = {2, 3, 4, false, true, 300, -1, 0, 0, false};
DriverMotor V2 = {5, 6, 7, false, true, 300, -1, 0, 0, false};
DriverMotor V3 = {8, 9, 10, false, true, 300, -1, 0, 0, false};
DriverMotor V4 = {22, 24, 26, false, true, 300, -1, 0, 0, false};
DriverMotor V5 = {23, 25, 27, false, true, 300, -1, 0, 0, false};

// =========================
// Buttons / Joystick / Mode
// A0/A1=V3上下 | A2=STOPALL | A3=保留 | A4=模式 | A5/A6=搖桿X/Y | A7=搖桿SW
// =========================
const int V3_FWD_BTN = A0;   // 上（平台 V3 正轉）
const int V3_REV_BTN = A1;   // 下（平台 V3 反轉）

const int STOPALL_BTN  = A2;    // 急停：全部馬達停止（永遠有效）
const int RESERVED_A3  = A3;    // 保留，尚未定義功能

const int MODE_SWITCH  = A4;    // HIGH = Local, LOW = Remote
const int JOY_X        = A5;    // 類比搖桿 X → V4
const int JOY_Y        = A6;    // 類比搖桿 Y → V5
const int JOY_SW       = A7;    // 搖桿按鍵（保留）

// 類比搖桿死區（中心約 512）；加寬以避免未動時數值/馬達跳動
const int JOY_LOW  = 120;
const int JOY_HIGH = 880;

bool lastA2 = HIGH;
bool pendingA2 = HIGH;
bool stableA2 = HIGH;
unsigned long lastA2Debounce = 0;
const unsigned long A2_DEBOUNCE_MS = 120;

bool V3_by_btn = false;
int lastJoyXZone = 0;   // X → V5 左右
int lastJoyYZone = 0;   // Y → V4 前後

// 搖桿/本地按鈕預設速度 = UI Preset 3（80×2 = 160 µs）
const int LOCAL_JOY_STEP_DELAY = 160;
bool debouncedModeState = HIGH;
bool pendingModeState = HIGH;
unsigned long lastModeDebounceTime = 0;
const unsigned long MODE_DEBOUNCE_DELAY = 100; // ms

bool V4_by_joy = false;
bool V5_by_joy = false;

// =========================
// Limit switches
// =========================
const int LIMIT_V123 = 34;
const int LIMIT_V4   = 35;
const int LIMIT_V5   = 36;

bool limitV123Triggered = false;
bool limitV4Triggered = false;
bool limitV5Triggered = false;

// =========================
// Mode
// =========================
bool remoteMode() {
  return debouncedModeState == LOW;
}

// =========================
// MPU6050 setup / read
// =========================
void setupMPU6050() {
  Serial.println("ERR MPU NOT SUPPORTED");
}

bool readMPU6050(float &Ax, float &Ay, float &Az,
                 float &Gx, float &Gy, float &Gz,
                 float &Temp, float &Pitch, float &Roll) {
  return false;
}

void printMPU6050() {
  // disabled
}

// =========================
// Setup
// =========================
void setupDriverMotor(DriverMotor &m) {
  pinMode(m.pulPin, OUTPUT);
  pinMode(m.dirPin, OUTPUT);
  pinMode(m.enaPin, OUTPUT);

  digitalWrite(m.pulPin, LOW);
  digitalWrite(m.dirPin, HIGH);
  digitalWrite(m.enaPin, LOW);
}

void setupInputs() {
  pinMode(V3_FWD_BTN, INPUT_PULLUP);
  pinMode(V3_REV_BTN, INPUT_PULLUP);

  pinMode(STOPALL_BTN, INPUT_PULLUP);
  pinMode(RESERVED_A3, INPUT_PULLUP);
  pinMode(MODE_SWITCH, INPUT_PULLUP);
  pinMode(JOY_SW, INPUT_PULLUP);

  pinMode(LIMIT_V123, INPUT_PULLUP);
  pinMode(LIMIT_V4, INPUT_PULLUP);
  pinMode(LIMIT_V5, INPUT_PULLUP);
}

void setup() {
  Serial.begin(115200);

  // ★ 序列埠讀取超時設 10ms，確保 readStringUntil 不會長時間 block
  Serial.setTimeout(10);

  setupDriverMotor(V1);
  setupDriverMotor(V2);
  setupDriverMotor(V3);
  setupDriverMotor(V4);
  setupDriverMotor(V5);

  setupInputs();
  setupMPU6050();

  debouncedModeState = digitalRead(MODE_SWITCH);
  pendingModeState = debouncedModeState;

  Serial.println("OK MOTOR-BOARD READY VER:2026-06-11-PIN");
}

// =========================
// Motor helper
// =========================
DriverMotor* getDriverMotor(String axis) {
  axis.trim();
  if (axis == "V1") return &V1;
  if (axis == "V2") return &V2;
  if (axis == "V3") return &V3;
  if (axis == "V4") return &V4;
  if (axis == "V5") return &V5;
  return nullptr;
}

void startDriverMotor(DriverMotor &m, bool dir) {
  m.direction = dir;
  m.running = true;
  m.targetSteps = -1;
  m.lastStepTime = micros();
  m.pulseState = false;
  digitalWrite(m.dirPin, dir ? HIGH : LOW);
  digitalWrite(m.pulPin, LOW);
}

void stepDriverMotor(DriverMotor &m, bool dir, long steps) {
  m.direction = dir;
  m.running = true;
  m.targetSteps = steps;
  m.stepCount = 0;
  m.lastStepTime = micros();
  m.pulseState = false;
  digitalWrite(m.dirPin, dir ? HIGH : LOW);
  digitalWrite(m.pulPin, LOW);
}

void stopDriverMotor(DriverMotor &m) {
  m.running = false;
  m.targetSteps = -1;
  digitalWrite(m.pulPin, LOW);
}

void handleDriverPulse(DriverMotor &m, const char* name) {
  if (!m.running) return;

  digitalWrite(m.dirPin, m.direction ? HIGH : LOW);

  unsigned long now = micros();
  if (now - m.lastStepTime >= m.stepDelay) {
    m.lastStepTime = now;
    m.pulseState = !m.pulseState;
    digitalWrite(m.pulPin, m.pulseState ? HIGH : LOW);

    if (!m.pulseState) {
      m.stepCount++;
      if (m.targetSteps > 0 && m.stepCount >= m.targetSteps) {
        m.running = false;
        digitalWrite(m.pulPin, LOW);
        Serial.print("EVENT DONE ");
        Serial.println(name);
      }
    }
  }
}

// =========================
// Stop / Reset
// =========================
void resetMotor(DriverMotor &m) {
  m.running = false;
  m.direction = true;
  m.stepDelay = 500;
  m.targetSteps = -1;
  m.stepCount = 0;
  m.lastStepTime = 0;
  m.pulseState = false;

  digitalWrite(m.pulPin, LOW);
  digitalWrite(m.dirPin, HIGH);
  digitalWrite(m.enaPin, LOW);
}

void resetAll() {
  resetMotor(V1);
  resetMotor(V2);
  resetMotor(V3);
  resetMotor(V4);
  resetMotor(V5);
  Serial.println("OK INIT");
}

void stopAll() {
  stopDriverMotor(V1);
  stopDriverMotor(V2);
  stopDriverMotor(V3);
  stopDriverMotor(V4);
  stopDriverMotor(V5);
  Serial.println("OK STOP ALL");
}

void stopV123() {
  stopDriverMotor(V1);
  stopDriverMotor(V2);
  stopDriverMotor(V3);
  Serial.println("EVENT LIMIT 34 V123");
}

void stopV4Limit() {
  stopDriverMotor(V4);
  Serial.println("EVENT LIMIT 35 V4");
}

void stopV5Limit() {
  stopDriverMotor(V5);
  Serial.println("EVENT LIMIT 36 V5");
}

// =========================
// A2 STOPALL — always active
// =========================
void handleEmergencyStop() {
  bool reading = digitalRead(STOPALL_BTN);
  if (reading != pendingA2) {
    lastA2Debounce = millis();
    pendingA2 = reading;
  }
  if ((millis() - lastA2Debounce) > A2_DEBOUNCE_MS) {
    if (reading == LOW && stableA2 == HIGH) {
      stopAll();
      Serial.println("EVENT ESTOP A2");
    }
    stableA2 = reading;
    lastA2 = reading;
  }
}

// =========================
// A4 mode switch change
// =========================
void handleModeSwitchChange() {
  bool reading = digitalRead(MODE_SWITCH);
  
  if (reading != pendingModeState) {
    lastModeDebounceTime = millis();
    pendingModeState = reading;
  }
  
  if ((millis() - lastModeDebounceTime) > MODE_DEBOUNCE_DELAY) {
    if (reading != debouncedModeState) {
      debouncedModeState = reading;
      stopAll();
      Serial.print("EVENT MODE ");
      Serial.println(debouncedModeState == LOW ? "REMOTE" : "LOCAL");
    }
  }
}

// =========================
// Limits always active
// =========================
void handleLimits() {
  bool limV123 = digitalRead(LIMIT_V123);
  bool limV4   = digitalRead(LIMIT_V4);
  bool limV5   = digitalRead(LIMIT_V5);

  if (limV123 == LOW && !limitV123Triggered) {
    limitV123Triggered = true;
    stopV123();
  }
  if (limV4 == LOW && !limitV4Triggered) {
    limitV4Triggered = true;
    stopV4Limit();
  }
  if (limV5 == LOW && !limitV5Triggered) {
    limitV5Triggered = true;
    stopV5Limit();
  }

  if (limV123 == HIGH) limitV123Triggered = false;
  if (limV4   == HIGH) limitV4Triggered   = false;
  if (limV5   == HIGH) limitV5Triggered   = false;
}

// =========================
// Local buttons — V3 上下（按住運轉、放開停止，同鍵盤邏輯）
// =========================
void handleButtons() {
  if (remoteMode()) return;

  bool up   = digitalRead(V3_FWD_BTN) == LOW;
  bool down = digitalRead(V3_REV_BTN) == LOW;

  if (up && down) {
    if (V3_by_btn) {
      stopDriverMotor(V3);
      V3_by_btn = false;
    }
    return;
  }

  if (up) {
    if (!V3.running || V3.direction || !V3_by_btn) {
      V3.stepDelay = LOCAL_JOY_STEP_DELAY;
      startDriverMotor(V3, false);  // 上按鈕 → 反轉
      V3_by_btn = true;
    }
  } else if (down) {
    if (!V3.running || !V3.direction || !V3_by_btn) {
      V3.stepDelay = LOCAL_JOY_STEP_DELAY;
      startDriverMotor(V3, true);   // 下按鈕 → 正轉
      V3_by_btn = true;
    }
  } else if (V3_by_btn) {
    stopDriverMotor(V3);
    V3_by_btn = false;
  }
}

// =========================
// Local joystick — Y=V4 前後(W/S), X=V5 左右(I/K)，Preset 3 速度
// =========================
void handleJoystick() {
  if (remoteMode()) return;

  int x = analogRead(JOY_X);
  int y = analogRead(JOY_Y);

  // Y 軸 → V4 前後（對應鍵盤 W=REV / S=FWD）
  int yZone = 0;
  if (y > JOY_HIGH) yZone = 1;
  else if (y < JOY_LOW) yZone = -1;

  if (yZone != lastJoyYZone) {
    if (yZone == 1) {
      V4.stepDelay = LOCAL_JOY_STEP_DELAY;
      startDriverMotor(V4, true);   // 前
      V4_by_joy = true;
    } else if (yZone == -1) {
      V4.stepDelay = LOCAL_JOY_STEP_DELAY;
      startDriverMotor(V4, false);  // 後
      V4_by_joy = true;
    } else if (V4_by_joy) {
      stopDriverMotor(V4);
      V4_by_joy = false;
    }
    lastJoyYZone = yZone;
  }

  // X 軸 → V5 左右（對應鍵盤 I=REV / K=FWD）
  int xZone = 0;
  if (x > JOY_HIGH) xZone = 1;
  else if (x < JOY_LOW) xZone = -1;

  if (xZone != lastJoyXZone) {
    if (xZone == 1) {
      V5.stepDelay = LOCAL_JOY_STEP_DELAY;
      startDriverMotor(V5, true);   // 右
      V5_by_joy = true;
    } else if (xZone == -1) {
      V5.stepDelay = LOCAL_JOY_STEP_DELAY;
      startDriverMotor(V5, false); // 左
      V5_by_joy = true;
    } else if (V5_by_joy) {
      stopDriverMotor(V5);
      V5_by_joy = false;
    }
    lastJoyXZone = xZone;
  }
}

// =========================
// Status
// =========================
void printDriverStatus(const char* name, DriverMotor &m) {
  Serial.print("STATUS ");
  Serial.print(name);
  Serial.print(" ");
  Serial.print(m.running ? "RUNNING" : "STOPPED");
  Serial.print(" DIR=");
  Serial.print(m.direction ? "FWD" : "REV");
  Serial.print(" SPD=");
  Serial.print(m.stepDelay);
  Serial.print(" STEP=");
  Serial.print(m.stepCount);
  Serial.print(" TARGET=");
  Serial.println(m.targetSteps);
}

void printStatus() {
  Serial.print("MODE ");
  Serial.println(remoteMode() ? "REMOTE" : "LOCAL");
  printDriverStatus("V1", V1);
  printDriverStatus("V2", V2);
  printDriverStatus("V3", V3);
  printDriverStatus("V4", V4);
  printDriverStatus("V5", V5);
}

// =========================
// ★ Serial command handler
// =========================
void handleSerial(String cmd) {
  cmd.trim();
  if (cmd.length() == 0) return;

  // ── MPU ──────────────────────────────
  if (cmd == "MPU ON") {
    Serial.println("ERR MPU NOT SUPPORTED");
    return;
  }
  if (cmd == "MPU OFF") {
    Serial.println("OK MPU OFF");
    return;
  }
  if (cmd == "MPU STATUS") {
    Serial.println("MPU STATUS OFF");
    return;
  }

  // ── System ───────────────────────────
  if (cmd == "STOPALL" || cmd == "STOP ALL") {
    stopAll();
    return;
  }
  if (cmd == "INIT") {
    resetAll();
    return;
  }
  if (cmd == "VERSION") {
    Serial.println("OK VERSION:2026-06-10-MPU-FIX");
    return;
  }
  if (cmd == "STATUS") {
    printStatus();
    return;
  }

  // ── Parse axis commands ───────────────
  int firstSpace = cmd.indexOf(' ');
  if (firstSpace < 0) {
    Serial.print("ERR UNKNOWN CMD: ");
    Serial.println(cmd);
    return;
  }

  String verb = cmd.substring(0, firstSpace);
  String rest = cmd.substring(firstSpace + 1);
  rest.trim();

  // A4 僅切換搖桿/實體按鈕是否啟用；序列埠指令任何模式都接受

  // FWD <axis>
  if (verb == "FWD") {
    DriverMotor* m = getDriverMotor(rest);
    if (!m) { Serial.println("ERR BAD AXIS"); return; }
    startDriverMotor(*m, true);
    Serial.print("OK FWD ");
    Serial.println(rest);
    return;
  }

  // REV <axis>
  if (verb == "REV") {
    DriverMotor* m = getDriverMotor(rest);
    if (!m) { Serial.println("ERR BAD AXIS"); return; }
    startDriverMotor(*m, false);
    Serial.print("OK REV ");
    Serial.println(rest);
    return;
  }

  // STOP <axis>
  if (verb == "STOP") {
    DriverMotor* m = getDriverMotor(rest);
    if (!m) { Serial.println("ERR BAD AXIS"); return; }
    stopDriverMotor(*m);
    Serial.print("OK STOP ");
    Serial.println(rest);
    return;
  }

  // SPD <axis> <delay_us>
  if (verb == "SPD") {
    int sp = rest.indexOf(' ');
    if (sp < 0) { Serial.println("ERR SPD FORMAT"); return; }
    String axis = rest.substring(0, sp);
    int val = rest.substring(sp + 1).toInt();
    DriverMotor* m = getDriverMotor(axis);
    if (!m) { Serial.println("ERR BAD AXIS"); return; }
    if (val < 50) { Serial.println("ERR SPD TOO LOW"); return; }
    m->stepDelay = val;
    Serial.print("OK SPD ");
    Serial.print(axis);
    Serial.print(" ");
    Serial.println(val);
    return;
  }

  // STEP <axis> <steps>
  if (verb == "STEP") {
    int sp = rest.indexOf(' ');
    if (sp < 0) { Serial.println("ERR STEP FORMAT"); return; }
    String axis = rest.substring(0, sp);
    long steps = rest.substring(sp + 1).toInt();
    DriverMotor* m = getDriverMotor(axis);
    if (!m) { Serial.println("ERR BAD AXIS"); return; }
    if (steps <= 0) { Serial.println("ERR STEP COUNT"); return; }
    stepDriverMotor(*m, m->direction, steps);
    Serial.print("OK STEP ");
    Serial.print(axis);
    Serial.print(" ");
    Serial.println(steps);
    return;
  }

  Serial.print("ERR UNKNOWN CMD: ");
  Serial.println(cmd);
}

// =========================
// ★ Main loop — non-blocking
// =========================
void loop() {
  // 永遠優先處理安全事件
  handleEmergencyStop();
  handleModeSwitchChange();
  handleLimits();

  // 本地按鈕與搖桿（僅 Local 模式）
  handleButtons();
  handleJoystick();

  // 馬達脈衝輸出
  handleDriverPulse(V1, "V1");
  handleDriverPulse(V2, "V2");
  handleDriverPulse(V3, "V3");
  handleDriverPulse(V4, "V4");
  handleDriverPulse(V5, "V5");

  // ★ 序列埠讀取：只在有資料時才讀，絕不 block
  if (Serial.available()) {
    String cmd = Serial.readStringUntil('\n');
    handleSerial(cmd);
  }

  // ★ MPU 輸出：millis() 非阻塞計時，每 500ms 讀一次
  printMPU6050();
}
