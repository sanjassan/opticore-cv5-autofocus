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
};

DriverMotor V1 = {2, 3, 4, false, true, 300, -1, 0};
DriverMotor V2 = {5, 6, 7, false, true, 300, -1, 0};
DriverMotor V3 = {8, 9, 10, false, true, 300, -1, 0};
DriverMotor V4 = {22, 24, 26, false, true, 300, -1, 0};
DriverMotor V5 = {23, 25, 27, false, true, 300, -1, 0};

// =========================
// Buttons / Joystick / Mode
// =========================
const int V1_FWD_BTN = A0;
const int V1_REV_BTN = A1;

const int JOY_X = A2;
const int JOY_Y = A3;
const int JOY_SW = A4;

const int MODE_SWITCH = A5;     // HIGH = Local, LOW = Remote
const int STOP_ALL_BTN = A6;    // Always active

const int JOY_LOW  = 250;
const int JOY_HIGH = 750;

bool lastA0 = HIGH;
bool lastA1 = HIGH;
bool lastA6 = HIGH;
bool lastModeState = HIGH;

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
  return digitalRead(MODE_SWITCH) == LOW;
}

// =========================
// MPU6050 setup / read
// =========================
void setupMPU6050() {
  Wire.begin();

  // ★ 防止 I2C 掛死：設定 3ms 超時，失敗時自動重置匯流排
  Wire.setWireTimeout(3000, true);

  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x6B);   // PWR_MGMT_1
  Wire.write(0x00);   // wake up
  byte err = Wire.endTransmission(true);

  if (err == 0) {
    Serial.println("OK MPU READY");
  } else {
    Serial.print("ERR MPU WAKE ");
    Serial.println(err);
  }
}

bool readMPU6050(float &Ax, float &Ay, float &Az,
                 float &Gx, float &Gy, float &Gz,
                 float &Temp, float &Pitch, float &Roll) {

  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);
  byte err = Wire.endTransmission(false);

  if (err != 0) {
    // 不逐次印錯誤，避免序列埠被淹沒
    return false;
  }

  int n = Wire.requestFrom(MPU_ADDR, 14, true);

  if (n < 14) {
    return false;
  }

  int16_t AcX = Wire.read() << 8 | Wire.read();
  int16_t AcY = Wire.read() << 8 | Wire.read();
  int16_t AcZ = Wire.read() << 8 | Wire.read();

  int16_t TempRaw = Wire.read() << 8 | Wire.read();

  int16_t GyX = Wire.read() << 8 | Wire.read();
  int16_t GyY = Wire.read() << 8 | Wire.read();
  int16_t GyZ = Wire.read() << 8 | Wire.read();

  Ax = AcX / 16384.0;
  Ay = AcY / 16384.0;
  Az = AcZ / 16384.0;

  Gx = GyX / 131.0;
  Gy = GyY / 131.0;
  Gz = GyZ / 131.0;

  Temp = TempRaw / 340.0 + 36.53;

  Pitch = atan2(Ax, sqrt(Ay * Ay + Az * Az)) * 180.0 / PI;
  Roll  = atan2(Ay, sqrt(Ax * Ax + Az * Az)) * 180.0 / PI;

  return true;
}

// ★ 非阻塞 MPU 輸出：只用 millis() 計時，不在迴圈中 block
void printMPU6050() {
  if (!mpuEnabled) return;

  unsigned long now = millis();
  if (now - lastMpuPrint < MPU_PRINT_INTERVAL) return;
  lastMpuPrint = now;

  float Ax, Ay, Az, Gx, Gy, Gz, Temp, Pitch, Roll;

  if (!readMPU6050(Ax, Ay, Az, Gx, Gy, Gz, Temp, Pitch, Roll)) {
    mpuFailCount++;
    if (mpuFailCount >= MPU_MAX_FAIL) {
      // ★ 連續失敗太多次 → 自動關閉，避免 I2C 持續卡死
      mpuEnabled = false;
      mpuFailCount = 0;
      Serial.println("ERR MPU AUTO DISABLED");
    }
    return;
  }

  // 成功讀取 → 重置失敗計數
  mpuFailCount = 0;

  Serial.print("MPU ");
  Serial.print("AX="); Serial.print(Ax, 3);
  Serial.print(" AY="); Serial.print(Ay, 3);
  Serial.print(" AZ="); Serial.print(Az, 3);
  Serial.print(" GX="); Serial.print(Gx, 3);
  Serial.print(" GY="); Serial.print(Gy, 3);
  Serial.print(" GZ="); Serial.print(Gz, 3);
  Serial.print(" TEMP="); Serial.print(Temp, 2);
  Serial.print(" PITCH="); Serial.print(Pitch, 2);
  Serial.print(" ROLL="); Serial.println(Roll, 2);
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
  pinMode(V1_FWD_BTN, INPUT_PULLUP);
  pinMode(V1_REV_BTN, INPUT_PULLUP);

  pinMode(JOY_SW, INPUT_PULLUP);
  pinMode(MODE_SWITCH, INPUT_PULLUP);
  pinMode(STOP_ALL_BTN, INPUT_PULLUP);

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

  lastModeState = digitalRead(MODE_SWITCH);

  Serial.println("OK READY VER:2026-06-10-MPU-FIX");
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
  digitalWrite(m.dirPin, dir ? HIGH : LOW);
}

void stepDriverMotor(DriverMotor &m, bool dir, long steps) {
  m.direction = dir;
  m.running = true;
  m.targetSteps = steps;
  m.stepCount = 0;
  digitalWrite(m.dirPin, dir ? HIGH : LOW);
}

void stopDriverMotor(DriverMotor &m) {
  m.running = false;
  m.targetSteps = -1;
  digitalWrite(m.pulPin, LOW);
}

void handleDriverPulse(DriverMotor &m, const char* name) {
  if (!m.running) return;

  digitalWrite(m.dirPin, m.direction ? HIGH : LOW);

  digitalWrite(m.pulPin, HIGH);
  delayMicroseconds(m.stepDelay);

  digitalWrite(m.pulPin, LOW);
  delayMicroseconds(m.stepDelay);

  m.stepCount++;

  if (m.targetSteps > 0 && m.stepCount >= m.targetSteps) {
    m.running = false;
    Serial.print("EVENT DONE ");
    Serial.println(name);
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
// A6 always active
// =========================
void handleEmergencyStop() {
  bool a6 = digitalRead(STOP_ALL_BTN);
  if (lastA6 == HIGH && a6 == LOW) {
    stopAll();
    Serial.println("EVENT ESTOP A6");
  }
  lastA6 = a6;
}

// =========================
// A5 mode switch change
// =========================
void handleModeSwitchChange() {
  bool nowModeState = digitalRead(MODE_SWITCH);
  if (nowModeState != lastModeState) {
    stopAll();
    Serial.print("EVENT MODE ");
    Serial.println(remoteMode() ? "REMOTE" : "LOCAL");
  }
  lastModeState = nowModeState;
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
// Local buttons
// =========================
void handleButtons() {
  if (remoteMode()) return;

  bool a0 = digitalRead(V1_FWD_BTN);
  bool a1 = digitalRead(V1_REV_BTN);

  if (lastA0 == HIGH && a0 == LOW) {
    startDriverMotor(V1, true);
    Serial.println("OK BTN FWD V1");
  }
  if (lastA1 == HIGH && a1 == LOW) {
    startDriverMotor(V1, false);
    Serial.println("OK BTN REV V1");
  }

  lastA0 = a0;
  lastA1 = a1;
}

// =========================
// Local joystick  X=V4, Y=V5
// =========================
void handleJoystick() {
  if (remoteMode()) return;

  int x = analogRead(JOY_X);
  int y = analogRead(JOY_Y);

  if      (x > JOY_HIGH) startDriverMotor(V4, true);
  else if (x < JOY_LOW)  startDriverMotor(V4, false);
  else if (V4.running) { stopDriverMotor(V4); Serial.println("OK JOY STOP V4"); }

  if      (y > JOY_HIGH) startDriverMotor(V5, true);
  else if (y < JOY_LOW)  startDriverMotor(V5, false);
  else if (V5.running) { stopDriverMotor(V5); Serial.println("OK JOY STOP V5"); }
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
    mpuEnabled = true;
    mpuFailCount = 0;
    Serial.println("OK MPU ON");
    return;
  }
  if (cmd == "MPU OFF") {
    mpuEnabled = false;
    mpuFailCount = 0;
    Serial.println("OK MPU OFF");
    return;
  }
  if (cmd == "MPU STATUS") {
    Serial.print("MPU STATUS ");
    Serial.println(mpuEnabled ? "ON" : "OFF");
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
