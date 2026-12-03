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

// 2026-06-23 重新接線：全部移至 22~38 大排針，LED/蜂鳴器移至 35~41
// 備份：mega_backup_20260623.ino
DriverMotor V1 = {22, 24, 26, false, true, 300, -1, 0, 0, false};  // PUL=22 DIR=24 ENA=26
DriverMotor V2 = {23, 25, 27, false, true, 300, -1, 0, 0, false};  // PUL=23 DIR=25 ENA=27
DriverMotor V3 = {28, 30, 32, false, true, 300, -1, 0, 0, false};  // PUL=28 DIR=30 ENA=32
DriverMotor V4 = {29, 31, 33, false, true, 300, -1, 0, 0, false};  // PUL=29 DIR=31 ENA=33
DriverMotor V5 = {34, 36, 38, false, true, 300, -1, 0, 0, false};  // PUL=34 DIR=36 ENA=38

// =========================
// Buttons / Joystick / Mode
// 2026-06-23 重接：搖桿移至 A8/A9/A10，按鈕移至 A11~A15
// 舊：搖桿 A5/A6/A7，按鈕 A0/A1/A2/A3/A4
// =========================
const int V3_FWD_BTN = A11;  // 上（平台 V3 正轉）  舊 A0
const int V3_REV_BTN = A12;  // 下（平台 V3 反轉）  舊 A1

const int STOPALL_BTN  = A13;   // 急停  舊 A2
const int RESERVED_A14 = A14;   // 保留  舊 A3

const int MODE_SWITCH  = A15;   // LOW=Remote / HIGH=Local  舊 A4
const int JOY_X        = A8;    // 類比搖桿 X → V4  舊 A5
const int JOY_Y        = A9;    // 類比搖桿 Y → V5  舊 A6
const int JOY_SW       = A10;   // 搖桿按鍵  舊 A7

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
// 軟體模式覆寫：A4 接線不穩時用 UI 強制鎖定模式，忽略實體開關抖動
// 0 = AUTO（跟隨 A4 實體開關）, 1 = 強制 REMOTE, 2 = 強制 LOCAL
int modeOverride = 1;   // 預設強制 REMOTE，避免接線不穩導致無法操控馬達

bool V4_by_joy = false;
bool V5_by_joy = false;

// =========================
// Limit switches
// =========================
const int LIMIT_V123 = 40;   // 舊 34
const int LIMIT_V4   = 42;   // 舊 35
const int LIMIT_V5   = 44;   // 舊 36

bool limitV123Triggered = false;
bool limitV4Triggered = false;
bool limitV5Triggered = false;

// 限位開關軟體總開關：接線不穩造成誤觸時，可由 UI 關閉（預設開啟＝安全）
bool limitsEnabled = true;
// 去抖：限位腳需「持續」LOW 達此時間才視為真正觸發，濾除接線雜訊造成的瞬間誤觸
const unsigned long LIMIT_DEBOUNCE_MS = 40;
unsigned long limV123LowSince = 0;
unsigned long limV4LowSince   = 0;
unsigned long limV5LowSince   = 0;

// =========================
// 指示燈 + 蜂鳴器（繼電器驅動）
//   紅 D29 = 急停 / 限位觸發
//   黃 D30 = 馬達轉動中
//   綠 D28 = 正常待機
//   蜂鳴器 D31 = 暫無功能
// 多數繼電器模組為 active-LOW（寫 LOW 才導通）。若燈號相反，
// 把 LED_ACTIVE_LOW 改成 false 重新燒錄即可。
// =========================
const int LED_GREEN  = 35;   // 綠 G
const int LED_RED    = 39;   // 紅 R
const int LED_YELLOW = 37;   // 黃 Y
const int BUZZER     = 41;   // 蜂鳴器

const bool LED_ACTIVE_LOW = true;   // 繼電器模組為 active-LOW（LOW 點亮）
bool ledManualOverride = false;     // LIGHT 測試指令時暫停自動狀態燈

inline void ledWrite(int pin, bool on) {
  digitalWrite(pin, (on ^ LED_ACTIVE_LOW) ? HIGH : LOW);
}
// 讀回目前邏輯狀態（on=true）；OUTPUT 腳 digitalRead 會回傳最後寫入值
inline bool ledState(int pin) {
  return (digitalRead(pin) == HIGH) ^ LED_ACTIVE_LOW;
}
inline void ledToggle(int pin) { ledWrite(pin, !ledState(pin)); }
// 顏色名稱 -> 腳位（含 BUZZER）；找不到回 -1
inline int ledPinByName(const String& name) {
  if (name == "RED")    return LED_RED;
  if (name == "YELLOW") return LED_YELLOW;
  if (name == "GREEN")  return LED_GREEN;
  if (name == "BUZZER") return BUZZER;
  return -1;
}

// =========================
// Mode
// =========================
bool remoteMode() {
  if (modeOverride == 1) return true;    // 強制 REMOTE
  if (modeOverride == 2) return false;   // 強制 LOCAL
  return debouncedModeState == LOW;      // AUTO：跟隨 A4 實體開關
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
// 馬達激磁(ENA)管理
//   只有「轉動中」才通電出力,停下立即釋放,消除 DM542 待機保持電流
//   造成的嗡聲/微振(特別是 V3 影響畫面銳利度)。
//   此接線:ENA=LOW 激磁(enable / 通電出力)、ENA=HIGH 釋放(disable / 斷電)。
//   ── energizeMotor() 在 start/step 送脈衝前呼叫;releaseMotor() 在 stop / 走完 /
//      限位 / 急停 / reset 時呼叫。所以待機時所有軸都是釋放狀態(不振動)。
// =========================
const unsigned long ENA_SETTLE_US = 1200;  // 激磁後等驅動器穩定再送脈衝,避免首步掉步
inline void energizeMotor(DriverMotor &m) { digitalWrite(m.enaPin, LOW); }
inline void releaseMotor(DriverMotor &m)  { digitalWrite(m.enaPin, HIGH); }

// =========================
// Setup
// =========================
void setupDriverMotor(DriverMotor &m) {
  pinMode(m.pulPin, OUTPUT);
  pinMode(m.dirPin, OUTPUT);
  pinMode(m.enaPin, OUTPUT);

  digitalWrite(m.pulPin, LOW);
  digitalWrite(m.dirPin, HIGH);
  digitalWrite(m.enaPin, HIGH);   // 開機待機 = 釋放(不通電、不振動)
}

void setupInputs() {
  pinMode(V3_FWD_BTN, INPUT_PULLUP);
  pinMode(V3_REV_BTN, INPUT_PULLUP);

  pinMode(STOPALL_BTN, INPUT_PULLUP);
  pinMode(RESERVED_A14, INPUT_PULLUP);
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
  setupLights();
  setupMPU6050();

  debouncedModeState = digitalRead(MODE_SWITCH);
  pendingModeState = debouncedModeState;

  Serial.println("OK MOTOR-BOARD READY VER:2026-06-23-REWIRE3");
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
  energizeMotor(m);                 // 轉動前先激磁
  delayMicroseconds(ENA_SETTLE_US); // 等驅動器穩定,避免首步掉步
  m.direction = dir;
  m.running = true;
  m.targetSteps = -1;
  m.lastStepTime = micros();
  m.pulseState = false;
  digitalWrite(m.dirPin, dir ? HIGH : LOW);
  digitalWrite(m.pulPin, LOW);
}

void stepDriverMotor(DriverMotor &m, bool dir, long steps) {
  energizeMotor(m);                 // 轉動前先激磁
  delayMicroseconds(ENA_SETTLE_US); // 等驅動器穩定,避免首步掉步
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
  releaseMotor(m);                  // 停下立即釋放,待機不通電(不振動)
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
        releaseMotor(m);            // 走完步數立即釋放,待機不通電(不振動)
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
  digitalWrite(m.enaPin, HIGH);   // reset 後待機 = 釋放(不通電、不振動)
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
  Serial.print("EVENT LIMIT "); Serial.print(LIMIT_V123); Serial.println(" V123");
}

void stopV4Limit() {
  stopDriverMotor(V4);
  Serial.print("EVENT LIMIT "); Serial.print(LIMIT_V4); Serial.println(" V4");
}

void stopV5Limit() {
  stopDriverMotor(V5);
  Serial.print("EVENT LIMIT "); Serial.print(LIMIT_V5); Serial.println(" V5");
}

// =========================
// 指示燈
// =========================
void setupLights() {
  pinMode(LED_GREEN,  OUTPUT);
  pinMode(LED_RED,    OUTPUT);
  pinMode(LED_YELLOW, OUTPUT);
  pinMode(BUZZER,     OUTPUT);
  ledWrite(LED_GREEN,  false);
  ledWrite(LED_RED,    false);
  ledWrite(LED_YELLOW, false);
  ledWrite(BUZZER,     false);
}

bool anyMotorRunning() {
  return V1.running || V2.running || V3.running || V4.running || V5.running;
}

bool faultActive() {
  // 急停鈕按住（A2 LOW）或任一限位觸發
  return (digitalRead(STOPALL_BTN) == LOW) ||
         limitV123Triggered || limitV4Triggered || limitV5Triggered;
}

// 紅=急停/限位、黃=運轉、綠=待機（紅優先 > 黃 > 綠）
void updateStatusLights() {
  if (ledManualOverride) return;   // LIGHT 測試指令期間不自動覆寫
  bool red    = faultActive();
  bool yellow = !red && anyMotorRunning();
  bool green   = !red && !yellow;
  ledWrite(LED_RED,    red);
  ledWrite(LED_YELLOW, yellow);
  ledWrite(LED_GREEN,  green);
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
      // 有軟體覆寫時，實體開關抖動只更新狀態、不動作（不 stopAll、不切模式）
      if (modeOverride == 0) {
        stopAll();
        Serial.print("EVENT MODE ");
        Serial.println(debouncedModeState == LOW ? "REMOTE" : "LOCAL");
      }
    }
  }
}

// =========================
// Limits — 去抖 + 軟體總開關（接線不穩時避免誤觸而把馬達卡住）
// =========================
void handleLimits() {
  if (!limitsEnabled) {   // 軟體關閉：不因限位停馬達，並清掉所有觸發狀態
    limitV123Triggered = limitV4Triggered = limitV5Triggered = false;
    limV123LowSince = limV4LowSince = limV5LowSince = 0;
    return;
  }

  unsigned long now = millis();
  bool limV123 = digitalRead(LIMIT_V123);
  bool limV4   = digitalRead(LIMIT_V4);
  bool limV5   = digitalRead(LIMIT_V5);

  // 每條限位線：需「持續」LOW 達 LIMIT_DEBOUNCE_MS 才視為真觸發，瞬間雜訊不算
  if (limV123 == LOW) {
    if (limV123LowSince == 0) limV123LowSince = now;
    if (!limitV123Triggered && (now - limV123LowSince) >= LIMIT_DEBOUNCE_MS) {
      limitV123Triggered = true;
      stopV123();
      Serial.println("EVENT LIMIT V123");
    }
  } else { limV123LowSince = 0; limitV123Triggered = false; }

  if (limV4 == LOW) {
    if (limV4LowSince == 0) limV4LowSince = now;
    if (!limitV4Triggered && (now - limV4LowSince) >= LIMIT_DEBOUNCE_MS) {
      limitV4Triggered = true;
      stopV4Limit();
      Serial.println("EVENT LIMIT V4");
    }
  } else { limV4LowSince = 0; limitV4Triggered = false; }

  if (limV5 == LOW) {
    if (limV5LowSince == 0) limV5LowSince = now;
    if (!limitV5Triggered && (now - limV5LowSince) >= LIMIT_DEBOUNCE_MS) {
      limitV5Triggered = true;
      stopV5Limit();
      Serial.println("EVENT LIMIT V5");
    }
  } else { limV5LowSince = 0; limitV5Triggered = false; }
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

  // ── MODE 軟體覆寫（UI 按鈕用，A4 接線不穩時鎖定模式）─────────
  // MODE REMOTE = 強制遠端（鍵盤/UI 可操控馬達，忽略 A4 抖動）
  // MODE LOCAL  = 強制本地（搖桿/實體按鈕）
  // MODE AUTO   = 交還 A4 實體開關
  // 放在遠端模式檢查之前，故任何模式下都能切換。
  if (cmd.startsWith("MODE")) {
    String arg = (cmd.length() > 4) ? cmd.substring(4) : "";
    arg.trim();
    arg.toUpperCase();
    if (arg == "") {   // 查詢目前模式
      Serial.print("OK MODE ");
      Serial.print(modeOverride == 1 ? "REMOTE" : modeOverride == 2 ? "LOCAL" : "AUTO");
      Serial.print(" EFFECTIVE ");
      Serial.println(remoteMode() ? "REMOTE" : "LOCAL");
      return;
    }
    if      (arg == "REMOTE") modeOverride = 1;
    else if (arg == "LOCAL")  modeOverride = 2;
    else if (arg == "AUTO")   modeOverride = 0;
    else { Serial.println("ERR MODE ARG"); return; }
    stopAll();   // 切換模式時先停所有馬達，安全
    Serial.print("OK MODE ");
    Serial.print(arg);
    Serial.print(" EFFECTIVE ");
    Serial.println(remoteMode() ? "REMOTE" : "LOCAL");
    return;
  }

  // ── LIMITS 限位開關（查詢 / 軟體開關，接線不穩時可關閉）─────────
  // LIMITS        = 查詢目前狀態與各限位腳原始電位（診斷接線用）
  // LIMITS ON/OFF = 啟用 / 停用限位自動停止
  if (cmd.startsWith("LIMITS")) {
    String arg = (cmd.length() > 6) ? cmd.substring(6) : "";
    arg.trim();
    arg.toUpperCase();
    if      (arg == "ON")  limitsEnabled = true;
    else if (arg == "OFF") limitsEnabled = false;
    else if (arg != "")    { Serial.println("ERR LIMITS ARG"); return; }
    Serial.print("OK LIMITS ");
    Serial.print(limitsEnabled ? "ON" : "OFF");
    Serial.print(" V123=");  Serial.print(digitalRead(LIMIT_V123) == LOW ? "TRIG" : "open");
    Serial.print(" V4=");    Serial.print(digitalRead(LIMIT_V4)   == LOW ? "TRIG" : "open");
    Serial.print(" V5=");    Serial.println(digitalRead(LIMIT_V5) == LOW ? "TRIG" : "open");
    return;
  }

  // ── LIGHT 測試指令（UI 按鈕用）─────────
  // LIGHT RED|YELLOW|GREEN|BUZZER|ALL = 手動點亮並暫停自動狀態燈
  // LIGHT OFF = 全部關閉（仍手動）
  // LIGHT AUTO = 交還自動狀態燈控制
  if (cmd.startsWith("LIGHT")) {
    String arg = (cmd.length() > 5) ? cmd.substring(5) : "";
    arg.trim();
    arg.toUpperCase();
    if (arg == "AUTO") {
      ledManualOverride = false;
      Serial.println("OK LIGHT AUTO");
      return;
    }
    // LIGHT TOGGLE <RED|YELLOW|GREEN|BUZZER>：單顆獨立反相（不影響其他顆）
    if (arg.startsWith("TOGGLE")) {
      String c = arg.substring(6); c.trim();
      int pin = ledPinByName(c);
      if (pin < 0) { Serial.println("ERR LIGHT ARG"); return; }
      ledManualOverride = true;
      ledToggle(pin);
      Serial.print("OK LIGHT TOGGLE "); Serial.print(c);
      Serial.println(ledState(pin) ? " ON" : " OFF");
      return;
    }
    ledManualOverride = true;
    ledWrite(LED_RED,    false);
    ledWrite(LED_YELLOW, false);
    ledWrite(LED_GREEN,  false);
    ledWrite(BUZZER,     false);
    if (arg == "RED")         ledWrite(LED_RED,    true);
    else if (arg == "YELLOW") ledWrite(LED_YELLOW, true);
    else if (arg == "GREEN")  ledWrite(LED_GREEN,  true);
    else if (arg == "BUZZER") ledWrite(BUZZER,     true);
    else if (arg == "ALL") {
      ledWrite(LED_RED,    true);
      ledWrite(LED_YELLOW, true);
      ledWrite(LED_GREEN,  true);
    } else if (arg != "OFF") {
      Serial.println("ERR LIGHT ARG");
      return;
    }
    Serial.print("OK LIGHT ");
    Serial.println(arg);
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

  // 運動指令僅 Remote 模式（A4=LOW）接受；Local 模式用搖桿/實體按鈕
  if (!remoteMode()) {
    if (verb == "FWD" || verb == "REV" || verb == "SPD" || verb == "STEP") {
      Serial.println("ERR NOT REMOTE MODE");
      return;
    }
  }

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

  // ★ 指示燈狀態更新（紅=急停/限位、黃=運轉、綠=待機）
  updateStatusLights();

  // ★ MPU 輸出：millis() 非阻塞計時，每 500ms 讀一次
  printMPU6050();
}
