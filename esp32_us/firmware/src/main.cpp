// =============================================================================
// ESP32-Stepper-System2  —  CV5-compatible firmware (US microscope stage)
//
// Base: github.com/KevinCKHo/ESP32-Stepper-Motor-Breakout-Board  firmware V6
// Adds: the Taiwan OptiCore CV5 Arduino-Mega serial protocol, so the CV5 Python
//       app (mega_controller.py) can drive this board unchanged.
//
// Three ways to control it (all share one motion engine and one state):
//   1. Wi-Fi AP "ESP32-Stepper-System2" / 12345678, web UI at http://192.168.4.1/
//   2. USB serial 115200 — CV5 / Mega protocol (FWD, REV, STOP, SPD, STEP, STATUS ...)
//   3. USB serial 115200 — web-bridge commands (PING, MOVE, JSON ...) used by
//      host/scope_bridge.py to serve the same web UI over USB
//
// Physical motors (MP6500 drivers, full step):
//   X = Motor1 (STEP 27 / DIR 14)  +dir = "Right"    limits: +35  -34
//   Y = Motor2 (STEP 25 / DIR 26)  +dir = "Up"       limits: +39  -36
//   Z = Motor3 (STEP 19 / DIR 18)  +dir = "Forward"  limits: +22  -23
//   A = Motor4 (STEP 32 / DIR 33)  +dir = "Forward"  no limits
//   ("+dir" is the web-UI slider > 90 direction, same as the original firmware)
//
// CV5 virtual axes -> physical motor
//   V1 (coarse Z knob), V2 (fine Z knob), V3 (stage lift)  -> Z
//   V4 (front/back) and V6 (V4 helper)                      -> Y
//   V5 (left/right)                                         -> X
//   V7 (spare)                                              -> A
//   CV5 "FWD" = physical +dir, unless INVERT <motor> 1 is set (saved in flash).
//
// Several virtual axes share the Z motor. Rule: while Z is running, a FWD/REV
// in the SAME direction from another alias joins the running move (keeps its
// speed) — this makes CV5 "SyncZ" (FWD V2 + FWD V3) run Z at the V2 speed.
// STOP on ANY alias stops the physical motor. STEP always takes over.
// =============================================================================
#include <WiFi.h>
#include <WebServer.h>
#include <DHT.h>
#include <Preferences.h>
#include "soc/gpio_struct.h"

#define FW_VERSION "ESP32-CV5-2026-12-04"

// --- DHT11 Environmental Sensor Configuration ---
#define DHTPIN 21
#define DHTTYPE DHT11
DHT dht(DHTPIN, DHTTYPE);

// --- RGB status LED ---
const int bluPin = 4;
const int redPin = 16;
const int grnPin = 17;

// --- Wi-Fi Access Point Credentials ---
const char* ssid = "ESP32-Stepper-System2";
const char* password = "12345678";

// --- Limit Switch Pins (switch to GND) ---
const int limXmin = 34; // Left limit
const int limXmax = 35; // Right limit
const int limYmin = 36; // Down limit
const int limYmax = 39; // Up limit
const int limZmin = 23; // Backward limit
const int limZmax = 22; // Forward limit

WebServer server(80);

// =============================================================================
// Motion engine: one hardware timer ISR generates STEP pulses for all motors
// =============================================================================
#define TICK_US        20      // ISR period (µs)
#define MIN_HALF_US    500     // fastest half-period = 1000 full steps/s (original web max)
#define NOPIN          255
#define LIMIT_DEBOUNCE 3       // consecutive ISR ticks a switch must read LOW

enum { MX = 0, MY = 1, MZ = 2, MA = 3, NMOT = 4 };
enum { EVT_NONE = 0, EVT_DONE = 1, EVT_LIMIT = 2 };
#define OWNER_NONE -1
#define OWNER_WEB   7          // virtual axes use 0..6 (V1..V7)

struct Motor {
  const char* name;
  uint8_t stepPin, dirPin;
  uint8_t posLim, negLim;      // limit hit while moving + / - (NOPIN = none)
  uint8_t dirLevelPos;         // DIR pin level for +dir
  volatile bool running;
  volatile bool posDir;
  volatile uint32_t halfTicks;
  volatile uint32_t ticks;
  volatile bool level;
  volatile int32_t target;     // -1 = continuous
  volatile int32_t count;      // full steps since this move started
  volatile uint8_t evt;
  volatile uint8_t evtPin;
  volatile uint8_t limCnt;
  volatile int8_t owner;
};

Motor mot[NMOT] = {
  {"X", 27, 14, 35, 34, HIGH},
  {"Y", 25, 26, 39, 36, LOW },   // original firmware flips Y
  {"Z", 19, 18, 22, 23, HIGH},
  {"A", 32, 33, NOPIN, NOPIN, HIGH},
};

portMUX_TYPE motionMux = portMUX_INITIALIZER_UNLOCKED;
hw_timer_t* stepTimer = nullptr;
volatile bool limitsEnabled = true;

static inline bool IRAM_ATTR pinIsHigh(uint8_t pin, uint32_t in0, uint32_t in1) {
  return pin < 32 ? ((in0 >> pin) & 1) : ((in1 >> (pin - 32)) & 1);
}
static inline void IRAM_ATTR pinWrite(uint8_t pin, bool high) {
  if (pin < 32) { if (high) GPIO.out_w1ts = (1UL << pin); else GPIO.out_w1tc = (1UL << pin); }
  else { if (high) GPIO.out1_w1ts.val = (1UL << (pin - 32)); else GPIO.out1_w1tc.val = (1UL << (pin - 32)); }
}

void IRAM_ATTR onStepTick() {
  uint32_t in0 = GPIO.in;
  uint32_t in1 = GPIO.in1.val;
  portENTER_CRITICAL_ISR(&motionMux);
  for (int i = 0; i < NMOT; i++) {
    Motor& m = mot[i];
    if (!m.running) continue;
    if (limitsEnabled) {
      uint8_t lp = m.posDir ? m.posLim : m.negLim;
      if (lp != NOPIN && !pinIsHigh(lp, in0, in1)) {
        if (++m.limCnt >= LIMIT_DEBOUNCE) {
          m.running = false; m.level = false; pinWrite(m.stepPin, false);
          m.evt = EVT_LIMIT; m.evtPin = lp;
          continue;
        }
      } else {
        m.limCnt = 0;
      }
    }
    if (++m.ticks >= m.halfTicks) {
      m.ticks = 0;
      m.level = !m.level;
      pinWrite(m.stepPin, m.level);
      if (!m.level) {                       // falling edge = one full step done
        m.count++;
        if (m.target > 0 && m.count >= m.target) {
          m.running = false;
          m.evt = EVT_DONE;
        }
      }
    }
  }
  portEXIT_CRITICAL_ISR(&motionMux);
}

// =============================================================================
// Persistent config: INVERT / SCALE per physical motor
// =============================================================================
Preferences prefs;
bool  cfgInvert[NMOT] = {false, false, false, false};
float cfgScale[NMOT]  = {1.0f, 1.0f, 1.0f, 1.0f};

void loadConfig() {
  prefs.begin("cv5", false);
  for (int i = 0; i < NMOT; i++) {
    char k[8];
    snprintf(k, sizeof(k), "inv%s", mot[i].name);   cfgInvert[i] = prefs.getBool(k, false);
    snprintf(k, sizeof(k), "scl%s", mot[i].name);   cfgScale[i]  = prefs.getFloat(k, 1.0f);
  }
}
void saveConfig(int i) {
  char k[8];
  snprintf(k, sizeof(k), "inv%s", mot[i].name);   prefs.putBool(k, cfgInvert[i]);
  snprintf(k, sizeof(k), "scl%s", mot[i].name);   prefs.putFloat(k, cfgScale[i]);
}

// =============================================================================
// Global state (shared by web UI, USB bridge and CV5 protocol)
// =============================================================================
bool virtualEmergencyStop = false;
bool ledEnabled = true;
bool thermalEmergencyStop = false;
int  sVal[NMOT]     = {90, 90, 90, 90};     // web slider values (90 = stop)
int  lastSVal[NMOT] = {90, 90, 90, 90};
bool motor4Enabled = false;
float currentTemp = 0;
float currentHum = 0;
unsigned long lastDHTRead = 0;

// LED: AUTO (status colours) or manual override from CV5 "LIGHT"
bool lightAuto = true;
bool lightRed = false, lightYellow = false, lightGreen = false;
int  lastR = -1, lastG = -1, lastB = -1;

// --- CV5 virtual axes ---
struct VAxis {
  const char* name;
  uint8_t motor;
  bool dirFwd;          // last FWD/REV (STEP uses it, like the Mega)
  uint32_t halfUs;      // SPD value = half period in µs (Mega semantics)
  int32_t stepCount;
  int32_t target;
};
VAxis vax[7] = {
  {"V1", MZ, true, 500, 0, -1},
  {"V2", MZ, true, 500, 0, -1},
  {"V3", MZ, true, 500, 0, -1},
  {"V4", MY, true, 500, 0, -1},
  {"V5", MX, true, 500, 0, -1},
  {"V6", MY, true, 500, 0, -1},
  {"V7", MA, true, 500, 0, -1},
};

bool masterStop() { return virtualEmergencyStop || thermalEmergencyStop; }

bool limitPressed(uint8_t pin) { return pin != NOPIN && digitalRead(pin) == LOW; }

uint32_t halfTicksFor(uint32_t halfUs) {
  if (halfUs < MIN_HALF_US) halfUs = MIN_HALF_US;
  return (halfUs + TICK_US - 1) / TICK_US;
}

int vaxisIndex(const char* name) {
  for (int i = 0; i < 7; i++) if (!strcmp(name, vax[i].name)) return i;
  return -1;
}

// Remember how far the owning virtual axis got (Mega STATUS "STEP=")
void snapshotOwner(int mi) {
  int8_t o = mot[mi].owner;
  if (o >= 0 && o < 7) vax[o].stepCount = mot[mi].count;
}

void stopMotor(int mi) {
  portENTER_CRITICAL(&motionMux);
  mot[mi].running = false;
  mot[mi].level = false;
  pinWrite(mot[mi].stepPin, false);
  portEXIT_CRITICAL(&motionMux);
  snapshotOwner(mi);
}

void stopAllMotors() { for (int i = 0; i < NMOT; i++) stopMotor(i); }

void printLimitEvent(uint8_t pin, int8_t owner, int mi) {
  Serial.print("EVENT LIMIT ");
  Serial.print(pin);
  Serial.print(" ");
  if (owner >= 0 && owner < 7) Serial.println(vax[owner].name);
  else { Serial.print("WEB-"); Serial.println(mot[mi].name); }
}

// Start a move. Returns false if blocked (E-stop / limit already pressed).
bool startMotor(int mi, int8_t owner, bool posDir, uint32_t halfUs, int32_t target) {
  Motor& m = mot[mi];
  if (masterStop()) return false;
  if (limitsEnabled && limitPressed(posDir ? m.posLim : m.negLim)) {
    if (m.running) stopMotor(mi);
    printLimitEvent(posDir ? m.posLim : m.negLim, owner, mi);
    return false;
  }
  if (m.running) stopMotor(mi);
  digitalWrite(m.dirPin, posDir ? m.dirLevelPos : !m.dirLevelPos);
  portENTER_CRITICAL(&motionMux);
  m.posDir = posDir;
  m.halfTicks = halfTicksFor(halfUs);
  m.ticks = 0;
  m.level = false;
  m.target = target;
  m.count = 0;
  m.evt = EVT_NONE;
  m.limCnt = 0;
  m.owner = owner;
  m.running = true;
  portEXIT_CRITICAL(&motionMux);
  return true;
}

uint32_t scaledHalfUs(int vi) {
  float h = vax[vi].halfUs * cfgScale[vax[vi].motor];
  if (h > 2000000.0f) h = 2000000.0f;
  return (uint32_t)h;
}

bool physDirFor(int vi, bool fwd) { return cfgInvert[vax[vi].motor] ? !fwd : fwd; }

// =============================================================================
// RGB status LED
// =============================================================================
void writeRGB(int r, int g, int b) {
  if (r == lastR && g == lastG && b == lastB) return;
  lastR = r; lastG = g; lastB = b;
  analogWrite(redPin, r);
  analogWrite(grnPin, g);
  analogWrite(bluPin, b);
}

void updateLED() {
  if (!ledEnabled) { writeRGB(0, 0, 0); return; }
  if (!lightAuto) {
    int r = (lightRed || lightYellow) ? 255 : 0;
    int g = lightGreen ? 255 : (lightYellow ? 100 : 0);
    writeRGB(r, g, 0);
    return;
  }
  bool anyLimit = limitPressed(limXmin) || limitPressed(limXmax) || limitPressed(limYmin) ||
                  limitPressed(limYmax) || limitPressed(limZmin) || limitPressed(limZmax);
  if (masterStop()) writeRGB(255, 0, 0);
  else if (anyLimit) writeRGB(255, 100, 0);
  else writeRGB(0, 255, 0);
}

// ---------------------------------------------------------------------------
// HTML Interface (unchanged from the original firmware)
// ---------------------------------------------------------------------------
void handleRoot() {
  // static: keeps this multi-KB string out of loopTask's stack
  static const char index_html[] PROGMEM = R"rawliteral(

<!DOCTYPE html>
<html><head>
<title>Microscope Control</title>
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<style>
/* Reset default margins and padding for a clean look */
*{box-sizing:border-box;margin:0;padding:0;}
/* Main background styling: Dark theme, centered content */
body{font-family:-apple-system,sans-serif;background:#1c1c1e;display:flex;justify-content:center;padding:20px;}
.shell{width:100%;max-width:390px;}
.card{background:rgba(44,44,46,0.95);border-radius:22px;padding:20px;margin-bottom:12px;border:0.5px solid rgba(255,255,255,0.1);}
.lbl{font-size:11px;font-weight:600;letter-spacing:.08em;text-transform:uppercase;color:rgba(255,255,255,0.4);margin-bottom:10px;}
.title{font-size:22px;font-weight:600;color:#fff;margin-bottom:16px;}
.speed{font-size:32px;font-weight:300;color:#fff;text-align:center;}
.spdsub{font-size:12px;color:rgba(255,255,255,0.35);text-align:center;margin-bottom:12px;}
input[type=range]{-webkit-appearance:none;width:100%;height:6px;background:rgba(255,255,255,0.12);border-radius:3px;outline:none;}
input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:28px;height:28px;background:#fff;border-radius:50%;}
.tgl{width:51px;height:31px;border-radius:16px;border:none;float:right;}
.tgl.off{background:rgba(255,255,255,0.14);}
.tgl.on{background:#ff3b30;}
.tgl.led-on{background:#34c759;}
.swg{display:grid;grid-template-columns:1fr 1fr;gap:8px;}
.swp{border-radius:12px;padding:8px;text-align:center;background:rgba(255,255,255,0.07);font-size:10px;color:rgba(255,255,255,0.4);}
.swp.hit{background:rgba(255,59,48,0.2);color:#ff3b30;}
/* Temperature/Humidity Styles */
.env-grid{display:grid;grid-template-columns:1fr 1fr;gap:15px;text-align:center;}
.env-val{font-size:24px;font-weight:500;color:#ffffff;margin-top:5px;}
</style>
</head><body>
<div class="shell">
  <div class="card">
    <button class="tgl off" id="btnE" onclick="toggleE()"></button>
    <div class="title">Microscope</div>
    <div style="color:rgba(255,255,255,0.4);font-size:13px;" id="esub">System Armed</div>
  </div>
  <div class="card">
    <div class="lbl">Environment</div>
    <div class="env-grid">
      <div><div class="lbl">Temperature</div><div class="env-val" id="dispT">--°C</div></div>
      <div><div class="lbl">Humidity</div><div class="env-val" id="dispH">--%</div></div>
    </div>
  </div>
  <div class="card">
    <div class="lbl">Motor 1 (X-Axis)</div>
    <div class="speed" id="spd1">0</div>
    <div class="spdsub" id="dir1">Stopped</div>
    <input type="range" min="0" max="180" value="90" id="sl1" oninput="onSl(1,this.value)" onpointerup="rstSl(1)">
  </div>
  <div class="card">
    <div class="lbl">Motor 2 (Y-Axis)</div>
    <div class="speed" id="spd2">0</div>
    <div class="spdsub" id="dir2">Stopped</div>
    <input type="range" min="0" max="180" value="90" id="sl2" oninput="onSl(2,this.value)" onpointerup="rstSl(2)">
  </div>
  <div class="card">
    <div class="lbl">Motor 3 (Z-Axis)</div>
    <div class="speed" id="spd3">0</div>
    <div class="spdsub" id="dir3">Stopped</div>
    <input type="range" min="0" max="180" value="90" id="sl3" oninput="onSl(3,this.value)" onpointerup="rstSl(3)">
  </div>
  <div class="card">
    <button class="tgl off" id="btnM4" onclick="toggleM4()"></button>
    <div class="lbl">Motor 4 (Extra-Axis)</div>
    <div class="speed" id="spd4">0</div>
    <div class="spdsub" id="dir4">Disabled</div>
    <input type="range" min="0" max="180" value="90" id="sl4" disabled oninput="onSl(4,this.value)" onpointerup="rstSl(4)">
  </div>
  <div class="card">
    <div class="lbl">Limits</div>
    <div class="swg" id="swg">
      <div class="swp" id="xm">X MIN</div><div class="swp" id="xx">X MAX</div>
      <div class="swp" id="ym">Y MIN</div><div class="swp" id="yx">Y MAX</div>
      <div class="swp" id="zm">Z MIN</div><div class="swp" id="zx">Z MAX</div>
    </div>
    <div style="margin-top:20px; padding-top:15px; border-top:0.5px solid rgba(255,255,255,0.1);">
      <button class="tgl led-on" id="btnL" onclick="toggleLED()"></button>
      <div class="lbl" style="margin-top:8px;">Status LED</div>
    </div>
  </div>
</div>
<script>
let eOn = false;
let ledOn = true;
let m4On = false;
let limits = {xm:false, xx:false, ym:false, yx:false, zm:false, zx:false};
let moveCtrls = [null, null, null, null];
const dirLabels = {
  1: { fwd: 'Right',    rev: 'Left'      },
  2: { fwd: 'Up',       rev: 'Down'      },
  3: { fwd: 'Forward',  rev: 'Backward' },
  4: { fwd: 'Forward',  rev: 'Backward' }
};
function toggleE() {
  eOn = !eOn;
  document.getElementById('btnE').className = 'tgl ' + (eOn ? 'on' : 'off');
  fetch('/estop?active=' + (eOn ? '1' : '0'));
  const disabled = eOn;
  document.getElementById('sl1').disabled = disabled;
  document.getElementById('sl2').disabled = disabled;
  document.getElementById('sl3').disabled = disabled;
  document.getElementById('sl4').disabled = disabled || !m4On;
}
function toggleM4() {
  m4On = !m4On;
  document.getElementById('btnM4').className = 'tgl ' + (m4On ? 'on' : 'off');
  fetch('/motor4?enable=' + (m4On ? '1' : '0'));
  if (!m4On) {
    document.getElementById('sl4').value = 90;
    document.getElementById('spd4').textContent = '0';
  }
  document.getElementById('dir4').textContent = m4On ? 'Stopped' : 'Disabled';
  document.getElementById('sl4').disabled = eOn || !m4On;
}
function toggleLED() {
  ledOn = !ledOn;
  document.getElementById('btnL').className = 'tgl ' + (ledOn ? 'led-on' : 'off');
  fetch('/led?enable=' + (ledOn ? '1' : '0'));
}
function onSl(m, v) {
  if (eOn) return;
  if (m === 4 && !m4On) return;
  let val = parseInt(v);
  if (m === 1) {
    if (limits.xm && val < 90) val = 90;
    if (limits.xx && val > 90) val = 90;
  } else if (m === 2) {
    if (limits.ym && val < 90) val = 90;
    if (limits.yx && val > 90) val = 90;
  } else if (m === 3) {
    if (limits.zm && val < 90) val = 90;
    if (limits.zx && val > 90) val = 90;
  }
  document.getElementById('sl' + m).value = val;
  const db = (val >= 88 && val <= 92);
  const lbl = dirLabels[m];
  document.getElementById('spd'+m).textContent = db ? '0' : Math.round(Math.abs(val-90)/90*100);
  document.getElementById('dir'+m).textContent = db ? 'Stopped' : (val > 90 ? lbl.fwd : lbl.rev);
  if (moveCtrls[m-1]) moveCtrls[m-1].abort();
  moveCtrls[m-1] = new AbortController();
  fetch(`/move?m=${m}&v=${val}`, { signal: moveCtrls[m-1].signal });
}
function rstSl(m) {
  document.getElementById('sl'+m).value = 90;
  onSl(m, 90);
}
setInterval(() => {
  fetch('/status').then(r => r.json()).then(d => {
    limits = d;
    ['xm','xx','ym','yx','zm','zx'].forEach(k => {
      document.getElementById(k).className = 'swp ' + (d[k] ? 'hit' : '');
    });
    document.getElementById('dispT').textContent = d.t + "°C";
    document.getElementById('dispH').textContent = d.h + "%";
    // Update the UI text to show WHY the system is locked
    const sub = document.getElementById('esub');
    if (d.therm) {
      sub.textContent = "OVERHEAT LOCKOUT";
      sub.style.color = "#ff3b30";
    } else {
      sub.textContent = eOn ? "Manual E-Stop" : "System Armed";
      sub.style.color = "rgba(255,255,255,0.4)";
    }

    // Disable sliders if thermal lock is active
    const lockout = eOn || d.therm;
    document.getElementById('sl1').disabled = lockout;
    document.getElementById('sl2').disabled = lockout;
    document.getElementById('sl3').disabled = lockout;
    document.getElementById('sl4').disabled = lockout || !m4On;
  });
}, 50);
</script>
</body></html>
  )rawliteral";
  server.send(200, "text/html; charset=utf-8", index_html);
}

// =============================================================================
// Shared command logic (web UI, USB bridge)
// =============================================================================
void applyMove(int motor, int val) {
  if (motor >= 1 && motor <= 3) sVal[motor - 1] = val;
  if (motor == 4 && motor4Enabled) sVal[MA] = val;
}

void applyMotor4(bool enable) {
  motor4Enabled = enable;
  if (!motor4Enabled) sVal[MA] = 90;
}

String buildStatusJson() {
  String j = "{";
  j += "\"xm\":" + String(digitalRead(limXmin) == LOW ? "true":"false") + ",";
  j += "\"xx\":" + String(digitalRead(limXmax) == LOW ? "true":"false") + ",";
  j += "\"ym\":" + String(digitalRead(limYmin) == LOW ? "true":"false") + ",";
  j += "\"yx\":" + String(digitalRead(limYmax) == LOW ? "true":"false") + ",";
  j += "\"zm\":" + String(digitalRead(limZmin) == LOW ? "true":"false") + ",";
  j += "\"zx\":" + String(digitalRead(limZmax) == LOW ? "true":"false") + ",";
  j += "\"t\":" + String(currentTemp, 1) + ",";
  j += "\"h\":" + String(currentHum, 1) + ",";
  j += "\"therm\":" + String(thermalEmergencyStop ? "true" : "false") + "}";
  return j;
}

// --- Wi-Fi API handlers (same URLs/replies as the original firmware) ---
void handleMove() {
  if (server.hasArg("m") && server.hasArg("v")) {
    applyMove(server.arg("m").toInt(), server.arg("v").toInt());
    server.send(200, "text/plain", "OK");
  }
}
void handleMotor4() {
  if (server.hasArg("enable")) {
    applyMotor4(server.arg("enable") == "1");
    server.send(200, "text/plain", "OK");
  }
}
void handleEStop() {
  if (server.hasArg("active")) {
    virtualEmergencyStop = (server.arg("active") == "1");
    server.send(200, "text/plain", "OK");
  }
}
void handleLED() {
  if (server.hasArg("enable")) {
    ledEnabled = (server.arg("enable") == "1");
    server.send(200, "text/plain", "OK");
  }
}
void handleStatus() {
  server.send(200, "application/json", buildStatusJson());
}

// Web sliders -> motion engine (acts only when a slider value changes)
void processWeb() {
  for (int i = 0; i < NMOT; i++) {
    if (i == MA && !motor4Enabled) sVal[MA] = 90;
    int sv = sVal[i];
    if (sv == lastSVal[i]) continue;
    lastSVal[i] = sv;
    bool neutral = (sv >= 88 && sv <= 92);
    if (neutral || masterStop()) {
      if (mot[i].running && mot[i].owner == OWNER_WEB) stopMotor(i);
      continue;
    }
    int freq = map(abs(sv - 90), 1, 90, 16, 1000);       // steps/s, same as original
    uint32_t halfUs = 500000UL / (uint32_t)freq;
    bool posDir = sv > 90;
    if (mot[i].running && mot[i].owner == OWNER_WEB && mot[i].posDir == posDir) {
      portENTER_CRITICAL(&motionMux);
      mot[i].halfTicks = halfTicksFor(halfUs);              // change speed on the fly
      portEXIT_CRITICAL(&motionMux);
    } else if (!startMotor(i, OWNER_WEB, posDir, halfUs, -1)) {
      sVal[i] = 90; lastSVal[i] = 90;                       // blocked by limit / E-stop
    }
  }
}

// =============================================================================
// Events from the ISR -> serial (CV5 format)
// =============================================================================
void processEvents() {
  for (int i = 0; i < NMOT; i++) {
    uint8_t e, pin; int8_t o;
    portENTER_CRITICAL(&motionMux);
    e = mot[i].evt; pin = mot[i].evtPin; o = mot[i].owner;
    mot[i].evt = EVT_NONE;
    portEXIT_CRITICAL(&motionMux);
    if (e == EVT_NONE) continue;
    snapshotOwner(i);
    if (e == EVT_DONE) {
      if (o >= 0 && o < 7) { Serial.print("EVENT DONE "); Serial.println(vax[o].name); }
    } else if (e == EVT_LIMIT) {
      printLimitEvent(pin, o, i);
      if (o == OWNER_WEB) { sVal[i] = 90; lastSVal[i] = 90; }
    }
  }
}

bool lastMasterStop = false;
void processSafety() {
  bool ms = masterStop();
  if (ms && !lastMasterStop) {
    stopAllMotors();
    for (int i = 0; i < NMOT; i++) { sVal[i] = 90; lastSVal[i] = 90; }
    Serial.println(thermalEmergencyStop ? "EVENT ESTOP THERM" : "EVENT ESTOP WEB");
  }
  lastMasterStop = ms;
}

// =============================================================================
// CV5 (Arduino Mega) protocol
// =============================================================================
void printAxisStatus(int vi) {
    Motor& m = mot[vax[vi].motor];
    bool owns = (m.owner == vi);
    bool running = owns && m.running;
    Serial.print("STATUS ");
    Serial.print(vax[vi].name);
    Serial.print(running ? " RUNNING" : " STOPPED");
    Serial.print(" DIR=");
    Serial.print(vax[vi].dirFwd ? "FWD" : "REV");
    Serial.print(" SPD=");
    Serial.print(vax[vi].halfUs);
    Serial.print(" STEP=");
    Serial.print(owns ? (long)m.count : (long)vax[vi].stepCount);
    Serial.print(" TARGET=");
    Serial.println((long)vax[vi].target);
}

// Exactly like the Mega: "MODE ..." + 5 axis lines (CV5 reads exactly 6 lines)
void printStatus() {
  Serial.println("MODE REMOTE");
  for (int vi = 0; vi < 5; vi++) printAxisStatus(vi);
}

// Extra info for this board (V6, V7, limits, sensors) — separate command
void printStatusX() {
  for (int vi = 5; vi < 7; vi++) printAxisStatus(vi);
  Serial.print("STATUS BOARD ESP32 LIMITS=");
  Serial.print(limitsEnabled ? "ON" : "OFF");
  Serial.print(" ESTOP="); Serial.print(virtualEmergencyStop ? 1 : 0);
  Serial.print(" THERM="); Serial.print(thermalEmergencyStop ? 1 : 0);
  Serial.print(" T="); Serial.print(currentTemp, 1);
  Serial.print(" H="); Serial.print(currentHum, 1);
  Serial.print(" XMIN="); Serial.print(limitPressed(limXmin));
  Serial.print(" XMAX="); Serial.print(limitPressed(limXmax));
  Serial.print(" YMIN="); Serial.print(limitPressed(limYmin));
  Serial.print(" YMAX="); Serial.print(limitPressed(limYmax));
  Serial.print(" ZMIN="); Serial.print(limitPressed(limZmin));
  Serial.print(" ZMAX="); Serial.println(limitPressed(limZmax));
}

void printConfig() {
  Serial.print("OK CFG");
  for (int i = 0; i < NMOT; i++) { Serial.print(" INVERT_"); Serial.print(mot[i].name); Serial.print("="); Serial.print(cfgInvert[i] ? 1 : 0); }
  for (int i = 0; i < NMOT; i++) { Serial.print(" SCALE_");  Serial.print(mot[i].name); Serial.print("="); Serial.print(cfgScale[i], 2); }
  Serial.print(" MIN_HALF_US="); Serial.println(MIN_HALF_US);
}

int motorIndex(const char* s) {
  for (int i = 0; i < NMOT; i++) if (!strcmp(s, mot[i].name)) return i;
  return -1;
}

void resetAxes() {
  stopAllMotors();
  for (int i = 0; i < 7; i++) {
    vax[i].dirFwd = true; vax[i].halfUs = 500; vax[i].stepCount = 0; vax[i].target = -1;
  }
}

void cmdRun(int vi, bool fwd, const char* verb) {
  vax[vi].dirFwd = fwd;
  vax[vi].target = -1;
  int mi = vax[vi].motor;
  bool pd = physDirFor(vi, fwd);
  Motor& m = mot[mi];
  if (m.running && m.owner >= 0 && m.owner < 7 && m.owner != vi && m.posDir == pd) {
    // another alias of this motor is already moving the same way: join it
  } else if (!startMotor(mi, vi, pd, scaledHalfUs(vi), -1)) {
    Serial.print(masterStop() ? "ERR ESTOP ACTIVE " : "ERR LIMIT ACTIVE ");
    Serial.println(vax[vi].name);
    return;
  }
  Serial.print("OK "); Serial.print(verb); Serial.print(" "); Serial.println(vax[vi].name);
}

void handleCommand(char* line) {
  // upper-case and split into up to 3 tokens
  for (char* c = line; *c; ++c) *c = toupper(*c);
  char raw[96]; strncpy(raw, line, sizeof(raw) - 1); raw[sizeof(raw) - 1] = 0;
  char* t0 = strtok(line, " \t");
  if (!t0) return;
  char* t1 = strtok(NULL, " \t");
  char* t2 = strtok(NULL, " \t");

  // ---- MPU (not on this board; same replies as the Mega) ----
  if (!strcmp(t0, "MPU")) {
    if (t1 && !strcmp(t1, "OFF"))         Serial.println("OK MPU OFF");
    else if (t1 && !strcmp(t1, "STATUS")) Serial.println("MPU STATUS OFF");
    else                                  Serial.println("ERR MPU NOT SUPPORTED");
    return;
  }

  // ---- system ----
  if (!strcmp(t0, "STOPALL") || (!strcmp(t0, "STOP") && (!t1 || !strcmp(t1, "ALL")))) {
    stopAllMotors();
    for (int i = 0; i < NMOT; i++) { sVal[i] = 90; lastSVal[i] = 90; }
    Serial.println("OK STOP ALL");
    return;
  }
  if (!strcmp(t0, "INIT"))    { resetAxes(); Serial.println("OK INIT"); return; }
  if (!strcmp(t0, "VERSION")) { Serial.println("OK VERSION:" FW_VERSION); return; }
  if (!strcmp(t0, "STATUS"))  { printStatus(); return; }
  if (!strcmp(t0, "STATUSX")) { printStatusX(); return; }
  if (!strcmp(t0, "MODE"))    { Serial.println("OK MODE REMOTE"); return; }   // no local panel
  if (!strcmp(t0, "LIMITS")) {
    if (t1 && (!strcmp(t1, "ON") || !strcmp(t1, "OFF"))) {
      limitsEnabled = !strcmp(t1, "ON");
      Serial.print("OK LIMITS "); Serial.println(t1);
    } else Serial.println("ERR LIMITS FORMAT");
    return;
  }
  if (!strcmp(t0, "LIGHT")) {
    if (t1 && !strcmp(t1, "TOGGLE") && t2) {
      lightAuto = false;
      if (!strcmp(t2, "RED")) lightRed = !lightRed;
      else if (!strcmp(t2, "YELLOW")) lightYellow = !lightYellow;
      else if (!strcmp(t2, "GREEN")) lightGreen = !lightGreen;
      Serial.print("OK LIGHT TOGGLE "); Serial.println(t2);         // BUZZER: none on this board
    } else if (t1) {
      if (!strcmp(t1, "AUTO")) lightAuto = true;
      else {
        lightAuto = false;
        lightRed    = !strcmp(t1, "RED")    || !strcmp(t1, "ALL");
        lightYellow = !strcmp(t1, "YELLOW") || !strcmp(t1, "ALL");
        lightGreen  = !strcmp(t1, "GREEN")  || !strcmp(t1, "ALL");
      }
      Serial.print("OK LIGHT "); Serial.println(t1);
    } else Serial.println("ERR LIGHT FORMAT");
    return;
  }

  // ---- board config (saved in flash) ----
  if (!strcmp(t0, "CFG")) { printConfig(); return; }
  if (!strcmp(t0, "INVERT") || !strcmp(t0, "SCALE")) {
    int mi = t1 ? motorIndex(t1) : -1;
    if (mi < 0 || !t2) { Serial.println("ERR usage: INVERT <X|Y|Z|A> <0|1>  /  SCALE <X|Y|Z|A> <0.1-100>"); return; }
    if (t0[0] == 'I') {
      cfgInvert[mi] = (t2[0] == '1');
    } else {
      float f = atof(t2);
      if (f < 0.1f || f > 100.0f) { Serial.println("ERR SCALE RANGE 0.1-100"); return; }
      cfgScale[mi] = f;
    }
    saveConfig(mi);
    printConfig();
    return;
  }

  // ---- web-bridge commands (host/scope_bridge.py) ----
  if (!strcmp(t0, "PING")) { Serial.println("PONG ESP32-Stepper-System2 USB2 CV5"); return; }
  if (!strcmp(t0, "JSON")) { Serial.println(buildStatusJson()); return; }
  if (!strcmp(t0, "MOVE")) {
    if (!t1 || !t2) { Serial.println("ERR usage: MOVE <m> <v>"); return; }
    int m = atoi(t1), v = atoi(t2);
    if (m < 1 || m > 4 || v < 0 || v > 180) { Serial.println("ERR range"); return; }
    applyMove(m, v);
    Serial.println("OK");
    return;
  }
  if (!strcmp(t0, "ESTOP") || !strcmp(t0, "M4") || !strcmp(t0, "LED")) {
    if (!t1 || (strcmp(t1, "0") && strcmp(t1, "1"))) { Serial.println("ERR usage: <cmd> 0|1"); return; }
    bool on = (t1[0] == '1');
    if (t0[0] == 'E') virtualEmergencyStop = on;
    else if (t0[0] == 'M') applyMotor4(on);
    else ledEnabled = on;
    Serial.println("OK");
    return;
  }

  // ---- CV5 axis commands ----
  int vi = t1 ? vaxisIndex(t1) : -1;
  if (!strcmp(t0, "FWD") || !strcmp(t0, "REV")) {
    if (vi < 0) { Serial.println("ERR BAD AXIS"); return; }
    cmdRun(vi, t0[0] == 'F', t0);
    return;
  }
  if (!strcmp(t0, "STOP")) {
    if (vi < 0) { Serial.println("ERR BAD AXIS"); return; }
    stopMotor(vax[vi].motor);                    // any alias stops the physical motor
    Serial.print("OK STOP "); Serial.println(vax[vi].name);
    return;
  }
  if (!strcmp(t0, "SPD")) {
    if (!t2) { Serial.println("ERR SPD FORMAT"); return; }
    if (vi < 0) { Serial.println("ERR BAD AXIS"); return; }
    long val = atol(t2);
    if (val < 50) { Serial.println("ERR SPD TOO LOW"); return; }
    vax[vi].halfUs = (uint32_t)val;
    Motor& m = mot[vax[vi].motor];
    if (m.running && m.owner == vi) {
      portENTER_CRITICAL(&motionMux);
      m.halfTicks = halfTicksFor(scaledHalfUs(vi));
      portEXIT_CRITICAL(&motionMux);
    }
    Serial.print("OK SPD "); Serial.print(vax[vi].name); Serial.print(" "); Serial.println(val);
    return;
  }
  if (!strcmp(t0, "STEP")) {
    if (!t2) { Serial.println("ERR STEP FORMAT"); return; }
    if (vi < 0) { Serial.println("ERR BAD AXIS"); return; }
    long n = atol(t2);
    if (n <= 0) { Serial.println("ERR STEP COUNT"); return; }
    vax[vi].target = n;
    vax[vi].stepCount = 0;
    if (!startMotor(vax[vi].motor, vi, physDirFor(vi, vax[vi].dirFwd), scaledHalfUs(vi), n)) {
      Serial.print(masterStop() ? "ERR ESTOP ACTIVE " : "ERR LIMIT ACTIVE ");
      Serial.println(vax[vi].name);
      return;
    }
    Serial.print("OK STEP "); Serial.print(vax[vi].name); Serial.print(" "); Serial.println(n);
    return;
  }

  Serial.print("ERR UNKNOWN CMD: ");
  Serial.println(raw);
}

// Non-blocking line reader
static char serialBuf[96];
static uint8_t serialLen = 0;
void handleSerialInput() {
  while (Serial.available()) {
    char c = (char)Serial.read();
    if (c == '\r') continue;
    if (c == '\n') {
      serialBuf[serialLen] = '\0';
      if (serialLen) handleCommand(serialBuf);
      serialLen = 0;
    } else if (serialLen < sizeof(serialBuf) - 1) {
      serialBuf[serialLen++] = c;
    } else {
      serialLen = 0;
      Serial.println("ERR LINE TOO LONG");
    }
  }
}

// =============================================================================
void setup() {
  Serial.begin(115200);

  pinMode(redPin, OUTPUT);
  pinMode(grnPin, OUTPUT);
  pinMode(bluPin, OUTPUT);
  for (int i = 0; i < NMOT; i++) {
    pinMode(mot[i].stepPin, OUTPUT); digitalWrite(mot[i].stepPin, LOW);
    pinMode(mot[i].dirPin, OUTPUT);  digitalWrite(mot[i].dirPin, mot[i].dirLevelPos);
    mot[i].running = false; mot[i].owner = OWNER_NONE; mot[i].evt = EVT_NONE;
  }
  pinMode(limXmin, INPUT_PULLUP); pinMode(limXmax, INPUT_PULLUP);
  pinMode(limYmin, INPUT_PULLUP); pinMode(limYmax, INPUT_PULLUP);
  pinMode(limZmin, INPUT_PULLUP); pinMode(limZmax, INPUT_PULLUP);

  loadConfig();

  stepTimer = timerBegin(0, 80, true);              // 80 MHz / 80 = 1 MHz
  timerAttachInterrupt(stepTimer, &onStepTick, true);
  timerAlarmWrite(stepTimer, TICK_US, true);
  timerAlarmEnable(stepTimer);

  dht.begin();

  WiFi.softAP(ssid, password);
  server.on("/", handleRoot);
  server.on("/move", handleMove);
  server.on("/estop", handleEStop);
  server.on("/led", handleLED);
  server.on("/status", handleStatus);
  server.on("/motor4", handleMotor4);
  server.begin();

  Serial.println("OK MOTOR-BOARD READY VER:" FW_VERSION);
}

void loop() {
  server.handleClient();
  handleSerialInput();
  processEvents();

  // DHT11 read briefly blocks interrupts: read every 1 s while idle, every 10 s while moving
  bool anyRunning = mot[0].running || mot[1].running || mot[2].running || mot[3].running;
  unsigned long now = millis();
  if ((!anyRunning && now - lastDHTRead >= 1000) || now - lastDHTRead >= 10000) {
    lastDHTRead = now;
    float t = dht.readTemperature();
    float h = dht.readHumidity();
    if (!isnan(t) && !isnan(h)) { currentTemp = t; currentHum = h; thermalEmergencyStop = (currentTemp > 40.0); }
  }

  processSafety();
  processWeb();
  updateLED();
}
