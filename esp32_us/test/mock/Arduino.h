// Minimal Arduino/ESP32 mock so main.cpp can be compiled and run on Linux.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cctype>
#include <cmath>
using std::isnan;
#include <string>
#include <unistd.h>
#include <fcntl.h>
#include <time.h>

#define IRAM_ATTR
#define PROGMEM
#define HIGH 1
#define LOW 0
#define OUTPUT 1
#define INPUT_PULLUP 2

inline unsigned long micros_() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1000000UL + t.tv_nsec / 1000; }
inline unsigned long millis() { return micros_() / 1000; }
inline long map(long x, long a, long b, long c, long d) { return (x - a) * (d - c) / (b - a) + c; }

// ---- GPIO simulation ----
extern int g_level[64];
extern int g_mode[64];
extern int g_analog[64];
inline void pinMode(int p, int m) { g_mode[p] = m; if (m == INPUT_PULLUP) g_level[p] = 1; }
inline void digitalWrite(int p, int v) { g_level[p] = v ? 1 : 0; }
inline int digitalRead(int p) { return g_level[p]; }
inline void analogWrite(int p, int v) { g_analog[p] = v; }

// ---- String ----
class String {
 public:
  std::string s;
  String() {}
  String(const char* c) : s(c) {}
  String(const std::string& x) : s(x) {}
  String(float f, int d) { char b[32]; snprintf(b, sizeof b, "%.*f", d, f); s = b; }
  String(int i) : s(std::to_string(i)) {}
  String& operator+=(const String& o) { s += o.s; return *this; }
  String& operator+=(const char* o) { s += o; return *this; }
  friend String operator+(const String& a, const String& b) { return String(a.s + b.s); }
  friend String operator+(const char* a, const String& b) { return String(std::string(a) + b.s); }
  friend String operator+(const String& a, const char* b) { return String(a.s + b); }
  bool operator==(const char* o) const { return s == o; }
  int toInt() const { return atoi(s.c_str()); }
  const char* c_str() const { return s.c_str(); }
};

// ---- Serial over stdin/stdout (connected to a pty by the test) ----
struct SerialMock {
  void begin(int) { fcntl(0, F_SETFL, fcntl(0, F_GETFL) | O_NONBLOCK); setvbuf(stdout, nullptr, _IONBF, 0); }
  int peek_ = -1;
  int available() { if (peek_ >= 0) return 1; unsigned char c; if (::read(0, &c, 1) == 1) { peek_ = c; return 1; } return 0; }
  int read() { if (peek_ < 0 && !available()) return -1; int c = peek_; peek_ = -1; return c; }
  void w(const std::string& x) { fputs(x.c_str(), stdout); }
  void print(const char* x) { w(x); }
  void print(const String& x) { w(x.s); }
  void print(char x) { w(std::string(1, x)); }
  void print(int x) { w(std::to_string(x)); }
  void print(unsigned x) { w(std::to_string(x)); }
  void print(long x) { w(std::to_string(x)); }
  void print(unsigned long x) { w(std::to_string(x)); }
  void print(bool x) { w(x ? "1" : "0"); }
  void print(double x, int d = 2) { char b[32]; snprintf(b, sizeof b, "%.*f", d, x); w(b); }
  template <class T> void println(T x) { print(x); w("\r\n"); }
  void println(double x, int d) { print(x, d); w("\r\n"); }
  void println() { w("\r\n"); }
};
extern SerialMock Serial;

// ---- FreeRTOS / timer stubs ----
typedef int portMUX_TYPE;
#define portMUX_INITIALIZER_UNLOCKED 0
#define portENTER_CRITICAL(x) (void)0
#define portEXIT_CRITICAL(x) (void)0
#define portENTER_CRITICAL_ISR(x) (void)0
#define portEXIT_CRITICAL_ISR(x) (void)0
struct hw_timer_t {};
extern void (*g_isr)();
inline hw_timer_t* timerBegin(int, int, bool) { static hw_timer_t t; return &t; }
inline void timerAttachInterrupt(hw_timer_t*, void (*f)(), bool) { g_isr = f; }
inline void timerAlarmWrite(hw_timer_t*, int, bool) {}
inline void timerAlarmEnable(hw_timer_t*) {}
