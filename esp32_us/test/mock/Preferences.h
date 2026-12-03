#pragma once
#include "Arduino.h"
#include <map>
struct Preferences {
  std::map<std::string, float> f; std::map<std::string, bool> b;
  void begin(const char*, bool) {}
  bool getBool(const char* k, bool d) { return b.count(k) ? b[k] : d; }
  float getFloat(const char* k, float d) { return f.count(k) ? f[k] : d; }
  void putBool(const char* k, bool v) { b[k] = v; }
  void putFloat(const char* k, float v) { f[k] = v; }
};
