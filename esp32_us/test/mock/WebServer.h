#pragma once
#include "Arduino.h"
struct WebServer {
  WebServer(int) {}
  void on(const char*, void (*)()) {}
  void begin() {}
  void handleClient() {}
  bool hasArg(const char*) { return false; }
  String arg(const char*) { return String(""); }
  void send(int, const char*, const char*) {}
  void send(int, const char*, const String&) {}
};
