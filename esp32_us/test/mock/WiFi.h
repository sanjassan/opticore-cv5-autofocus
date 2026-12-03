#pragma once
#include "Arduino.h"
struct WiFiMock { void softAP(const char*, const char*) {} };
extern WiFiMock WiFi;
