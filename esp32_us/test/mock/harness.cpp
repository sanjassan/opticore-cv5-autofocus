// Runs the firmware on Linux: stdin/stdout = serial; simulates the 20 us timer ISR.
// Also counts rising edges on each STEP pin (written to /tmp/steps.txt) so tests can
// verify step counts, and reads /tmp/limits.txt ("<pin> <0|1>" lines) to press switches.
#include "Arduino.h"
#include "soc/gpio_struct.h"
#include "WiFi.h"
int g_level[64]; int g_mode[64]; int g_analog[64];
SerialMock Serial; WiFiMock WiFi; GpioMock GPIO; void (*g_isr)() = nullptr;
void setup(); void loop();
int main() {
  setup();
  const int stepPins[4] = {27, 25, 19, 32};
  long rises[4] = {0, 0, 0, 0}; int prev[4] = {0, 0, 0, 0};
  unsigned long last = micros_(), lastDump = 0, lastLim = 0;
  for (;;) {
    loop();
    unsigned long now = micros_();
    int n = 0;
    while (now - last >= 20 && n < 2000) {          // catch up ISR ticks
      last += 20; n++;
      if (g_isr) g_isr();
      for (int i = 0; i < 4; i++) { int l = g_level[stepPins[i]]; if (l && !prev[i]) rises[i]++; prev[i] = l; }
    }
    if (now - last > 100000) last = now;            // don't spiral if starved
    if (now - lastDump > 20000) {
      lastDump = now;
      FILE* f = fopen("/tmp/steps.txt", "w"); if (f) { fprintf(f, "%ld %ld %ld %ld\n", rises[0], rises[1], rises[2], rises[3]); fclose(f); }
    }
    if (now - lastLim > 20000) {
      lastLim = now;
      FILE* f = fopen("/tmp/limits.txt", "r");
      if (f) { int p, v; while (fscanf(f, "%d %d", &p, &v) == 2) if (p >= 0 && p < 64) g_level[p] = v; fclose(f); }
    }
    usleep(5);
  }
}
