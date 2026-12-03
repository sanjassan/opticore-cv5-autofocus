#!/usr/bin/env bash
# Compile esp32_us/firmware/src/main.cpp for Linux (mock Arduino), run it on a pty,
# and test it with the CV5 mega_controller.py. No hardware needed.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
g++ -std=c++17 -O1 -Wall -Wno-unused-variable -I"$HERE/mock" -include Arduino.h -x c++ \
    "$HERE/../firmware/src/main.cpp" "$HERE/mock/harness.cpp" -o /tmp/fw_sim
printf "34 1\n35 1\n36 1\n39 1\n22 1\n23 1\n" > /tmp/limits.txt
python3 "$HERE/mock/run_sim.py" & SIM=$!
trap 'kill $SIM 2>/dev/null; pkill -f /tmp/fw_sim 2>/dev/null || true' EXIT
sleep 1.5
python3 "$HERE/test_cv5_protocol.py" 2>&1 | grep -vE "TX\]|RX\]|^\[MOTOR\]"
