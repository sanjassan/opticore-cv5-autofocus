import Jetson.GPIO as GPIO
import time

GPIO.setmode(GPIO.BOARD)
GPIO.setup(16, GPIO.OUT, initial=GPIO.LOW)

# 手動切換，用三用電表量 Pin 16 電壓
print("輸出 HIGH")
GPIO.output(16, GPIO.HIGH)
time.sleep(15)

print("輸出 LOW")
GPIO.output(16, GPIO.LOW)
time.sleep(3)

GPIO.cleanup()
