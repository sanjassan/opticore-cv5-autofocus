import serial
import time

PORT = "/dev/ttyUSB1"
BAUD = 115200

print(f"Opening serial port {PORT}...")
try:
    ser = serial.Serial(PORT, BAUD, timeout=1.0)
    print("Waiting 3 seconds for Arduino reset...")
    time.sleep(3)
    
    # Read boot messages
    while ser.in_waiting:
        print(f"[BOOT] {ser.readline().decode(errors='ignore').strip()}")
        
    print("\nSending 'VERSION' command...")
    ser.write(b"VERSION\n")
    ser.flush()
    time.sleep(0.5)
    
    while ser.in_waiting:
        print(f"[VERSION] {ser.readline().decode(errors='ignore').strip()}")
        
    print("\nSending 'STATUS' command...")
    ser.write(b"STATUS\n")
    ser.flush()
    time.sleep(0.5)
    
    while ser.in_waiting:
        print(f"[STATUS] {ser.readline().decode(errors='ignore').strip()}")
        
    ser.close()
    print("Done.")
except Exception as e:
    print(f"Error: {e}")
