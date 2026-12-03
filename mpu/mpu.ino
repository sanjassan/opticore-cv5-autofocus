#include <Wire.h>

const int MPU_ADDR = 0x68;

const unsigned long PRINT_INTERVAL = 500;
unsigned long lastPrintTime = 0;

bool mpuEnabled = true;

void setup() {
  Serial.begin(115200);
  Serial.setTimeout(10);
  Wire.begin();

  // 喚醒 MPU6050
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x6B);
  Wire.write(0x00);
  byte err = Wire.endTransmission(true);

  Serial.println("OK MPU ARDUINO READY");

  if (err == 0) {
    Serial.println("OK MPU6050 CONNECTED");
  } else {
    Serial.print("ERR MPU6050 WAKE ");
    Serial.println(err);
  }

  Serial.println("COMMANDS: MPU ON / MPU OFF / MPU STATUS");
}

void loop() {
  handleSerialCommand();
  printMPU6050();
}

void handleSerialCommand() {
  if (!Serial.available()) return;

  String cmd = Serial.readStringUntil('\n');
  cmd.trim();

  if (cmd == "MPU ON") {
    mpuEnabled = true;
    Serial.println("OK MPU ON");
  }
  else if (cmd == "MPU OFF") {
    mpuEnabled = false;
    Serial.println("OK MPU OFF");
  }
  else if (cmd == "MPU STATUS") {
    Serial.print("MPU ");
    Serial.println(mpuEnabled ? "ON" : "OFF");
  }
  else if (cmd.length() > 0) {
    Serial.println("ERR UNKNOWN_CMD");
  }
}

bool readMPU6050(
  float &Ax, float &Ay, float &Az,
  float &Gx, float &Gy, float &Gz,
  float &Temp, float &Pitch, float &Roll
) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);
  byte err = Wire.endTransmission(false);

  if (err != 0) {
    Serial.print("ERR MPU WRITE ");
    Serial.println(err);
    return false;
  }

  int n = Wire.requestFrom(MPU_ADDR, 14, true);

  if (n < 14) {
    Serial.print("ERR MPU READ BYTES ");
    Serial.println(n);
    return false;
  }

  int16_t AcX = Wire.read() << 8 | Wire.read();
  int16_t AcY = Wire.read() << 8 | Wire.read();
  int16_t AcZ = Wire.read() << 8 | Wire.read();

  int16_t TempRaw = Wire.read() << 8 | Wire.read();

  int16_t GyX = Wire.read() << 8 | Wire.read();
  int16_t GyY = Wire.read() << 8 | Wire.read();
  int16_t GyZ = Wire.read() << 8 | Wire.read();

  Ax = AcX / 16384.0;
  Ay = AcY / 16384.0;
  Az = AcZ / 16384.0;

  Gx = GyX / 131.0;
  Gy = GyY / 131.0;
  Gz = GyZ / 131.0;

  Temp = TempRaw / 340.0 + 36.53;

  Pitch = atan2(Ax, sqrt(Ay * Ay + Az * Az)) * 180.0 / PI;
  Roll  = atan2(Ay, sqrt(Ax * Ax + Az * Az)) * 180.0 / PI;

  return true;
}

void printMPU6050() {
  if (!mpuEnabled) return;

  unsigned long now = millis();

  if (now - lastPrintTime < PRINT_INTERVAL) return;

  lastPrintTime = now;

  float Ax, Ay, Az;
  float Gx, Gy, Gz;
  float Temp, Pitch, Roll;

  if (!readMPU6050(Ax, Ay, Az, Gx, Gy, Gz, Temp, Pitch, Roll)) {
    return;
  }

  Serial.print("MPU ");

  Serial.print("AX=");
  Serial.print(Ax, 3);

  Serial.print(" AY=");
  Serial.print(Ay, 3);

  Serial.print(" AZ=");
  Serial.print(Az, 3);

  Serial.print(" GX=");
  Serial.print(Gx, 3);

  Serial.print(" GY=");
  Serial.print(Gy, 3);

  Serial.print(" GZ=");
  Serial.print(Gz, 3);

  Serial.print(" TEMP=");
  Serial.print(Temp, 2);

  Serial.print(" PITCH=");
  Serial.print(Pitch, 2);

  Serial.print(" ROLL=");
  Serial.println(Roll, 2);
}
