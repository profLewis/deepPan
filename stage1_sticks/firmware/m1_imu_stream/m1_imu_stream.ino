// M1: stream raw LSM6DS3TR-C data from a Seeed XIAO nRF52840 Sense over USB.
//
// Board core : "Seeed nRF52 Boards" (the non-mbed core; it is also the one with
//              Bluefruit BLE MIDI that later milestones use).
//              Board manager URL:
//              https://files.seeedstudio.com/arduino/package_seeeduino_boards_index.json
// Board      : Seeed XIAO nRF52840 Sense
// Libraries  : none beyond Wire (registers are driven directly for speed).
//
// Output: binary packets over USB serial, 21 bytes each, little-endian:
//   u16 sync   = 0x5AA5  (bytes A5 5A)
//   u16 seq    : packet counter, wraps at 65535
//   u32 t_us   : micros() when the sample was read
//   i16 gx gy gz  : gyro, 70 mdps/LSB  (+/-2000 dps)
//   i16 ax ay az  : accel, 0.488 mg/LSB (+/-16 g)
//   u8  chk    : XOR of bytes 2..19 (seq through az)
//
// LED: green blink = streaming, solid red = IMU not found.

#include <Arduino.h>
#include <Wire.h>

// ---- LSM6DS3TR-C registers ----
static const uint8_t IMU_ADDR   = 0x6A;
static const uint8_t WHO_AM_I   = 0x0F;  // expect 0x6A
static const uint8_t CTRL1_XL   = 0x10;
static const uint8_t CTRL2_G    = 0x11;
static const uint8_t CTRL3_C    = 0x12;
static const uint8_t STATUS_REG = 0x1E;
static const uint8_t OUTX_L_G   = 0x22;  // gyro XYZ then accel XYZ, 12 bytes

// 833 Hz, +/-16 g  -> ODR 0111, FS 01
static const uint8_t XL_CFG = 0x74;
// 833 Hz, +/-2000 dps -> ODR 0111, FS 11
static const uint8_t G_CFG  = 0x7C;
// BDU=1 (bit6), IF_INC=1 (bit2)
static const uint8_t C3_CFG = 0x44;

static TwoWire *imu = nullptr;

static bool writeReg(uint8_t reg, uint8_t val) {
  imu->beginTransmission(IMU_ADDR);
  imu->write(reg);
  imu->write(val);
  return imu->endTransmission() == 0;
}

static bool readRegs(uint8_t reg, uint8_t *buf, uint8_t n) {
  imu->beginTransmission(IMU_ADDR);
  imu->write(reg);
  if (imu->endTransmission(false) != 0) return false;
  if (imu->requestFrom(IMU_ADDR, n) != n) return false;
  for (uint8_t i = 0; i < n; i++) buf[i] = imu->read();
  return true;
}

static bool probe(TwoWire *w) {
  imu = w;
  imu->begin();
  imu->setClock(400000);
  uint8_t id = 0;
  return readRegs(WHO_AM_I, &id, 1) && id == 0x6A;
}

static void fail() {
  pinMode(LED_RED, OUTPUT);
  digitalWrite(LED_RED, LOW);  // LEDs are active-low
  while (true) delay(1000);
}

void setup() {
  pinMode(LED_GREEN, OUTPUT);
  digitalWrite(LED_GREEN, HIGH);

#ifdef PIN_LSM6DS3TR_C_POWER
  // The Sense powers the IMU from a GPIO.
  pinMode(PIN_LSM6DS3TR_C_POWER, OUTPUT);
  digitalWrite(PIN_LSM6DS3TR_C_POWER, HIGH);
  delay(50);
#endif

  Serial.begin(115200);  // USB CDC: the rate is ignored
  uint32_t t0 = millis();
  while (!Serial && millis() - t0 < 5000) delay(10);

  // The IMU sits on the internal bus (Wire1) on this core; fall back to Wire.
  bool ok = false;
#if defined(WIRE_INTERFACES_COUNT) && WIRE_INTERFACES_COUNT > 1
  ok = probe(&Wire1);
#endif
  if (!ok) ok = probe(&Wire);
  if (!ok) fail();

  writeReg(CTRL3_C, 0x01);  // software reset
  delay(20);
  if (!writeReg(CTRL3_C, C3_CFG) ||
      !writeReg(CTRL1_XL, XL_CFG) ||
      !writeReg(CTRL2_G, G_CFG)) fail();
  delay(100);  // let the filters settle
}

void loop() {
  static uint16_t seq = 0;
  static uint32_t lastBlink = 0;
  static uint8_t pkt[21];

  uint8_t status;
  if (!readRegs(STATUS_REG, &status, 1)) return;
  if ((status & 0x03) != 0x03) return;  // wait for both accel and gyro

  uint32_t t = micros();
  uint8_t raw[12];
  if (!readRegs(OUTX_L_G, raw, 12)) return;

  pkt[0] = 0xA5; pkt[1] = 0x5A;
  pkt[2] = seq & 0xFF; pkt[3] = seq >> 8;
  pkt[4] = t & 0xFF; pkt[5] = (t >> 8) & 0xFF;
  pkt[6] = (t >> 16) & 0xFF; pkt[7] = t >> 24;
  memcpy(&pkt[8], raw, 12);  // gx gy gz ax ay az, already little-endian
  uint8_t chk = 0;
  for (uint8_t i = 2; i < 20; i++) chk ^= pkt[i];
  pkt[20] = chk;
  Serial.write(pkt, sizeof(pkt));

  seq++;
  if (millis() - lastBlink > 500) {
    lastBlink = millis();
    digitalWrite(LED_GREEN, !digitalRead(LED_GREEN));
  }
}
