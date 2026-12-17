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
//   u32 t_us   : sample time, us (TIMER3; see below)
//   i16 gx gy gz  : gyro, 70 mdps/LSB  (+/-2000 dps)
//   i16 ax ay az  : accel, 0.488 mg/LSB (+/-16 g)
//   u8  chk    : XOR of bytes 2..19 (seq through az)
//
// LED: green blink = streaming, solid red = IMU not found.
//
// 17 Dec: read through the IMU's FIFO (continuous mode, gyro + accel at 833 Hz), so a stall in
// the loop or on USB no longer loses samples: the first run (3 Dec) missed 2 in 60 s polling
// STATUS_REG. Timestamps come from TIMER3 at 1 MHz (the core's micros() steps every ~0.98 ms),
// counted back from the moment each batch is read at the nominal 1200.5 us period. If the FIFO
// overruns, it is restarted and the lost time shows as a timestamp gap ("Missed by MCU").
// The 12-byte burst read relies on the FIFO output address rolling back from 0x3F to 0x3E; this
// is checked at start-up, and the sketch falls back to word-by-word reads if it doesn't.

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
static const uint8_t FIFO_CTRL3 = 0x08;  // decimation: gyro bits 5:3, accel bits 2:0
static const uint8_t FIFO_CTRL5 = 0x0A;  // ODR_FIFO bits 6:3, FIFO_MODE bits 2:0
static const uint8_t FIFO_STATUS1 = 0x3A; // unread words [7:0]; STATUS2: [2:0] high bits, 0x40 overrun
static const uint8_t FIFO_STATUS3 = 0x3C; // pattern: next word (0 = gyro x of a data set)
static const uint8_t FIFO_OUT_L = 0x3E;
static const uint8_t FIFO_ON  = (0x7 << 3) | 0x6;   // 833 Hz, continuous
static const uint8_t FIFO_OFF = 0x00;               // bypass (empties it)
static const float PERIOD_US = 1e6f / 833.0f;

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

// ---- microsecond clock (as tenor_stick_midi): TIMER3 at 1 MHz ----
static void usClockStart() {
  NRF_TIMER3->TASKS_STOP = 1;
  NRF_TIMER3->MODE = TIMER_MODE_MODE_Timer;
  NRF_TIMER3->BITMODE = TIMER_BITMODE_BITMODE_32Bit;
  NRF_TIMER3->PRESCALER = 4;               // 16 MHz / 2^4 = 1 MHz
  NRF_TIMER3->TASKS_CLEAR = 1;
  NRF_TIMER3->TASKS_START = 1;
}
static inline uint32_t usNow() { NRF_TIMER3->TASKS_CAPTURE[0] = 1; return NRF_TIMER3->CC[0]; }

static bool burstOk = true;

static bool fifoStatus(uint16_t &words, bool &overrun, uint16_t &pattern) {
  uint8_t st[4];
  if (!readRegs(FIFO_STATUS1, st, 4)) return false;
  words = st[0] | ((st[1] & 0x07) << 8);
  overrun = st[1] & 0x40;
  pattern = st[2] | ((st[3] & 0x03) << 8);
  return true;
}

static bool readSet(uint8_t *raw) {        // one data set: gx gy gz ax ay az
  if (burstOk) return readRegs(FIFO_OUT_L, raw, 12);
  for (int i = 0; i < 6; i++) if (!readRegs(FIFO_OUT_L, raw + 2 * i, 2)) return false;
  return true;
}

static void fifoRestart() {
  writeReg(FIFO_CTRL5, FIFO_OFF);
  writeReg(FIFO_CTRL5, FIFO_ON);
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
      !writeReg(CTRL2_G, G_CFG) ||
      !writeReg(FIFO_CTRL3, (1 << 3) | 1)) fail();   // gyro and accel in the FIFO, no decimation
  delay(100);  // let the filters settle
  usClockStart();
  // check the burst read: 12 bytes from FIFO_OUT_L must take exactly one data set (6 words)
  fifoRestart();
  delay(20);
  uint16_t w0, w1, pat;
  bool ov;
  uint8_t raw[12];
  fifoStatus(w0, ov, pat);
  readRegs(FIFO_OUT_L, raw, 12);
  fifoStatus(w1, ov, pat);
  burstOk = (w0 - w1 == 6 || w0 - w1 == 5) && pat == 0;   // (one more may arrive meanwhile)
  fifoRestart();
}

void loop() {
  static uint16_t seq = 0;
  static uint32_t lastBlink = 0;
  static uint8_t pkt[21];

  uint16_t words, pattern;
  bool overrun;
  if (!fifoStatus(words, overrun, pattern)) return;
  if (overrun) { fifoRestart(); return; }   // samples lost: the next batch's times show the gap
  while (pattern != 0 && words > 0) {       // realign to the start of a data set
    uint8_t w[2];
    readRegs(FIFO_OUT_L, w, 2);
    if (!fifoStatus(words, overrun, pattern)) return;
  }
  uint16_t sets = words / 6;
  if (sets == 0) return;
  if (sets > 16) sets = 16;                 // keep USB writes short; the rest next time
  uint32_t tRead = usNow();
  for (uint16_t k = 0; k < sets; k++) {
    uint8_t raw[12];
    if (!readSet(raw)) return;
    uint32_t t = tRead - (uint32_t)((words / 6 - 1 - k) * PERIOD_US);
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
  }
  if (millis() - lastBlink > 500) {
    lastBlink = millis();
    digitalWrite(LED_GREEN, !digitalRead(LED_GREEN));
  }
}
