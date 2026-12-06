// ============================================================================
// TENOR STICK - BLE MIDI FIRMWARE, GYRO ON (owner's brief, 6 Dec 2026)
// Board: "Seeed XIAO nRF52840 Sense" in the "Seeed nRF52 Boards" core (non-mbed).
// No IMU library: the LSM6DS3TR-C is driven by register over Wire1 at 400 kHz, as in M1.
//
//  * Advertises as TenorStick-L (note 60) or TenorStick-R (note 62), MIDI channel 1.
//  * Accel +-16 g and gyro +-2000 dps, both 833 Hz (the brief had the gyro off; it is on so
//    the stick knows its orientation at impact, which is how it will later pick the note).
//  * Mahony orientation filter at 833 Hz; gyro bias measured at boot and tracked when still.
//  * Hit: net acceleration (gravity removed using the orientation) above 2.8 g; peak over a
//    3.5 ms window -> velocity 20-127; 35 ms retrigger lockout; Note Off after 25 ms.
//  * Each hit also notifies a 25-byte HitDetail on a custom characteristic: timestamp, note,
//    velocity, peak net g, peak gyro, orientation quaternion and gyro vector at the trigger,
//    and samples missed. The host uses these for note-by-orientation and drift (M5, M6).
//  * Low latency: 833 Hz polling with one 12-byte burst read (~0.4 ms), 7.5 ms connection
//    interval requested, Note On sent the moment the 3.5 ms window closes (before anything
//    else), no serial output unless DEBUG_SERIAL. Trigger-to-radio ~4-5 ms + the host's
//    connection interval (macOS/iOS usually grant 11.25-15 ms to MIDI peripherals).
//  * BLE Battery Service, Device Information; shake-to-wake from System OFF after 3 min idle.
//  * Charging: P0.13 (HICHG) is left alone -> 50 mA (0.5C for the 100 mAh 500839 cell).
//    The power switch is in the battery lead, so it must be ON to charge.
// ============================================================================

#include <bluefruit.h>
#include <Wire.h>

// ---------------- which stick ----------------
#define STICK_SIDE 'L'                       // 'L' or 'R'
#if STICK_SIDE == 'L'
  #define STICK_NAME "TenorStick-L"
  #define STICK_NOTE 60                      // C4
#else
  #define STICK_NAME "TenorStick-R"
  #define STICK_NOTE 62                      // D4
#endif
#define MIDI_CHANNEL 1                       // 1-16

// ---------------- hit detection (brief) ----------------
#define HIT_THRESH_G       2.8f              // net acceleration trigger
#define PEAK_WINDOW_US     3500UL
#define LOCKOUT_MS         35UL
#define NOTE_LEN_MS        25UL
#define VEL_MIN            20
#define VEL_MAX            127
#define VEL_FULL_G         16.0f             // peak net g that gives VEL_MAX (sensor limit)

// ---------------- power ----------------
#define SLEEP_TIMEOUT_MS   180000UL
#define WAKE_THRESH_LSB    48                // x 2 g / 64 = 1.5 g (accel at +-2 g in sleep)
#define DEBUG_SERIAL       0                 // 1: print each hit on USB serial

// ---------------- LSM6DS3TR-C ----------------
static const uint8_t IMU_ADDR    = 0x6A;
static const uint8_t WHO_AM_I    = 0x0F;
static const uint8_t CTRL1_XL    = 0x10;
static const uint8_t CTRL2_G     = 0x11;
static const uint8_t CTRL3_C     = 0x12;
static const uint8_t CTRL6_C     = 0x15;
static const uint8_t WAKE_UP_SRC = 0x1B;
static const uint8_t STATUS_REG  = 0x1E;
static const uint8_t OUTX_L_G    = 0x22;     // gx gy gz ax ay az, 12 bytes
static const uint8_t TAP_CFG     = 0x58;
static const uint8_t WAKE_UP_THS = 0x5B;
static const uint8_t WAKE_UP_DUR = 0x5C;
static const uint8_t MD1_CFG     = 0x5E;
static const float   G_PER_LSB   = 0.000488f;   // +-16 g
static const float   DPS_PER_LSB = 0.070f;      // +-2000 dps
static const float   DEG2RAD     = 0.01745329f;

static TwoWire *imu = nullptr;

static bool writeReg(uint8_t reg, uint8_t val) {
    imu->beginTransmission(IMU_ADDR); imu->write(reg); imu->write(val);
    return imu->endTransmission() == 0;
}
static bool readRegs(uint8_t reg, uint8_t *buf, uint8_t n) {
    imu->beginTransmission(IMU_ADDR); imu->write(reg);
    if (imu->endTransmission(false) != 0) return false;
    if (imu->requestFrom(IMU_ADDR, n) != n) return false;
    for (uint8_t i = 0; i < n; i++) buf[i] = imu->read();
    return true;
}
static bool probe(TwoWire *w) {
    imu = w; imu->begin(); imu->setClock(400000);
    uint8_t id = 0;
    return readRegs(WHO_AM_I, &id, 1) && id == 0x6A;
}

// ---------------- BLE ----------------
BLEDis  bledis;
BLEMidi blemidi;
BLEBas  blebas;
// HitDetail service 19B10010-E8F2-537E-4F6C-D104768A1214, characteristic ...0011...
const uint8_t HIT_SVC_UUID[]  = {0x14, 0x12, 0x8A, 0x76, 0x04, 0xD1, 0x6C, 0x4F,
                                 0x7E, 0x53, 0xF2, 0xE8, 0x10, 0x00, 0xB1, 0x19};
const uint8_t HIT_CHR_UUID[]  = {0x14, 0x12, 0x8A, 0x76, 0x04, 0xD1, 0x6C, 0x4F,
                                 0x7E, 0x53, 0xF2, 0xE8, 0x11, 0x00, 0xB1, 0x19};
BLEService        hitSvc(HIT_SVC_UUID);
BLECharacteristic hitChr(HIT_CHR_UUID);

struct __attribute__((packed)) HitDetail {   // 25 bytes (needs MTU > 23: most hosts negotiate)
    uint32_t t_us;                           // micros() at the trigger
    uint8_t  note, velocity;
    uint16_t peak_net_mg;                    // peak net acceleration, mg
    uint16_t peak_gyro_dps;                  // peak |gyro| over the window
    int16_t  q[4];                           // orientation at the trigger, x 10000 (w x y z)
    int16_t  gyro_raw[3];                    // gyro at the trigger, 70 mdps / LSB
    uint8_t  missed;                         // IMU samples missed since the last hit (sat. 255)
};

// ---------------- orientation (Mahony) ----------------
float q0 = 1, q1 = 0, q2 = 0, q3 = 0;
float biasX = 0, biasY = 0, biasZ = 0;       // dps

static void mahony(float gx, float gy, float gz, float ax, float ay, float az, float dt, float kp) {
    // gx.. in rad/s, ax.. in g; gravity in the body frame from q:
    float vx = 2 * (q1 * q3 - q0 * q2), vy = 2 * (q0 * q1 + q2 * q3), vz = q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3;
    float n = sqrtf(ax * ax + ay * ay + az * az);
    if (kp > 0 && n > 0.85f && n < 1.15f) {  // correct only when the stick isn't accelerating
        ax /= n; ay /= n; az /= n;
        gx += kp * (ay * vz - az * vy);
        gy += kp * (az * vx - ax * vz);
        gz += kp * (ax * vy - ay * vx);
    }
    float h = 0.5f * dt, a = q0, b = q1, c = q2, d = q3;
    q0 += (-b * gx - c * gy - d * gz) * h;
    q1 += ( a * gx + c * gz - d * gy) * h;
    q2 += ( a * gy - b * gz + d * gx) * h;
    q3 += ( a * gz + b * gy - c * gx) * h;
    n = 1.0f / sqrtf(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
    q0 *= n; q1 *= n; q2 *= n; q3 *= n;
}

// ---------------- state ----------------
uint32_t lastSampleUs = 0, bootMs = 0;
uint32_t lastActivityMs = 0, lastBatMs = 0;
uint32_t lastTrigMs = 0, noteOffAtMs = 0, ledOffAtMs = 0;
bool     noteOn = false, inWindow = false;
uint32_t windowStartUs = 0;
float    peakNet = 0, peakGyro = 0;
uint8_t  missed = 0;
HitDetail hd;

// ---------------- MIDI ----------------
static void midiSend(uint8_t status, uint8_t note, uint8_t vel) {
    if (!Bluefruit.connected()) return;
    uint8_t msg[3] = {(uint8_t)(status | (MIDI_CHANNEL - 1)), note, vel};
    blemidi.send(msg, 3);
}

// Later: pick the note from the orientation at impact (M6). For now one note per stick.
static uint8_t pickNote() { return STICK_NOTE; }   // reads the global hd

// ---------------- battery (divider 1 M / 510 k, P0.14 held LOW) ----------------
static float readBatteryVolts() {
    uint32_t raw = 0;
    for (int i = 0; i < 8; i++) raw += analogRead(PIN_VBAT);
    return (raw / 8 / 4096.0f) * 3.6f * (1510.0f / 510.0f);
}
static uint8_t batteryPercent(float v) {
    if (v >= 4.15f) return 100;
    if (v <= 3.30f) return 0;
    return (uint8_t)((v - 3.30f) / 0.85f * 100.0f);
}

// ---------------- sleep ----------------
static void sleepUntilShaken() {
    if (noteOn) midiSend(0x80, hd.note, 0);
    Bluefruit.Advertising.stop();
    writeReg(CTRL2_G, 0x00);                 // gyro off
    writeReg(CTRL1_XL, 0x20);                // accel 26 Hz, +-2 g
    writeReg(CTRL6_C, 0x10);                 // low-power accel
    writeReg(WAKE_UP_DUR, 0x00);
    writeReg(WAKE_UP_THS, WAKE_THRESH_LSB & 0x3F);
    writeReg(TAP_CFG, 0x80);                 // interrupts enable
    writeReg(MD1_CFG, 0x20);                 // wake-up -> INT1
    delay(100);
    uint8_t d; readRegs(WAKE_UP_SRC, &d, 1);
    digitalWrite(LED_RED, LOW); delay(150); digitalWrite(LED_RED, HIGH);
    pinMode(PIN_LSM6DS3TR_C_INT1, INPUT_PULLDOWN);
    nrf_gpio_cfg_sense_input(g_ADigitalPinMap[PIN_LSM6DS3TR_C_INT1], NRF_GPIO_PIN_PULLDOWN, NRF_GPIO_PIN_SENSE_HIGH);
    sd_power_system_off();                   // a wake is a reset: setup() runs again
}

static void fail() {
    while (true) { digitalWrite(LED_RED, LOW); delay(100); digitalWrite(LED_RED, HIGH); delay(400); }
}

// ============================================================================
void setup() {
    pinMode(LED_RED, OUTPUT);   digitalWrite(LED_RED, HIGH);   // LEDs are active-low
    pinMode(LED_GREEN, OUTPUT); digitalWrite(LED_GREEN, HIGH);
    pinMode(LED_BLUE, OUTPUT);  digitalWrite(LED_BLUE, HIGH);
    pinMode(VBAT_ENABLE, OUTPUT); digitalWrite(VBAT_ENABLE, LOW);   // keep LOW: protects P0.31
    analogReference(AR_DEFAULT); analogReadResolution(12);
#if DEBUG_SERIAL
    Serial.begin(115200);
#endif

#ifdef PIN_LSM6DS3TR_C_POWER
    pinMode(PIN_LSM6DS3TR_C_POWER, OUTPUT); digitalWrite(PIN_LSM6DS3TR_C_POWER, HIGH); delay(50);
#endif
    bool ok = false;
#if defined(WIRE_INTERFACES_COUNT) && WIRE_INTERFACES_COUNT > 1
    ok = probe(&Wire1);
#endif
    if (!ok) ok = probe(&Wire);
    if (!ok) fail();
    writeReg(CTRL3_C, 0x01); delay(20);      // software reset (clears the sleep set-up)
    if (!writeReg(CTRL3_C, 0x44) ||          // BDU, IF_INC
        !writeReg(CTRL1_XL, 0x74) ||         // 833 Hz, +-16 g
        !writeReg(CTRL2_G, 0x7C)) fail();    // 833 Hz, +-2000 dps
    delay(100);

    // gyro bias: average 0.4 s (keep the stick still at power-on; tracked later anyway)
    float sx = 0, sy = 0, sz = 0; int n = 0;
    uint32_t t0 = millis();
    while (millis() - t0 < 400) {
        uint8_t st, r[12];
        if (!readRegs(STATUS_REG, &st, 1) || (st & 0x02) == 0) continue;
        if (!readRegs(OUTX_L_G, r, 12)) continue;
        sx += (int16_t)(r[0] | r[1] << 8); sy += (int16_t)(r[2] | r[3] << 8); sz += (int16_t)(r[4] | r[5] << 8);
        n++;
    }
    if (n > 0) { biasX = sx / n * DPS_PER_LSB; biasY = sy / n * DPS_PER_LSB; biasZ = sz / n * DPS_PER_LSB; }

    Bluefruit.configPrphBandwidth(BANDWIDTH_MAX);   // MTU 247 for the 25-byte HitDetail
    Bluefruit.begin();
    Bluefruit.setTxPower(4);
    Bluefruit.setName(STICK_NAME);
    Bluefruit.autoConnLed(false);                   // blue LED is ours (hit flash)
    Bluefruit.Periph.setConnInterval(6, 6);         // ask for 7.5 ms, the BLE minimum (latency)

    bledis.setManufacturer("deepPan");
    bledis.setModel(STICK_NAME);
    bledis.begin();
    blemidi.begin();
    hitSvc.begin();
    hitChr.setProperties(CHR_PROPS_NOTIFY);
    hitChr.setPermission(SECMODE_OPEN, SECMODE_NO_ACCESS);
    hitChr.setFixedLen(sizeof(HitDetail));
    hitChr.begin();
    blebas.begin();
    blebas.write(batteryPercent(readBatteryVolts()));

    Bluefruit.Advertising.addFlags(BLE_GAP_ADV_FLAGS_LE_ONLY_GENERAL_DISC_MODE);
    Bluefruit.Advertising.addTxPower();
    Bluefruit.Advertising.addService(blemidi);      // MIDI apps look for this UUID
    Bluefruit.ScanResponse.addName();
    Bluefruit.Advertising.restartOnDisconnect(true);
    Bluefruit.Advertising.setInterval(32, 244);
    Bluefruit.Advertising.start(0);

    digitalWrite(LED_GREEN, LOW); delay(120); digitalWrite(LED_GREEN, HIGH);
    bootMs = lastActivityMs = millis();
    lastSampleUs = micros();
}

// ============================================================================
void loop() {
    uint32_t nowMs = millis();

    uint8_t st;
    if (readRegs(STATUS_REG, &st, 1) && (st & 0x03) == 0x03) {
        uint8_t r[12];
        if (readRegs(OUTX_L_G, r, 12)) {
            uint32_t tUs = micros();
            float dt = (tUs - lastSampleUs) * 1e-6f;
            lastSampleUs = tUs;
            if (dt > 0.0018f && missed < 255) missed++;       // > 1.5 periods: a sample was lost
            if (dt > 0.02f) dt = 0.0012f;

            int16_t graw[3] = {(int16_t)(r[0] | r[1] << 8), (int16_t)(r[2] | r[3] << 8), (int16_t)(r[4] | r[5] << 8)};
            float gx = graw[0] * DPS_PER_LSB - biasX, gy = graw[1] * DPS_PER_LSB - biasY, gz = graw[2] * DPS_PER_LSB - biasZ;
            float ax = (int16_t)(r[6] | r[7] << 8) * G_PER_LSB;
            float ay = (int16_t)(r[8] | r[9] << 8) * G_PER_LSB;
            float az = (int16_t)(r[10] | r[11] << 8) * G_PER_LSB;
            float gyroMag = sqrtf(gx * gx + gy * gy + gz * gz);
            float aMag = sqrtf(ax * ax + ay * ay + az * az);

            // still: track the gyro bias slowly (drift, M5)
            if (gyroMag < 3.0f && fabsf(aMag - 1.0f) < 0.05f) {
                biasX += 0.001f * (gx); biasY += 0.001f * (gy); biasZ += 0.001f * (gz);
            }

            float kp = (nowMs - bootMs < 1500) ? 10.0f : 1.0f;     // converge fast after boot
            mahony(gx * DEG2RAD, gy * DEG2RAD, gz * DEG2RAD, ax, ay, az, dt, kp);

            // net acceleration: remove gravity (body frame) using the orientation
            float vx = 2 * (q1 * q3 - q0 * q2), vy = 2 * (q0 * q1 + q2 * q3), vz = q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3;
            float nx = ax - vx, ny = ay - vy, nz = az - vz;
            float net = sqrtf(nx * nx + ny * ny + nz * nz);

            if (gyroMag > 25.0f || net > 0.25f) lastActivityMs = nowMs;

            if (!inWindow) {
                if (net > HIT_THRESH_G && nowMs - lastTrigMs >= LOCKOUT_MS) {
                    inWindow = true; windowStartUs = tUs; lastTrigMs = nowMs;
                    peakNet = net; peakGyro = gyroMag;
                    hd.t_us = tUs;
                    hd.q[0] = q0 * 10000; hd.q[1] = q1 * 10000; hd.q[2] = q2 * 10000; hd.q[3] = q3 * 10000;
                    hd.gyro_raw[0] = graw[0]; hd.gyro_raw[1] = graw[1]; hd.gyro_raw[2] = graw[2];
                }
            } else {
                if (net > peakNet) peakNet = net;
                if (gyroMag > peakGyro) peakGyro = gyroMag;
                if (tUs - windowStartUs >= PEAK_WINDOW_US) {         // window over: play it
                    inWindow = false;
                    float f = constrain((peakNet - HIT_THRESH_G) / (VEL_FULL_G - HIT_THRESH_G), 0.0f, 1.0f);
                    hd.velocity = VEL_MIN + (uint8_t)(f * (VEL_MAX - VEL_MIN) + 0.5f);
                    hd.peak_net_mg = (uint16_t)min(peakNet * 1000.0f, 65535.0f);
                    hd.peak_gyro_dps = (uint16_t)min(peakGyro, 65535.0f);
                    hd.missed = missed; missed = 0;
                    if (noteOn) midiSend(0x80, hd.note, 0);         // previous note still sounding
                    hd.note = pickNote();
                    midiSend(0x90, hd.note, hd.velocity);
                    noteOn = true; noteOffAtMs = nowMs + NOTE_LEN_MS;
                    if (Bluefruit.connected() && hitChr.notifyEnabled()) hitChr.notify(&hd, sizeof(hd));
                    digitalWrite(LED_BLUE, LOW); ledOffAtMs = nowMs + 30;
#if DEBUG_SERIAL
                    Serial.printf("hit v=%u net=%.2fg gyro=%.0fdps missed=%u\n", hd.velocity, peakNet, peakGyro, hd.missed);
#endif
                }
            }
        }
    }

    if (noteOn && (int32_t)(nowMs - noteOffAtMs) >= 0) { midiSend(0x80, hd.note, 0); noteOn = false; }
    if (ledOffAtMs && (int32_t)(nowMs - ledOffAtMs) >= 0) { digitalWrite(LED_BLUE, HIGH); ledOffAtMs = 0; }

    if (nowMs - lastBatMs > 30000) {
        lastBatMs = nowMs;
        uint8_t pct = batteryPercent(readBatteryVolts());
        if (Bluefruit.connected()) blebas.notify(pct); else blebas.write(pct);
    }

    if (nowMs - lastActivityMs > SLEEP_TIMEOUT_MS) sleepUntilShaken();
}
