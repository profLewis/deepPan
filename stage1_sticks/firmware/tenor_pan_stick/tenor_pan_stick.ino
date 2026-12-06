// ============================================================================
// TENOR STEEL PAN STICK - SEEED XIAO NRF52840 SENSE FIRMWARE
// From the owner's handoff plan (6 Dec 2026). Board: "Seeed XIAO nRF52840 Sense" in the
// "Seeed nRF52 Boards" core (non-mbed). Library: Seeed Arduino LSM6DS3.
//
//  1. Shake-to-wake via LSM6DS3TR-C INT1 (P0.11) from nRF52840 System OFF (~5 uA)
//  2. Hit detection: gyro peak (+-2000 dps) + impact acceleration spike
//  3. BLE notifications: hit events + raw 6-axis IMU stream
//  4. Standard BLE Battery Service (watch the unprotected E-flite cell)
//
// Changes from the plan's listing:
//  * VBAT_ENABLE (P0.14) is held LOW all the time. Driving it HIGH between reads leaves
//    the divider's bottom open, so P0.31 sees the whole battery voltage (up to 4.2 V),
//    above what the pin may take. The scale uses the core's 3.6 V ADC reference.
//  * Sleep: the accelerometer is set to +-2 g at 26 Hz in low-power mode, so the wake-up
//    threshold LSB is 2 g / 64 = 31 mg; 48 LSB = 1.5 g (the plan's value 4 was ~0.13 g,
//    labelled as 1 g at 16 g).
//  * The end of the loop (raw stream, battery update, sleep check) was cut off in the
//    pasted plan and is rebuilt here.
// ============================================================================

#include <bluefruit.h>
#include <LSM6DS3.h>
#include <Wire.h>

// --- HARDWARE PINS (XIAO nRF52840 Sense variant.h) ---
#define IMU_INT1_PIN     PIN_LSM6DS3TR_C_INT1  // P0.11
#define VBAT_ENABLE_PIN  VBAT_ENABLE           // P0.14: LOW = divider on (keep LOW)
#define VBAT_READ_PIN    PIN_VBAT              // P0.31

// --- TUNABLE STRIKE & POWER PARAMETERS ---
#define SAMPLE_RATE_HZ       416
#define HIT_GYRO_THRESH_DPS  180.0f
#define HIT_ACCEL_THRESH_G   3.2f
#define HIT_REFRACTORY_MS    28
#define SLEEP_TIMEOUT_MS     180000UL          // 3 minutes idle
#define WAKE_THRESH_LSB      48                // x 2 g / 64 = 1.5 g

// --- BLE UUIDS: service 19B10000-E8F2-537E-4F6C-D104768A1214 ---
const uint8_t PAN_SERVICE_UUID[] = {0x14, 0x12, 0x8A, 0x76, 0x04, 0xD1, 0x6C, 0x4F,
                                    0x7E, 0x53, 0xF2, 0xE8, 0x00, 0x00, 0xB1, 0x19};
const uint8_t HIT_CHAR_UUID[]    = {0x14, 0x12, 0x8A, 0x76, 0x04, 0xD1, 0x6C, 0x4F,
                                    0x7E, 0x53, 0xF2, 0xE8, 0x01, 0x00, 0xB1, 0x19};
const uint8_t RAW_CHAR_UUID[]    = {0x14, 0x12, 0x8A, 0x76, 0x04, 0xD1, 0x6C, 0x4F,
                                    0x7E, 0x53, 0xF2, 0xE8, 0x02, 0x00, 0xB1, 0x19};

BLEService        panService(PAN_SERVICE_UUID);
BLECharacteristic hitChar(HIT_CHAR_UUID);
BLECharacteristic rawChar(RAW_CHAR_UUID);
BLEBas            bleBas;

LSM6DS3 imu(I2C_MODE, 0x6A);

struct __attribute__((packed)) HitPacket {     // 9 bytes
    uint32_t timestamp_ms;
    uint8_t  midi_velocity;                    // 1-127
    uint16_t peak_gyro_dps;
    uint16_t peak_accel_mg;
};

struct __attribute__((packed)) RawImuPacket {  // 16 bytes
    uint32_t timestamp_ms;
    int16_t  ax, ay, az;                       // 1 LSB = 0.488 mg at +-16 g
    int16_t  gx, gy, gz;                       // 1 LSB = 70 mdps at +-2000 dps
};

uint32_t lastActivityMs  = 0;
uint32_t lastHitMs       = 0;
uint32_t lastBatReadMs   = 0;
bool     inStrikePeak    = false;
float    peakGyroWindow  = 0.0f;
float    peakAccelWindow = 0.0f;

// ============================================================================
// SHAKE-TO-WAKE + SYSTEM OFF
// ============================================================================
void enterDeepSleepShakeToWake() {
    Bluefruit.Advertising.stop();
    imu.writeRegister(LSM6DS3_ACC_GYRO_CTRL2_G,     0x00);   // gyro off
    imu.writeRegister(LSM6DS3_ACC_GYRO_CTRL1_XL,    0x20);   // accel 26 Hz, +-2 g
    imu.writeRegister(LSM6DS3_ACC_GYRO_CTRL6_C,     0x10);   // XL_HM_MODE = 1: low-power accel
    imu.writeRegister(LSM6DS3_ACC_GYRO_WAKE_UP_DUR, 0x00);
    imu.writeRegister(LSM6DS3_ACC_GYRO_WAKE_UP_THS, WAKE_THRESH_LSB & 0x3F);
    imu.writeRegister(LSM6DS3_ACC_GYRO_TAP_CFG1,    0x80);   // INTERRUPTS_ENABLE
    imu.writeRegister(LSM6DS3_ACC_GYRO_MD1_CFG,     0x20);   // wake-up -> INT1
    delay(100);                                              // let the filter settle
    uint8_t dummy;
    imu.readRegister(&dummy, LSM6DS3_ACC_GYRO_WAKE_UP_SRC);  // clear anything pending

    digitalWrite(LED_RED, LOW); delay(150); digitalWrite(LED_RED, HIGH);

    // INT1 high wakes the chip (a wake from System OFF is a reset: setup() runs again)
    pinMode(IMU_INT1_PIN, INPUT_PULLDOWN);
    nrf_gpio_cfg_sense_input(g_ADigitalPinMap[IMU_INT1_PIN], NRF_GPIO_PIN_PULLDOWN, NRF_GPIO_PIN_SENSE_HIGH);
    sd_power_system_off();
}

// ============================================================================
// BATTERY (XIAO divider 1 M / 510 k; P0.14 held LOW)
// ============================================================================
float readBatteryVolts() {
    uint32_t raw = 0;
    for (int i = 0; i < 8; i++) raw += analogRead(VBAT_READ_PIN);
    raw /= 8;
    return (raw / 4096.0f) * 3.6f * (1510.0f / 510.0f);
}

uint8_t batteryPercent(float vbat) {
    if (vbat >= 4.15f) return 100;
    if (vbat <= 3.30f) return 0;
    return (uint8_t)(((vbat - 3.30f) / (4.15f - 3.30f)) * 100.0f);
}

// ============================================================================
// SETUP
// ============================================================================
void setup() {
    pinMode(LED_RED, OUTPUT);   digitalWrite(LED_RED, HIGH);
    pinMode(LED_GREEN, OUTPUT); digitalWrite(LED_GREEN, HIGH);
    pinMode(LED_BLUE, OUTPUT);  digitalWrite(LED_BLUE, HIGH);

    pinMode(VBAT_ENABLE_PIN, OUTPUT);
    digitalWrite(VBAT_ENABLE_PIN, LOW);         // keep LOW: protects P0.31
    analogReference(AR_DEFAULT);                // 3.6 V
    analogReadResolution(12);

    imu.settings.accelRange      = 16;
    imu.settings.gyroRange       = 2000;
    imu.settings.accelSampleRate = SAMPLE_RATE_HZ;
    imu.settings.gyroSampleRate  = SAMPLE_RATE_HZ;
    if (imu.begin() != 0) {                     // no IMU: blink red forever
        while (true) { digitalWrite(LED_RED, LOW); delay(100); digitalWrite(LED_RED, HIGH); delay(400); }
    }
    imu.writeRegister(LSM6DS3_ACC_GYRO_MD1_CFG, 0x00);   // no wake-up routing while awake
    uint8_t dummy;
    imu.readRegister(&dummy, LSM6DS3_ACC_GYRO_WAKE_UP_SRC);

    Bluefruit.configPrphBandwidth(BANDWIDTH_MAX);
    Bluefruit.begin();
    Bluefruit.setTxPower(4);
    Bluefruit.setName("TenorPanStick");
    Bluefruit.Periph.setConnInterval(6, 12);    // 7.5-15 ms

    panService.begin();
    hitChar.setProperties(CHR_PROPS_NOTIFY);
    hitChar.setPermission(SECMODE_OPEN, SECMODE_NO_ACCESS);
    hitChar.setFixedLen(sizeof(HitPacket));
    hitChar.begin();
    rawChar.setProperties(CHR_PROPS_NOTIFY);
    rawChar.setPermission(SECMODE_OPEN, SECMODE_NO_ACCESS);
    rawChar.setFixedLen(sizeof(RawImuPacket));
    rawChar.begin();

    bleBas.begin();
    bleBas.write(batteryPercent(readBatteryVolts()));

    Bluefruit.Advertising.addFlags(BLE_GAP_ADV_FLAGS_LE_ONLY_GENERAL_DISC_MODE);
    Bluefruit.Advertising.addTxPower();
    Bluefruit.Advertising.addService(panService);
    Bluefruit.ScanResponse.addName();
    Bluefruit.Advertising.restartOnDisconnect(true);
    Bluefruit.Advertising.setInterval(32, 244);
    Bluefruit.Advertising.start(0);

    digitalWrite(LED_GREEN, LOW); delay(120); digitalWrite(LED_GREEN, HIGH);
    lastActivityMs = millis();
}

// ============================================================================
// LOOP: poll the IMU (~416 Hz), detect hits, stream, battery, sleep
// ============================================================================
void loop() {
    uint32_t now = millis();

    uint8_t status = 0;
    imu.readRegister(&status, LSM6DS3_ACC_GYRO_STATUS_REG);
    if (status & 0x03) {
        int16_t ax = imu.readRawAccelX(), ay = imu.readRawAccelY(), az = imu.readRawAccelZ();
        int16_t gx = imu.readRawGyroX(),  gy = imu.readRawGyroY(),  gz = imu.readRawGyroZ();

        float accelMagG  = sqrtf((float)ax * ax + (float)ay * ay + (float)az * az) * 0.000488f;
        float gyroMagDps = sqrtf((float)gx * gx + (float)gy * gy + (float)gz * gz) * 0.070f;

        if (gyroMagDps > 25.0f || fabsf(accelMagG - 1.0f) > 0.25f) lastActivityMs = now;

        if (!inStrikePeak && (now - lastHitMs > HIT_REFRACTORY_MS)) {
            if (gyroMagDps > HIT_GYRO_THRESH_DPS && accelMagG > HIT_ACCEL_THRESH_G) {
                inStrikePeak    = true;
                peakGyroWindow  = gyroMagDps;
                peakAccelWindow = accelMagG;
            }
        } else if (inStrikePeak) {
            if (gyroMagDps > peakGyroWindow) peakGyroWindow  = gyroMagDps;
            if (accelMagG > peakAccelWindow) peakAccelWindow = accelMagG;
            if (accelMagG < peakAccelWindow * 0.65f) {          // impact over: send the hit
                inStrikePeak = false;
                lastHitMs    = now;
                if (Bluefruit.connected() && hitChar.notifyEnabled()) {
                    HitPacket hp;
                    hp.timestamp_ms  = now;
                    float norm = constrain((peakGyroWindow - 180.0f) / 1420.0f, 0.0f, 1.0f);
                    hp.midi_velocity = (uint8_t)(1 + norm * 126.0f);
                    hp.peak_gyro_dps = (uint16_t)min(peakGyroWindow, 65535.0f);
                    hp.peak_accel_mg = (uint16_t)min(peakAccelWindow * 1000.0f, 65535.0f);
                    hitChar.notify(&hp, sizeof(hp));
                }
            }
        }

        if (Bluefruit.connected() && rawChar.notifyEnabled()) {
            RawImuPacket rp = {now, ax, ay, az, gx, gy, gz};
            rawChar.notify(&rp, sizeof(rp));
        }
    }

    if (now - lastBatReadMs > 30000) {
        lastBatReadMs = now;
        uint8_t pct = batteryPercent(readBatteryVolts());
        if (Bluefruit.connected()) bleBas.notify(pct); else bleBas.write(pct);
    }

    if (now - lastActivityMs > SLEEP_TIMEOUT_MS) enterDeepSleepShakeToWake();
}
