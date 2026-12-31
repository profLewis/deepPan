// The sensor board: a second XIAO nRF52840 (Sense or plain). It hears the stick over Bluetooth, reads
// the three Hall sensors, and tells the sound box (p2_audio) which pad to play. No computer needed.
// Board: "Seeed XIAO nRF52840 (Sense)" in "Seeed nRF52 Boards" (not mbed). Plan: ../../hall/stick1/BOX.md
//
//   D0, D1, D2  sensors 1, 2, 3, each through its 1 k, with 104 (100 nF) from the pin to GND
//   3V3, GND    sensors' + and - rails (NEVER 5 V to the sensors)
//   D10         also gives 3.3 V, enough for ONE sensor's + (6 mA): bypasses a bad 3V3 joint
//   D6 (TX)     to GP0 on the expansion board's GP0/GP1 connector; its GND to GND, its VCC (jumper on 5V) to 5V
//
// Stick link: tenor_stick_midi's HitDetail characteristic (open, no pairing). One computer or board at
// a time can hold the stick, so the Mac must let go of it first. LED: slow red blink = looking for it.
// Each hit flashes the pad's colour: 1 red, 2 green, 3 blue; white = no sensor saw the magnet (silent).
// USB serial (115200): every hit; send s for a live reading of the sensors, c to check the wiring
// and the stick (it also looks again for sensors: only those found at power-up or by c can play), t to play the three pads (tests the wire to the sound box),
// r to restart.

#include <Arduino.h>
#include <initializer_list>
#include <Adafruit_TinyUSB.h>
#include <bluefruit.h>

static const char STICK[] = "TenorStick-L";
static const int N = 3;
static const uint8_t PIN[N] = {A0, A1, A2};
static const float MV_PER_COUNT = 3000.0f / 4096;              // 3.0 V reference
static const float SENS = 60.0f;                               // DRV5055A1 at 3.3 V, mV/mT
static const float MIN_MT = 0.7f;                              // as stick1_ble.py
static const int BINS = 8;                                     // 8 x 5 ms look-back, as p2_stick1
static const uint32_t SCAN_US = 500, BIN_US = 5000;

const uint8_t HIT_SVC_UUID[] = {0x14, 0x12, 0x8A, 0x76, 0x04, 0xD1, 0x6C, 0x4F, 0x7E, 0x53, 0xF2, 0xE8, 0x10, 0x00, 0xB1, 0x19};
const uint8_t HIT_CHR_UUID[] = {0x14, 0x12, 0x8A, 0x76, 0x04, 0xD1, 0x6C, 0x4F, 0x7E, 0x53, 0xF2, 0xE8, 0x11, 0x00, 0xB1, 0x19};
BLEClientService hitSvc(HIT_SVC_UUID);
BLEClientCharacteristic hitChr(HIT_CHR_UUID);

static float mv[N], slow[N], peakBin[BINS][N];
static int binNow = 0;
static volatile uint32_t hitCount = 0;                         // written by the BLE task
static volatile uint8_t hitVel = 0;

static void onHit(BLEClientCharacteristic *, uint8_t *d, uint16_t len) {
  if (len < 6 || d[5] == 0) return;                            // HitDetail: t_us (4), note, velocity, ...; 0 = not played
  hitVel = d[5];
  hitCount++;
}

static void onScan(ble_gap_evt_adv_report_t *r) {
  uint8_t name[32] = {0};
  int n = Bluefruit.Scanner.parseReportByType(r, BLE_GAP_AD_TYPE_COMPLETE_LOCAL_NAME, name, sizeof name - 1);
  if (n > 0 && !strcmp((char *)name, STICK)) Bluefruit.Central.connect(r);
  else Bluefruit.Scanner.resume();
}

static void onConnect(uint16_t h) {
  BLEConnection *c = Bluefruit.Connection(h);
  c->requestMtuExchange(64);                                   // HitDetail is 27 bytes, over the default 20
  delay(200);
  if (!hitSvc.discover(h) || !hitChr.discover() || !hitChr.enableNotify()) {
    Serial.println("# this stick has no HitDetail service: flash the current tenor_stick_midi");
    Bluefruit.disconnect(h);
    return;
  }
  Serial.println("# stick connected");
}

static void onDisconnect(uint16_t, uint8_t reason) {
  Serial.printf("# stick disconnected (0x%02X), looking for it\n", reason);
}

static float readMv(int i) { return analogRead(PIN[i]) * MV_PER_COUNT; }

// Is a powered sensor on this pin? Try to move it with the weak pull-up and pull-down (13 k). Through 1 k a sensor
// holds it to about 250 mV of swing, wherever the magnet is. Through 10 k (also fine for hits) it moves more but still
// doesn't reach either end. An empty pin or an unpowered sensor drops to 0.
static bool sensorOn(uint8_t pin) {
  float v[2];
  for (int up = 0; up < 2; up++) {
    pinMode(pin, up ? INPUT_PULLUP : INPUT_PULLDOWN);
    delay(20);
    analogRead(pin);
    v[up] = analogRead(pin) * MV_PER_COUNT;
  }
  pinMode(pin, INPUT);
  delay(5);
  return v[1] - v[0] < 800 || (v[0] > 500 && v[1] < 2800);
}

static bool live[N];                                           // tested at power-up: only these can play
static void findSensors() { for (int i = 0; i < N; i++) live[i] = sensorOn(PIN[i]); }

// What is on each sensor pin? Time how long the weak pull-up (13 k) takes to lift it: a bare pin rises at once,
// one with only its 104 in about 1 ms, one with a powered sensor or a dead sensor never reaches 3.3 V.
// D3 has nothing on it: the control, which must rise at once.
static void check() {
  static const uint8_t P[N + 1] = {A0, A1, A2, A3};
  float v[N + 1];
  for (int i = 0; i <= N; i++) { analogRead(P[i]); v[i] = analogRead(P[i]) * MV_PER_COUNT / 1000; }   // all, before any pull-up
  for (int i = 0; i <= N; i++) {
    pinMode(P[i], OUTPUT); digitalWrite(P[i], LOW); delay(5);
    pinMode(P[i], INPUT_PULLUP);
    uint32_t t = micros();
    while (!digitalRead(P[i]) && micros() - t < 30000) {}
    t = micros() - t;
    delay(20);
    float up = analogRead(P[i]) * MV_PER_COUNT / 1000;
    pinMode(P[i], INPUT);
    delay(5);
    const char *say = sensorOn(P[i]) ? (v[i] > 1.0f && v[i] < 2.3f ? "sensor ok" : v[i] >= 2.3f ? "high: magnet near, or wired to 3V3?" : "low: magnet near, or wired to GND?") : t >= 30000 ? "held low: sensor without power, or a short to GND"
                      : t < 300 ? "nothing connected to this pin" : "only a capacitor connected: no sensor signal";
    Serial.printf("D%d %.2f V, with pull-up %.2f V after %lu us: %s\n", i, v[i], up, (unsigned long)t, say);
    delay(100);
  }
  findSensors();
  Serial.printf("playing sensors:%s%s%s\n", live[0] ? " 1" : "", live[1] ? " 2" : "", live[2] ? " 3" : "");
  Serial.println(Bluefruit.Central.connected() ? "stick: connected" : "stick: not found yet");
}

void setup() {
  Serial.begin(115200);
  Serial1.begin(115200);                                       // TX = D6
  for (int p : {LED_RED, LED_GREEN, LED_BLUE}) { pinMode(p, OUTPUT); digitalWrite(p, HIGH); }
  pinMode(D10, OUTPUT_H0H1);                                   // high drive: up to about 10 mA
  digitalWrite(D10, HIGH);
  analogReference(AR_INTERNAL_3_0);
  analogReadResolution(12);
  delay(50);
  findSensors();
  for (int i = 0; i < N; i++) { readMv(i); slow[i] = readMv(i); }

  // Starting Bluetooth while the computer is still setting up USB froze the program (29 Dec 2026): let USB finish first.
  for (uint32_t t = millis(); !TinyUSBDevice.mounted() && millis() - t < 2000;) delay(10);   // no computer: go on after 2 s
  delay(300);
  Bluefruit.configCentralBandwidth(BANDWIDTH_MAX);
  Bluefruit.begin(0, 1);
  Bluefruit.setName("deepPan hub");
  Bluefruit.autoConnLed(false);
  hitSvc.begin();
  hitChr.setNotifyCallback(onHit);
  hitChr.begin();
  Bluefruit.Central.setConnInterval(6, 12);                    // 7.5-15 ms
  Bluefruit.Central.setConnectCallback(onConnect);
  Bluefruit.Central.setDisconnectCallback(onDisconnect);
  Bluefruit.Scanner.setRxCallback(onScan);
  Bluefruit.Scanner.restartOnDisconnect(true);
  Bluefruit.Scanner.setInterval(160, 80);
  Bluefruit.Scanner.useActiveScan(true);                       // the name is in the scan response
  Bluefruit.Scanner.start(0);
}

static void light(int rgb) {                                   // bit 0 red, 1 green, 2 blue; the LEDs are active low
  digitalWrite(LED_RED, !(rgb & 1));
  digitalWrite(LED_GREEN, !(rgb & 2));
  digitalWrite(LED_BLUE, !(rgb & 4));
}

static void playHit(int vel) {
  int best = 0;
  float b = 0;
  for (auto &bin : peakBin) for (int i = 0; i < N; i++) if (live[i] && fabsf(bin[i]) > fabsf(b)) { b = bin[i]; best = i; }
  bool seen = fabsf(b) >= MIN_MT;
  Serial1.printf("P,%d,%d\n", seen ? best + 1 : 0, vel);        // pad 0 = no sensor saw it: p2_audio ignores it,
                                                               // p2_stick1 uses its own sensors
  Serial.printf("hit velocity %d  strongest sensor %d (%+.1f mT)%s\n", vel, best + 1, b, seen ? "" : "  too weak: silent");
  light(seen ? 1 << best : 7);
}

void loop() {
  static uint32_t next = micros(), binT = 0, ledT = 0, showT = 0, done = 0;
  static bool show = false;
  uint32_t t = micros();
  if ((int32_t)(t - next) >= 0) {
    next = t + SCAN_US;
    if (t - binT >= BIN_US) { binT = t; binNow = (binNow + 1) % BINS; for (float &p : peakBin[binNow]) p = 0; }
    for (int i = 0; i < N; i++) {
      mv[i] = readMv(i);
      float d = mv[i] - slow[i];                               // change from the last ~0.5 s, so a steady
      slow[i] += d * (SCAN_US / 500000.0f);                    // offset can't win every hit
      d /= SENS;
      if (fabsf(d) > fabsf(peakBin[binNow][i])) peakBin[binNow][i] = d;
    }
  }
  if (hitCount != done) { done = hitCount; ledT = millis(); playHit(hitVel); }
  if (ledT) {
    if (millis() - ledT > 150) { ledT = 0; light(0); }
  } else {
    light(!Bluefruit.Central.connected() && millis() % 1000 < 300);
  }
  while (Serial.available()) {
    char c = Serial.read();
    if (c == 's') show = !show;
    if (c == 'c') check();
    if (c == 'r') NVIC_SystemReset();
    if (c == 't') for (int i = 1; i <= N; i++) { Serial1.printf("P,%d,80\n", i); Serial.printf("sent pad %d\n", i); delay(500); }
  }
  if (show && millis() - showT > 200) {
    showT = millis();
    for (int i = 0; i < N; i++) Serial.printf("S%d %.3f V%s", i + 1, mv[i] / 1000, i < N - 1 ? "   " : "\n");
  }
}
