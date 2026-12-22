// deepPan one-stick rig: ONE stick with a tip magnet, DRV5055A1QLPG sensors, ONE Pico 2.
// USE_MUX 0 (first go): 3 sensors straight into GP26, GP27, GP28 (a Pico has no 4th free ADC pin).
// USE_MUX 1: 8 sensors through one CD74HC4067.
// No piezos. Build sheet: stage2_mockup/hall/stick1/README.md. Pins match the hub (p2_hall).
//
// Board: "Raspberry Pi Pico 2" (arduino-pico core). A Pico 1 works too.
//   arduino-cli compile --fqbn rp2040:rp2040:rpipico2 p2_stick1
//
// No-mux wiring: GP26 = O3.H0, GP27 = C3.H0, GP28 = O4.H0, each through 1 k, 100 nF to GND.
// Unconnected pins are found at boot and ignored, so start with one sensor.
// Mux wiring: S0-S3 -> GP10-13   EN -> GP14   SIG -> GP27 (ADC1)   mux VCC and sensors -> 3V3(OUT)
//   C0-C4 = pad O3 sensors H0-H4    C5-C7 = pad C3 sensors H0-H2 (each through 1 k, 100 nF to GND)
//   C14 = 3V3 and C15 = GND (self-test)    C8-C13 -> GND
//
// Commands (type + Enter):  ? settings   c self-test   b new baselines   s stream on/off
//   k<vel> the stick felt a hit (sent by stick1_ble.py, from the stick's BLE): answer with an F line
//   h<mT> field needed for a hit   v<m/s> slowest hit   x swap the hand sign
// Output:
//   H,<t_us>,<pad>,<note>,<vel>,<hand>      a hit, as p2_hall sends it
//   F,<t_us>,<pad>,<note>,<vel>,<hand>,<sensor>,<mT>   answer to k: the biggest field change in the last
//                                           40 ms names the pad ("?" if none reached 0.5 mT)
//   I,<t_us>,<sensor>,<mT>,<m/s>            its strongest sensor, field and approach speed
//   S,<t_us>,<dB in 0.01 mT>...              stream, 1 kHz
//   N,<sensor>,...                        the sensors, in stream order
//   T,<channel>,<volts>,<verdict>           self-test       # ...  status

#include <Arduino.h>
#include "hardware/adc.h"
#include "hit.h"

#ifndef USE_MUX
#define USE_MUX 0
#endif

static const uint8_t S_PINS[4] = {10, 11, 12, 13};
static const uint8_t EN_PIN = 14, SIG_PIN = 27, SIG_ADC = 1;
#if USE_MUX
static const int N = 8;                         // sensors, on C0..C7
static const char *SENSOR[N] = {"O3.H0", "O3.H1", "O3.H2", "O3.H3", "O3.H4", "C3.H0", "C3.H1", "C3.H2"};
static const int PAD_OF[N] = {0, 0, 0, 0, 0, 1, 1, 1};
#else
static const int N = 3;                         // sensors, on GP26, GP27, GP28
static const char *SENSOR[N] = {"O3.H0", "C3.H0", "O4.H0"};
static const int PAD_OF[N] = {0, 1, 2};
#endif
static bool on[N];                              // connected (found by baselines())
static const char *PAD[3] = {"O3", "C3", "O4"};
static const uint8_t NOTE[3] = {69, 81, 62};    // A4, A5, D4
static const uint32_t SCAN_US = 100, SETTLE_US = 3;
static const float MV_PER_COUNT = 3300.0f / 4096.0f;
static const float SENS = 60.0f;                // mV/mT: A1 at 3.3 V. Sensor and ADC share the 3V3 rail
static const float HAND_MT = 10.0f;             // the sign is unreliable below this (sim_hits.py)
static const float QUIET_MT = 0.3f;

static HitDetector det;
static float base[N], dB[N];
static bool streaming = false, handFlip = false;
static uint32_t late = 0;

// Peak signed dB of each sensor in 5 ms bins: BLE brings the stick's hit 10-30 ms after contact; a longer
// look back lets the pad just left win (80 ms: 5 % of clear hits, 40 ms: 2 %).
static const int BINS = 8;
static const uint32_t PEAK_BIN_US = 5000;
static const float SEEN_MT = 0.5f;
static float peakBin[BINS][N];                  // of dB less its 0.5 s average, so a steady offset
static float slow[N];                           // (parked magnet, poor contact) can't win every hit
static int binNow = 0;

static float readCh(uint8_t ch, int n = 1) {
#if USE_MUX
  for (int i = 0; i < 4; i++) digitalWrite(S_PINS[i], (ch >> i) & 1);
#else
  adc_select_input(ch);
#endif
  delayMicroseconds(SETTLE_US);
  uint32_t a = 0;
  for (int i = 0; i < n; i++) a += adc_read();
  return (float)a / n;
}

// A sensor holds its voltage against the Pico's weak pull-up; a pin with nothing on it, or only its
// 100 nF, goes to 3.3 V (50-80 k x 100 nF: allow 50 ms).
static bool connected(int i) {
#if USE_MUX
  float v = readCh(i, 16);
#else
  gpio_pull_up(26 + i);
  delay(50);
  float v = readCh(i, 16);
  gpio_disable_pulls(26 + i);
  delay(2);
#endif
  v *= MV_PER_COUNT / 1000;
  return v > 0.1f && v < 3.2f;
}

static void baselines() {
  for (int i = 0; i < N; i++) on[i] = connected(i);
  const int K = 2000, M = 3;                    // ~0.5 s; the noise of 3-scan means, as hit.h uses
  static float x[K / M][N];
  double mean[N] = {0};
  for (int k = 0; k < K / M; k++) {
    for (int i = 0; i < N; i++) x[k][i] = 0;
    for (int m = 0; m < M; m++) {
      uint32_t t = micros();
      for (int i = 0; i < N; i++) x[k][i] += readCh(i) / M;
      while (micros() - t < SCAN_US) {}
    }
    for (int i = 0; i < N; i++) mean[i] += x[k][i];
  }
  float worst = 0;
  Serial.print("# noise uT rms (0.3 ms means):");
  for (int i = 0; i < N; i++) {
    base[i] = mean[i] / (K / M);
    float v = 0;
    for (int k = 0; k < K / M; k++) v += (x[k][i] - base[i]) * (x[k][i] - base[i]);
    float rms = sqrtf(v / (K / M)) * MV_PER_COUNT / SENS;
    if (!on[i]) { Serial.printf(" %s:off", SENSOR[i]); continue; }
    if (rms > worst) worst = rms;
    Serial.printf(" %s:%.0f", SENSOR[i], rms * 1000);
  }
  det.noiseMt = constrain(worst, 0.02f, 0.3f);
  det.reset();
  Serial.printf(" | used %.3f mT\n", det.noiseMt);
}

static void selfTest() {
#if !USE_MUX
  for (int i = 0; i < N; i++) {
    bool c = connected(i);
    float v = readCh(i, 64) * MV_PER_COUNT / 1000;
    Serial.printf("T,GP%d,%.3f,%s %s\n", 26 + i, v, SENSOR[i], v < 0.1f ? "BAD: no signal (sensor VCC, GND or a short)"
                  : !c ? "not connected" : fabsf(v - 1.65f) < 0.12f ? "ok" : "off centre: magnet or steel near, or a wiring fault");
  }
#else
  for (int ch = 0; ch < 16; ch++) {
    float v = readCh(ch, 64) * MV_PER_COUNT / 1000;
    const char *say;
    if (ch < N) say = v < 0.1f ? "BAD: no signal (sensor VCC, OUT or the 1 k)" : v > 3.2f ? "BAD: at 3V3 (short, or VCC and OUT swapped)"
                    : fabsf(v - 1.65f) < 0.12f ? "ok" : "off centre: magnet or steel near, or a wiring fault";
    else if (ch == 14) say = v > 3.2f ? "ok" : "BAD: should be 3V3 (S0-S3, EN or SIG wiring)";
    else say = v < 0.05f ? "ok" : "BAD: should be GND (S0-S3, EN or SIG wiring)";
    Serial.printf("T,%d,%.3f,%s%s%s\n", ch, v, ch < N ? SENSOR[ch] : "", ch < N ? " " : "", say);
  }
#endif
}

static void settings() {
  Serial.print("N");
  for (int i = 0; i < N; i++) Serial.printf(",%s", SENSOR[i]);
  Serial.println();
  Serial.printf("# p2_stick1 | hit %.2f mT | slowest %.2f m/s | noise %.3f mT | hand %s | stream %s | late scans %lu\n", det.hitMt,
                det.minSpeed, det.noiseMt, handFlip ? "swapped" : "dB<0 = R (N out)", streaming ? "on" : "off", (unsigned long)late);
}

static void stickHit(int vel) {
  int best = 0;
  float b = 0;
  for (int k = 0; k < BINS; k++)
    for (int i = 0; i < N; i++) if (fabsf(peakBin[k][i]) > fabsf(b)) { b = peakBin[k][i]; best = i; }
  bool seen = fabsf(b) >= SEEN_MT;
  int p = PAD_OF[best];
  char hand = fabsf(b) < HAND_MT ? '?' : ((b < 0) != handFlip) ? 'R' : 'L';
  Serial.printf("F,%lu,%s,%d,%d,%c,%s,%.2f\n", (unsigned long)micros(), seen ? PAD[p] : "?", seen ? NOTE[p] : 0, vel, hand, SENSOR[best], b);
}

// Without the Mac: xiao_hub's hits come in on GP1 (pin 2) as P,<any>,<velocity>; this board's own sensors
// choose the pad, and P,<pad 1-3>,<velocity> goes out on GP0 (pin 1) to the sound box (p2_audio).
static const float PLAY_MT = 0.7f;              // as stick1_ble.py

static void relayHit(int vel) {
  int best = 0;
  float b = 0;
  for (int k = 0; k < BINS; k++)
    for (int i = 0; i < N; i++) if (fabsf(peakBin[k][i]) > fabsf(b)) { b = peakBin[k][i]; best = i; }
  int pad = fabsf(b) >= PLAY_MT ? PAD_OF[best] + 1 : 0;
  if (pad) Serial1.printf("P,%d,%d\n", pad, vel);
  Serial.printf("R,%d,%d,%s,%.2f\n", pad, vel, SENSOR[best], b);
}

static void pollHub() {
  static char line[24];
  static int n = 0;
  while (Serial1.available()) {
    char c = Serial1.read();
    if (c == '\n' || c == '\r') {
      line[n] = 0;
      int pad, vel;
      if (n && sscanf(line, "P,%d,%d", &pad, &vel) == 2) relayHit(constrain(vel, 1, 127));
      n = 0;
    } else if (n < 23) line[n++] = c;
  }
}

static void command(const char *s) {
  float a = atof(s + 1);
  if (s[0] == 'k') { stickHit(constrain((int)a, 1, 127)); return; }
  switch (s[0]) {
    case 'c': selfTest(); break;
    case 'b': baselines(); break;
    case 's': streaming = !streaming; break;
    case 'h': if (a > 0) det.hitMt = a; break;
    case 'v': if (a > 0) det.minSpeed = a; break;
    case 'x': handFlip = !handFlip; break;
    case '?': break;
    default: Serial.printf("# unknown '%s'\n", s);
  }
  settings();
}

static void pollSerial() {
  static char line[16];
  static int n = 0;
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') { line[n] = 0; if (n) command(line); n = 0; }
    else if (n < 15) line[n++] = c;
  }
}

void setup() {
  Serial.begin(115200);
  Serial1.setTX(0);
  Serial1.setRX(1);
  Serial1.begin(115200);
  gpio_pull_up(1);
  pinMode(LED_BUILTIN, OUTPUT);
#if USE_MUX
  for (int i = 0; i < 4; i++) pinMode(S_PINS[i], OUTPUT);
  pinMode(EN_PIN, OUTPUT);
  digitalWrite(EN_PIN, LOW);                    // the one mux is always on
  adc_init();
  adc_gpio_init(SIG_PIN);
  adc_select_input(SIG_ADC);
#else
  adc_init();
  for (int i = 0; i < N; i++) adc_gpio_init(26 + i);
#endif
  uint32_t t0 = millis();
  while (!Serial && millis() - t0 < 3000) {}
  selfTest();
  baselines();
  settings();
}

void loop() {
  static uint32_t next = micros(), ledOff = 0;
  static int div = 0;
  if ((int32_t)(micros() - next) > (int32_t)SCAN_US) { late++; next = micros(); }
  while ((int32_t)(micros() - next) < 0) {}
  next += SCAN_US;
  uint32_t t = micros();
  for (int i = 0; i < N; i++) {
    if (!on[i]) { dB[i] = 0; continue; }
    float c = readCh(i);
    dB[i] = (c - base[i]) * MV_PER_COUNT / SENS;
    if (fabsf(dB[i]) < QUIET_MT) base[i] += (c - base[i]) * 5e-5f;      // ~2 s
  }
  static uint32_t binT = 0;
  if (t - binT >= PEAK_BIN_US) { binT = t; binNow = (binNow + 1) % BINS; for (int i = 0; i < N; i++) peakBin[binNow][i] = 0; }
  for (int i = 0; i < N; i++) {
    float d = dB[i] - slow[i];
    slow[i] += d * 2e-4f;                       // 0.1 ms / 0.5 s
    if (fabsf(d) > fabsf(peakBin[binNow][i])) peakBin[binNow][i] = d;
  }
  Hit h;
  if (det.step(t, dB, N, h)) {
    int p = PAD_OF[h.sensor];
    char hand = fabsf(h.mT) < HAND_MT ? '?' : ((h.mT < 0) != handFlip) ? 'R' : 'L';
    Serial.printf("H,%lu,%s,%u,%u,%c\n", (unsigned long)h.t, PAD[p], NOTE[p], hitVelocity(h.speed), hand);
    Serial.printf("I,%lu,%s,%.2f,%.2f\n", (unsigned long)h.t, SENSOR[h.sensor], h.mT, h.speed);
    digitalWrite(LED_BUILTIN, HIGH);
    ledOff = t + 50000;
  }
  if ((int32_t)(t - ledOff) > 0) digitalWrite(LED_BUILTIN, LOW);
  if (streaming && ++div >= 10) {
    div = 0;
    char o[96];
    int n = snprintf(o, sizeof o, "S,%lu", (unsigned long)t);
    for (int i = 0; i < N; i++) n += snprintf(o + n, sizeof o - n, ",%d", (int)lroundf(dB[i] * 100));
    o[n++] = '\n';
    if (Serial.availableForWrite() >= n) Serial.write(o, n);            // drop a line, never stall the scan
  }
  pollSerial();
  pollHub();
}
