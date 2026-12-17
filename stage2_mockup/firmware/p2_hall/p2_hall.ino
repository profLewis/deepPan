// deepPan stage 2, hub Pico 2: 29 piezos + 101 DRV5055 Hall sensors through 10 CD74HC4067
// muxes (stage2_mockup/hall/HALL.md). Finds each hit's pad, velocity and hand, sends it to the
// control box over a UART and logs it on USB serial.
//
// Board: "Raspberry Pi Pico 2" in the arduino-pico core (earlephilhower). channels.h comes from
// make_channels.py (re-run it if hall_channels.csv changes).
//
// Wiring (hall_hub_wiring.png):
//   S0-S3 -> GP10-13 (all muxes)   EN0-EN3 -> GP14-17 (low = on; one EN line enables one mux on
//   each ADC line)   ADC0 GP26: piezo muxes   ADC1 GP27: outer Hall   ADC2 GP28: central + inner Hall
//   Spare C15: H-O0 reads 3V3H_A / 2, H-C0 reads 3V3H_B / 2 (rail monitors); H-O1, H-C1 read GND.
//   UART1 to the control box: GP4 TX -> box GP1, GP5 RX <- box GP0, 1 Mbaud.
//
// The hit decision (HALL.md, "Firmware"):
//   1. Hall baselines from 200 scans at boot, then a slow average (~2 s) while a sensor is quiet.
//   2. Every scan: dB = (V - Vbase) * 3.3 / (S * Vrail) per sensor (S = 60 mV/mT for the A1 at
//      3.3 V; Vrail from the rail monitor, so the ADC reference cancels). A ring buffer keeps the
//      last RING scans. A pad is ARMED for ARM_MS when any of its sensors moves > ARM_MT.
//   3. A piezo above threshold opens a PZ_WINDOW_US window; every pad whose piezo crosses in it
//      is a candidate.
//   4. Score = strongest |dB| / noise on the pad's sensors over -3 .. +2 ms round the trigger.
//      Hit = the armed candidate with the highest score. No armed candidate: crosstalk if another
//      pad's score is clearly bigger (dropped), else the candidate with the biggest piezo peak.
//   5. Hand: the sign of dB at the strongest sensor, only when |dB| > HAND_MT.
//
// USB serial commands (type + Enter):
//   ?        settings              b       re-measure all baselines (keep the pan quiet)
//   t<mV>    piezo threshold        a<mT>   arming threshold, e.g. a0.5
//   s<pad>   stream that pad's Hall dB at 100 Hz, e.g. sO3 ("s" alone stops)
//   x        swap the hand sign     d       DIRECT bench mode (H1): no muxes, a sensor straight on
//                                          each of GP26-28; streams D lines at 1 kHz. "m" returns.
// USB output lines:
//   H,<t_us>,<pad>,<note>,<vel>,<hand>               the hit (the same line goes to the box)
//   E,<t_us>,<pad>,<peak_mV>,<score>,<armed>,<n>,<cand:mV:score>...    the decision, for the logs
//   B,<pad>,<dB H0>,<dB H1>,...                     the hit pad's peak dB per sensor (mT, signed)
//   X,<t_us>,<pad>,<score>                          dropped as crosstalk
//   S,<t_us>,<pad>,<dB>...  stream     D,<t_us>,<mT GP26>,<mT GP27>,<mT GP28>  direct mode
//   # ...                                           status

#include <Arduino.h>
#include <algorithm>
#include "hardware/adc.h"
#include "channels.h"

// ---------------- settings ----------------
static const uint8_t S_PINS[4] = {10, 11, 12, 13};
static const uint8_t EN_PINS[4] = {14, 15, 16, 17};
static const uint8_t BOX_TX = 4, BOX_RX = 5;
static const uint32_t BOX_BAUD = 1000000;
static const uint32_t SETTLE_US = 3;          // after a select change
static const float SENS_MV_PER_MT = 60.0f;    // DRV5055A1 at 3.3 V (A2 30, A3 15, A4 7.5)
static const float MV_PER_COUNT = 3300.0f / 4095.0f;
static float pzThreshMv = 60.0f;              // piezo hit threshold above baseline
static float armMt = 0.5f;                    // Hall arming threshold
static const uint32_t ARM_MS = 20;
static const uint32_t PZ_WINDOW_US = 2000;    // collect candidates for this long after the first
static const uint32_t PRE_US = 3000, POST_US = 2000;   // Hall scoring window round the trigger
static const float HAND_MT = 3.0f;
static const float CROSSTALK_RATIO = 3.0f;    // another pad this many times the best candidate's score
static const float SCORE_MIN = 4.0f;          // a candidate counts as "seen" by its Hall sensors above this
static const uint32_t RETRIGGER_MS = 30;
static const float VEL_MAX_MV = 2500.0f;      // piezo peak that gives velocity 127
static const float BASE_ALPHA = 3e-4f;        // baseline follow, per scan (~2 s at 0.6 ms a scan)
static const float QUIET_MT = 0.3f;           // a sensor this close to baseline is "quiet"
static bool handFlip = false;                 // false: dB > 0 (S pole at the face) = LEFT stick (S out)
// ------------------------------------------

#define RING 24                               // scans kept (~14 ms)
static int16_t lut[4][16][3];                 // (en, ch, line) -> index in CHANS, or -1
static uint16_t raw[N_CHANS];
static float pzBase[N_PADS];
static float hBase[N_SENSORS], hVar[N_SENSORS];
static int16_t ringDb[RING][N_SENSORS];       // dB in 0.01 mT
static uint32_t ringT[RING];
static int ringHead = 0;
static float railA = 2048, railB = 2048;      // rail monitor readings (counts, Vrail / 2)
static uint32_t armUntil[N_PADS], lastHit[N_PADS];
static int8_t pzChan[N_PADS], hChan[N_SENSORS];
static int streamPad = -1;
static bool direct = false;

static inline void muxSelect(uint8_t en, uint8_t ch) {
  for (int i = 0; i < 4; i++) digitalWrite(S_PINS[i], (ch >> i) & 1);
  for (int i = 0; i < 4; i++) digitalWrite(EN_PINS[i], i == en ? LOW : HIGH);
}

static inline uint16_t readLine(uint8_t line) {
  adc_select_input(line);
  return adc_read();
}

// One full scan: 4 EN x 16 channels, the 3 lines read at each step (~0.6 ms).
static uint32_t scan() {
  for (uint8_t en = 0; en < 4; en++) {
    for (uint8_t ch = 0; ch < 16; ch++) {
      bool any = lut[en][ch][0] >= 0 || lut[en][ch][1] >= 0 || lut[en][ch][2] >= 0;
      if (!any) continue;
      muxSelect(en, ch);
      delayMicroseconds(SETTLE_US);
      for (uint8_t line = 0; line < 3; line++) {
        int k = lut[en][ch][line];
        if (k >= 0) raw[k] = readLine(line);
      }
    }
  }
  for (int k = 0; k < N_CHANS; k++) {
    if (CHANS[k].kind == K_RAIL_A) railA += (raw[k] - railA) * 0.01f;
    if (CHANS[k].kind == K_RAIL_B) railB += (raw[k] - railB) * 0.01f;
  }
  return micros();
}

static inline float hallDb(int s) {
  float rail = SENSOR_RAIL[s] ? railB : railA;           // counts of Vrail / 2
  return (raw[hChan[s]] - hBase[s]) * 3300.0f / (SENS_MV_PER_MT * 2.0f * rail);
}

static inline float pzMv(int p) { return (raw[pzChan[p]] - pzBase[p]) * MV_PER_COUNT; }

static void measureBaselines() {
  const int N = 200;
  static uint16_t buf[N][N_SENSORS];   // 40 kB: medians for the Hall sensors
  double pz[N_PADS] = {0};
  for (int k = 0; k < N; k++) {
    scan();
    for (int s = 0; s < N_SENSORS; s++) buf[k][s] = raw[hChan[s]];
    for (int p = 0; p < N_PADS; p++) pz[p] += raw[pzChan[p]];
    delayMicroseconds(300);
  }
  static uint16_t col[N];
  for (int s = 0; s < N_SENSORS; s++) {
    for (int k = 0; k < N; k++) col[k] = buf[k][s];
    std::sort(col, col + N);
    hBase[s] = col[N / 2];
    hVar[s] = 0.05f * 0.05f;                 // start at 0.05 mT rms; learnt while quiet
  }
  for (int p = 0; p < N_PADS; p++) pzBase[p] = pz[p] / N;
  Serial.printf("# baselines: rail A %.3f V, rail B %.3f V\n", railA * 2 * MV_PER_COUNT / 1000, railB * 2 * MV_PER_COUNT / 1000);
}

// Hall bookkeeping for one scan: ring buffer, arming, slow baseline and noise.
static void hallStep(uint32_t t) {
  ringT[ringHead] = t;
  for (int s = 0; s < N_SENSORS; s++) {
    float d = hallDb(s);
    ringDb[ringHead][s] = (int16_t)constrain(d * 100.0f, -32000.0f, 32000.0f);
    float a = fabsf(d);
    if (a > armMt) armUntil[SENSOR_PAD[s]] = t + ARM_MS * 1000;
    if (a < QUIET_MT) {
      hBase[s] += (raw[hChan[s]] - hBase[s]) * BASE_ALPHA;
      hVar[s] += (d * d - hVar[s]) * 1e-3f;
    }
  }
  ringHead = (ringHead + 1) % RING;
}

// Strongest |dB| / noise on a pad's sensors between t0 - PRE_US and t0 + POST_US; also the
// signed dB of the strongest sensor and each sensor's signed peak.
static float padScore(int p, uint32_t t0, float *signedPeak, float *perSensor) {
  float best = 0, bestDb = 0;
  for (int s = 0; s < N_SENSORS; s++) {
    if (SENSOR_PAD[s] != p) continue;
    float pk = 0;
    for (int r = 0; r < RING; r++) {
      int32_t dt = (int32_t)(ringT[r] - t0);
      if (dt < -(int32_t)PRE_US || dt > (int32_t)POST_US) continue;
      float d = ringDb[r][s] / 100.0f;
      if (fabsf(d) > fabsf(pk)) pk = d;
    }
    if (perSensor) perSensor[SENSOR_IDX[s]] = pk;
    float z = fabsf(pk) / sqrtf(fmaxf(hVar[s], 1e-4f));
    if (z > best) { best = z; bestDb = pk; }
  }
  if (signedPeak) *signedPeak = bestDb;
  return best;
}

static uint8_t velocity(float mv) {
  if (mv <= pzThreshMv) return 1;
  float v = logf(mv / pzThreshMv) / logf(VEL_MAX_MV / pzThreshMv);
  return (uint8_t)constrain(1 + v * 126.0f, 1.0f, 127.0f);
}

static void sendHit(uint32_t t, int p, uint8_t vel, char hand) {
  char line[48];
  int n = snprintf(line, sizeof(line), "H,%lu,%s,%u,%u,%c\n", (unsigned long)t, PAD_NAME[p], PAD_NOTE[p], vel, hand);
  Serial2.write(line, n);
  Serial.write(line, n);
}

static void hitEvent(uint32_t t0) {
  float peak[N_PADS];
  bool cand[N_PADS];
  for (int p = 0; p < N_PADS; p++) { peak[p] = pzMv(p); cand[p] = peak[p] > pzThreshMv; }
  while (micros() - t0 < PZ_WINDOW_US + POST_US) {        // the piezo window, then the Hall tail
    uint32_t t = scan();
    hallStep(t);
    if (t - t0 > PZ_WINDOW_US) continue;
    for (int p = 0; p < N_PADS; p++) {
      float v = pzMv(p);
      if (v > peak[p]) peak[p] = v;
      if (v > pzThreshMv) cand[p] = true;
    }
  }
  float score[N_PADS], sdb[N_PADS];
  for (int p = 0; p < N_PADS; p++) score[p] = padScore(p, t0, &sdb[p], nullptr);
  int hit = -1, loud = -1;
  for (int p = 0; p < N_PADS; p++) {
    if (!cand[p] || (int32_t)(t0 - lastHit[p]) < (int32_t)(RETRIGGER_MS * 1000)) continue;
    bool armed = (int32_t)(armUntil[p] - t0) > 0 && score[p] >= SCORE_MIN;   // armed at the trigger or in the tail
    if (armed && (hit < 0 || score[p] > score[hit])) hit = p;
    if (loud < 0 || peak[p] > peak[loud]) loud = p;
  }
  if (loud < 0) return;                                    // everything crossing was in its retrigger mask
  bool armedHit = hit >= 0;
  if (!armedHit) {
    int other = -1;
    for (int p = 0; p < N_PADS; p++) if (!cand[p] && (other < 0 || score[p] > score[other])) other = p;
    if (other >= 0 && score[other] >= SCORE_MIN && score[other] > CROSSTALK_RATIO * fmaxf(score[loud], 1.0f)) {
      Serial.printf("X,%lu,%s,%.1f\n", (unsigned long)t0, PAD_NAME[other], score[other]);
      return;
    }
    hit = loud;
  }
  char hand = '?';
  if (fabsf(sdb[hit]) > HAND_MT) hand = ((sdb[hit] > 0) != handFlip) ? 'L' : 'R';
  uint8_t vel = velocity(peak[hit]);
  lastHit[hit] = t0;
  sendHit(t0, hit, vel, hand);
  Serial.printf("E,%lu,%s,%.0f,%.1f,%d", (unsigned long)t0, PAD_NAME[hit], peak[hit], score[hit], armedHit);
  int n = 0;
  for (int p = 0; p < N_PADS; p++) n += cand[p];
  Serial.printf(",%d", n);
  for (int p = 0; p < N_PADS; p++) if (cand[p]) Serial.printf(",%s:%.0f:%.1f", PAD_NAME[p], peak[p], score[p]);
  Serial.println();
  float per[5] = {0};
  padScore(hit, t0, nullptr, per);
  Serial.printf("B,%s", PAD_NAME[hit]);
  int ns = PAD_NAME[hit][0] == 'O' ? 5 : PAD_NAME[hit][0] == 'C' ? 3 : 1;
  for (int i = 0; i < ns; i++) Serial.printf(",%.2f", per[i]);
  Serial.println();
}

// ---------------- direct bench mode (H1) ----------------
static float dBase[3];
static void directMode() {
  float acc[3] = {0};
  for (int k = 0; k < 500; k++) for (int l = 0; l < 3; l++) acc[l] += readLine(l);
  for (int l = 0; l < 3; l++) dBase[l] = acc[l] / 500;
  Serial.println("# direct mode: D,<t_us>,<mT GP26>,<mT GP27>,<mT GP28> at 1 kHz, 3.3 V rail assumed; 'm' to leave");
  uint32_t next = micros();
  while (true) {
    while ((int32_t)(micros() - next) < 0) {}
    next += 1000;
    Serial.printf("D,%lu", (unsigned long)micros());
    for (int l = 0; l < 3; l++) Serial.printf(",%.3f", (readLine(l) - dBase[l]) * MV_PER_COUNT / SENS_MV_PER_MT);
    Serial.println();
    if (Serial.available() && Serial.peek() == 'm') { Serial.read(); direct = false; return; }
  }
}

// ---------------- commands ----------------
static void settings() {
  Serial.printf("# pads %d sensors %d chans %d | piezo %.0f mV | arm %.2f mT | hand %s | stream %s\n",
                N_PADS, N_SENSORS, N_CHANS, pzThreshMv, armMt, handFlip ? "swapped" : "dB>0 = L",
                streamPad < 0 ? "off" : PAD_NAME[streamPad]);
}

static void command(String s) {
  s.trim();
  if (!s.length()) return;
  char c = s[0];
  String arg = s.substring(1);
  arg.trim();
  if (c == 'b') measureBaselines();
  else if (c == 't' && arg.toFloat() > 0) pzThreshMv = arg.toFloat();
  else if (c == 'a' && arg.toFloat() > 0) armMt = arg.toFloat();
  else if (c == 'x') handFlip = !handFlip;
  else if (c == 'd') direct = true;
  else if (c == 's') {
    streamPad = -1;
    for (int p = 0; p < N_PADS; p++) if (arg.equalsIgnoreCase(PAD_NAME[p])) streamPad = p;
  } else if (c != '?' && c != 'm') Serial.printf("# unknown '%s'\n", s.c_str());
  settings();
}

static void pollSerial() {
  static String line;
  while (Serial.available()) {
    char ch = Serial.read();
    if (ch == '\n' || ch == '\r') { command(line); line = ""; }
    else if (line.length() < 24) line += ch;
  }
}

void setup() {
  Serial.begin(115200);
  Serial2.setTX(BOX_TX);
  Serial2.setRX(BOX_RX);
  Serial2.begin(BOX_BAUD);
  pinMode(LED_BUILTIN, OUTPUT);
  for (int i = 0; i < 4; i++) { pinMode(S_PINS[i], OUTPUT); pinMode(EN_PINS[i], OUTPUT); digitalWrite(EN_PINS[i], HIGH); }
  adc_init();
  for (int g = 26; g <= 28; g++) adc_gpio_init(g);     // RP2350 erratum E9: no pulls on ADC pins
  memset(lut, -1, sizeof(lut));
  for (int k = 0; k < N_CHANS; k++) {
    const Chan &c = CHANS[k];
    lut[c.en][c.ch][c.line] = k;
    if (c.kind == K_PIEZO) pzChan[c.pad] = k;
    if (c.kind == K_HALL) hChan[c.sensor] = k;
  }
  uint32_t t0 = millis();
  while (!Serial && millis() - t0 < 3000) {}
  Serial.println("# deepPan p2_hall (hub)");
  measureBaselines();
  settings();
}

void loop() {
  pollSerial();
  if (direct) { directMode(); settings(); return; }
  uint32_t t = scan();
  hallStep(t);
  for (int p = 0; p < N_PADS; p++) {
    if (pzMv(p) > pzThreshMv && (int32_t)(t - lastHit[p]) >= (int32_t)(RETRIGGER_MS * 1000)) {
      digitalWrite(LED_BUILTIN, HIGH);
      hitEvent(t);
      digitalWrite(LED_BUILTIN, LOW);
      break;
    }
  }
  // idle piezo baselines follow slow drift
  for (int p = 0; p < N_PADS; p++) if (pzMv(p) < pzThreshMv / 2) pzBase[p] += (raw[pzChan[p]] - pzBase[p]) * 1e-3f;
  static uint32_t nextStream = 0;
  if (streamPad >= 0 && (int32_t)(t - nextStream) >= 0) {
    nextStream = t + 10000;
    Serial.printf("S,%lu,%s", (unsigned long)t, PAD_NAME[streamPad]);
    for (int s = 0; s < N_SENSORS; s++) if (SENSOR_PAD[s] == streamPad) Serial.printf(",%.2f", hallDb(s));
    Serial.println();
  }
}
