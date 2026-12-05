// deepPan stage 2: piezo hit sensors on a Raspberry Pi Pico 2.
//
// Board: "Raspberry Pi Pico 2" in the arduino-pico core (earlephilhower,
// board manager URL in ../README.md). USB serial, 115200 (ignored by USB).
//
// Wiring (stage2_mockup/README.md, figure 12):
//   mux OUTER   (O0-O11 on C0-C11) SIG -> GP26 / ADC0
//   mux CENTRAL (C0-C11 on C0-C11) SIG -> GP27 / ADC1
//   mux INNER   (I0-I4  on C0-C4)  SIG -> GP28 / ADC2
//   S0-S3 (all three muxes) <- GP10-GP13, EN -> GND, VCC -> 3V3
// Each pad: piezo -> 1k -> 1N4728 to GND -> 1N4148 -> 10 nF || 1 M -> mux Cn.
// The held node decays with tau = 1 M x 10 nF = 10 ms; a full sweep of all
// 29 pads takes about 0.15 ms, so no hit is missed.
//
// Modes (type a command + Enter in any serial terminal, or use the host tool):
//   m      mux mode (default): 29 pads through 3 muxes
//   d      direct mode: no mux, one pad circuit straight on each of GP26-28
//          (pads reported as A0, A1, A2). Use it for the first bench tests.
//   t<mV>  hit threshold above baseline, e.g. t60 (default 60 mV)
//   w<ms>  event window: after the first channel crosses the threshold, keep
//          every channel's maximum for this long (default 4 ms)
//   o<pad> scope: capture one channel at 100 kHz around the next hit, e.g. oO3
//          or oA0. Captures repeat until any new command arrives.
//   b      re-measure the baselines (keep the pads quiet for 0.2 s)
//   ?      print the settings
//
// Output lines (text, comma-separated):
//   # ...                                  comment / status
//   P,<name>,<name>,...                    pad order for E lines (sent on start
//                                          and on every mode change)
//   E,<t_us>,<pad>,<peak_mV>,<rise_us>,<v0>,<v1>,...
//        one per strike: the pad with the largest peak, its peak above baseline,
//        time from threshold to peak, then every pad's maximum (mV above
//        baseline) during the window, in P order. Crosstalk = vN / peak.
//   O,<pad>,<dt_us>,<n>,<pre>,<mV0>,<mV1>,...
//        scope capture: n samples dt_us apart, trigger at index pre.

#include <Arduino.h>
#include "hardware/adc.h"

static const uint8_t SEL_PINS[4] = {10, 11, 12, 13};
static const float MV_PER_COUNT = 3300.0f / 4095.0f;
static const uint32_t SETTLE_US = 4;    // mux + ADC input settle after select
static const uint32_t LOCKOUT_US = 15000;  // after an event, wait for decay

struct Pad {
  const char *name;
  uint8_t adc;   // 0..2 (GP26..GP28)
  int8_t addr;   // mux channel, or -1 in direct mode
};

static const Pad MUX_PADS[] = {
  {"O0",0,0},{"O1",0,1},{"O2",0,2},{"O3",0,3},{"O4",0,4},{"O5",0,5},
  {"O6",0,6},{"O7",0,7},{"O8",0,8},{"O9",0,9},{"O10",0,10},{"O11",0,11},
  {"C0",1,0},{"C1",1,1},{"C2",1,2},{"C3",1,3},{"C4",1,4},{"C5",1,5},
  {"C6",1,6},{"C7",1,7},{"C8",1,8},{"C9",1,9},{"C10",1,10},{"C11",1,11},
  {"I0",2,0},{"I1",2,1},{"I2",2,2},{"I3",2,3},{"I4",2,4},
};
static const Pad DIRECT_PADS[] = {{"A0",0,-1},{"A1",1,-1},{"A2",2,-1}};
static const int MAX_PADS = sizeof(MUX_PADS) / sizeof(MUX_PADS[0]);

static const Pad *pads = MUX_PADS;
static int nPads = MAX_PADS;
static bool muxMode = true;

static uint16_t threshCounts = 60.0f / MV_PER_COUNT;
static uint32_t windowUs = 4000;
static float baseline[MAX_PADS];      // counts
static uint16_t cur[MAX_PADS];        // latest reading, counts
static uint16_t evMax[MAX_PADS];      // max during the event window
static uint32_t evT[MAX_PADS];        // when that max was reached
static int scopePad = -1;

static int8_t curAddr = -1;
static inline void selectAddr(int8_t a) {
  if (a < 0 || a == curAddr) return;
  for (int i = 0; i < 4; i++) digitalWrite(SEL_PINS[i], (a >> i) & 1);
  curAddr = a;
  delayMicroseconds(SETTLE_US);
}

static inline uint16_t readAdc(uint8_t ch) {
  adc_select_input(ch);
  return adc_read();
}

// One sweep over all pads. In mux mode the three muxes share an address, so
// each address costs one settle and up to three conversions.
static void sweep() {
  if (!muxMode) {
    for (int i = 0; i < nPads; i++) cur[i] = readAdc(pads[i].adc);
    return;
  }
  for (int8_t a = 0; a < 12; a++) {
    selectAddr(a);
    for (int i = 0; i < nPads; i++)
      if (pads[i].addr == a) cur[i] = readAdc(pads[i].adc);
  }
}

static void measureBaselines() {
  double sum[MAX_PADS] = {0};
  const int N = 400;
  for (int k = 0; k < N; k++) {
    sweep();
    for (int i = 0; i < nPads; i++) sum[i] += cur[i];
    delayMicroseconds(300);
  }
  Serial.print("# baselines mV:");
  for (int i = 0; i < nPads; i++) {
    baseline[i] = sum[i] / N;
    Serial.printf(" %s=%.0f", pads[i].name, baseline[i] * MV_PER_COUNT);
  }
  Serial.println();
}

static void printPads() {
  Serial.print("P");
  for (int i = 0; i < nPads; i++) { Serial.print(','); Serial.print(pads[i].name); }
  Serial.println();
}

static void printSettings() {
  Serial.printf("# mode=%s pads=%d thresh_mV=%.0f window_ms=%.1f scope=%s\n",
                muxMode ? "mux" : "direct", nPads, threshCounts * MV_PER_COUNT,
                windowUs / 1000.0f, scopePad < 0 ? "off" : pads[scopePad].name);
}

static void setMode(bool mux) {
  muxMode = mux;
  pads = mux ? MUX_PADS : DIRECT_PADS;
  nPads = mux ? MAX_PADS : 3;
  scopePad = -1;
  curAddr = -1;
  measureBaselines();
  printPads();
  printSettings();
}

static inline int above(int i) {
  int v = (int)cur[i] - (int)(baseline[i] + 0.5f);
  return v > 0 ? v : 0;
}

// ---- scope: triggered capture of one pad at 100 kHz ----
static const int SC_N = 4000;   // 40 ms
static const int SC_PRE = 400;  // 4 ms before the trigger
static const uint32_t SC_DT = 10;
static uint16_t scBuf[SC_N];

static void scopeCapture() {
  const Pad &p = pads[scopePad];
  selectAddr(p.addr);
  adc_select_input(p.adc);
  uint16_t trig = baseline[scopePad] + threshCounts;
  int w = 0, trigAt = -1, filled = 0;
  uint32_t next = micros();
  while (true) {
    while ((int32_t)(micros() - next) < 0) {}
    next += SC_DT;
    uint16_t v = adc_read();
    if (trigAt < 0) {
      scBuf[w] = v;
      w = (w + 1) % SC_PRE;
      if (filled < SC_PRE) filled++;
      if (filled == SC_PRE && v > trig) trigAt = 0;
      if (Serial.available()) return;   // a new command cancels the scope
    } else {
      scBuf[SC_PRE + trigAt] = v;
      if (++trigAt >= SC_N - SC_PRE) break;
    }
  }
  // unroll the pre-trigger ring buffer (oldest first)
  static uint16_t pre[SC_PRE];
  for (int i = 0; i < SC_PRE; i++) pre[i] = scBuf[(w + i) % SC_PRE];
  memcpy(scBuf, pre, sizeof(pre));
  Serial.printf("O,%s,%lu,%d,%d", p.name, (unsigned long)SC_DT, SC_N, SC_PRE);
  float b = baseline[scopePad];
  for (int i = 0; i < SC_N; i++) Serial.printf(",%.0f", (scBuf[i] - b) * MV_PER_COUNT);
  Serial.println();
  digitalWrite(LED_BUILTIN, HIGH);
  delay(LOCKOUT_US / 1000);
  digitalWrite(LED_BUILTIN, LOW);
}

// ---- commands ----
static void handleCommand(String s) {
  s.trim();
  if (s.length() == 0) return;
  char c = s[0];
  String arg = s.substring(1);
  arg.trim();
  if (c == 'm') setMode(true);
  else if (c == 'd') setMode(false);
  else if (c == 't' && arg.toInt() > 0) threshCounts = arg.toInt() / MV_PER_COUNT;
  else if (c == 'w' && arg.toFloat() > 0) windowUs = arg.toFloat() * 1000;
  else if (c == 'b') measureBaselines();
  else if (c == 'o') {
    scopePad = -1;
    for (int i = 0; i < nPads; i++)
      if (arg.equalsIgnoreCase(pads[i].name)) scopePad = i;
    if (scopePad < 0) Serial.printf("# no pad '%s' in this mode\n", arg.c_str());
  } else if (c != '?') Serial.printf("# unknown command '%s'\n", s.c_str());
  printSettings();
}

static void pollSerial() {
  static String line;
  while (Serial.available()) {
    char ch = Serial.read();
    if (ch == '\n' || ch == '\r') { handleCommand(line); line = ""; }
    else if (line.length() < 32) line += ch;
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(LED_BUILTIN, OUTPUT);
  for (int i = 0; i < 4; i++) { pinMode(SEL_PINS[i], OUTPUT); digitalWrite(SEL_PINS[i], LOW); }
  adc_init();
  // adc_gpio_init disables the digital input buffer and pulls: needed on the
  // RP2350 (erratum E9: a pulled-down input can latch near 2.2 V).
  for (int g = 26; g <= 28; g++) adc_gpio_init(g);
  uint32_t t0 = millis();
  while (!Serial && millis() - t0 < 3000) {}
  Serial.println("# deepPan p2_hits");
  setMode(true);
}

void loop() {
  pollSerial();
  if (scopePad >= 0) { scopeCapture(); return; }

  sweep();
  int first = -1;
  for (int i = 0; i < nPads; i++)
    if (above(i) > threshCounts) { first = i; break; }
  if (first < 0) {
    // idle: let the baselines follow slow drift (time constant ~1000 sweeps)
    for (int i = 0; i < nPads; i++) baseline[i] += (cur[i] - baseline[i]) * 0.001f;
    return;
  }

  // An event: collect every pad's maximum over the window.
  uint32_t t0 = micros();
  for (int i = 0; i < nPads; i++) { evMax[i] = above(i); evT[i] = t0; }
  while (micros() - t0 < windowUs) {
    sweep();
    uint32_t t = micros();
    for (int i = 0; i < nPads; i++) {
      uint16_t v = above(i);
      if (v > evMax[i]) { evMax[i] = v; evT[i] = t; }
    }
  }
  int best = 0;
  for (int i = 1; i < nPads; i++) if (evMax[i] > evMax[best]) best = i;

  digitalWrite(LED_BUILTIN, HIGH);
  Serial.printf("E,%lu,%s,%.0f,%lu", (unsigned long)t0, pads[best].name,
                evMax[best] * MV_PER_COUNT, (unsigned long)(evT[best] - t0));
  for (int i = 0; i < nPads; i++) Serial.printf(",%.0f", evMax[i] * MV_PER_COUNT);
  Serial.println();

  // Lockout: wait until everything has decayed below half the threshold, or
  // LOCKOUT_US, whichever is first.
  uint32_t tl = micros();
  while (micros() - tl < LOCKOUT_US) {
    sweep();
    bool quiet = true;
    for (int i = 0; i < nPads; i++) if (above(i) > threshCounts / 2) { quiet = false; break; }
    if (quiet) break;
  }
  digitalWrite(LED_BUILTIN, LOW);
}
