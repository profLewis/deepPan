// The sound box: Pico H + Waveshare Pico-Audio (speakers), stacked on a SEENGREAT Pico Expansion Mini.
// Board: "Raspberry Pi Pico" in the arduino-pico core. Plan: ../../hall/stick1/BOX.md
//
// Hits arrive as lines (115200) on EITHER wire of the GP0/GP1 connector, or over USB:
//   P,<pad 1-3>,<velocity 1-127>
//   H,<t>,<pad name>,...,<vel>,...            the Pico 2's own hits (p2_stick1), also understood
// Commands, same way:  1 | 2 = which Pico-Audio version (saved; restarts)   t = play the three pads
//   p = pattern: every hit, wherever it lands, plays the next chord of C F G G (saved; again = off)
//   c = chords / single notes (saved)   v<0-100> = volume (saved)   ? = settings
//   l = steady tone for 15 s   b = left, right, left, right   d = check the signals on the audio pins
//   w = is the XIAO's wire connected?
// Buttons on the expansion board: K1 (GP20) chords / single notes, K2 (GP21) volume 20-40-60-80-100.
//
// Pico-Audio versions (Waveshare wiki):   DIN   BCK   LRCK   MCLK
//   1  original, PCM5101A                 26    27    28     -
//   2  Rev2.1, CS4344                     22    28    27     26
// At power-up it beeps once on version 1, twice on version 2. Silence: send the other number.

#include <Arduino.h>
#include <initializer_list>
#include <EEPROM.h>
#include <I2S.h>
#include "synth.h"

// Version 2 needs MCLK to be exactly 256 x LRCK, but the I2S library rounds each clock's divider down on
// its own. 144 MHz and 46875 Hz make both exact (6 and 48); at the default 200 MHz the chip stays silent.
static const uint32_t SYS_KHZ = 144000;

static const uint8_t K1 = 20, K2 = 21;
static const uint8_t NOTES[3] = {69, 81, 62};                  // A4, A5, D4 (as stick1_ble.py)
static const uint8_t CHORDS[3][4] = {{60, 67, 72, 76}, {65, 69, 72, 77}, {62, 67, 71, 79}};   // C, F, G

static const uint8_t PATTERN[4] = {0, 1, 2, 2};                // C F G G
static const uint32_t BOUNCE_MS = 150, RESTART_MS = 3000;      // pattern: skip bounces; a pause starts again at C
static const char *const MODE[3] = {"notes", "chords", "pattern C F G G"};   // cfg.chords

struct Settings { uint32_t magic; int32_t version, chords, volume; };
static Settings cfg = {0xDEE9B002, 1, 1, 60};
static Synth synth;
static SerialPIO wire0(NOPIN, 0, 128), wire1(NOPIN, 1, 128);  // listen only: GP0 and GP1
static I2S *i2s = nullptr;
static volatile bool ready = false;
static volatile bool audioOk = false;
static volatile uint32_t frames = 0;                           // samples the I2S has taken: rises by RATE a second
static volatile bool leftOn = true, rightOn = true;
static uint32_t hits = 0;

static void save() { EEPROM.put(0, cfg); EEPROM.commit(); }

static void audioStart(int version) {
  i2s = new I2S(OUTPUT);
  if (version == 1) {
    i2s->setBCLK(27);                                          // LRCK is the next pin, 28
    i2s->setDATA(26);
  } else {
    i2s->swapClocks();                                         // LRCK 27, BCK 28
    i2s->setBCLK(27);
    i2s->setDATA(22);
    i2s->setMCLK(26);
    i2s->setMCLKmult(256);
  }
  i2s->setBitsPerSample(16);
  i2s->setBuffers(4, 64);                                      // 4 x 2 ms
  audioOk = i2s->begin(Synth::RATE);
}

// The expansion board's colour LED (WS2812) is on GP22, which is also version 2's sound data, so sound
// lights it at random. This sends it "black"; it then stays dark while GP22 is held low.
static void ledOff() {
  pinMode(22, OUTPUT);
  digitalWrite(22, LOW);
  delayMicroseconds(300);
  uint32_t mhz = rp2040.f_cpu() / 1000000;
  noInterrupts();
  for (int i = 0; i < 24; i++) {                               // 24 zero bits: 0.3 us high, 0.9 us low
    gpio_put(22, 1);
    busy_wait_at_least_cycles(mhz * 3 / 10);
    gpio_put(22, 0);
    busy_wait_at_least_cycles(mhz * 9 / 10);
  }
  interrupts();
  delayMicroseconds(300);
}

static void render(int ms) {
  for (int n = ms * Synth::RATE / 1000; n > 0; n--) { int16_t s = synth.sample(); i2s->write16(leftOn ? s : 0, rightOn ? s : 0); frames = frames + 1; }
}

static void play(int pad, int vel) {                           // pad 0-2
  vel = constrain(vel, 1, 127);
  rp2040.fifo.push_nb((uint32_t)pad << 8 | vel);
  digitalWrite(LED_BUILTIN, HIGH);
  Serial.printf("# %lu pad %d velocity %d\n", (unsigned long)++hits, pad + 1, vel);
}

static void hit(int pad, int vel) {                            // pad 1-3, or 0 = no sensor saw it
  static uint32_t last = 0;
  static int step = 0;
  if (cfg.chords != 2) { if (pad >= 1 && pad <= 3) play(pad - 1, vel); return; }
  uint32_t t = millis();
  if (t - last < BOUNCE_MS) return;
  if (t - last > RESTART_MS) step = 0;
  last = t;
  play(PATTERN[step], vel);
  step = (step + 1) % 4;
}

static void settings() {
  Serial.printf("# p2_audio | version %ld | %s | volume %ld | hits %lu | sound %s, %lu samples\n", (long)cfg.version,
                MODE[cfg.chords], (long)cfg.volume, (unsigned long)hits, audioOk ? "running" : "NOT STARTED", (unsigned long)frames);
}

// Count the edges on each audio pin for 10 ms: LRCK should show 2 x RATE a second, BCK 64 x RATE.
static void signals() {
  static uint32_t n[4], high[4];
  static const uint8_t PIN[4] = {22, 26, 27, 28};
  memset(n, 0, sizeof n); memset(high, 0, sizeof high);
  uint32_t total = 0, last = gpio_get_all(), t = micros();
  while (micros() - t < 10000) {
    for (int k = 0; k < 16; k++) {
      uint32_t v = gpio_get_all(), x = v ^ last;
      last = v;
      for (int i = 0; i < 4; i++) { n[i] += x >> PIN[i] & 1; high[i] += v >> PIN[i] & 1; }
      total++;
    }
  }
  for (int i = 0; i < 4; i++) Serial.printf("# GP%d: %lu edges/s, high %lu%%\n", PIN[i], (unsigned long)n[i] * 100, (unsigned long)(high[i] * 100 / total));
}

// Is a sender on GP0 / GP1? A connected TX pin idles at 3.3 V and beats the weak pull-down; an open wire doesn't.
static void wires() {
  for (int p = 0; p < 2; p++) {
    gpio_set_pulls(p, false, true);
    delay(3);
    int high = 0;
    for (int i = 0; i < 100; i++) { high += gpio_get(p); delayMicroseconds(20); }
    gpio_set_pulls(p, true, false);
    Serial.printf("# GP%d %s\n", p, high > 50 ? "connected" : "nothing there");
  }
}

static void parse(char *s) {
  if (s[1] == ',') {
    char *f[6];
    int n = 0;
    char kind = s[0];
    for (char *p = strtok(s, ","); p && n < 6; p = strtok(nullptr, ",")) f[n++] = p;
    if (kind == 'P' && n >= 3) hit(atoi(f[1]), atoi(f[2]));
    if (kind == 'H' && n >= 5) {
      static const char *NAME[3] = {"O3", "C3", "O4"};
      for (int i = 0; i < 3; i++) if (!strcmp(f[2], NAME[i])) hit(i + 1, atoi(f[4]));
    }
    return;
  }
  switch (s[0]) {
    case '1': case '2': if (s[1]) return; cfg.version = s[0] - '0'; save(); Serial.println("# saved, restarting"); delay(100); rp2040.reboot(); break;
    case 'c': if (s[1]) return; cfg.chords = cfg.chords == 1 ? 0 : 1; save(); break;
    case 'p': if (s[1]) return; cfg.chords = cfg.chords == 2 ? 1 : 2; save(); break;
    case 'v': if (!isdigit(s[1])) return; cfg.volume = constrain(atoi(s + 1), 0, 100); synth.volume = cfg.volume; save(); break;
    case 't': if (s[1]) return; for (int i = 0; i < 3; i++) { play(i, 80); delay(500); } break;
    case 'l': if (s[1]) return; for (int i = 0; i < 60; i++) { rp2040.fifo.push_nb(3u << 8 | 127); delay(250); } break;
    case 'b': if (s[1]) return;
      for (int k = 0; k < 4; k++) {                            // left, right, left, right: 2 s each
        leftOn = !(k & 1); rightOn = k & 1;
        Serial.println(leftOn ? "# left" : "# right");
        for (int i = 0; i < 8; i++) { rp2040.fifo.push_nb(3u << 8 | 127); delay(250); }
      }
      leftOn = rightOn = true;
      break;
    case 'd': if (s[1]) return; signals(); break;
    case 'w': if (s[1]) return; wires(); return;
    case '?': break;
    default: return;
  }
  settings();
}

static void feed(Stream &in, char *line, int &len) {
  while (in.available()) {
    char c = in.read();
    if (c == '\n' || c == '\r') { line[len] = 0; if (len) parse(line); len = 0; }
    else if (len < 63) line[len++] = c;
  }
}

static bool pressed(uint8_t pin, bool &was, uint32_t &t) {
  bool down = !digitalRead(pin), hit = down && !was && millis() - t > 200;
  if (hit) t = millis();
  was = down;
  return hit;
}

void setup() {
  set_sys_clock_khz(SYS_KHZ, true);                            // before anything that sets a divider from it
  Serial.begin(115200);
  wire0.begin(115200);
  wire1.begin(115200);
  gpio_pull_up(0);                                             // quiet when nothing is plugged in
  gpio_pull_up(1);
  pinMode(LED_BUILTIN, OUTPUT);
  pinMode(K1, INPUT_PULLUP);
  pinMode(K2, INPUT_PULLUP);
  EEPROM.begin(256);
  Settings s;
  EEPROM.get(0, s);
  if (s.magic == cfg.magic && s.chords >= 0 && s.chords <= 2) cfg = s;
  synth.volume = cfg.volume;
  ready = true;
}

void loop() {
  static char a[64], b[64], c[64];
  static int na = 0, nb = 0, nc = 0;
  feed(Serial, a, na);
  feed(wire0, b, nb);
  feed(wire1, c, nc);
  static bool w1 = false, w2 = false;
  static uint32_t t1 = 0, t2 = 0, ledT = 0;
  if (pressed(K1, w1, t1)) { cfg.chords = cfg.chords == 1 ? 0 : 1; save(); settings(); }
  if (pressed(K2, w2, t2)) { cfg.volume = cfg.volume >= 100 ? 20 : cfg.volume / 20 * 20 + 20; synth.volume = cfg.volume; save(); settings(); }
  if (millis() - ledT > 60) { ledT = millis(); digitalWrite(LED_BUILTIN, LOW); }
}

// ---------------- core 1: sound ----------------
void setup1() {
  while (!ready) delay(1);
  synth.begin();
  ledOff();                                                    // version 2 will still make it flicker
  audioStart(cfg.version);
  static const uint8_t A = 76;
  render(200);
  for (int k = 0; k < cfg.version; k++) { synth.play(&A, 1, 100, true); render(300); }
}

void loop1() {
  uint32_t m;
  while (rp2040.fifo.pop_nb(&m)) {
    int pad = m >> 8;
    static const uint8_t TONE = 81;
    if (pad == 3) synth.play(&TONE, 1, 127, true);
    else if (cfg.chords) synth.play(CHORDS[pad], 4, m & 0xff, true);
    else synth.play(&NOTES[pad], 1, m & 0xff, false);
  }
  render(2);
}
