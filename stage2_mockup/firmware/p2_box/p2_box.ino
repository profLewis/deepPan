// deepPan stage 2, control box Pico 2 (on the Pico Audio board): takes each hit from the hub
// Pico over the control lead's UART, sends it to the computer as USB-MIDI, and plays it.
//
// Board: "Raspberry Pi Pico 2" in the arduino-pico core, Tools > USB Stack: "Adafruit TinyUSB".
// Hub link: UART0, GP1 RX <- hub GP4, GP0 TX -> hub GP5, 1 Mbaud. Lines from the hub:
//   H,<t_us>,<pad>,<note>,<vel>,<hand>      (p2_hall.ino)
// MIDI: note on, channel 1 for the right stick / unknown, channel 2 for the left; note off after
// NOTE_MS. Hands come from the Hall sign, so set the computer's instrument to omni if unsure.
//
// Sound: a small steelpan-like voice (3 partials near 1:2:3, the upper ones dying faster) on
// core 1, out through I2S. CHECK THE PINS for your audio board: arduino-pico needs LRCLK =
// BCLK + 1. Pimoroni Pico Audio Pack: DATA 9, BCLK 10, LRCLK 11 (the defaults here).
//
// Front panel (17 Dec): ELEGOO 0.96 in SSD1306 OLED on I2C1 (SDA GP2, SCL GP3, 3V3, GND) shows
// the last hit; the EC11 knob (A GP6, B GP7, push GP8, common to GND) runs a menu: turn to pick
// a setting, push to change it (turn), push again to keep it. Settings are saved in flash.
//   Volume 0-100 %   Ring 50-200 % (how long the notes sound)   Transpose -12..+12
//   MIDI: by hand (right ch 1, left ch 2) or all on ch 1
// The display redraws only when nothing has played for 300 ms: a full redraw holds the loop
// for about 10 ms, and a hit must not wait for it.
// Libraries: Adafruit SSD1306 (and Adafruit GFX, BusIO).

#include <Arduino.h>
#include <Adafruit_TinyUSB.h>
#include <I2S.h>
#include <Wire.h>
#include <EEPROM.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>

static const uint8_t HUB_TX = 0, HUB_RX = 1;
static const uint32_t HUB_BAUD = 1000000;
static const uint8_t I2S_DATA = 9, I2S_BCLK = 10;   // LRCLK = BCLK + 1
static const int AMP_ENABLE = -1;                   // a pin that must be high to unmute, or -1
static const uint32_t RATE = 44100;
static const uint32_t NOTE_MS = 30;
static const uint8_t OLED_SDA = 2, OLED_SCL = 3, OLED_ADDR = 0x3C;
static const uint32_t OLED_I2C_HZ = 1000000;        // most SSD1306 modules manage 1 MHz; 400000 if not
static const uint8_t ENC_A = 6, ENC_B = 7, ENC_SW = 8;

struct Settings { uint32_t magic; int volume, ring, transpose, midiByHand; };
static Settings cfg = {0xDEE9A401, 60, 100, 0, 1};
static volatile float gVolume = 0.25f, gRing = 1.0f;   // read by the synth on core 1

Adafruit_USBD_MIDI usbMidi;

// ---------------- core 0: hub link and MIDI ----------------
struct Off { uint8_t note, ch; uint32_t at; bool used; };
static Off offs[16];

static void midi3(uint8_t a, uint8_t b, uint8_t c) {
  uint8_t m[3] = {a, b, c};
  usbMidi.write(m, 3);
}

static char lastPad[6] = "--";
static uint8_t lastNote = 0, lastVel = 0;
static char lastHand = ' ';
static uint32_t lastHitMs = 0, hits = 0;
static bool dirty = true;

static void hit(uint8_t note, uint8_t vel, char hand) {
  note = (uint8_t)constrain((int)note + cfg.transpose, 0, 127);
  uint8_t ch = (cfg.midiByHand && hand == 'L') ? 1 : 0;
  midi3(0x90 | ch, note, vel);
  lastNote = note; lastVel = vel; lastHand = hand; lastHitMs = millis(); hits++; dirty = true;
  for (auto &o : offs) if (!o.used) { o = {note, ch, millis() + NOTE_MS, true}; break; }
  rp2040.fifo.push_nb(((uint32_t)note << 8) | vel);   // to the synth on core 1
}

static void parse(char *s) {
  if (s[0] != 'H' || s[1] != ',') return;
  char *f[6];
  int n = 0;
  for (char *p = strtok(s, ","); p && n < 6; p = strtok(nullptr, ",")) f[n++] = p;
  if (n < 6) return;
  strncpy(lastPad, f[2], sizeof(lastPad) - 1);
  hit((uint8_t)atoi(f[3]), (uint8_t)constrain(atoi(f[4]), 1, 127), f[5][0]);
  Serial.printf("hit %s note %s vel %s hand %c\n", f[2], f[3], f[4], f[5][0]);
}

// ---------------- front panel ----------------
Adafruit_SSD1306 oled(128, 64, &Wire1, -1);
static bool haveOled = false;
static int menu = 0;                // which setting the knob points at
static bool editing = false;
static const char *MENU[4] = {"Volume", "Ring", "Transpose", "MIDI"};
static volatile int encSteps = 0;

static void applySettings() {
  gVolume = 0.4f * cfg.volume / 100.0f;
  gRing = cfg.ring / 100.0f;
}

static void saveSettings() {
  EEPROM.put(0, cfg);
  EEPROM.commit();
}

static void encoderIsr() {          // quadrature: one step per detent (4 edges on an EC11)
  static uint8_t prev = 0;
  static int8_t acc = 0;
  static const int8_t T[16] = {0, -1, 1, 0, 1, 0, 0, -1, -1, 0, 0, 1, 0, 1, -1, 0};
  uint8_t cur = (digitalRead(ENC_A) << 1) | digitalRead(ENC_B);
  acc += T[(prev << 2) | cur];
  prev = cur;
  if (acc >= 4) { encSteps++; acc = 0; }
  if (acc <= -4) { encSteps--; acc = 0; }
}

static const char *noteName(uint8_t n) {
  static char buf[6];
  static const char *N[12] = {"C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"};
  snprintf(buf, sizeof(buf), "%s%d", N[n % 12], n / 12 - 1);
  return buf;
}

static void valueText(int i, char *out, int n) {
  if (i == 0) snprintf(out, n, "%d %%", cfg.volume);
  else if (i == 1) snprintf(out, n, "%d %%", cfg.ring);
  else if (i == 2) snprintf(out, n, "%+d", cfg.transpose);
  else snprintf(out, n, "%s", cfg.midiByHand ? "by hand" : "all ch 1");
}

static void draw() {
  oled.clearDisplay();
  oled.setTextColor(SSD1306_WHITE);
  oled.setTextSize(1);
  oled.setCursor(0, 0);
  oled.printf("deepPan  %lu hits", (unsigned long)hits);
  oled.setTextSize(2);
  oled.setCursor(0, 14);
  if (lastNote) oled.printf("%s %s", lastPad, noteName(lastNote));
  else oled.print("ready");
  oled.setTextSize(1);
  oled.setCursor(0, 33);
  if (lastNote) oled.printf("vel %3u  %s", lastVel, lastHand == 'L' ? "left" : lastHand == 'R' ? "right" : "hand ?");
  oled.fillRect(0, 43, lastVel, 3, SSD1306_WHITE);
  char v[16];
  valueText(menu, v, sizeof(v));
  oled.setCursor(0, 54);
  if (editing) { oled.fillRect(0, 52, 128, 12, SSD1306_WHITE); oled.setTextColor(SSD1306_BLACK); }
  oled.printf("%s%s: %s", editing ? "> " : "", MENU[menu], v);
  oled.display();
}

static void panel() {
  int steps;
  noInterrupts(); steps = encSteps; encSteps = 0; interrupts();
  if (steps) {
    if (!editing) menu = (menu + 4 + (steps % 4)) % 4;
    else if (menu == 0) cfg.volume = constrain(cfg.volume + 5 * steps, 0, 100);
    else if (menu == 1) cfg.ring = constrain(cfg.ring + 10 * steps, 50, 200);
    else if (menu == 2) cfg.transpose = constrain(cfg.transpose + steps, -12, 12);
    else cfg.midiByHand = !cfg.midiByHand;
    applySettings();
    dirty = true;
  }
  static bool was = true;
  static uint32_t tDown = 0;
  bool up = digitalRead(ENC_SW);
  if (!up && was && millis() - tDown > 40) {          // a press (debounced)
    tDown = millis();
    editing = !editing;
    if (!editing) saveSettings();
    dirty = true;
  }
  was = up;
  if (haveOled && dirty && millis() - lastHitMs > 300) { draw(); dirty = false; }
}

void setup() {
  usbMidi.setStringDescriptor("deepPan");
  usbMidi.begin();
  Serial.begin(115200);
  Serial1.setTX(HUB_TX);
  Serial1.setRX(HUB_RX);
  Serial1.setFIFOSize(512);                           // hits keep arriving while the display draws
  Serial1.begin(HUB_BAUD);
  pinMode(LED_BUILTIN, OUTPUT);
  EEPROM.begin(256);
  Settings s;
  EEPROM.get(0, s);
  if (s.magic == cfg.magic) cfg = s;
  applySettings();
  pinMode(ENC_A, INPUT_PULLUP); pinMode(ENC_B, INPUT_PULLUP); pinMode(ENC_SW, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(ENC_A), encoderIsr, CHANGE);
  attachInterrupt(digitalPinToInterrupt(ENC_B), encoderIsr, CHANGE);
  Wire1.setSDA(OLED_SDA);
  Wire1.setSCL(OLED_SCL);
  Wire1.begin();
  Wire1.setClock(OLED_I2C_HZ);
  haveOled = oled.begin(SSD1306_SWITCHCAPVCC, OLED_ADDR);
  if (haveOled) draw();
}

void loop() {
  static char line[64];
  static int len = 0;
  while (Serial1.available()) {
    char c = Serial1.read();
    if (c == '\n') { line[len] = 0; parse(line); len = 0; }
    else if (len < (int)sizeof(line) - 1) line[len++] = c;
  }
  uint32_t now = millis();
  bool any = false;
  for (auto &o : offs) {
    if (o.used && (int32_t)(now - o.at) >= 0) { midi3(0x80 | o.ch, o.note, 0); o.used = false; }
    any |= o.used;
  }
  digitalWrite(LED_BUILTIN, any);
  while (usbMidi.available()) usbMidi.read();         // ignore anything the computer sends
  panel();
}

// ---------------- core 1: the synth ----------------
I2S i2s(OUTPUT);
struct Voice { float ph[3], dph[3], amp[3], dec[3]; };
static Voice voices[8];
static int nextVoice = 0;
static const float RATIO[3] = {1.0f, 2.003f, 2.997f};
static const float LEVEL[3] = {1.0f, 0.45f, 0.25f};
static const float T60[3] = {1.6f, 0.6f, 0.3f};      // seconds to fall 60 dB

static void start(uint8_t note, uint8_t vel) {
  Voice &v = voices[nextVoice];
  nextVoice = (nextVoice + 1) % 8;
  float f = 440.0f * powf(2.0f, (note - 69) / 12.0f);
  float a = (vel / 127.0f) * (vel / 127.0f);
  for (int k = 0; k < 3; k++) {
    v.ph[k] = 0;
    v.dph[k] = 2.0f * PI * f * RATIO[k] / RATE;
    v.amp[k] = a * LEVEL[k];
    v.dec[k] = powf(10.0f, -3.0f / (T60[k] * gRing * RATE));
  }
}

void setup1() {
  if (AMP_ENABLE >= 0) { pinMode(AMP_ENABLE, OUTPUT); digitalWrite(AMP_ENABLE, HIGH); }
  i2s.setBCLK(I2S_BCLK);
  i2s.setDATA(I2S_DATA);
  i2s.setBitsPerSample(16);
  i2s.begin(RATE);
}

void loop1() {
  uint32_t msg;
  while (rp2040.fifo.pop_nb(&msg)) start(msg >> 8, msg & 0xff);
  for (int n = 0; n < 64; n++) {                     // a block, then check for new notes
    float y = 0;
    for (auto &v : voices) {
      for (int k = 0; k < 3; k++) {
        if (v.amp[k] < 1e-5f) continue;
        y += v.amp[k] * sinf(v.ph[k]);
        v.ph[k] += v.dph[k];
        if (v.ph[k] > 2.0f * PI) v.ph[k] -= 2.0f * PI;
        v.amp[k] *= v.dec[k];
      }
    }
    int16_t s = (int16_t)constrain(y * gVolume * 32767.0f, -32767.0f, 32767.0f);
    i2s.write16(s, s);
  }
}
