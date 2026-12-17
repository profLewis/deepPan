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
// Not yet: the OLED and the menu knob.

#include <Arduino.h>
#include <Adafruit_TinyUSB.h>
#include <I2S.h>

static const uint8_t HUB_TX = 0, HUB_RX = 1;
static const uint32_t HUB_BAUD = 1000000;
static const uint8_t I2S_DATA = 9, I2S_BCLK = 10;   // LRCLK = BCLK + 1
static const int AMP_ENABLE = -1;                   // a pin that must be high to unmute, or -1
static const uint32_t RATE = 44100;
static const uint32_t NOTE_MS = 30;
static const float VOLUME = 0.25f;

Adafruit_USBD_MIDI usbMidi;

// ---------------- core 0: hub link and MIDI ----------------
struct Off { uint8_t note, ch; uint32_t at; bool used; };
static Off offs[16];

static void midi3(uint8_t a, uint8_t b, uint8_t c) {
  uint8_t m[3] = {a, b, c};
  usbMidi.write(m, 3);
}

static void hit(uint8_t note, uint8_t vel, char hand) {
  uint8_t ch = hand == 'L' ? 1 : 0;
  midi3(0x90 | ch, note, vel);
  for (auto &o : offs) if (!o.used) { o = {note, ch, millis() + NOTE_MS, true}; break; }
  rp2040.fifo.push_nb(((uint32_t)note << 8) | vel);   // to the synth on core 1
}

static void parse(char *s) {
  if (s[0] != 'H' || s[1] != ',') return;
  char *f[6];
  int n = 0;
  for (char *p = strtok(s, ","); p && n < 6; p = strtok(nullptr, ",")) f[n++] = p;
  if (n < 6) return;
  hit((uint8_t)atoi(f[3]), (uint8_t)constrain(atoi(f[4]), 1, 127), f[5][0]);
  Serial.printf("hit %s note %s vel %s hand %c\n", f[2], f[3], f[4], f[5][0]);
}

void setup() {
  usbMidi.setStringDescriptor("deepPan");
  usbMidi.begin();
  Serial.begin(115200);
  Serial1.setTX(HUB_TX);
  Serial1.setRX(HUB_RX);
  Serial1.begin(HUB_BAUD);
  pinMode(LED_BUILTIN, OUTPUT);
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
    v.dec[k] = powf(10.0f, -3.0f / (T60[k] * RATE));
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
    int16_t s = (int16_t)constrain(y * VOLUME * 32767.0f, -32767.0f, 32767.0f);
    i2s.write16(s, s);
  }
}
