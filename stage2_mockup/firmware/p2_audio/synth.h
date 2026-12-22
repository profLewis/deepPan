// Integer steelpan-like synth: 3 partials near 1:2:3 per tone, up to 4 tones per pad. No floating
// point per sample, because the Pico H (RP2040) has no FPU. Also compiles on a computer (test_synth.cpp).
#pragma once
#include <math.h>
#include <stdint.h>
#include <string.h>

struct Synth {
  static const int RATE = 46875, OSC = 48, TAB = 1024, STEP = 16;
  struct Osc { uint32_t ph, dph, amp, dec; int32_t up; };      // amp Q24; dec Q16 per STEP samples
  int16_t sine[TAB];
  Osc o[OSC];
  int next = 0, tick = 0;
  int32_t volume = 40;                                         // 0-100

  void begin() {
    for (int i = 0; i < TAB; i++) sine[i] = (int16_t)lround(32767 * sin(2 * M_PI * i / TAB));
    memset(o, 0, sizeof o);
  }

  static uint32_t decay(float t60) { return (uint32_t)(65536.0f * powf(10.0f, -3.0f * STEP / (t60 * RATE))); }

  // Midi notes n[0..count-1] together. damp: fade whatever is sounding in about 60 ms.
  void play(const uint8_t *n, int count, int vel, bool damp) {
    static const float RATIO[3] = {1.0f, 2.003f, 2.997f}, LEVEL[3] = {1.0f, 0.6f, 0.35f}, T60[3] = {1.8f, 0.7f, 0.35f};
    if (damp) { uint32_t d = decay(0.06f); for (auto &x : o) if (x.dec > d) x.dec = d; }
    float a = (0.45f + 0.55f * vel / 127.0f) / count;          // soft hits still loud: small speakers
    for (int c = 0; c < count; c++) {
      float f = 440.0f * powf(2.0f, (n[c] - 69) / 12.0f);
      for (int k = 0; k < 3; k++) {
        Osc &x = o[next];
        next = (next + 1) % OSC;
        x.ph = 0;
        x.dph = (uint32_t)(f * RATIO[k] / RATE * 4294967296.0f);
        x.amp = (uint32_t)(a * LEVEL[k] / 1.95f * 16777216.0f);
        x.dec = decay(T60[k]);
        x.up = 0;
      }
    }
  }

  int16_t sample() {
    int32_t y = 0;
    bool dec = ++tick >= STEP;
    if (dec) tick = 0;
    for (auto &x : o) {
      if (x.amp < 256) continue;
      int32_t a = x.amp >> 9;                                  // Q15
      if (x.up < 64) a = a * ++x.up >> 6;                      // 1.4 ms attack, no click
      y += a * sine[x.ph >> 22] >> 15;
      x.ph += x.dph;
      if (dec) x.amp = (uint32_t)((uint64_t)x.amp * x.dec >> 16);
    }
    y = y * volume / 25;                                       // 100 = 4 x, into the limiter
    int32_t m = y < 0 ? -y : y;
    if (m > 16000) m = 16000 + (int32_t)((int64_t)(m - 16000) * 16000 / (m - 16000 + 16000));   // smooth, never reaches 32000
    return (int16_t)(y < 0 ? -m : m);
  }
};
