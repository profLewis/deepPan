// Hall-only hit detector for the one-stick rig (p2_stick1). Plain C++, no Arduino calls, so
// ../../hall/stick1/sim_hits.py can compile it on the computer and test it on simulated strokes.
//
// There is no piezo: a hit is "the tip magnet was approaching fast, then stopped". The field
// (root sum of squares over all sensors) gives a rough range by the dipole law r = (K / B)^(1/3); its rate of change is the
// approach speed. The A1 clips near 22 mT, so directly over a sensor r stops at ~13 mm slightly
// before contact.
// "Fast" and "stopped" are both judged against the noise, or weak far-off fields look like motion.
// What it can't tell apart: a hit, and a fast stroke that stops or turns within range without
// touching. That needs a piezo.
#pragma once
#include <math.h>
#include <stdint.h>

struct Hit {
  uint32_t t;        // us
  int sensor;        // index of the strongest sensor
  float mT;          // its signed dB
  float speed;       // peak approach speed, m/s (rough)
};

class HitDetector {
 public:
  // settings
  float hitMt = 1.0f;         // the strongest sensor must reach this at the hit
  float minSpeed = 0.4f;      // m/s: slower approaches are placing, not hitting
  float stopFrac = 0.35f;     // "stopped" = approach speed below this share of its peak
  float noiseMt = 0.05f;      // rms of a 0.25 ms mean (measured at boot by the sketch)
  float rearmMm = 6.0f;       // lift off this far before the next hit
  uint32_t lockoutUs = 30000;

  static constexpr float K_MT_MM3 = 45300.0f;   // 5 x 10 mm N52: Br V / (2 pi), on axis
  static constexpr float TRACK_MT = 0.6f;       // below this the range is mostly noise
  static constexpr float SAT_MT = 21.0f;
  static constexpr int BIN_US = 250, LAG = 6;   // speed from 0.25 ms means, 1.5 ms apart

  void reset() { n_ = 0; cnt_ = 0; peakV_ = 0; armed_ = true; started_ = false; }

  // One scan of all sensors. True when a hit is found.
  bool step(uint32_t t, const float *dB, int nSensors, Hit &h) {
    if (nSensors > 16) nSensors = 16;
    if (!started_) { reset(); started_ = true; binT_ = t; clear(); }
    for (int i = 0; i < nSensors; i++) sum_[i] += dB[i];
    cnt_++;
    if (t - binT_ < (uint32_t)BIN_US) return false;
    int s = 0;
    for (int i = 0; i < nSensors; i++) if (fabsf(sum_[i]) > fabsf(sum_[s])) s = i;
    float b = sum_[s] / cnt_, a = 0;
    for (int i = 0; i < nSensors; i++) a += sum_[i] * sum_[i];
    a = sqrtf(fmaxf(a / (cnt_ * cnt_) - nSensors * noiseMt * noiseMt, 0));   // all sensors, less the noise
    binT_ = t; clear();
    if (a < TRACK_MT) {                         // nothing near: forget the approach
      n_ = 0; peakV_ = 0;
      if (t - lastT_ > lockoutUs) armed_ = true;
      return false;
    }
    float r = cbrtf(K_MT_MM3 / fminf(a, SAT_MT));
    if (!armed_) {
      if (r < rMin_) rMin_ = r;
      if (t - lastT_ > lockoutUs && r > rMin_ + rearmMm) { armed_ = true; n_ = 0; peakV_ = 0; }
      else return false;
    }
    r_[n_ % (LAG + 1)] = r; tr_[n_ % (LAG + 1)] = t; n_++;
    if (n_ <= LAG) return false;
    int old = n_ % (LAG + 1);                   // oldest entry
    float v = (r_[old] - r) * 1000.0f / (float)(t - tr_[old]);   // mm/ms = m/s, + = approaching
    float dt = (float)(t - tr_[old]) / 1000.0f;
    float sv = 1.41f * r / 3.0f * noiseMt / fminf(a, SAT_MT) / dt;               // noise of v
    if (v - 3 * sv > peakV_) peakV_ = v - 3 * sv;
    if (peakV_ >= minSpeed && v + sv < stopFrac * peakV_) {
      float pv = peakV_;
      peakV_ = 0; n_ = 0;
      if (a < hitMt) return false;              // stopped or turned too far away
      armed_ = false; lastT_ = t; rMin_ = r;
      h.t = t; h.sensor = s; h.mT = b; h.speed = pv;
      return true;
    }
    return false;
  }

 private:
  void clear() { for (int i = 0; i < 16; i++) sum_[i] = 0; cnt_ = 0; }
  float sum_[16], r_[LAG + 1], peakV_ = 0, rMin_ = 0;
  uint32_t tr_[LAG + 1], binT_ = 0, lastT_ = 0;
  int cnt_ = 0, n_ = 0;
  bool armed_ = true, started_ = false;
};

static inline uint8_t hitVelocity(float speed) {   // 0.4 .. 5 m/s -> 1 .. 127, log
  float v = 1.0f + 126.0f * logf(speed / 0.4f) / logf(5.0f / 0.4f);
  return (uint8_t)(v < 1 ? 1 : v > 127 ? 127 : v);
}
