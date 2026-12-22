#!/usr/bin/env python3
"""Compile synth.h on this computer and check it: right pitches, no clipping, clean damping.
    python test_synth.py [out.wav]
"""
import os, subprocess, sys, tempfile
import numpy as np
from scipy.io import wavfile

here = os.path.dirname(os.path.abspath(__file__))
SRC = r'''
#include "synth.h"
#include <stdio.h>
static const uint8_t C[3][4] = {{60,67,72,76},{65,69,72,77},{62,67,71,79}};
static Synth s;
int main() { s.begin(); s.volume = 100;
  for (int p = 0; p < 6; p++) { s.play(C[p % 3], 4, 127, true);
    for (int i = 0; i < Synth::RATE / (p < 3 ? 1 : 8); i++) { int16_t x = s.sample(); fwrite(&x, 2, 1, stdout); } } }
'''
with tempfile.TemporaryDirectory() as d:
    open(d + "/t.cpp", "w").write(SRC)
    subprocess.run(["c++", "-std=c++17", "-O2", "-fsanitize=undefined", "-I", here, d + "/t.cpp", "-o", d + "/t"], check=True)
    x = np.frombuffer(subprocess.run([d + "/t"], check=True, capture_output=True).stdout, np.int16)
R = 46875
ok = True
for p, want in enumerate([(60, 67, 72, 76), (65, 69, 72, 77), (62, 67, 71, 79)]):
    y = x[p * R:(p + 1) * R].astype(float)
    F = np.abs(np.fft.rfft(y * np.hanning(R)))
    for n in want:
        f = 440 * 2 ** ((n - 69) / 12)
        k = int(round(f)); pk = k - 6 + F[k - 6:k + 7].argmax()
        good = abs(pk - f) <= 1.5 and F[pk] > 0.05 * F.max()
        ok &= good
        print(f"pad {p + 1} note {n}: {f:.1f} Hz, found {pk} Hz {'ok' if good else 'WRONG'}")
peak = np.abs(x.astype(int)).max()
print("peak", peak, "of 32767"); ok &= 8000 < peak < 32767
old = np.abs(np.fft.rfft(x[int(1.1 * R):int(1.9 * R)] * np.hanning(int(0.8 * R))))
c4, f4 = (old[int(f * 0.8) - 3:int(f * 0.8) + 4].max() for f in (261.6, 349.2))
print(f"C left over in the F chord: {c4 / f4:.1%}"); ok &= c4 < 0.05 * f4
if len(sys.argv) > 1: wavfile.write(sys.argv[1], R, x)
sys.exit(0 if ok else "FAILED")
