"""The one-stick rig's geometry: pads O3 and C3 laid flat side by side, as on the pan
(C3 inward of O3), with their real sensor positions. Millimetres, seen from ABOVE (the playing
side), origin at O3's centre. Must match SENSORS in ../../firmware/p2_stick1/p2_stick1.ino."""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
HW = os.path.join(HERE, "..", "..", "hardware")
GAP = 3.0

_t = {t["pad"]: np.array(t["polygon"]) for t in json.load(open(os.path.join(HW, "tiles3d.json"))) if t["pad"] in ("O3", "C3")}
_h = {h["pad"]: np.array(h["hall"]) for h in json.load(open(os.path.join(HW, "hall_sensors.json"))) if h["pad"] in ("O3", "C3")}


def _shift():
    a, c = _t["O3"], _t["C3"]
    x = -200.0
    while np.hypot(*(c[:, None] + [x + 0.5, 0] - a[None]).transpose(2, 0, 1)).min() > GAP:
        x += 0.5                                         # slide C3 towards O3 until the gap is GAP
    return np.array([x, 0.0])


OFFSET = {"O3": np.zeros(2), "C3": _shift()}
OUTLINE = {p: _t[p] + OFFSET[p] for p in ("O3", "C3")}
SENSORS = [(f"{p}.H{i}", p, q + OFFSET[p]) for p in ("O3", "C3") for i, q in enumerate(_h[p])]   # mux C0..C7
XY = np.array([s[2] for s in SENSORS])
PAD = [s[1] for s in SENSORS]
