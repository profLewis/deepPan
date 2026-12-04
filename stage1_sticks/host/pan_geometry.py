"""Tenor pan pad geometry from the stage 3 model, in a level frame.

Reads the 29 note pads (O0-O11 outer, C0-C11 central, I0-I4 inner) from
stage3_printed_pan/data/notepads/notepad_properties.json and levels them with
the rotation the section generator uses, then (if stage3_printed_pan/data/drum_axis.json
exists) corrects that so the drum wall is exactly vertical (the drum frame):

    x : right (O3 / A side), mm
    y : up the drum axis (out of the pan), mm
    z : towards O0 (F#), mm      -- origin on the drum axis

Each pad is approximated by its centroid, unit normal and a half-size taken from
its bounding box. That is enough for the stick's surface model (strike points
must lie on a pad) and for drawing mock-up templates. The full meshes come from
stage 3's generate_notepad.py if finer outlines are needed.

    from pan_geometry import load_pads
    pads = load_pads()
    pads["C6"].centroid, pads["C6"].normal, pads["C6"].half_size
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

STAGE3 = Path(__file__).resolve().parents[2] / "stage3_printed_pan"
PROPS = STAGE3 / "data" / "notepads" / "notepad_properties.json"
OFFSET = STAGE3 / "data" / "pan_centroid_offset.json"
SECTIONS = STAGE3 / "data" / "quarters" / "section_properties.json"
DRUM_AXIS = STAGE3 / "data" / "drum_axis.json"   # wall-vertical correction, from stage2_mockup/hardware/scan_surface.py


@dataclass
class Pad:
    index: str          # O0..O11, C0..C11, I0..I4
    note: str           # e.g. "F#"
    octave: int
    ring: str           # outer / central / inner
    centroid: np.ndarray  # level frame, mm
    normal: np.ndarray    # level frame, unit
    bbox: np.ndarray      # original bounding-box size, mm
    half_size: float      # conservative pad radius, mm: min(bbox half-extent, half the gap to the nearest pad)

    @property
    def midi(self):
        names = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
        return 12 * (self.octave + 1) + names.index(self.note)


def level_rotation():
    return np.array(json.load(open(SECTIONS))["rotation_matrix"])


def drum_correction():
    """(R, t): p_drum = R @ (p_level - t), so the drum wall is vertical and its axis is the
    y axis. Identity if drum_axis.json hasn't been made yet."""
    if DRUM_AXIS.exists():
        d = json.load(open(DRUM_AXIS))
        return np.array(d["rotation_matrix"]), np.array(d["axis_point"])
    return np.eye(3), np.zeros(3)


def load_pads():
    R = level_rotation()
    Rd, td = drum_correction()
    off = np.array(json.load(open(OFFSET))["centroid_offset_mm"])
    pads = {}
    for p in json.load(open(PROPS)):
        c = Rd @ (R @ (np.array(p["centroid"]) - off) - td)
        n = Rd @ (R @ np.array(p["normal"]))
        b = np.array(p["bbox_size"])
        pads[p["index"]] = Pad(p["index"], p["note"], p["octave"], p["ring"], c, n / np.linalg.norm(n), b,
                               float(min(b[0], b[2]) / 2))
    # Conservative radius: never more than half the distance to the nearest
    # neighbouring pad, so the circles cannot overlap.
    for k, p in pads.items():
        nn = min(np.linalg.norm(p.centroid - q.centroid) for j, q in pads.items() if j != k)
        p.half_size = min(p.half_size, nn / 2)
    return pads


def nearest_pad(point, pads=None):
    """Pad whose centroid is nearest to a level-frame point (mm), and that distance."""
    pads = pads or load_pads()
    best = min(pads.values(), key=lambda p: np.linalg.norm(p.centroid - point))
    return best, float(np.linalg.norm(best.centroid - point))


if __name__ == "__main__":
    pads = load_pads()
    print(f"{'pad':4} {'note':5} {'midi':4} {'ring':8} {'x':>7} {'y':>7} {'z':>7}  half-size (mm)")
    for k in sorted(pads, key=lambda k: ("OCI".index(k[0]), int(k[1:]))):
        p = pads[k]
        print(f"{k:4} {p.note + str(p.octave):5} {p.midi:4} {p.ring:8} {p.centroid[0]:7.1f} {p.centroid[1]:7.1f} "
              f"{p.centroid[2]:7.1f}  {p.half_size:5.1f}")
