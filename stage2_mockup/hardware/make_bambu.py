#!/usr/bin/env python3
"""Bambu Studio project files (.3mf) with every setting in them, for the P1S 0.4 nozzle.

Uses Bambu Studio's own command line and system presets (from the installed app), with the
inheritance resolved here (the command line doesn't resolve it fully), plus the overrides
below. Each plate holds one filament. The project is then sliced once by Bambu Studio to
check it: no supports, no mesh repairs, filament and time per plate.

    python make_bambu.py first_batch     # -> print/first_batch/first_batch.3mf

Open the .3mf in Bambu Studio, say yes to loading the project's presets, pick each plate,
check the AMS slot matches the filament named on the plate, and print.
"""
import copy
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile

import trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
APP = "/Applications/BambuStudio.app"
EXE = f"{APP}/Contents/MacOS/BambuStudio"
PROFILES = f"{APP}/Contents/Resources/profiles/BBL"

MACHINE = "Bambu Lab P1S 0.4 nozzle"

COMMON = {
    "enable_support": "0",                 # nothing in these parts needs support
    "enable_prime_tower": "0",             # one filament per file: no tower, no purging
    "brim_type": "auto_brim",
    "seam_position": "aligned",
    "sparse_infill_pattern": "gyroid",
}
PROCESSES = {
    # skins, lids, test strip: fine layers for the curved playing face, stiff
    "PLA fine": dict(base="0.12mm Fine @BBL X1C", set=dict(COMMON, **{
        "wall_loops": "3", "top_shell_layers": "6", "bottom_shell_layers": "5",
        "sparse_infill_density": "40%"})),
    # skins: the playing face is a shallow curve (1-2 mm over 50+ mm), so every layer shows
    # as a wide terrace. 0.08 mm layers make the steps a third lower; ironing every top
    # surface (not just the topmost) flattens each terrace. Finish with 240-400 grit.
    "PLA skin": dict(base="0.08mm High Quality @BBL X1C", set=dict(COMMON, **{
        "wall_loops": "3", "top_shell_layers": "8", "bottom_shell_layers": "6",
        "sparse_infill_density": "40%", "top_surface_pattern": "monotonicline",
        "ironing_type": "top", "ironing_flow": "10%", "ironing_spacing": "0.15"})),
    # stick handle halves, standing on their rear faces: the slicer's brim welded on and the
    # squashed first layer blocked the cap's spigot and closed the magnet holes, so the halves
    # now print lifted on their own raft, ribs and snap-off posts (butt_housing/print_base.py)
    "PLA handle": dict(base="0.12mm Fine @BBL X1C", set=dict(COMMON, **{
        "wall_loops": "3", "top_shell_layers": "6", "bottom_shell_layers": "5",
        "sparse_infill_density": "40%", "brim_type": "no_brim",      # the halves bring their own raft
        "curr_bed_type": "Textured PEI Plate"})),                     # the owner's plate
    # printed pins at 45 deg (owner, 15 Dec): tree supports under the low ends, peelable brim
    "PLA pins angled": dict(base="0.12mm Fine @BBL X1C", set=dict(COMMON, **{
        "wall_loops": "4", "top_shell_layers": "6", "bottom_shell_layers": "5",
        "sparse_infill_density": "100%", "sparse_infill_pattern": "zig-zag", "enable_support": "1", "support_type": "tree(auto)",
        "brim_type": "outer_only", "brim_width": "3", "brim_object_gap": "0.3",
        "curr_bed_type": "Textured PEI Plate"})),
    # the 45 deg pins on our own raft, fins and domed posts (pins_v12.supported_plate): no slicer supports
    "PLA pins own supports": dict(base="0.12mm Fine @BBL X1C", set=dict(COMMON, **{
        "wall_loops": "4", "top_shell_layers": "6", "bottom_shell_layers": "5",
        "sparse_infill_density": "100%", "sparse_infill_pattern": "zig-zag", "brim_type": "no_brim",
        "curr_bed_type": "Textured PEI Plate"})),
    # plain functional parts (mux sleds, hub sled): 0.20 mm layers, Textured PEI
    "PLA parts": dict(base="0.20mm Standard @BBL X1C", set=dict(COMMON, **{
        "wall_loops": "3", "top_shell_layers": "4", "bottom_shell_layers": "4",
        "sparse_infill_density": "25%", "curr_bed_type": "Textured PEI Plate"})),
    # TPU 95A parts (stick end cap): solid-ish, slow
    "TPU": dict(base="0.20mm Standard @BBL X1C", set=dict(COMMON, **{
        "wall_loops": "3", "top_shell_layers": "5", "bottom_shell_layers": "4",
        "sparse_infill_density": "40%"})),
    # foaming tiles: walls are 2-2.4 mm so mostly perimeters anyway
    "ePLA-LW tiles": dict(base="0.20mm Standard @BBL X1C", set=dict(COMMON, **{
        "wall_loops": "3", "top_shell_layers": "4", "bottom_shell_layers": "3",
        "sparse_infill_density": "15%"})),
}
FILAMENTS = {
    # plain PLA: Generic PLA, bed 65 C for the first layer so small parts stick (owner, 11 Dec),
    # 55 C for the other layers (owner, 15 Dec), on every plate type
    "PLA": dict(base="Generic PLA", name="deepPan Generic PLA", set={
        f"{p}_plate_temp{s}": [t] for p in ("hot", "textured", "cool", "eng", "supertack", "effect")
        for s, t in (("_initial_layer", "65"), ("", "55"))}),
    "TPU 95A": dict(base="Bambu TPU 95A @BBL X1C", name="deepPan TPU 95A", set={}),
    "ePLA-LW": dict(base="Bambu PLA Aero @BBL X1C", name="deepPan eSUN ePLA-LW", set={
        # foaming: more heat = more foam = less flow. 230 C / 0.65 is moderate foaming, so
        # the piezo seat and magnet pockets stay crisp. Raise to 240-250 C with 0.5-0.55 for
        # lighter, rougher parts.
        "nozzle_temperature": ["230"], "nozzle_temperature_initial_layer": ["230"],
        "filament_flow_ratio": ["0.65"], "filament_vendor": ["eSUN"],
        "filament_max_volumetric_speed": ["6"]}),
}
BATCHES = {
    "mux_sleds": [     # stage 2 with Hall sensors (16 Dec): one sled per mux (mux_sled.py)
        ("PLA", "PLA parts", "PLA", [(f"print/mux_sleds/mux_sled_{n}.3mf", f"mux sled {n}") for n in
                                     ("P-O", "P-C", "P-I", "H-O0", "H-O1", "H-O2", "H-O3", "H-C0", "H-C1", "H-C2")]),
    ],
    "hub_and_hall_test": [   # the Pico/regulator sled, and the Hall hole test pieces (hall_test.py)
        ("PLA_hub", "PLA parts", "PLA", [("print/mux_sleds/hub_sled.3mf", "hub sled")]),
        ("PLA_hall_test", "PLA fine", "PLA", [("print/hall_test/hall_test_skin_4.stl", "Hall test skin 4 mm"),
                                              ("print/hall_test/hall_test_skin_10.stl", "Hall test skin 10 mm"),
                                              ("print/hall_test/hall_test_tile.stl", "Hall test tile")]),
        ("TPU_hall_keepers", "TPU", "TPU 95A", [("print/hall_test/hall_test_keeper_4.stl", "keeper for 4 mm skin"),
                                                ("print/hall_test/hall_test_keeper_10.stl", "keeper for 10 mm skin")]),
    ],
    "first_batch": [   # one project file per filament: (suffix, process, filament, [(file, object name)])
        ("PLA", "PLA fine", "PLA", [("print/first_batch/fit_test.3mf", "fit test strip"),
                                    ("print/tiles/skins/skin_I3.3mf", "skin I3"),
                                    ("print/tiles/lids/lid_I3.3mf", "lid I3")]),
        ("ePLA-LW", "ePLA-LW tiles", "ePLA-LW", [("print/tiles/tile_I3.3mf", "tile I3")]),
    ],
    "stick_cap": [     # stage 1: the pod on the stick's butt end and its domed end cap
        ("PLA", "PLA fine", "PLA", [("../../stage1_sticks/hardware/stick_cap.stl", "stick cap body"),
                                    ("../../stage1_sticks/hardware/stick_cap_end.stl", "stick cap end")]),
    ],
    "handle_A": [      # stage 1: clamshell handle, 401230 LiPo (both halves, split face down)
        ("PLA", "PLA fine", "PLA", [("../../stage1_sticks/hardware/handle/handle_A_bottom.stl", "handle A bottom"),
                                    ("../../stage1_sticks/hardware/handle/handle_A_top.stl", "handle A top")]),
    ],
    "handle_B": [      # stage 1: clamshell handle, E-flite 150 mAh LiPo
        ("PLA", "PLA fine", "PLA", [("../../stage1_sticks/hardware/handle/handle_B_bottom.stl", "handle B bottom"),
                                    ("../../stage1_sticks/hardware/handle/handle_B_top.stl", "handle B top")]),
    ],
    "housing_v6": [    # stage 1: butt-end housing v6 (battery in the stick's bore)
        ("PLA", "PLA fine", "PLA", [("../../stage1_sticks/hardware/butt_housing/housing_part1.stl", "part 1 cradle"),
                                    ("../../stage1_sticks/hardware/butt_housing/housing_part2.stl", "part 2 cover"),
                                    ("../../stage1_sticks/hardware/butt_housing/housing_part3.stl", "part 3 cap"),
                                    ("../../stage1_sticks/hardware/butt_housing/drill_pilot.stl", "drill pilot jig 3 mm"),
                                    ("../../stage1_sticks/hardware/butt_housing/drill_guide_9.stl", "drill guide 9 mm"),
                                    ("../../stage1_sticks/hardware/butt_housing/drill_guide_9.5.stl", "drill guide 9.5 mm"),
                                    ("../../stage1_sticks/hardware/butt_housing/drill_guide_10.stl", "drill guide 10 mm")]),
        ("TPU", "TPU", "TPU 95A", [("../../stage1_sticks/hardware/butt_housing/housing_part4.stl", "part 4 TPU tether")]),
    ],
    "housing_v6B": [   # stage 1: butt-end housing v6, version B (E-flite on a half-lap)
        ("PLA", "PLA fine", "PLA", [("../../stage1_sticks/hardware/butt_housing/housing_part1B.stl", "part 1B cradle + sleeve"),
                                    ("../../stage1_sticks/hardware/butt_housing/housing_part2B.stl", "part 2B cover"),
                                    ("../../stage1_sticks/hardware/butt_housing/housing_part3.stl", "part 3 cap")]),
        ("TPU", "TPU", "TPU 95A", [("../../stage1_sticks/hardware/butt_housing/housing_part4.stl", "part 4 TPU tether")]),
    ],
    "housing_v11": [   # stage 1: oval handle over board + battery, half-lapped stick, 2 x 3 mm metal cross pins
        ("PLA", "PLA handle", "PLA", [("../../stage1_sticks/hardware/butt_housing/housing_v11_part1_print.stl", "v11 part 1 cradle"),
                                    ("../../stage1_sticks/hardware/butt_housing/housing_v11_part2_print.stl", "v11 part 2 cover"),
                                    ("../../stage1_sticks/hardware/butt_housing/housing_v11_part3.stl", "v11 part 3 cap")]),
        ("PLA_lap_jig", "PLA fine", "PLA", [("../../stage1_sticks/hardware/butt_housing/lap_jig.stl", "lap jig")]),
        ("TPU", "TPU", "TPU 95A", [("../../stage1_sticks/hardware/butt_housing/housing_v11_part4.stl", "v11 part 4 TPU tether")]),
    ],
    "housing_v12": [   # stage 1: v11 without the switch, 3 mm magnets, board stops; halves print front-end down
        ("PLA", "PLA handle", "PLA", [("../../stage1_sticks/hardware/butt_housing/housing_v12_part1_print.stl", "v12 part 1 cradle"),
                                      ("../../stage1_sticks/hardware/butt_housing/housing_v12_part2_print.stl", "v12 part 2 cover"),
                                      ("../../stage1_sticks/hardware/butt_housing/housing_v12_part3.stl", "v12 part 3 cap")]),
        ("TPU", "TPU", "TPU 95A", [("../../stage1_sticks/hardware/butt_housing/housing_v12_part4.stl", "v12 part 4 TPU tether")]),
    ],
    "housing_v13": [   # stage 1: v12 + M3 screw into a heat-set insert at the USB end
        ("PLA", "PLA handle", "PLA", [("../../stage1_sticks/hardware/butt_housing/housing_v13_part1_print.stl", "v13 part 1 cradle"),
                                      ("../../stage1_sticks/hardware/butt_housing/housing_v13_part2_print.stl", "v13 part 2 cover"),
                                      ("../../stage1_sticks/hardware/butt_housing/housing_v13_part3.stl", "v13 part 3 cap")]),
        ("TPU", "TPU", "TPU 95A", [("../../stage1_sticks/hardware/butt_housing/housing_v13_part4.stl", "v13 part 4 TPU tether")]),
    ],
    "pins_v12": [      # stage 1: printed 3 mm cross pins for handle v12, lying down (layers along the pin)
        ("PLA", "PLA handle", "PLA", [("../../stage1_sticks/hardware/butt_housing/pins_v12.stl", "v12 pins")]),
    ],
    "pins_v12_angled": [   # the same pins tilted 45 deg, with tree supports
        ("PLA", "PLA pins angled", "PLA", [("../../stage1_sticks/hardware/butt_housing/pins_v12_angled.stl", "v12 pins 45deg")]),
    ],
    "pins_v12_supported": [   # the 45 deg pins on their own raft, fins and snap-off posts
        ("PLA", "PLA pins own supports", "PLA", [("../../stage1_sticks/hardware/butt_housing/pins_v12_supported.stl", "v12 pins 45deg own supports")]),
    ],
    "skin_test": [     # skin I3 again, fine layers + ironing, to compare with the first one
        ("PLA", "PLA skin", "PLA", [("print/tiles/skins/skin_I3.3mf", "skin I3 fine")]),
    ],
}


def find(kind, name):
    for k in (kind, "machine", "process", "filament"):
        p = os.path.join(PROFILES, k, name + ".json")
        if os.path.exists(p):
            return p
    raise FileNotFoundError(name)


def resolve(kind, name):
    """A system preset with its inherits/include chain merged in (child wins)."""
    d = json.load(open(find(kind, name)))
    out = {}
    if d.get("inherits"):
        out.update(resolve(kind, d["inherits"]))
    for inc in d.get("include", []):
        out.update(resolve(kind, inc))
    out.update({k: v for k, v in d.items() if k not in ("inherits", "include")})
    return out


def preset(kind, base, name, overrides, tmp):
    d = resolve(kind, base)
    d.update(copy.deepcopy(overrides))
    d.update({"name": name, "instantiation": "true"})
    if name != base:                                    # a user preset on top of the system one
        d.update({"from": "User", "inherits": base})
    for k in ("setting_id", "filament_settings_id", "print_settings_id"):
        d.pop(k, None)
    if kind == "filament":
        d["filament_settings_id"] = [name]
    elif kind == "process":
        d["print_settings_id"] = name
    # single-nozzle printer: one value per list
    for k, v in list(d.items()):
        if isinstance(v, list) and len(v) == 2 and kind == "filament" and k.startswith(("nozzle_", "filament_", "long_", "retraction_")):
            d[k] = v[:1]
    p = os.path.join(tmp, re.sub(r"\W+", "_", name) + ".json")
    json.dump(d, open(p, "w"), indent=1)
    return p


def named_copy(src, name, tmp):
    """Re-export as STL named after the object (Bambu shows the file name)."""
    m = trimesh.load(os.path.join(HERE, src), force="mesh", process=False)
    p = os.path.join(tmp, name + ".stl")      # the command line takes filament ids only with STL
    m.export(p)
    return p


def run(args, cwd):
    r = subprocess.run([EXE] + args, cwd=cwd, capture_output=True, text=True)
    res = os.path.join(cwd, "result.json")
    out = json.load(open(res)) if os.path.exists(res) else {}
    if r.returncode != 0 or out.get("return_code", 0) != 0:
        sys.exit(f"Bambu Studio failed ({r.returncode}): {out.get('error_string')}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    return out


def build_project(batch, suffix, proc, fil, items):
    outdir = os.path.join(HERE, "print", batch)
    os.makedirs(outdir, exist_ok=True)
    final = os.path.join(outdir, f"{batch}_{suffix}.3mf")
    with tempfile.TemporaryDirectory() as tmp:
        machine = preset("machine", MACHINE, MACHINE, {}, tmp)   # keeps its name: presets list it as compatible
        process = preset("process", PROCESSES[proc]["base"], f"deepPan {proc}", PROCESSES[proc]["set"], tmp)
        filament = preset("filament", FILAMENTS[fil]["base"], FILAMENTS[fil]["name"], FILAMENTS[fil]["set"], tmp)
        models = [named_copy(src, nm, tmp) for src, nm in items]
        run(["--load-settings", f"{machine};{process}", "--load-filaments", filament,
             "--arrange", "1", "--orient", "0", "--outputdir", tmp, "--export-3mf", "project.3mf"] + models, tmp)
        proj = os.path.join(tmp, "project.3mf")
        chk = os.path.join(tmp, "check")                          # slice the saved project to check it
        os.makedirs(chk)
        res = run(["--slice", "0", "--outputdir", chk, "--export-3mf", "sliced.3mf", proj], chk)
        z = zipfile.ZipFile(os.path.join(chk, "sliced.3mf"))
        stats = re.findall(r'<metadata key="name" value="([^"]*)"/>\s*<metadata key="matrix".*?<mesh_stat ([^/]*)/>',
                           z.read("Metadata/model_settings.config").decode(), re.S)
        ps = json.loads(z.read("Metadata/project_settings.config"))
        os.replace(proj, final)
    print(f"{os.path.relpath(final, HERE)}  [{FILAMENTS[fil]['name']}, {ps['layer_height']} mm layers, "
          f"{ps['nozzle_temperature'][0]} C, flow {ps['filament_flow_ratio'][0]}, supports {'ON' if ps['enable_support'] == '1' else 'off'}]")
    for nm, stat in stats:
        bad = {k: v for k, v in re.findall(r'(\w+)="(\d+)"', stat) if k != "face_count" and v != "0"}
        print(f"    {nm:20s} mesh {'OK' if not bad else 'repaired by Bambu: ' + str(bad)}")
    for pl in res["sliced_plates"]:
        g = sum(f.get("total_used_g", 0) for f in pl["filaments"])
        sup = pl["feature_type_times"].get("Support", 0) + pl["feature_type_times"].get("Support interface", 0)
        print(f"    plate {pl['id']}: {pl['total_predication'] / 60:.0f} min, {g:.1f} g, support {sup:.0f} s"
              f"{'; WARNING ' + pl['warning_message'] if pl['warning_message'] else ''}")


def main():
    batch = sys.argv[1] if len(sys.argv) > 1 else "first_batch"
    for job in BATCHES[batch]:
        build_project(batch, *job)


if __name__ == "__main__":
    main()
