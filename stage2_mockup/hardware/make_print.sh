#!/bin/sh
# Build every printable STL for stage 2 into print/ (run from this folder).
set -e
mkdir -p print/piezo_module_lids
O="openscad -q"
$O -o print/mux_box_base.stl -D 'part="base"' mux_box.scad
for r in OUTER CENTRAL INNER; do $O -o print/mux_box_lid_$r.stl -D 'part="lid_print"' -D "ring=\"$r\"" mux_box.scad; done
$O -o print/piezo_module_base.stl -D 'part="base"' piezo_module.scad
for p in O0 O1 O2 O3 O4 O5 O6 O7 O8 O9 O10 O11 C0 C1 C2 C3 C4 C5 C6 C7 C8 C9 C10 C11 I0 I1 I2 I3 I4; do
  $O -o print/piezo_module_lids/lid_$p.stl -D 'part="lid_print"' -D "label=\"$p\"" piezo_module.scad
done
for s in large small; do
  $O -o print/piezo_mount_ring_$s.stl -D 'part="ring"' -D "size=\"$s\"" piezo_mount.scad
  $O -o print/piezo_mount_plate_$s.stl -D 'part="plate"' -D "size=\"$s\"" piezo_mount.scad
done
$O -o print/piezo_gauge.stl -D 'part="gauge"' piezo_mount.scad
python3 make_tiles.py   # tessellated tiles (Python: manifold3d, trimesh, shapely)
echo done
