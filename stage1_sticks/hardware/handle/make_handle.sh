#!/bin/sh
# Builds the clamshell halves for both batteries, and previews, into this folder (OpenSCAD CLI).
cd "$(dirname "$0")"
for b in A B; do
  for p in bottom top; do
    openscad -q -D "build=\"$b\"" -D "part_to_render=\"$p\"" -o "handle_${b}_${p}.stl" pan_stick_handle.scad
  done
  openscad -q -D "build=\"$b\"" -D 'part_to_render="assembled"' --imgsize=1400,700 --viewall --autocenter \
    --camera=0,0,0,60,0,30,0 --colorscheme=Tomorrow -o "handle_${b}_assembled.png" pan_stick_handle.scad
done
