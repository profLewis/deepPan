#!/bin/sh
# Builds the 3 parts (print orientation) and 2 previews into this folder.
cd "$(dirname "$0")"
for p in part1 part2 part3 part4; do
  openscad -q -D "part=\"$p\"" -o "housing_${p}.stl" butt_housing.scad
done
for v in assembled exploded; do
  openscad -q -D "part=\"$v\"" --imgsize=1400,900 --viewall --autocenter \
    --camera=0,0,0,70,0,35,0 --colorscheme=Tomorrow -o "housing_${v}.png" butt_housing.scad
done
# version B (E-flite on a half-lap)
for p in part1B part2B; do
  openscad -q -D "part=\"$p\"" -o "housing_${p}.stl" butt_housing.scad
done
for v in assembledB cutawayB; do
  openscad -q -D "part=\"$v\"" --imgsize=1600,700 --viewall --autocenter \
    --camera=0,0,0,70,0,35,0 --colorscheme=Tomorrow -o "housing_${v}.png" butt_housing.scad
done
