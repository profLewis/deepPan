// ============================================================================
// SMART TENOR STICK: BUTT-END HOUSING v6 (owner's spec, 6 Dec 2026)
// 3 parts: 1 lower cradle + rear bulkhead + stepped wood insert (PETG / tough PLA)
//          2 top cover shell (PETG / tough PLA)
//          3 tethered TPU end cap with USB-C dust plug and switch pocket (TPU 95A)
// Battery: 500839 LiPo inside a 9.5 x 65 mm bore drilled in the stick's butt end.
// Board: XIAO nRF52840 Sense sanded to 16.5 mm wide. Switch: SS-12D00G3.
//
// Axes: z along the stick, z = 0 on the housing's rear face, +z toward the wood.
//       x across the board's width, y perpendicular to it (+y = the component side).
//
// Departures from the spec (see README.md):
//  * OD 18.6, not 16.5: the 16.65 mm PCB pocket can't sit inside a 16.5 mm cylinder
//    (no wall, no rails). 18.6 leaves 0.9 mm beside the board's edges.
//  * The spec's "X = -2.3 / +4.7" are read as offsets across the board's thickness (y):
//    USB-C centre 2.3 above the axis (board top face at y = 0.7), switch 4.7 below it, in
//    the cavity under the board where its pins go. Sideways, the board wouldn't fit.
//  * No side snap grooves (0.9 mm walls): the cover's front end hooks under a 45 deg lip
//    on the shoulder and its rear end is clamped by the TPU tether ring and the grip tape.
//  * Tether groove 0.5 deep (1.0 would cut through the wall by the board's corners).
//  * No 3.2 mm switch pocket in the cap: 4.7 off-axis it broke through the dome; the
//    cap's hollow already clears the 2.2 mm toggle by 0.8.
//  * USB-C plug tongue 4.5 long (to the cap's rim) so the cap prints rim down, no support.
// ============================================================================

part = "assembled";   // "part1", "part2", "part3", "assembled", "exploded"
$fn = 96;

// --- main sizes ---
OD      = 18.6;
R       = OD / 2;
WALL    = 0.9;
R_IN    = R - WALL;              // 8.4

// --- board (sanded XIAO) ---
PCB_W   = 16.5;
POCKET_W= 16.65;
PCB_T   = 1.6;
PCB_L   = 21.0;
USB_OVER= 1.48;
USB_Y   = 2.3;                   // USB-C centre above the axis
USB_SH  = 3.2;                   // USB-C shell height
PCB_TOP = USB_Y - USB_SH / 2;    // 0.7
PCB_BOT = PCB_TOP - PCB_T;       // -0.9
SPLIT   = PCB_TOP;               // part 1 / part 2 split plane (y)
RAIL    = 0.8;                   // ledge rails under the PCB's edges

// --- along the axis ---
BULK    = 2.2;                   // rear bulkhead
CRADLE  = 21.2;
Z_CR1   = BULK + CRADLE;         // 23.4: shoulder starts
SHOULDER= 8.0;
Z_SH1   = Z_CR1 + SHOULDER;      // 31.4: flat face against the wood
WOOD_OD = 12.7;
TENON_D = 9.35;
TENON_L = 12.0;
BORE    = 5.5;                   // wire bore through tenon and shoulder

// --- rear: cap spigot, tether groove ---
SPIG_L  = 1.5;                   // spigot the cap's skirt goes over
SKIRT_T = 0.8;
R_SPIG  = R - SKIRT_T - 0.1;
BEAD    = 0.3;                   // cap bead / spigot groove
CHAMF   = 0.9;                   // 45 deg from spigot to full OD
TG_Z0   = SPIG_L + CHAMF + 0.4;  // tether groove
TG_W    = 3.2;
TG_D    = 0.3;

// --- openings in the bulkhead ---
USB_CUT = [9.2 + 0.25, 3.4 + 0.25];
SW_Y    = -4.7;
SW_RECESS = [2.85, 6.85, 0.8];   // x, y, depth (inside face)
SW_SLOT = [2.1, 4.6];

// --- cap ---
CAP_H   = 10.0;
CAP_IN_D= 4.5;                   // hollow depth from the rim
CAP_ID  = OD - 3.0;
TONGUE  = [8.3, 2.4, 4.5];
STRAP   = [2.5, 0.8, 28.0];      // width, thickness, length
RING_W  = 3.0;
RING_T  = 0.8;
RING_ID = 2 * (R - TG_D) + 0.1;

module stadium(w, h) { hull() for (s = [-1, 1]) translate([s * (w - h) / 2, 0]) circle(d = h); }

module outer_body() {
    union() {
        cylinder(r = R_SPIG, h = SPIG_L);
        translate([0, 0, SPIG_L]) cylinder(r1 = R_SPIG, r2 = R, h = CHAMF);
        translate([0, 0, SPIG_L + CHAMF]) cylinder(r = R, h = Z_CR1 - SPIG_L - CHAMF);
        translate([0, 0, Z_CR1]) cylinder(r1 = R, r2 = WOOD_OD / 2, h = SHOULDER);
        translate([0, 0, Z_SH1]) cylinder(d = TENON_D, h = TENON_L);
    }
}

module grooves() {
    // bead groove round the spigot, tether groove round the cradle's rear end
    translate([0, 0, 0.5]) difference() { cylinder(r = R_SPIG + 1, h = 0.5); cylinder(r = R_SPIG - BEAD, h = 0.5); }
    translate([0, 0, TG_Z0]) difference() { cylinder(r = R + 1, h = TG_W); cylinder(r = R - TG_D, h = TG_W); }
}

module interior() {
    // PCB pocket (its rear edge reaches into the bulkhead: USB-C flush with the rear face)
    // (front end narrows at 45 deg into the wire bore so it prints upright without a flat roof)
    hull() {
        translate([-POCKET_W / 2, PCB_BOT, BULK - (BULK - USB_OVER) - 0.05])
            cube([POCKET_W, SPLIT - PCB_BOT + 0.01, PCB_L + 0.3]);
        translate([-BORE / 2, PCB_BOT, USB_OVER + PCB_L + 0.25 + (POCKET_W - BORE) / 2])
            cube([BORE, SPLIT - PCB_BOT + 0.01, 0.01]);
    }
    // cavity under the board: inside radius, inside the rails; 45 deg roof at the front
    intersection() {
        hull() {
            translate([0, 0, BULK]) cylinder(r = R_IN, h = CRADLE - 2);
            translate([0, 0, Z_CR1 - 2 + (R_IN - BORE / 2)]) cylinder(r = BORE / 2, h = 0.01);   // 45 deg roof
        }
        translate([-(POCKET_W / 2 - RAIL), -20, 0]) cube([POCKET_W - 2 * RAIL, 20 + PCB_BOT + 0.01, 60]);
    }
    // wire bore through shoulder and tenon
    translate([0, 0, Z_CR1 - 3]) cylinder(d = BORE, h = 40);
    // USB-C opening
    translate([0, USB_Y, -1]) linear_extrude(BULK + 1.2) stadium(USB_CUT[0], USB_CUT[1]);
    // switch: recess in the inside face, slot through for the toggle
    translate([-SW_RECESS[0] / 2, SW_Y - SW_RECESS[1] / 2, BULK - SW_RECESS[2]]) cube([SW_RECESS[0], SW_RECESS[1], SW_RECESS[2] + 0.5]);
    translate([-SW_SLOT[0] / 2, SW_Y - SW_SLOT[1] / 2, -1]) cube([SW_SLOT[0], SW_SLOT[1], BULK + 2]);
}

// the cover's space: above the split, from the bulkhead to a 45 deg face in the shoulder
module cover_region() {
    hull() {
        translate([-20, SPLIT, BULK]) cube([40, 0.01, Z_CR1 - BULK]);
        translate([-20, SPLIT + 20, BULK]) cube([40, 0.01, Z_CR1 - BULK + 20]);
    }
}

module part1() {
    difference() {
        outer_body();
        interior();
        grooves();
        cover_region();
    }
}

module part2() {
    difference() {
        intersection() { outer_body(); cover_region(); }
        interior();
        grooves();
        // hollow over the board: inside radius above the split (>= 3.8 above the PCB), its
        // front a 45 deg cone into the wire bore (no flat roof when printed upright)
        intersection() {
            hull() {
                translate([0, 0, BULK - 0.01]) cylinder(r = R_IN, h = CRADLE);
                translate([0, 0, Z_CR1 + (R_IN - BORE / 2)]) cylinder(r = BORE / 2, h = 0.01);
            }
            translate([-20, SPLIT - 0.01, 0]) cube([40, 20, 60]);
            // under the tether groove keep >= 0.8 of wall (0.9 - 0.5 would be one line)
            union() {
                translate([0, 0, TG_Z0 + TG_W + 0.4]) cylinder(r = 20, h = 60);
                cylinder(r = R - TG_D - 0.8, h = 60);
            }
        }
    }
}

// cap, in place: rim at z = SPIG_L, dome behind the rear face
module cap_world() {
    zc = SPIG_L - (CAP_H - R);                  // sphere centre
    difference() {
        union() {
            translate([0, 0, zc]) cylinder(r = R, h = SPIG_L - zc);
            intersection() {
                translate([0, 0, zc]) sphere(r = R);
                translate([-20, -20, zc - 20]) cube([40, 40, 20]);
            }
        }
        translate([0, 0, -0.01]) cylinder(r = R_SPIG + 0.15, h = SPIG_L + 0.1);          // skirt
        translate([0, 0, SPIG_L - CAP_IN_D]) cylinder(d = CAP_ID, h = CAP_IN_D);           // hollow
        // no separate switch pocket: the toggle (2.2 proud) clears the hollow's ceiling by 0.8, and
        // a 3.2 mm pocket 4.7 off-axis would break through the dome (only ~4 mm deep there)
    }
    // friction bead inside the skirt
    translate([0, 0, 0.55]) difference() { cylinder(r = R_SPIG + 0.15, h = 0.4); cylinder(r = R_SPIG + 0.15 - BEAD, h = 0.4); }
    // USB-C dust plug, from the ceiling to the rim
    translate([0, USB_Y, SPIG_L - CAP_IN_D]) linear_extrude(TONGUE[2]) offset(r = 0.3) offset(delta = -0.3) square([TONGUE[0], TONGUE[1]], center = true);
}

module ring() { difference() { cylinder(d = RING_ID + 2 * RING_T, h = RING_W); translate([0, 0, -0.1]) cylinder(d = RING_ID, h = RING_W + 0.2); } }

// cap for printing: rim on the bed, dome up; strap and ring flat on the bed beside it
module part3() {
    translate([0, 0, SPIG_L]) rotate([0, 180, 0]) cap_world();
    translate([R - 0.4, -STRAP[0] / 2, 0]) cube([STRAP[2] + 0.8, STRAP[0], STRAP[1]]);
    translate([R + STRAP[2] + RING_ID / 2 + RING_T, 0, 0]) ring();
}

module board() {   // for the drawings: PCB, USB-C shell, shield
    color("ForestGreen") translate([-PCB_W / 2, PCB_BOT, USB_OVER]) cube([PCB_W, PCB_T, PCB_L]);
    color("Silver") translate([0, USB_Y, 0]) linear_extrude(7.3) stadium(8.9, USB_SH);
    color("Silver") translate([-6.5, PCB_TOP, 9]) cube([13, 2.4, 12]);
    color("Gold") translate([-1.35, SW_Y - 3.35, BULK - 0.8]) cube([2.7, 6.7, 3.5]);   // switch body
}

if (part == "p2world") part2();
else if (part == "capworld") cap_world();
else if (part == "boardonly") board();
else if (part == "part1") part1();
else if (part == "part2") translate([0, 0, -BULK]) part2();      // printed standing on its rear edge
else if (part == "part3") part3();
else if (part == "exploded") {
    color("DimGray") part1();
    color("SlateGray") translate([0, 14, 0]) part2();
    color("SteelBlue") translate([0, 0, -14]) cap_world();
    board();
} else {
    color("DimGray") part1();
    color("SlateGray", 0.5) part2();
    color("SteelBlue") cap_world();
    color("SteelBlue") translate([0, 0, TG_Z0 + 0.1]) ring();
    board();
}
