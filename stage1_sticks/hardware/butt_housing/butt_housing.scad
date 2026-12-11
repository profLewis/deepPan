// ============================================================================
// SMART TENOR STICK: BUTT-END HOUSING v6 (owner's spec, 6 Dec 2026)
// 4 parts: 1 lower cradle + rear bulkhead + stepped wood insert (PETG / tough PLA)
//          2 top cover shell (PETG / tough PLA)
//          3 end cap with USB-C dust plug (PLA, clicks onto the spigot)
//          4 tether: housing ring + strap + cap ring (TPU 95A)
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
//  * No 3.2 mm switch pocket in the cap: the cap's 45 deg cone clears the 2.2 mm toggle by 0.9.
//  * Cap in PLA (6 Dec): hollow and tether groove are 45 deg, so it prints rim down, no support;
//    the TPU is only the tether (part 4).
// ============================================================================

part = "assembled";   // "part1", "part2", "part3", "assembled", "exploded";
                      // version B (E-flite): "part1B", "part2B", "assembledB", "cutawayB"
$fn = 96;

// --- main sizes ---
OD      = 18.6;
R       = OD / 2;
WALL    = 0.9;
R_IN    = R - WALL;              // 8.4

// --- board (sanded XIAO) ---
PCB_W   = 17.8;                  // full-width XIAO (not sanded, 6 Dec): measure and adjust
POCKET_W= PCB_W + 0.2;           // 18.0. Its edges come within 0.3 of the OD, so the walls
                                 // beside the board are cut away (board_windows): the edge
                                 // pads show flush under the grip tape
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

// --- pins: cover to part 1 (11 Dec) ---
// All point straight down (-y), the way the cover drops on. Two diamond-section pins on the
// cover's 45 deg front face go into part 1's shoulder; two small keys beside the USB-C opening
// (standing on the bed) go into slots open at part 1's rear face. They stop the cover sliding
// back or sideways and hold it by a push fit. Diamond sections and pointed roofs print with no
// supports and nothing floating. Too tight or loose: PIN_CL.
PIN_X   = 4.25;                  // slant pins at x = +-PIN_X, centred at z = PIN_Z
PIN_Z   = 26.6;
PIN_A   = 1.0;                   // half-diagonal of the diamond (2.0 mm across)
PIN_L   = 2.0;                   // below the face at the pin's centre
PIN_CH  = 0.3;                   // tip chamfer
PIN_CL  = 0.075;                 // clearance on each flat (pins and keys)
KEY_X   = 6.3;                   // rear keys at x = +-KEY_X, beside the USB-C opening
KEY_W   = 0.4;                   // half-width; straight sides KEY_H high, then a 45 deg point
KEY_H   = 0.4;
KEY_L   = 1.0;                   // depth into part 1

// --- openings in the bulkhead ---
USB_CUT = [9.2 + 0.25, 3.4 + 0.25];
SW_Y    = -4.7;
// SS-12D00G3 lying across the stick (long side along x, knob slides sideways): the owner's
// switch (photo, 6 Dec) looks ~8.5 x 3.6 mm, bigger than the brief's 6.7 x 2.7; upright it
// would hit the board and the wall. Measure it and set SW_BODY: room for up to ~10 x 4.5.
SW_BODY = [8.7, 3.7, 3.8];       // x (long), y, z (depth, pins excluded)
SW_KNOB = [1.6, 1.6, 2.2];       // knob x, y, and how far it stands off the body
SW_RECESS = [SW_BODY[0] + 0.2, SW_BODY[1] + 0.2, 0.8];   // x, y, depth (inside face)
SW_SLOT = [4.6, 2.1];            // x (knob + travel), y

// --- cap (PLA, 6 Dec) and tether (TPU) ---
// The cap is rigid PLA; only the tether (a ring in the housing's tether groove, a ring in the
// cap's groove, and the strap between) is TPU. The cap clicks over the spigot with a small 45 deg
// bead: CAP_BEAD - CAP_FIT = 0.1 mm interference stretches the 0.75 mm skirt ~1.2 %, inside
// PLA's elastic range. Too tight or too loose on a test print: change CAP_FIT.
CAP_CYL = 5.2;                   // straight band behind the rim: carries the tether groove
CAP_H   = CAP_CYL + R;           // 14.5: rim to the dome's top
CAP_ID  = OD - 3.0;
CAP_FIT = 0.1;                   // skirt over the spigot: radial clearance
CAP_BEAD= 0.2;                   // snap bead, 45 deg both sides, into the spigot's groove
CAP_GROOVE = [3.6, 2.0, 0.5];    // tether groove: centre depth from the rim, flat width, depth (45 deg sides)
PLUG    = false;                 // USB-C dust plug off (11 Dec): it hit the cover with a cable plugged in
TONGUE  = [8.1, 2.3];            // USB-C dust plug, PLA: slimmer than the socket's 8.34 x 2.56
PLUG_IN = SPIG_L;                // enters the socket 1.5 mm; must reach the rim (= the bed when printed)
STRAP   = [2.5, 0.8, 28.0];      // width, thickness, length (between the rings)
RING_W  = 3.0;                   // housing ring, in the 3.2 mm tether groove
RING_T  = 0.8;
RING_ID = 2 * (R - TG_D) + 0.1;
RING2_W = CAP_GROOVE[1] - 0.2;   // cap ring, in the cap's groove
RING2_ID= 2 * (R - CAP_GROOVE[2]) + 0.1;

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
    usb_switch_cuts();
    board_windows();
}

module board_windows() {
    // the walls beside the board's edges would be ~0.3 mm: cut them away along the board
    for (sx = [-1, 1]) translate([sx > 0 ? POCKET_W / 2 - 0.05 : -R - 1, PCB_BOT, USB_OVER - 0.05])
        cube([R + 1 - POCKET_W / 2 + 0.05, SPLIT - PCB_BOT + 0.01, PCB_L + 0.35]);
}

module usb_switch_cuts() {
    // USB-C opening
    translate([0, USB_Y, -1]) linear_extrude(BULK + 1.2) stadium(USB_CUT[0], USB_CUT[1]);
    // switch: recess in the inside face, slot through for the knob
    translate([-SW_RECESS[0] / 2, SW_Y - SW_RECESS[1] / 2, BULK - SW_RECESS[2]]) cube([SW_RECESS[0], SW_RECESS[1], SW_RECESS[2] + 0.5]);
    translate([-SW_SLOT[0] / 2, SW_Y - SW_SLOT[1] / 2, -1]) cube([SW_SLOT[0], SW_SLOT[1], BULK + 2]);
}

// the cover's space: above the split, from the rear face to a 45 deg face in the shoulder.
// The cover carries the upper half of the rear bulkhead and spigot: the board drops straight
// onto its ledges, the cover's half-wall closes over the USB-C, and the cap clips the two
// halves of the spigot together.
module cover_region() {
    hull() {
        translate([-20, SPLIT, -1]) cube([40, 0.01, Z_CR1 + 1]);
        translate([-20, SPLIT + 20, -1]) cube([40, 0.01, Z_CR1 + 21]);
    }
}

// a 2D profile drawn in (x, z), extruded along y from y0 to y1
module ybar(y0, y1) { multmatrix([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]]) translate([0, 0, -y1]) linear_extrude(y1 - y0) children(); }
module diamond(xc, zc, a) { polygon([[xc, zc - a], [xc + a, zc], [xc, zc + a], [xc - a, zc]]); }
PIN_YS = SPLIT + PIN_Z - Z_CR1;  // the face's height at a pin's centre
module pins() {                  // on part 2
    for (s = [-1, 1]) {
        x = s * PIN_X; y0 = PIN_YS - PIN_L;
        ybar(y0 + PIN_CH, PIN_YS + PIN_A + 0.9) diamond(x, PIN_Z, PIN_A);
        hull() {
            ybar(y0 + PIN_CH, y0 + PIN_CH + 0.01) diamond(x, PIN_Z, PIN_A);
            ybar(y0, y0 + 0.01) diamond(x, PIN_Z, PIN_A - PIN_CH);
        }
        ybar(SPLIT - KEY_L, SPLIT + 0.6)
            polygon([[s * KEY_X - KEY_W, 0], [s * KEY_X + KEY_W, 0], [s * KEY_X + KEY_W, KEY_H], [s * KEY_X, KEY_H + KEY_W], [s * KEY_X - KEY_W, KEY_H]]);
    }
}
module pin_holes() {             // in part 1
    c = PIN_CL; kh = KEY_H + c * (sqrt(2) - 1);
    for (s = [-1, 1]) {
        ybar(PIN_YS - PIN_L - 0.3, PIN_YS + PIN_A + 1.5) diamond(s * PIN_X, PIN_Z, PIN_A + c * sqrt(2));
        x = s * KEY_X;
        ybar(SPLIT - KEY_L - 0.2, SPLIT + 0.5)
            polygon([[x - KEY_W - c, -0.5], [x + KEY_W + c, -0.5], [x + KEY_W + c, kh], [x, kh + KEY_W + c], [x - KEY_W - c, kh]]);
    }
}

module part1() {
    difference() {
        outer_body();
        interior();
        grooves();
        cover_region();
        pin_holes();
    }
}

module part2() {
    pins();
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
        translate([0, 0, -0.01]) cylinder(r = R_SPIG + CAP_FIT, h = SPIG_L + 0.1);       // skirt
        cap_hollow();
        // tether groove, 45 deg sides (prints rim down without support)
        zg = SPIG_L - CAP_GROOVE[0]; w = CAP_GROOVE[1]; d = CAP_GROOVE[2];
        rotate_extrude() polygon([[R + 0.01, zg - w / 2 - d - 0.01], [R - d, zg - w / 2], [R - d, zg + w / 2], [R + 0.01, zg + w / 2 + d + 0.01]]);
        // no separate switch pocket: the toggle (2.2 proud) clears the cone by 0.9
    }
    // snap bead inside the skirt: a 45 deg ridge that clicks into the spigot's groove (z 0.5-1.0)
    rs = R_SPIG + CAP_FIT;
    rotate_extrude() polygon([[rs + 0.01, 0.75 - CAP_BEAD], [rs + 0.01, 0.75 + CAP_BEAD], [rs - CAP_BEAD, 0.75]]);
    // USB-C dust plug, from the cone's flat top to PLUG_IN into the socket
    if (PLUG) translate([0, USB_Y, SPIG_L - CAP_TOP_D - 0.1]) linear_extrude(PLUG_IN - (SPIG_L - CAP_TOP_D - 0.1)) offset(r = 0.3) offset(delta = -0.3) square([TONGUE[0], TONGUE[1]], center = true);
}

// The cap's inside, printed rim down with no flat roof wider than CAP_TOP_R * 2: the skirt's
// ledge is a 45 deg chamfer, the hollow is straight-sided to CAP_D0, then a 45 deg cone up to
// a small flat top. The switch knob (2.2 proud, out to r 6.2) clears the cone by 0.9.
CAP_D0    = 3.0;                 // hollow depth from the rim before the cone starts
CAP_TOP_R = 3.0;                 // flat top of the cone: a 6 mm bridge
CAP_TOP_D = CAP_D0 + CAP_ID / 2 - CAP_TOP_R;   // 7.8: depth of the flat top from the rim
module cap_hollow() {
    rs = R_SPIG + CAP_FIT;       // skirt's inside radius
    ri = CAP_ID / 2;
    rotate_extrude($fn = 96) polygon([
        [0, SPIG_L + 0.1], [rs, SPIG_L + 0.1], [rs, 0],            // skirt (depth 0 - SPIG_L)
        [ri, -(rs - ri)],                                           // 45 deg ledge
        [ri, SPIG_L - CAP_D0],                                      // straight side
        [CAP_TOP_R, SPIG_L - CAP_TOP_D],                            // 45 deg cone
        [0, SPIG_L - CAP_TOP_D]]);
}

module ring(id = RING_ID, w = RING_W) { difference() { cylinder(d = id + 2 * RING_T, h = w); translate([0, 0, -0.1]) cylinder(d = id, h = w + 0.2); } }
module ring2() { ring(RING2_ID, RING2_W); }

// part 3, PLA: the cap, rim on the bed, dome up
module part3() { translate([0, 0, SPIG_L]) rotate([0, 180, 0]) cap_world(); }

// part 4, TPU: the tether, flat on the bed: housing ring, strap, cap ring
module part4() {
    ra = RING_ID / 2 + RING_T; rb = RING2_ID / 2 + RING_T;
    ring();
    translate([ra - 0.4, -STRAP[0] / 2, 0]) cube([STRAP[2] + 0.8, STRAP[0], STRAP[1]]);
    translate([ra + STRAP[2] + rb, 0, 0]) ring2();
}
// cap ring in place (for the drawings)
module ring2_world() { translate([0, 0, SPIG_L - CAP_GROOVE[0] - RING2_W / 2]) ring2(); }

module board() {   // for the drawings: PCB, USB-C shell, shield
    color("ForestGreen") translate([-PCB_W / 2, PCB_BOT, USB_OVER]) cube([PCB_W, PCB_T, PCB_L]);
    color("Silver") translate([0, USB_Y, 0]) linear_extrude(7.3) stadium(8.9, USB_SH);
    color("Silver") translate([-6.5, PCB_TOP, 9]) cube([13, 2.4, 12]);
    color("Gold") translate([-SW_BODY[0] / 2, SW_Y - SW_BODY[1] / 2, BULK - 0.8]) cube(SW_BODY);   // switch body
    color("White") translate([-SW_KNOB[0] / 2, SW_Y - SW_KNOB[1] / 2, BULK - 0.8 - SW_KNOB[2]]) cube(SW_KNOB);
    color("Silver") for (dx = [-2.5, 0, 2.5]) translate([dx - 0.25, SW_Y - 0.25, BULK - 0.8 + SW_BODY[2]]) cube([0.5, 0.5, 3.0]);
}


// ============================================================================
// VERSION B: E-flite 150 mAh (EFLB1501S45) on a half-lap flat in the stick
// The pack (with its black plug block) lies on a flat cut in the stick's end; the white
// pigtail plug faces the board. Parts 1 and 2 run on over the battery as an 18.6 mm sleeve
// and end in a collar on the full-round stick. Both halves print split face down.
// ============================================================================
BAT_B   = [12.2, 5.5, 42.5];     // pack incl. its black plug block: measure and adjust
PLUG_L  = 5.5;                   // white pigtail plug standing out of the block
BLOCK   = [13.4, 5.9, 8.0];      // the pack's plug block, wider than the pack (photo, 6 Dec): measure
BLK_DROP= 0.6;                   // the stick's flat is cut this much deeper under the block, so the
                                 // wider block keeps >= 0.6 mm of wall at its pocket's corners
BAT_Z0  = USB_OVER + PCB_L + PLUG_L + 2.5;   // 30.5: battery's plug end (room to bend the wires)
FLAT_Y  = -0.5;                  // the half-lap flat = battery's bottom face
BAY_W   = BAT_B[0] + 0.4;        // 12.6
BAY_TOP = FLAT_Y + BAT_B[1] + 0.4;           // 5.4 (1.0 mm wall at the bay's corners)
Z_BAY1  = BAT_Z0 + BAT_B[2] + 1.0;           // 74: battery bay ends, stick full round again
COLLAR  = 8.0;
R_TIP   = 7.0;                   // collar's front radius (0.45 wall on the stick)
Z_B1    = Z_BAY1 + COLLAR;       // 82: front end of the sleeve
R_WOOD  = WOOD_OD / 2 + 0.1;
Z_W0    = BAT_Z0 - 0.5;          // the stick's end face
PIN_ZS  = [BAT_Z0 + BLOCK[2] + 4, Z_BAY1 - 5];   // 1.75 mm filament pins: line up the halves
PIN_X   = 7.6;                   // holes 1.5 deep each side: >= 1.4 mm inside the outer surface
PIN_D   = 1.95;
PIN_H   = 1.5;

module outer_B() {
    union() {
        cylinder(r = R_SPIG, h = SPIG_L);
        translate([0, 0, SPIG_L]) cylinder(r1 = R_SPIG, r2 = R, h = CHAMF);
        translate([0, 0, SPIG_L + CHAMF]) cylinder(r = R, h = Z_BAY1 - SPIG_L - CHAMF);
        translate([0, 0, Z_BAY1]) cylinder(r1 = R, r2 = R_TIP, h = COLLAR);
    }
}

module interior_B() {
    TGE = TG_Z0 + TG_W + 0.4;
    // PCB pocket (USB-C flush with the rear face)
    translate([-POCKET_W / 2, PCB_BOT, USB_OVER - 0.05]) cube([POCKET_W, SPLIT - PCB_BOT + 0.01, PCB_L + 0.6]);
    // cavity under the board (inside the rails)
    intersection() {
        translate([0, 0, BULK]) cylinder(r = R_IN, h = Z_CR1 - BULK);
        translate([-(POCKET_W / 2 - RAIL), -20, 0]) cube([POCKET_W - 2 * RAIL, 20 + PCB_BOT + 0.01, 60]);
    }
    // hollow over the board (>= 0.8 wall left under the tether groove)
    intersection() {
        union() {
            translate([0, 0, BULK - 0.01]) cylinder(r = R - TG_D - 0.8, h = Z_CR1 - BULK);
            translate([0, 0, TGE]) cylinder(r = R_IN, h = Z_CR1 - TGE);
        }
        translate([-20, SPLIT - 0.01, 0]) cube([40, 20, 60]);
    }
    // chamber in front of the board: the pigtail plug and the wires down to the switch
    translate([-BAY_W / 2, -4, Z_CR1 - 1.5]) cube([BAY_W, BAY_TOP + 4, BAT_Z0 - Z_CR1 + 1.6]);
    // the pack's wider plug block, with the flat dropped under it
    translate([-(BLOCK[0] + 0.4) / 2, FLAT_Y - BLK_DROP, BAT_Z0 - 0.01]) cube([BLOCK[0] + 0.4, BLOCK[1] + 0.4 + 0.01, BLOCK[2] + 0.5]);
    // battery bay
    translate([-BAY_W / 2, FLAT_Y, BAT_Z0]) cube([BAY_W, BAY_TOP - FLAT_Y, Z_BAY1 - BAT_Z0 + 0.01]);
    // the stick: half-lapped under the battery, full round in the collar
    intersection() {
        translate([0, 0, Z_W0]) cylinder(r = R_WOOD, h = Z_BAY1 - Z_W0 + 0.02);
        translate([-20, -20, 0]) cube([40, 20 + FLAT_Y + 0.01, 200]);
    }
    translate([0, 0, Z_BAY1]) cylinder(r = R_WOOD, h = COLLAR + 1);
    usb_switch_cuts();
    board_windows();
}

module pin_holes_B() {
    for (x = [-PIN_X, PIN_X], z = PIN_ZS) translate([x, SPLIT, z]) rotate([90, 0, 0]) cylinder(d = PIN_D, h = 2 * PIN_H, center = true);
}

module part1B_world() {
    difference() {
        outer_B();
        interior_B();
        grooves();
        translate([-20, SPLIT, -1]) cube([40, 20, 200]);
        pin_holes_B();
    }
}

module part2B_world() {
    difference() {
        intersection() { outer_B(); translate([-20, SPLIT, -1]) cube([40, 20, 200]); }   // incl. upper half of the bulkhead
        interior_B();
        grooves();
        pin_holes_B();
    }
}

module eflite() {   // for drawings: pack, black plug block, white pigtail plug
    color("RoyalBlue") translate([-BAT_B[0] / 2, FLAT_Y, BAT_Z0 + BLOCK[2]]) cube([BAT_B[0], BAT_B[1], BAT_B[2] - BLOCK[2]]);
    color("Black") translate([-BLOCK[0] / 2, FLAT_Y - BLK_DROP + 0.1, BAT_Z0 + 0.1]) cube(BLOCK);
    color("White") translate([-2.5, FLAT_Y + BAT_B[1] / 2 - 1.6, BAT_Z0 - PLUG_L]) cube([5, 3.2, PLUG_L]);
}

module stick_B(len = 140) {   // the stick, half-lapped
    color("BurlyWood") difference() {
        translate([0, 0, Z_W0]) cylinder(d = WOOD_OD, h = len - Z_W0);
        translate([-10, FLAT_Y, Z_W0 - 1]) cube([20, 10, Z_BAY1 - Z_W0 + 1]);
        translate([-10, FLAT_Y - BLK_DROP, Z_W0 - 1]) cube([20, 10, BAT_Z0 + BLOCK[2] + 0.5 - Z_W0 + 1]);
    }
}

if (part == "p1Bworld") part1B_world();
else if (part == "p2Bworld") part2B_world();
else if (part == "efliteonly") eflite();
else if (part == "stickB") stick_B();
else if (part == "part1B") rotate([-90, 0, 0]) translate([0, -SPLIT, 0]) part1B_world();   // split face down
else if (part == "part2B") rotate([90, 0, 0]) translate([0, -SPLIT, 0]) part2B_world();    // split face down
else if (part == "assembledB") {
    color("DimGray") part1B_world();
    color("SlateGray", 0.45) part2B_world();
    color("SteelBlue") cap_world();
    color("Orange") translate([0, 0, TG_Z0 + 0.1]) ring();
    color("Orange") ring2_world();
    board(); eflite(); stick_B();
} else if (part == "cutawayB") {
    difference() {
        union() { color("DimGray") part1B_world(); color("SlateGray") part2B_world(); color("SteelBlue") cap_world(); }
        translate([0, -20, -20]) cube([40, 40, 200]);
    }
    board(); eflite();
    difference() { stick_B(); translate([0, -20, -20]) cube([40, 40, 200]); }
} else if (part == "p2world") part2();
else if (part == "capworld") cap_world();
else if (part == "boardonly") board();
else if (part == "part1") part1();
else if (part == "part2") part2();      // printed standing on its rear face (half bulkhead on the bed)
else if (part == "part3") part3();
else if (part == "part4") part4();
else if (part == "exploded") {
    color("DimGray") part1();
    color("SlateGray") translate([0, 14, 0]) part2();
    color("SteelBlue") translate([0, 0, -14]) cap_world();
    board();
} else {
    color("DimGray") part1();
    color("SlateGray", 0.5) part2();
    color("SteelBlue") cap_world();
    color("Orange") translate([0, 0, TG_Z0 + 0.1]) ring();
    color("Orange") ring2_world();
    board();
}
