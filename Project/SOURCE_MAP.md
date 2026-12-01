# Source map: tower geometry, shield wires, and conductor data

This file records which reference each tower, shield-wire, and conductor value in
`config.py` comes from, the design rules the default geometry was checked against,
and which values are derived rather than read from a source. The gallop physics
itself (Den Hartog model, amplitudes, orbit, wind, blowout, ice shedding) is
documented in the README's *Orange Book basis* section and is not repeated here.

Bottom line: none of the free sources gives a fully dimensioned 230 kV lattice tower
with vertically stacked phases. The default tower is therefore the ABB drawing,
checked against the RUS and USBR design rules and against real tower data from the
AESO study.

## Sources

| ID | Source | Used for |
|---|---|---|
| **ABB** | ABB Power T&D Co., *Electrical Transmission and Distribution Reference Book*, 5th ed., 1997. Ch. 17, Fig. 13e (p. 590); Ch. 3, Table 2-A (p. 50) | Tower outline: arm heights, arm lengths, shield-wire peak height, typical span. Cross-check of Drake data |
| **RUS-200** | USDA Rural Utilities Service, Bulletin 1724E-200, *Design Manual for High Voltage Transmission Lines* (RD-GD-2015-78) | Phase and shield spacing (Table 6-1), galloping ellipses (Fig. 6-3), shield sag coordination (Sec. 6.d), shielding angle (Sec. 8, Table 8-3), tension limits (Table 9-3), conductor and shield-wire data (App. B) |
| **RUS-811** | USDA RUS Bulletin 1728F-811, *Electric Transmission Specifications and Drawings, 115 kV Through 230 kV* (Apr. 1999) | Insulator string lengths (Introduction, Table 1) |
| **USBR** | H. H. Farr, *Transmission Line Design Manual*, U.S. Bureau of Reclamation, 1980 | Steel-tower shielding angle and two shield wires (Ch. III), standard 230 kV insulator string length (Table 30), Davison galloping-ellipse method as a cross-check (Ch. II, Sec. 15) |
| **AESO** | CANA High Voltage, *S1 240 kV Galloping Study Report*, for the Alberta Electric System Operator, 2014 | Real middle-arm offsets on 240 kV double-circuit lattice towers (Table 5.3), galloping air gaps used in practice |
| **OB** | EPRI, *Transmission Line Reference Book: Wind-Induced Conductor Motion*, 2nd ed., 2006 | Flashover clearances for the galloping-ellipse check (Table 4.5-5), conductor presets (App. 1) |
| — | USDA RUS Bulletin 1724E-224, *Steel Pole Construction, 34.5 to 230 kV* | **Not used.** The copy on file contains the specifications only and stops at the "PART 2 DRAWINGS" divider, so it has no structure drawings |

## Values in `config.py`

| Setting | Value | Source | Notes |
|---|---|---|---|
| Cross-arm heights (phase A / B / C) | 29.87 / 23.77 / 17.68 m | ABB Fig. 13e | 98 / 78 / 58 ft. Assumes the drawing dimensions the arms, with the insulator strings hanging below |
| Vertical phase spacing | 6.10 m | ABB Fig. 13e | 20 ft. RUS-200 Table 6-1 needs ≥ 2.93 m at the tower and ≥ 2.74 m in the span at 230 kV |
| Arm tip offsets (A / B / C) | 4.88 / 7.32 / 4.88 m | ABB Fig. 13e | 16 / 24 / 16 ft, so the middle phase sits 2.44 m outboard. AESO's real towers use 3.65–5.0 m |
| Insulator string length | 2.29 m | USBR Table 30 | Standard 230 kV string, 2,286 mm. RUS-811 Table 1 gives 1.93 m (12 units) to 2.21 m (14 units) for 230 kV tangent strings |
| Conductor hang points (`attach_z_m`) | 27.58 / 21.48 / 15.39 m | Derived | Arm height minus 2.29 m |
| Shield-wire peak height | 33.53 m | ABB Fig. 13e | 110 ft, 12 ft above the top arm |
| Number of shield wires | 2 (`shield`, `shield_2`) | USBR Ch. III; ABB Fig. 13e | Steel tower lines normally carry two. `shield_2` sits over the far circuit, which is not modelled |
| Shield-wire lateral offset | ±3.0 m | **Derived** | Not dimensioned on the drawing. Chosen so the shielding angle to the outermost phase is 19.7°: inside USBR's 20° steel-tower limit, and inside the ~23° RUS-200 Table 8-3 gives for a 110 ft structure (interpolated between 26° at 99 ft and 21° at 116 ft) |
| Shield-wire type | 3/8" EHS steel | OB Table A1-11; RUS-200 App. B | 0.360 in, 0.273 lb/ft, 15,400 lb (68.5 kN). USBR uses 1/2" high-strength steel at 230 kV; not adopted |
| Shield-wire tension | 10.9 kN (15.9 % RTS) | RUS-200 Sec. 6.d; Table 9-3 | Gives a bare shield sag of 80 % of the phase sag (2.86 m vs 3.57 m). Under the 20 % EHS limit |
| Conductor | Drake ACSR, 795 kcmil 26/7 | OB App. 1; RUS-200 App. B | 1.108 in, 1.094 lb/ft, 31,500 lb (140.1 kN). ABB Table 2-A's older printing lists 31,200 lb; the RUS/OB value is used |
| Phase tension | 35 kN (25.0 % RTS) | OB Sec. 4.3.3; RUS-200 Table 9-3 | At RUS's 25 % final-unloaded limit (33.3 % initial). RUS recommends about 20 % where aeolian vibration is a problem and no dampers are fitted |
| Span | 250 m | Unchanged | ABB's average span for this tower is 900 ft (274 m); USBR's 230 kV ruling spans are 305–427 m; AESO used 365 m |

## Checks on the default geometry

Run with the values above (scratch calculation, not part of the test suite).

| Check | Rule | Result |
|---|---|---|
| Phase spacing at the tower | ≥ 9.6 ft (2.93 m), RUS-200 Table 6-1 | 6.10 m — pass |
| Shield to top phase at the tower | ≥ 6.4 ft (1.95 m), RUS-200 Table 6-1 | 5.95 m — pass |
| Phase spacing in the span, upper phase iced | ≥ 9.0 ft (2.74 m), RUS-200 Table 6-1 and Fig. 6-2 | 4.91 m — pass |
| Shield to phase in the span, shield iced | ≥ 5.6 ft (1.71 m), RUS-200 Table 6-1 | 4.43 m — pass |
| Shielding angle | ≤ 20° steel towers (USBR); ≤ ~23° at 110 ft (RUS-200 Table 8-3) | 17.5° / 19.7° / 5.9° to phases A / B / C — pass |
| Shield sag coordination | Shield sag = 80 % of phase sag, 60°F, no load (RUS-200 Sec. 6.d) | 80.1 % — pass |
| Double-loop galloping ellipses (RUS-200 Fig. 6-3) | Gaps ≥ 0.76 m phase-to-phase, ≥ 0.61 m phase-to-ground (OB Table 4.5-5, 230 kV) | Shield–A 3.95 m, A–B 4.60 m, B–C 4.72 m — pass |
| Single-loop galloping ellipses (RUS-200 Fig. 6-3) | Same gaps | Shield–A overlap; A–B 0.76 m (at the limit); B–C 1.98 m |

Single-loop ellipses are shown for completeness. RUS-200 Sec. 6.e(1) says single-loop
galloping rarely occurs in spans over 600–700 ft (183–213 m), and USBR switches to
half-size ellipses above 600 ft. The 250 m default span is beyond both, so the
double-loop result is the applicable one. The default `MODE_AERO_WEIGHTS` also
favour two loops.

Assumptions in the ellipse check: the 1/2 in ice, 2 psf wind loading of RUS-200
Fig. 6-3; weights and wind loads from RUS-200 App. B; iced sags from an elastic
change of state starting at the configured tension, with typical axial stiffness
(not taken from these sources) and no temperature or creep effects. That gives
iced sags of 4.76 m (phases) and 5.09 m (shield).

## Not adopted, or left open

- **Larger middle-phase offset.** AESO's 240 kV towers use 3.65–5.0 m. Those are
  bundled-conductor towers built to stricter Alberta galloping rules; the ABB value
  passes the RUS double-loop check, so the dimensioned drawing was kept.
- **1/2" shield wire.** USBR practice at 230 kV. The 3/8" EHS strand matches the RUS
  tables and keeps the existing preset.
- **Span length.** Kept at 250 m; typical 230 kV spans in these sources are 274–427 m.
- **Clearance-based alerting.** OB Table 4.5-5 (230 kV: 0.76 m phase-to-phase,
  0.61 m phase-to-ground) and AESO's 1.12 m / 0.64 m air gaps are the candidate
  thresholds if alerts are later based on the gap between conductors rather than
  on amplitude.
- **Far circuit.** The tower is double-circuit, but only the +Y circuit is
  simulated; `shield_2` is the only wire on the −Y side.
