# 1 · Bowtie chip — design overview

Source: [`bowtie.ipynb`](../bowtie.ipynb), cells 3–7 ("Main design"). The layout is reproduced
parameter-for-parameter in [`bowtie_design.py`](../bowtie_design.py).
`build_bowtie_design(notebook_layout=True)` gives the notebook's main design exactly. The default
is the frequency-planned layout, which carries the λ/4-readout changes and your hand tuning, both
described under [Readout](#readout).

`build_bowtie_design_v2()` builds that same final layout with no arguments: the plan's pads and
lengths from `results/frequency_plan.json`, plus `CUSTOM_OPTIONS`. It has no notebook-layout path
and takes per-qubit junction values:

```python
design = build_bowtie_design_v2(hfss_inductance={"Q1": "11nH"}, hfss_capacitance={"Q1": "2fF"})
```

Each value also sets the matching `aedt_*` option, converted to henries or farads because the pyaedt
renderers need plain numbers. Qubits left out get `10nH` and `0`. The frequency plan assumes
Lj = 11 nH, so pass that value when you need the planned qubit frequencies.

![Original layout](../figures/bowtie_original_layout.png)

*Figure 1 – original main design as built by the notebook (all couplers 10 mm, all readout
resonators 22 mm, all qubit pads 450 µm × 100 µm).*

## Chip and stack

| Item | Value |
|---|---|
| Design class | `designs.DesignPlanar` |
| Chip size | 11 mm × 11 mm |
| Substrate | silicon, 280 µm thick (`size_z = -280um`) — rendered in Ansys as material `silicon`, εr = 11.9 |
| Metal | zero-thickness PEC sheets (qiskit-metal renderers) |
| CPW (every line) | 10 µm centre trace, 6 µm gaps (Z0 ≈ 50 Ω) |

## Topology — "bowtie"

Two triangles, (Q0, Q2, Q4) and (Q1, Q3, Q4), sharing the centre qubit Q4. Every edge is a
direct qubit–qubit λ/2 bus; every qubit has one readout line.

```
   R0 ─ Q0 ───────── C04 ─────────        ───────── C41 ───────── Q1 ─ R1
         │                        \      /                        │
        C02                        Q4 ── R4                      C13
         │                        /      \                        │
   R2 ─ Q2 ───────── C24 ─────────        ───────── C43 ───────── Q3 ─ R3
```

## Components

### Qubits — `TransmonPocket6` (floating two-pad transmon)

| Qubit | Position (mm) | Orientation | Connection pads (loc_W, loc_H) |
|---|---|---|---|
| Q0 | (−2, +2) | 90° | `bus_Q4` (−1,−1), `bus_Q2` (−1,+1), `readout` (+1,+1) |
| Q1 | (+2, +2) | −90° | `readout` (−1,+1), `bus_Q3` (+1,+1), `bus_Q4` (+1,−1) |
| Q2 | (−2, −2) | −90° | `readout` (+1,−1), `bus_Q0` (−1,−1), `bus_Q4` (−1,+1) |
| Q3 | (+2, −2) | 90° | `readout` (−1,−1), `bus_Q1` (+1,−1), `bus_Q4` (+1,+1) |
| Q4 | (0, 0) | 0° | `bus_Q0..bus_Q3` at the four corners, `readout` (0,+1) top-centre |

Common: 650 µm × 650 µm pocket, `pad_gap` = 20 µm, junction drawn across the pad gap
(`inductor_width` 20 µm). Connection pads use the TransmonPocket6 defaults: 125 µm × 30 µm claw,
15 µm from the qubit pad, 10/6 µm CPW lead extending 100 µm past the pocket.
Original pads: **450 µm × 100 µm** on every qubit, so all five qubits had the same frequency.

Q0–Q3 have three claws at three of the four pocket corners and are mirror images of each other
(identical capacitance for identical pads). Q4 has five claws, so for the same pads it carries
more capacitance than the outer qubits.

### Couplers — `RouteMeander`, qubit claw → qubit claw

| Coupler | Joins | Meander style |
|---|---|---|
| C02 | Q0.bus_Q2 → Q2.bus_Q0 | side bus: 300 µm spacing, ±100 µm asymmetry, 300 µm jogged leads, fillet 99 µm |
| C13 | Q1.bus_Q3 → Q3.bus_Q1 | as C02, mirrored |
| C04, C41, C24, C43 | outer qubit ↔ Q4 | 200 µm spacing, 600 µm start lead, fillet 69 µm |

Both ends terminate on floating claws, so every coupler is an **open–open λ/2 bus resonator**.
Original length: 10 mm each.

### Readout

* Two feedlines: `TL_0` at x = −5 mm (Q0, Q2) and `TL_1` at x = +5 mm (Q1, Q3), each
  `LaunchpadWirebond → RouteStraight → CoupledLineTee → RouteStraight → CoupledLineTee →
  RouteStraight → LaunchpadWirebond`.
* `CoupledLineTee` (CLT_Q0…CLT_Q3) at y = ±3.0 mm: 200 µm coupled section, 4 µm coupling
  gap, `open_termination=True` (default), so the coupled stub ends **open**.
* R0–R3: `RouteMeander` from the qubit `readout` claw to the CLT `second_end`. 200 µm meander
  spacing, ±700 µm asymmetry. With the open CLT stub, the notebook geometry made these λ/2 lines.
* R4: `RouteMeander` from Q4 `readout` to launchpad `r4_lp` at (0, 5) mm (1.5 mm start lead).
  The notebook calls it an "open (unconnected) resonator". It is modelled as a λ/2 line ending
  on the **unbonded** pad. If that pad is wire-bonded to 50 Ω, R4 becomes a direct drive line,
  not a resonator.
* Original length: 22 mm for every resonator, ≈ 2.6 GHz as λ/2. That is far below the
  6.7–7.7 GHz readout band and the same for all five.

**Intended line types and the layout changes they need.** Readout resonators R0–R3 are
**λ/4**: open at the qubit claw, **shorted** at the CLT, inductively coupled to the feedline.
Couplers are λ/2. R4 is kept λ/2 (see [02_frequency_plan.md](02_frequency_plan.md)). A λ/4
readout at 6.8–7.6 GHz needs only 3.3–3.8 mm of route. With the feedlines at x = ±5 mm, the
qubit-to-CLT distance is already ~3 mm, so the resonators could not meander; they came out
nearly straight. The planned layout therefore moves the feedlines toward the qubits and tightens
the meanders. [`bowtie_meander_drc.ipynb`](../bowtie_meander_drc.ipynb) works this out and checks
the result with qiskit-metal's DRC. All values are constants in `bowtie_design.py`:

| Change | Notebook | Planned layout | Why |
|---|---|---|---|
| CLT coupled stub (`open_termination`) | open (True) | **shorted (False)** | makes R0–R3 λ/4 |
| Feedline x: launchpads `TL_*`, CLTs (`FEEDLINE_X_MM`) | ±5.0 mm | **±3.6 mm** | room for a λ/4 to meander |
| CLT y (`CLT_Y_MM`) | ±3.0 mm | **±2.8 mm** | meander baseline meets the CLT pin with no short jog |
| R0–R3 meander pitch / fillet (`RES_SPACING_UM`, `RES_FILLET_UM`) | 200 µm / 99 µm | **100 µm / 45 µm** | 5–11 meander turns in a 3.2–3.8 mm line |
| R0–R3 meander asymmetry (`RES_ASYMMETRY_UM`) | ±700 µm | **0 µm** | short meanders cannot form with ±700 µm |
| R4 fillet (`R4_FILLET_UM`) | 99 µm | **70 µm** | R4's end meander segments (162 µm) are too short for 2 × 99 µm |

**Hand tuning on top (`CUSTOM_OPTIONS` in `bowtie_design.py`).** You set these in
`bowtie_frequency_plan.ipynb`, and they override the constants above. Anything not listed keeps
its constant.

| Component | Options |
|---|---|
| R0 | meander spacing 240 µm, asymmetry −100 µm; leads: start 200 µm, end 50 µm |
| CLT_Q0 | `pos_y` 2.6 mm, `coupling_length` 300 µm, `down_length` 50 µm, `mirror` True |
| R1 | meander spacing 220 µm, asymmetry 100 µm; leads: start 200 µm, end 0 µm |
| CLT_Q1 | `coupling_length` 300 µm |
| R2 | meander spacing 240 µm, asymmetry 70 µm |
| CLT_Q2 | `pos_y` −2.6 mm, `down_length` 50 µm, `mirror` False |
| R3 | meander spacing 240 µm, asymmetry −200 µm; leads: start 100 µm, end 0 µm |
| CLT_Q3 | `down_length` 100 µm |
| TL_0_IN, TL_1_IN, r4_lp | `pos_y` 3.7 mm (from 5 mm) |
| TL_0_OUT, TL_1_OUT | `pos_y` −3.7 mm (from −5 mm) |
| R4 | leads: start 750 µm, end 750 µm |

The CLT `coupling_length` and `down_length` changes are what move R0–R2 in frequency; the rest
refolds the lines without changing their length (see
[02_frequency_plan.md](02_frequency_plan.md)). The chip is still 11 mm × 11 mm, so the launchpads
now sit about 1.5 mm in from the chip edge.

![Current layout](../figures/bowtie_freqplan_layout.png)

*Figure 1b – the layout with all of the above applied.*

`bowtie.ipynb` itself still has the old values. Copy these changes into it if you build the chip
from the notebook. `build_bowtie_design(notebook_layout=True)` still gives the notebook layout.

## What the notebook's analysis cells did (for reference)

| Cells | What | Result kept in |
|---|---|---|
| 13–28 | Q0 LOM with Q3D. Q0 edited to 490×150 µm pads, 30 µm gap, 70/70/90 µm claws, `cpw_extend` 150 µm. Lj = 11 nH. | `../../Q0/` — f01 = 5.026 GHz, EC = 234 MHz, Cq = 82.8 fF |
| 31–45 | Q1 LOM, same pads, default 125 µm claws. Lj = 9.5 nH. | `../../Q1/` — f01 = 5.397 GHz |
| 49–53 | `randomize_values` on pad sizes (seed 42), per-qubit `hfss_inductance`, ad-hoc lengths | (not used here) |
| 54–88 | HFSS eigenmode of R0–R4 alone. Only R0 was run, with only `start` opened, so the `end` was shorted (λ/4). 22 mm → ≈ 1.2 GHz, not converged after 40 passes at `pct_refinement` = 2 %. | `../../hfss_eig_f_convergence.csv` |

These Q3D matrices are the calibration data for the qubit model in
[02_frequency_plan.md](02_frequency_plan.md).
