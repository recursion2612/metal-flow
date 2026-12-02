# 2 · Frequency plan

Script: [`frequency_plan.py`](../frequency_plan.py) · models: [`freq_models.py`](../freq_models.py) ·
independent length check: [`check_line_lengths.py`](../check_line_lengths.py) ·
results: [`results/frequency_plan.json`](../results/frequency_plan.json),
[`results/frequency_plan.csv`](../results/frequency_plan.csv),
[`results/line_length_check.csv`](../results/line_length_check.csv) ·
previous plan, kept: [`results/frequency_plan_baseline.json`](../results/frequency_plan_baseline.json),
[`figures/bowtie_layout_baseline.png`](../figures/bowtie_layout_baseline.png)

**Line types.** Couplers are **λ/2**: claw to claw, open at both ends. Readout resonators
**R0–R3 are λ/4**: open at the qubit claw, shorted at the CoupledLineTee. **R4 stays λ/2** (your
choice): open at the claw and open on the unbonded launchpad `r4_lp`.

## Hand-tuned layout: planned vs current frequencies

The layout now carries your hand tuning, stored as `CUSTOM_OPTIONS` in `bowtie_design.py` and listed
in [01_design_overview.md](01_design_overview.md). **Planned** is the plan of record from before
that tuning. **Current** is the layout as drawn, evaluated without re-solving any length.

| Element | Type | Planned (GHz) | Current (GHz) | Deviation (MHz) | Distance to band edge now (MHz) |
|---|---|---|---|---|---|
| Q0 | qubit | 4.601 | 4.601 | 0 | 101 |
| Q1 | qubit | 4.805 | 4.805 | 0 | 305 |
| Q4 | qubit | 4.999 | 4.999 | 0 | 499 |
| Q2 | qubit | 5.196 | 5.196 | 0 | 304 |
| Q3 | qubit | 5.402 | 5.402 | 0 | 98 |
| C04 | λ/2 | 5.750 | 5.750 | 0 | 150 |
| C41 | λ/2 | 5.900 | 5.900 | 0 | 300 |
| C02 | λ/2 | 6.050 | 6.050 | 0 | 450 |
| C24 | λ/2 | 6.200 | 6.200 | 0 | 400 |
| C13 | λ/2 | 6.350 | 6.350 | 0 | 250 |
| C43 | λ/2 | 6.500 | 6.500 | 0 | 100 |
| **R0** | λ/4 | 6.800 | **6.723** | **−77** | **23** |
| **R1** | λ/4 | 7.001 | **6.839** | **−162** | 139 |
| R4 | λ/2 | 7.200 | 7.200 | 0 | 500 |
| **R2** | λ/4 | 7.400 | **7.494** | **+94** | 206 |
| R3 | λ/4 | 7.600 | 7.600 | 0 | 100 |

**Why only three lines moved.** No route length changed. All 11 routes still draw their full
`total_length`: the new spacing, asymmetry and lead settings refold each line at the same length,
and moving the launchpads changes nothing electrically. What did change is the CoupledLineTee
secondary line, which is part of a λ/4 resonator because the line continues through it to the
short:

| Line | Route as drawn (mm) | CLT coupling + down length now (µm) | Stub, planned → now (µm) | Deviation (MHz) |
|---|---|---|---|---|
| R0 | 3.782 | 300 + 50 | 279 → **329** | −77 |
| R1 | 3.637 | 300 + 100 | 279 → **379** | −162 |
| R2 | 3.378 | 200 + 50 | 279 → **229** | +94 |
| R3 | 3.256 | 200 + 100 | 279 → 279 | 0 |

(Each stub is coupling + down length, less 21 µm for the one 49 µm fillet.) `check_line_lengths.py`
reproduces all three deviations independently with qiskit-metal's `guided_wavelength`.

**What the deviations change.**

* **R0 is close to its band edge.** At 6.723 GHz it is 23 MHz above 6.7 GHz, which is less than the
  ±75 MHz uncertainty on a λ/4 line, so the real device could land below the band.
* **Two resonator pairs are closer.** R0–R1 are 116 MHz apart and R2–R3 are 106 MHz apart (both
  200 MHz as planned). R2–R3 is now the closest pair of any two elements on the chip; it was
  150 MHz (adjacent couplers). The resonators sharing a feedline stay far apart: R0/R2 on TL_0 by
  771 MHz, R1/R3 on TL_1 by 761 MHz.
* **Readout detuning is no longer uniform.** Resonator minus qubit is now 2.12 (R0), 2.03 (R1),
  2.30 (R2), 2.20 (R3) and 2.20 GHz (R4), against 2.2 GHz planned. χ moves with it: Q0 0.56 → 0.58,
  Q1 0.74 → 0.81, Q2 1.15 → 1.09 MHz.

**Decision (2026-11-05): keep the layout as drawn.** R0, R1 and R2 stay at the current frequencies
above, so these deviations are intentional.

**Getting back on target, if that changes.** The as-rendered route each line would need is in
`route_for_target_mm`: R0 3.732 mm (−50 µm), R1 3.537 mm (−100 µm), R2 3.428 mm (+50 µm).
`python frequency_plan.py --solve` applies this, but it rewrites the lengths and may refold your
meanders, so it has not been run. A dry test, which wrote no results, confirms RouteMeander can draw
all three at those lengths with your settings, with no unfilleted corners and the other lines unchanged.

**What HFSS will and won't show.** The eigenmode designs render the route alone, without the CLT
stub, so their isolated frequencies are unchanged (table below). They check εeff and the route
length, but **they cannot see these deviations**. Confirming them needs a model that includes the
CLT stub.

![Frequency allocation](../figures/frequency_plan.png)

*Figure 2 – every element against the three bands. Filled markers are the current layout; hollow
markers show the previously planned frequency wherever it differs.*

![Bowtie graph](../figures/bowtie_frequency_graph.png)

*Figure 3 – the same frequencies on the bowtie connectivity: nodes are qubits (f01), solid edges
are couplers, dashed stubs are readout resonators. The planned value is shown where it differs.*

![Current layout](../figures/bowtie_freqplan_layout.png)

*Figure 4 – the chip with `CUSTOM_OPTIONS` applied; labels sit outside the geometry. All 11 routes
realise their requested `total_length`. No two components overlap; the tightest clearance is
110 µm, R2 to its feedline. The layout before the tuning is kept as
[`figures/bowtie_layout_baseline.png`](../figures/bowtie_layout_baseline.png).*

## Result summary

### Qubits — same junction (Lj = 11 nH, Cj = 2 fF), unique pads

| Qubit | Target (GHz) | pad_width × pad_height (µm) | Predicted f01 (GHz) | EC (MHz) | α (MHz) | EJ/EC | g to readout (MHz) | χ readout (MHz) |
|---|---|---|---|---|---|---|---|---|
| Q0 | 4.60 | 568 × 126 | 4.601 | 194 | −216 | 77 | 80 | 0.58 |
| Q1 | 4.80 | 528 × 117 | 4.805 | 213 | −238 | 70 | 87 | 0.81 |
| Q4 | 5.00 | 475 × 106 | 4.999 | 231 | −260 | 64 | 73 | 0.52 |
| Q2 | 5.20 | 459 × 102 | 5.196 | 251 | −284 | 59 | 105 | 1.09 |
| Q3 | 5.40 | 428 × 95 | 5.402 | 272 | −310 | 55 | 111 | 1.44 |

g and χ use the frequencies the resonators and couplers have in the current layout.

g and χ for Q0–Q3 come from LOM with a λ/4 readout (`res_L4_corr`). That halves the resonator's
effective capacitance, so g is about √2 larger than for λ/2. Q4 reads out through the λ/2 R4. f01
does not depend on the readout type.

Before: every qubit had 450 × 100 µm pads, giving 5.26 GHz for Q0–Q3 (four identical qubits)
and 5.15 GHz for Q4 on this model. Pad gap, pocket and claws are unchanged from the notebook's
main design. Q4 needs larger pads than its position in the frequency order suggests, because its
five claws add capacitance.

### Couplers and readout resonators — unique lengths

| Line | Type | Joins | Target (GHz) | `total_length` (mm) | as rendered (mm) | notebook (mm) | ΔL start (µm) | ΔL end (µm) | Planned in-chip (GHz) | Current in-chip (GHz) | Isolated route — HFSS design should give (GHz) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C04 | λ/2 | Q0–Q4 | 5.75 | 9.660 | 9.660 | 10 | 280 | 325 | 5.750 | 5.750 | 6.104 |
| C41 | λ/2 | Q1–Q4 | 5.90 | 9.381 | 9.381 | 10 | 299 | 325 | 5.900 | 5.900 | 6.285 |
| C02 | λ/2 | Q0–Q2 | 6.05 | 9.146 | 9.146 | 10 | 279 | 332 | 6.050 | 6.050 | 6.446 |
| C24 | λ/2 | Q2–Q4 | 6.20 | 8.862 | 8.862 | 10 | 333 | 325 | 6.200 | 6.200 | 6.653 |
| C13 | λ/2 | Q1–Q3 | 6.35 | 8.647 | 8.647 | 10 | 300 | 349 | 6.350 | 6.350 | 6.818 |
| C43 | λ/2 | Q3–Q4 | 6.50 | 8.407 | 8.407 | 10 | 349 | 325 | 6.500 | 6.500 | 7.012 |
| R0 | λ/4 | Q0 → CLT_Q0 | 6.80 | 3.782 | 3.782 | 22 | 279 | **329** | 6.800 | **6.723** | 7.793 |
| R1 | λ/4 | Q1 → CLT_Q1 | 7.00 | 3.637 | 3.637 | 22 | 300 | **379** | 7.001 | **6.839** | 8.103 |
| R4 | λ/2 | Q4 → r4_lp | 7.20 | 7.509 | 7.509 | 22 | 402 | 287 | 7.200 | 7.200 | 7.850 |
| R2 | λ/4 | Q2 → CLT_Q2 | 7.40 | 3.378 | 3.378 | 22 | 332 | **229** | 7.400 | **7.494** | 8.723 |
| R3 | λ/4 | Q3 → CLT_Q3 | 7.60 | 3.256 | 3.256 | 22 | 348 | 279 | 7.600 | 7.600 | 9.049 |

R0–R3 meander on a 220–240 µm pitch with a 45 µm fillet and hand-set leads, between the qubit and
its feedline at x = ±3.6 mm. R4 uses a 200 µm meander with a 70 µm fillet and 750 µm leads. The
step before the hand tuning, and the DRC behind the fillets, are in
[`bowtie_meander_drc.ipynb`](../bowtie_meander_drc.ipynb).

For a λ/4 resonator the end correction is a larger share of the electrical length, so its
isolated-route frequency sits 1.1–1.45 GHz above the in-chip value. For the λ/2 lines the gap is
0.35–0.65 GHz.

**`total_length` vs "as rendered".** `QRoute.length`, and therefore `total_length`, assumes every
corner is filleted. The Ansys (and GDS) renderers skip a fillet when a neighbouring segment is
shorter than the radius, and each skipped corner is (2 − π/2)·fillet longer.
`frequency_plan.py --solve` therefore solves `total_length` so the **rendered** line hits the
target. In the current layout no route has a skipped corner, so the two lengths are equal. The earlier
straight-λ/4 layout had 1–5 per resonator. The qiskit-metal DRC reports any such corner as a
`short-segment` finding. The AEDT check confirms the lengths: the trace-sheet area of every
route equals the as-rendered length × 10 µm, and its bounding box matches the planned geometry
(`verify_ansys.py`).

In `bowtie.ipynb`, all couplers were 10 mm (≈ 5.6 GHz in-chip, all identical). All
resonators were 22 mm with open CLT stubs, i.e. λ/2 at ≈ 2.6 GHz, all identical and far below the
readout band.

Breakdown of the end corrections:

* Claw end, open (couplers and every resonator start): stub 141–264 µm, which grows as the pads
  shrink. Add the claw paddle, C_end ≈ 23.4 fF, worth ≈ 138 µm.
* CLT end, shorted (R0–R3): the secondary line, which is the down-leg plus the coupled section,
  less one fillet: 329, 379, 229 and 279 µm for R0–R3 (279 µm for each as planned). The line simply
  continues to the short, so there is no capacitive term.
* R4 launchpad, open: the 30 µm lead plus ≈ 44 fF of pad, worth 257 µm.

### Independent length check — `check_line_lengths.py`

This script re-derives every length using **only** qiskit-metal's
`cpw_calculations.guided_wavelength`, not the planning model. It rebuilds the layout and checks
that RouteMeander met `total_length`, that the as-rendered length matches the plan, and that the
frequency of the drawn line agrees with the plan. It then compares each line with λg(f_target)/n
(n = 2 or 4) minus the end corrections.

Each line gets one of three results:

* **PASS:** consistent and on target.
* **OFF TARGET:** consistent, but the drawn line is not on its target; the deviation is reported.
  Hand tuning can do this on purpose, so it doesn't count as a failure unless you pass `--strict`.
* **FAIL:** a length or frequency disagrees with the plan (tolerances 2 µm and 5 MHz). Exit code 1.

Result: **no failures**. 8 lines PASS, to within ±0.5 µm and ±1 MHz of target. R0, R1 and R2 are
OFF TARGET by −77, −162 and +93 MHz, matching the table at the top to within 1 MHz. Output:
[`results/line_length_check.csv`](../results/line_length_check.csv).

### Design-rule check — `qiskit_metal.validation.validate`

[`bowtie_meander_drc.ipynb`](../bowtie_meander_drc.ipynb) runs all 12 qiskit-metal rules:
`DEFAULT_RULES` plus `SHAPE_RULES`. Those cover metal overlap and spacing, CPW gap, chip bounds,
short segments, qubit clearance, ground continuity, self-intersection, sharp turns, fillet
starvation, pin alignment and dangling ends. The notebook layout is run alongside as a baseline.

| | bowtie.ipynb layout | this layout |
|---|---|---|
| errors | 0 | 0 |
| warnings | 1 (ground plane in 7 regions) | 1 (ground plane in 3 regions) |
| short-segment (before the CLT-y / R4-fillet fix) | – | 3 → 0 |

The remaining warning is the bowtie topology itself. Each coupler triangle (Q0–Q2–Q4 via
C02/C24/C04, Q1–Q3–Q4 via C13/C43/C41) encloses a ~4.3 mm² ground island. It is **waived with
that reason**, pinned to at most 3 regions, and the strict gate passes. **For fab:** tie both
islands to the main ground with airbridges over the couplers. The same rules and waiver were re-run
on the hand-tuned layout with the same result: 0 errors, and the waived ground-island warning as
the only finding. Report: [`results/drc_report.txt`](../results/drc_report.txt).

### Separation checks

* All 16 elements are inside their bands. R0 is 23 MHz from its band edge; every other element is
  at least 98 MHz from one.
* The closest pair of any two elements is R2–R3 at 106 MHz (150 MHz as planned, adjacent couplers).
  Qubit band to coupler band: 348 MHz (Q3 5.40 → C04 5.75). Coupler band to resonator band: 223 MHz
  (C43 6.50 → R0 6.72; 300 MHz as planned).
* Every coupler is 0.75–1.1 GHz above both of the qubits it joins. Every resonator is 2.03–2.30 GHz
  above its qubit (2.2 GHz as planned).

Qubit–qubit collision margins
([`results/qubit_collision_check.csv`](../results/qubit_collision_check.csv)):

| Pair | Relation | Δ (MHz) | min \|f01 − f12(other)\| (MHz) | min \|f01 − f02/2(other)\| (MHz) |
|---|---|---|---|---|
| Q1–Q4 | coupled | 194 | 66 | 64 |
| Q2–Q4 | coupled | 197 | 87 | 55 |
| Q0–Q4 | coupled | 398 | 137 | 268 |
| Q3–Q4 | coupled | 403 | 93 | 248 |
| Q0–Q2 | coupled | 595 | 311 | 453 |
| Q1–Q3 | coupled | 597 | 286 | 442 |
| Q0–Q1, Q2–Q3, Q1–Q2, Q0–Q3 | share Q4 (spectators) | 204, 206, 391, 801 | – | – |

The tightest margins are 55–66 MHz, between the hub Q4 and its 200 MHz neighbours. That is larger
than typical design tolerances for these collision types, but comparable to the junction spread
of fixed-frequency transmons (1–2 %, or 50–100 MHz). Post-fabrication trimming or annealing
would still be needed for a tight CR-gate plan.

## Model validation and uncertainty

| Check | Result |
|---|---|
| MoM vs Q3D, Q0 geometry (raw) | Cq 81.5 vs 82.8 fF (−1.6 %), f01 5.065 vs 5.027 GHz |
| MoM vs Q3D, Q1 geometry (raw) | Cq 82.5 vs 83.8 fF (−1.5 %), f01 5.438 vs 5.398 GHz |
| Calibration scale (mean Q3D/MoM) | 1.0158 |
| Leave-one-out: Q1 predicted from Q0's calibration | 5.3975 vs Q3D 5.3979 GHz (−0.4 MHz) |
| Leave-one-out: Q0 predicted from Q1's calibration | 5.0291 vs Q3D 5.0269 GHz (+2.2 MHz) |
| MoM stability vs mesh-origin shift | ≈ 5 MHz spread in f01 |
| Offline LOM wrapper vs notebook `LOManalysis` on the saved Q3D matrix | 5.0269 vs 5.0259 GHz (Q0) |
| Line lengths vs `guided_wavelength` (`check_line_lengths.py`) | all 11 consistent with the plan; R0, R1, R2 off target as tabulated above |
| Early HFSS point: the old λ/2 R0 isolated route (8.099 mm), your aborted run, 5 of 40 passes | 7.345 GHz vs 7.278 predicted (+0.9 %, not converged, Δf still 5.4 %) — [`results/aborted_R0_lambda2_run/`](../results/aborted_R0_lambda2_run/summary.json) |

What the validation does **not** cover:

* **Qubits.** The calibration points share one pad geometry (490 × 150 µm, 30 µm gap). The
  planned qubits use the main design's 20 µm gap and pads of 428–568 µm. Expect f01 within about
  ±50 MHz (≈ ±2 % in capacitance) of the table. The Q3D designs `fp_Qn_capacitance_q3d` settle
  this.
* **Lines.** εeff comes from conformal mapping. The one early HFSS point agrees to within 1 %
  before convergence. The claw loads are estimates (±30 % ⇒ ±40 µm). On a λ/4 resonator that is
  ±1 % (≈ ±75 MHz), twice the relative effect on a λ/2 line, because the line is half as long. The
  shorted CLT end is plain line length, but where exactly the short sits in the coupled section
  is uncertain by a few tens of µm. The isolated-route HFSS designs check εeff directly against
  the `f_isolated_route` column. In-chip λ/4 values are best confirmed by a driven-modal sim of
  resonator + CLT + feedline.
* **Materials.** All numbers use εr = 11.9 (Ansys silicon, room temperature) and PEC. At
  cryogenic temperature silicon has εr ≈ 11.45, which raises every line by ≈ +1.8 %
  (≈ +120 MHz at 7 GHz). Kinetic inductance of the real film lowers them again. Both shifts move
  qubits, buses and resonators together, so the band separations hold.
* **R4.** R4 assumes the launchpad `r4_lp` is left unbonded. If it is bonded to a 50 Ω line, R4 is
  no longer a resonator.

## Design decisions to revisit

* **Layout changes for λ/4.** Each is a constant in `bowtie_design.py`, with the hand tuning on top
  in `CUSTOM_OPTIONS`; the tables are in [01_design_overview.md](01_design_overview.md):
  * CLT stubs shorted
  * feedlines moved from x = ±5 to **±3.6 mm**
  * CLT y ±2.8 mm (Q0 and Q2 hand-set to ±2.6 mm)
  * R0–R3 fillet 45 µm; pitch, asymmetry and leads hand-set per resonator
  * R4 fillet 70 µm

  With the feedlines at ±5 mm a λ/4 resonator has only 0.2–0.8 mm of spare length, so it is
  nearly straight. At ±3.6 mm there is 1.4–2.0 mm to meander.
  `build_bowtie_design(notebook_layout=True)` still gives the original;
  `use_custom_options=False` gives the layout without the hand tuning.
* **R4** is λ/2 (see the top of this doc). To make it λ/4, replace `r4_lp` with a ShortToGround
  about 3.7 mm from Q4, set `LINE_N["R4"] = 4` and run `--solve`. With `r4_lp` now at y = 3.7 mm its
  tie is only 3.25 mm from Q4, so a λ/4 R4 would now fit.
* **Base qubit geometry.** The main design's 20 µm pad gap and default claws were kept for every
  qubit. The notebook's LOM cells had tried a 30 µm gap and modified claws on Q0/Q1, but only in
  the analysis cells.
* **Junction.** Lj = 11 nH for every qubit; change `LJ_NH` and rerun. **Targets** are in `TARGETS`
  at the top of `frequency_plan.py`.

## 2.1 Goal and bands

In the original layout every coupler was 10 mm, every readout resonator 22 mm, and every qubit had
450 × 100 µm pads. So each class sat on a single frequency, a guaranteed collision. The plan puts
every element on its own frequency inside its class band:

| Class | Band | Elements | Knob |
|---|---|---|---|
| Qubit f01 | 4.5 – 5.5 GHz | Q0 … Q4 | `pad_width`, `pad_height` (same junction everywhere) |
| Coupler (λ/2 bus) | 5.6 – 6.6 GHz | C02, C13, C04, C41, C24, C43 | `total_length` |
| Readout resonator | 6.7 – 7.7 GHz | R0 … R3 (λ/4), R4 (λ/2) | `total_length` |

Every target sits at least 100 MHz inside its band edge.

## 2.2 Choosing the targets

**Qubits.** Q4 is the hub and couples to every other qubit, so it goes to band centre (5.0 GHz).
The four outer qubits go to ±200 MHz and ±400 MHz around it. The two directly coupled outer pairs
(Q0–Q2, Q1–Q3) are 600 MHz apart:

| Q0 | Q1 | Q4 | Q2 | Q3 |
|---|---|---|---|---|
| 4.60 | 4.80 | 5.00 | 5.20 | 5.40 GHz |

For fixed-frequency transmons with anharmonicity α ≈ −(215…310) MHz, the dangerous detunings
between coupled qubits are Δ ≈ 0, Δ ≈ |α|/2 (the 0→2 two-photon line) and Δ ≈ |α| (one qubit's
1→2 line on the other's 0→1). A 200 MHz step sits between |α|/2 and |α|. Larger steps sit above
|α|.

**Couplers.** Each bus should stay well above both of the qubits it joins (dispersive bus,
g/Δ ≲ 0.1). Couplers are therefore ordered by the higher of their two qubit frequencies, in
150 MHz steps from 5.75 GHz:

| C04 | C41 | C02 | C24 | C13 | C43 |
|---|---|---|---|---|---|
| 5.75 | 5.90 | 6.05 | 6.20 | 6.35 | 6.50 GHz |

**Readout.** f_r = f_q + 2.2 GHz for every qubit, so every qubit has the same qubit–resonator
detuning:

| R0 | R1 | R4 | R2 | R3 |
|---|---|---|---|---|
| 6.80 | 7.00 | 7.20 | 7.40 | 7.60 GHz |

On each feedline the two resonators are 600 MHz apart (TL_0: R0/R2, TL_1: R1/R3).

## 2.3 Couplers and resonators — CPW line model

$$
f_1 = \frac{v_\mathrm{ph}}{n\,L_\mathrm{eff}},\qquad v_\mathrm{ph}=\frac{c}{\sqrt{\varepsilon_\mathrm{eff}}},\qquad
L_\mathrm{eff} = L_\mathrm{route} + \Delta L_\mathrm{start} + \Delta L_\mathrm{end},\qquad
n=\begin{cases}2 & \text{couplers, R4 (open–open)}\\ 4 & \text{R0–R3 (open–short)}\end{cases}
$$

* $\varepsilon_\mathrm{eff}$ comes from qiskit-metal's conformal-mapping CPW calculator
  (`cpw_calculations.guided_wavelength`) for a 10/6 µm CPW on 280 µm silicon with εr = 11.9 (the
  Ansys `silicon` value), with zero metal thickness and no kinetic inductance, exactly what HFSS
  sees. This gives εeff = 6.449, v_ph = 1.181 × 10⁸ m/s, Z0 = 50.0 Ω, and λg = 16.865 mm at 7 GHz.
* **End corrections.** These are the parts of the real resonator that are not inside the route.
  * Open end at a qubit claw (both ends of a coupler, the start of every resonator): the CPW stub
    from the claw to the pin, plus the claw paddle as an open-end capacitance $C_\mathrm{end}$,
    converted to length through $\tan(\beta\,\Delta L_C)=\omega Z_0 C_\mathrm{end}$. Each claw
    term is computed from its own qubit's geometry.
  * Shorted end at a CLT (R0–R3): the secondary line length up to the grounded end.
  * Open end at the launchpad (R4): the lead plus the pad capacitance.
* The route length is then $L_\mathrm{route}=v_\mathrm{ph}/(n f_\mathrm{target})-\Delta L$, where
  $L_\mathrm{route}$ is the **as-rendered** centre line. The renderer cannot fillet some corners,
  so rendered = `total_length` + k·42.5 µm, with k the number of unfilleted corners, which depends
  on the meander RouteMeander picks. With `--solve`, the script tries
  `total_length` = needed − k·42.5 µm for k = 0, 1, … for each route and keeps the first k that the
  rebuilt meander actually reproduces. The default run keeps every `total_length` and reports the
  frequency that results (see the top of this doc).
* **Isolated-route prediction.** The HFSS designs render the route alone. λ/2 lines are open at
  both ends. λ/4 resonators have only `start` open, so the far end is shorted to ground, as in
  the chip. They should return
  $f_\mathrm{iso}=v_\mathrm{ph}/\big(n(L_\mathrm{route}+m\,\delta_\mathrm{oc})\big)$, where m is the
  number of open ends (2 or 1) and $\delta_\mathrm{oc}\approx(w+2s)/4 = 5.5$ µm.

## 2.4 Qubits — calibrated MoM capacitance + LOM

The qubit frequency comes from the same chain qiskit-metal's `LOManalysis` uses, with Q3D
replaced by a fast electrostatic solver:

1. **Geometry.** Taken straight from the qiskit-metal qgeometry tables of one qubit: the pads, the
   claw paddles, and the ground plane over the component bounding box plus 0.2 mm (the Q3D
   default), with the pocket and channels cut out and endcaps at every pin. The CPW leads from the
   claws to the pins are left out. LOM treats the claws as grounded, so the leads only add
   claw-to-ground capacitance, which does not enter f01.
2. **Method of moments.** Zero-thickness conductors sit on a 280 µm silicon slab with vacuum above
   and below. The slab enters through its exact image series,
   $$
   G(\rho)=\frac{1}{4\pi\varepsilon_0\varepsilon_\mathrm{eff}}\left[\frac1\rho+\sum_{m\ge1}\frac{K^{2m-1}(1+K)}{\sqrt{\rho^2+(2mh)^2}}\right],
   \qquad K=\frac{\varepsilon_r-1}{\varepsilon_r+1},\ \varepsilon_\mathrm{eff}=\frac{\varepsilon_r+1}2 .
   $$
   The charge is piecewise-constant on rectangular panels from a graded quadtree clipped to the
   conductor edges. Panels are 8 µm by default and 2.5 µm inside every narrow gap between two
   conductors. That gives about 8000 panels and 7 s per qubit.
3. **Calibration to Q3D.** The notebook's two Q3D runs, Q0 and Q1 in their LOM-cell geometry,
   were rebuilt and solved with the MoM. One scale factor (Q3D/MoM qubit capacitance, averaged
   over both) is applied to every matrix.
4. **LOM.** qiskit-metal's own `extract_transmon_coupled_Noscillator` runs on the scaled matrix,
   with nets in the same alphabetical order Q3D uses. The junction is Lj = 11 nH and Cj = 2 fF,
   and the planned readout and bus frequencies are used. A λ/4 readout passes
   `res_L4_corr = [1, 0, …]`. For reference:
   $$
   E_J=\frac{(\Phi_0/2\pi)^2}{L_j},\quad E_C=\frac{e^2}{2C_\Sigma},\quad
   f_{01}\approx\sqrt{8E_JE_C}-E_C,\quad \alpha\approx -E_C .
   $$
5. **Pad rule.** Every qubit uses the same junction. The two pads are scaled together from the
   original 450 × 100 µm, `pad_width, pad_height = s·(450 µm, 100 µm)`. s is solved per qubit
   from a 5 × 5 sweep, with one family for the 3-claw Q0–Q3 and one for the 5-claw Q4. Each
   qubit is then re-solved directly at its rounded pad size.

### Why the model needed the conforming mesh

The first version assigned each square panel to the conductor under its centre. That moves every
edge by up to half a panel. Across the 20 µm pad gap, this moved pad-to-pad C by ±5 % and f01 by
up to ±200 MHz, depending only on where the grid happened to fall. Clipping panels to the true
polygon edges and refining the gaps brought the grid-offset spread down to about 5 MHz.
