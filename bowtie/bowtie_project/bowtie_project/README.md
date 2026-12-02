# Bowtie 5-qubit chip — frequency plan & Ansys verification set

Working folder for re-planning the frequencies of the bowtie chip in
[`bowtie.ipynb`](bowtie.ipynb) and setting up its HFSS / Q3D verification designs.
`bowtie.ipynb` itself was **not modified**. Everything new lives next to it.

![Frequency plan](figures/frequency_plan.png)

| Class (band) | Element: current frequency (GHz) — knob |
|---|---|
| Qubits (4.5–5.5) | Q0 4.60 (568×126 µm) · Q1 4.80 (528×117) · **Q4 5.00** (475×106) · Q2 5.20 (459×102) · Q3 5.40 (428×95) |
| Couplers, λ/2 (5.6–6.6) | C04 5.75 (9.660 mm) · C41 5.90 (9.381) · C02 6.05 (9.146) · C24 6.20 (8.862) · C13 6.35 (8.647) · C43 6.50 (8.407) |
| Resonators (6.7–7.7) | **R0 6.72** (3.782 mm, λ/4; planned 6.80, −77 MHz) · **R1 6.84** (3.637, λ/4; planned 7.00, −162 MHz) · R4 7.20 (7.509, **λ/2**) · **R2 7.49** (3.378, λ/4; planned 7.40, +94 MHz) · R3 7.60 (3.256, λ/4) |

Pads are `pad_width × pad_height`. Lengths are `total_length`. The same junction is used on every
qubit (Lj = 11 nH).

**Hand-tuned layout.** The layout carries your hand tuning (`CUSTOM_OPTIONS` in `bowtie_design.py`).
It moved R0, R1 and R2 away from the plan by changing their CoupledLineTee stubs; everything else is
unchanged. R0 is now only 23 MHz above the band edge. The previously planned frequencies are kept
next to the current ones, in [docs/02_frequency_plan.md](docs/02_frequency_plan.md) and in
`results/frequency_plan_baseline.json`.

**Line types:**
* Couplers are λ/2.
* Readout R0–R3 are **λ/4**: open at the qubit claw, shorted at the CoupledLineTee. A λ/4 line
  is only 3.3–3.8 mm long, so to let it meander the feedlines moved in from x = ±5 to ±3.6 mm.
  The CLTs have shorted stubs. See doc 1 and `bowtie_meander_drc.ipynb`.
* R4 stays **λ/2**, ending on the unbonded launchpad.

Before the plan, all couplers were 10 mm (≈ 5.6 GHz), all resonators 22 mm λ/2 (≈ 2.6 GHz) and
all qubit pads 450 × 100 µm (≈ 5.26 GHz). These are model estimates; the Ansys designs listed
below are the check. `check_line_lengths.py` independently re-derives every line length from
qiskit-metal's `guided_wavelength`: all 11 are consistent with the plan, and it reports R0, R1 and
R2 as off target by the amounts above.

**Ansys project "Bowtie":** 21 new designs, `fp_*`. That is HFSS eigenmode + Q3D per qubit, and
HFSS eigenmode per coupler/resonator, each rendering only that element. The λ/4 resonators are
rendered with their far end shorted. R1–R4 are named `fp_Rn_eigenmode_v2_hfss` (see doc 3). Nothing
has been solved and **the project is not saved**. These designs render the route alone, so they
cannot show the CLT-stub deviations.

**Worth knowing for other work:** with AEDT 2025 R2, pyEPR places route fillets on mirrored
corners (vertex IDs come back reversed). Also, `QRoute.length` under-counts the drawn length
whenever a fillet is skipped. Both are handled here and explained in
[docs/03_ansys_designs.md](docs/03_ansys_designs.md).

## Star topology for ECR gates (2026-11-23)

The side buses **C02 and C13 are removed** in an opt-in `topology="star"` layout: CR on their ~600 MHz
detuning took ~1 µs. Q4 is now the hub, and `ecr_frequency_plan.py` re-plans the qubits and the four
buses for **echoed cross-resonance (ECR)** gates. The bowtie layout and its plan files above are
unchanged. → [docs/04_ecr_frequency_plan.md](docs/04_ecr_frequency_plan.md)

| | Q4 | Q0 | Q1 | Q2 | Q3 | C04 | C41 | C24 | C43 |
|---|---|---|---|---|---|---|---|---|---|
| f (GHz) | 5.000 | 5.044 | 5.100 | 5.161 | 5.220 | 5.800 | 6.050 | 6.300 | 6.550 |

* Q4 is the **target of all four ECR gates**: every outer qubit is the control, above Q4 inside its
  straddling window, so no control has a spectator.
* Bus claws are narrowed to 63–84 µm so every pair has **static ZZ = 50 kHz** (J = 1.3–2.2 MHz).
* Estimated CR time is 162–290 ns (ECR 242–370 ns with the echo pulses), about 1.5× faster than the
  bowtie qubit frequencies at the same ZZ.
* Collision-free yield is 88 % at 10 MHz f01 scatter and 53 % at 20 MHz, so the plan needs tight
  junction control or trimming.
* Readout resonators keep their drawn lengths, but the new claw loading moves them: **R0 is now 6.668 GHz,
  32 MHz below the resonator band.**
* DRC is clean with no waiver: the star has no enclosed ground islands. Bus lengths PASS
  `check_line_lengths.py --star`. These are model numbers, not yet checked in Ansys.

## What was done

1. **Read the design.** The notebook's main-design cells were reproduced exactly in a module,
   and a labelled reference picture was saved. → [docs/01_design_overview.md](docs/01_design_overview.md)
2. **Frequency plan.** Every coupler and readout resonator got its own length, and every qubit
   its own `pad_width` × `pad_height` (same junction everywhere). Each element now sits at a
   unique frequency inside its band: qubits 4.5–5.5 GHz, couplers 5.6–6.6 GHz, resonators
   6.7–7.7 GHz. Frequencies are estimated without Ansys. Lines use a CPW model: λ/2 couplers,
   λ/4 R0–R3, λ/2 R4. Qubits use a Q3D-calibrated method-of-moments capacitance solver plus
   qiskit-metal's LOM. → [docs/02_frequency_plan.md](docs/02_frequency_plan.md)
4. **Length check.** `check_line_lengths.py` recomputes every coupler and resonator length from
   qiskit-metal's `guided_wavelength` (λg/2 or λg/4 minus end corrections). It confirms that the
   rebuilt layout draws exactly that length. All 11 lines pass to ±0.5 µm.
5. **Meanders + DRC.** `bowtie_meander_drc.ipynb` moves the feedlines in so the λ/4 resonators
   can meander, re-solves the lengths, and runs qiskit-metal's design-rule check
   (`qiskit_metal.validation.validate`, all 12 rules). Result: 0 errors. One warning remains: the
   bowtie's two enclosed ground islands, which need airbridges in fab. It is waived with that
   reason.
3. **Ansys designs.** The open project **Bowtie** was populated with 21 designs: HFSS eigenmode
   and Q3D capacitance for each qubit, HFSS eigenmode for each coupler and resonator. Each
   design renders only its own element. Setups are created but **not run**. The qiskit-metal
   renderer was closed after each design. The project was **not saved**.
   → [docs/03_ansys_designs.md](docs/03_ansys_designs.md)

## Files

| File | Purpose |
|---|---|
| `bowtie_design.py` | Layout builder and `LINE_N` (line type per route). `build_bowtie_design_v2()` = final layout with no arguments, per-qubit junction values. `build_bowtie_design(*load_freq_plan())` = the same layout, used by the scripts for now; `build_bowtie_design(notebook_layout=True)` = original notebook design. `topology="star"` (both builders) drops C02/C13 and their claws: `build_bowtie_design(*load_ecr_plan(), topology="star")` or `build_bowtie_design_v2(topology="star")` = ECR layout |
| `freq_models.py` | CPW λ/2 and λ/4 line model, MoM capacitance solver (slab Green's function, conforming quadtree), LOM wrapper |
| `check_line_lengths.py` | Independent check of every coupler/resonator length with qiskit-metal's `guided_wavelength`; reports PASS, OFF TARGET or FAIL per line (exit code 1 on any FAIL; `--strict` also on OFF TARGET; `--star` checks the ECR star layout) |
| `ecr_frequency_plan.py` | Star topology ECR plan: collision-rule allocation (Monte Carlo yield), bus claws for ZZ = 50 kHz, pads + bus lengths on the real geometry, CR/ECR estimates, DRC (`--targets` = allocation only) |
| `results/ecr_frequency_plan.json` / `.csv`, `results/ecr_pairs.csv`, `results/ecr_collision_margins.csv`, `results/ecr_yield.csv`, `results/ecr_vs_bowtie_frequencies.csv`, `results/ecr_line_length_check.csv`, `results/ecr_drc_report.txt`, `results/ecr_Qn_cap_matrix_model.csv` | ECR plan outputs (the bus-claw widths the star builder uses are in the JSON's `meta.bus_claw_options`) |
| `figures/ecr_frequency_plan.png`, `figures/ecr_collision_windows.png`, `figures/ecr_yield.png`, `figures/ecr_star_layout.png` | ECR plan figures |
| `frequency_plan.py` | Calibrates the qubit model to the notebook's Q3D data and evaluates the layout as drawn against the planned frequencies; `--solve` re-solves pads and lengths back onto the targets. Writes `results/` + `figures/` |
| `populate_ansys.py` | Creates the `fp_*` designs in the open Ansys project "Bowtie" (`--list` = read-only, `--redraw` = rebuild an `fp_*` design in place) |
| `verify_ansys.py` | Read-only check of every `fp_*` design: setup, variables, errors, unsolved, trace length vs plan |
| `bowtie_meander_drc.ipynb` | Why λ/4 resonators need the feedlines moved in; re-solves the lengths for the meandering layout, runs `check_line_lengths`, and runs qiskit-metal's DRC (`qiskit_metal.validation.validate`) with a documented waiver |
| `bowtie_frequency_plan.ipynb` | Companion notebook: build/view the planned chip, plan tables, figures |
| `results/frequency_plan.json` / `.csv` | Current plan: targets, planned and current frequencies, deviations, pad sizes, lengths, end corrections, calibration |
| `results/frequency_plan_baseline.json` / `.csv`, `figures/bowtie_layout_baseline.png`, `figures/frequency_plan_baseline.png` | The plan and figures from before the hand tuning; never overwritten |
| `results/qubit_sweep.csv` | MoM+LOM f01 vs. `pad_width` × `pad_height` (Q0-type and Q4-type qubits) |
| `results/qubit_collision_check.csv` | Qubit–qubit detunings vs. 0, α/2 and α |
| `results/line_length_check.csv` | Output of `check_line_lengths.py` |
| `results/drc_report.txt`, `results/drc_findings.csv` | qiskit-metal DRC report and findings for the planned layout (from `bowtie_meander_drc.ipynb`) |
| `figures/bowtie_layout_lambda4_feedline5mm.png`, `results/frequency_plan_feedline5mm.json` | The earlier λ/4 layout with feedlines at x = ±5 mm (nearly straight resonators), kept for comparison |
| `results/aborted_R0_lambda2_run/` | Convergence and eigenmodes exported from your aborted λ/2 R0 solve, before it was redrawn as λ/4 |
| `results/Qn_cap_matrix_model.csv` | Model Maxwell capacitance matrices (fF) at the chosen pads |
| `results/ansys_population_log.json` | Every Ansys design created: setup values, rendered objects, open terminations |
| `results/ansys_verification.json` | Output of `verify_ansys.py` |
| `figures/bowtie_original_layout.png` | Reference picture of the original chip |
| `figures/bowtie_freqplan_layout.png` | Current layout, labelled with frequencies (planned shown where they differ) |
| `figures/frequency_plan.png` | Frequency allocation chart: bands, current and previously planned frequencies |
| `figures/bowtie_frequency_graph.png` | Bowtie connectivity graph with current and planned frequencies |
| `do_no_edit/` | untouched reference notebooks |

## Reproduce

Use the `test-env` interpreter: `C:\Users\DELL\chip-design\metal-flow\test-env\Scripts\python.exe`.

```bash
C:/Users/DELL/chip-design/metal-flow/test-env/Scripts/python.exe frequency_plan.py
```

```bash
C:/Users/DELL/chip-design/metal-flow/test-env/Scripts/python.exe check_line_lengths.py
```

```bash
C:/Users/DELL/chip-design/metal-flow/test-env/Scripts/python.exe populate_ansys.py --list
```

```bash
C:/Users/DELL/chip-design/metal-flow/test-env/Scripts/python.exe populate_ansys.py
```

```bash
C:/Users/DELL/chip-design/metal-flow/test-env/Scripts/python.exe verify_ansys.py
```

```bash
C:/Users/DELL/chip-design/metal-flow/test-env/Scripts/python.exe ecr_frequency_plan.py
```

```bash
C:/Users/DELL/chip-design/metal-flow/test-env/Scripts/python.exe check_line_lengths.py --star
```

`frequency_plan.py` takes about 3 minutes and keeps every length. With `--solve` it re-solves pads
and lengths back onto the targets; the qubit sweep is cached in `results/qubit_sweep.csv`.
`populate_ansys.py` needs AEDT open with the project **Bowtie**. It skips designs that already exist.
