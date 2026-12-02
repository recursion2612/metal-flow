# 4 · Star topology and ECR frequency plan

Script: [`ecr_frequency_plan.py`](../ecr_frequency_plan.py) · layout: `build_bowtie_design(*load_ecr_plan(), topology="star")`
or `build_bowtie_design_v2(topology="star")` in [`bowtie_design.py`](../bowtie_design.py) ·
results: [`results/ecr_frequency_plan.json`](../results/ecr_frequency_plan.json),
[`results/ecr_frequency_plan.csv`](../results/ecr_frequency_plan.csv),
[`results/ecr_pairs.csv`](../results/ecr_pairs.csv),
[`results/ecr_collision_margins.csv`](../results/ecr_collision_margins.csv),
[`results/ecr_yield.csv`](../results/ecr_yield.csv),
[`results/ecr_line_length_check.csv`](../results/ecr_line_length_check.csv),
[`results/ecr_drc_report.txt`](../results/ecr_drc_report.txt)

The bowtie plan of record (`results/frequency_plan.json`, `frequency_plan_baseline.json`) is untouched.
The default layout (`topology="bowtie"`) is unchanged: its geometry hashes identically before and after
this change.

## Why the star

On the 6-bus plan the side buses C02 (Q0–Q2) and C13 (Q1–Q3) joined qubits about 600 MHz apart. A
cross-resonance (CR) ZX90 on those pairs took about 0.8–1.1 µs. Removing them leaves a star: Q4 is the
hub, and Q0–Q3 each couple to Q4 through their own λ/2 bus (C04, C41, C24, C43). Each outer qubit loses
the claw that fed its side bus. A bonus: the two ground islands that the coupler triangles enclosed are
gone, so the airbridge waiver of the bowtie DRC is no longer needed.

## Gate and rules

The gate is the **echoed cross-resonance (ECR)** gate. The qubits stay fixed-frequency (one 11 nH
junction each), so the plan is a frequency allocation under the usual fixed-frequency CR collision rules.
In every pair, the **higher-frequency qubit is the CR control**: the target sits inside the control's
straddling window (between its f12 and f01), where the ZX rate is largest.

| # | Collision (j = control, k = target, i = spectator, a neighbour of j) | Bound |
|---|---|---|
| 1 | f01,j = f01,k | ±17 MHz |
| 2 | f01 of one = f02/2 of the other | ±4 MHz |
| 3 | f01 of one = f12 of the other | ±25 MHz |
| 4 | target below the control's f12 (outside the straddling window) | — |
| 5 | f01,i = f01,k | ±17 MHz |
| 6 | f12,i = f01,k | ±25 MHz |
| 7 | f02,j = f01,k + f01,i | ±17 MHz |
| L | two outer qubits within 17 MHz (added here: they share Q4 and the feedlines) | ±17 MHz |

Types 1–7 and their bounds follow Hertzberg et al., *npj Quantum Information* (2021), IBM's collision
catalogue. Those bounds were set for IBM's devices, so treat them as placeholders until they are
re-derived for this chip's J.

## Method

1. **α(f).** All qubits share one junction (EJ fixed), so f01 and α are both set by EC, and one curve
   α(f01) serves every qubit. It is a quadratic fit to `results/qubit_sweep.csv`: α ≈ −260 MHz at 5.0 GHz.
2. **Allocation.** Q4 stays at 5.000 GHz, the band centre, which keeps R4 2.2 GHz above it. The four
   outer frequencies are chosen to maximise the share of chips with no collision when every f01 scatters
   independently by σ = 20 MHz (Monte Carlo, 20 000 chips, common random numbers, Nelder–Mead from six
   starts). Junction spread moves EJ, not EC, so α keeps its design value in the Monte Carlo.
3. **Couplings.** Each bus is set so that its pair's static ZZ is **50 kHz**. ZZ comes from a dressed
   model: two Duffing transmons plus the bus mode, with full capacitive coupling and no RWA. The knob is
   the width of the two bus claws (TransmonPocket6 `connection_pads.<bus>.pad_width`, the same width at
   both ends). The bus frequencies are 5.80 / 6.05 / 6.30 / 6.55 GHz. The pair needing the largest J
   gets the nearest bus, and every bus stays ≥ 300 MHz from the readout resonators of its two qubits.
4. **Layout.** Pad scale per qubit (pads = s × 450 × 100 µm, as in the bowtie plan) and claw width per
   bus are solved together by Newton/secant on the real star geometry. Capacitance comes from the MoM
   model calibrated to Q3D (scale 1.0158 from `frequency_plan.py`), with qiskit-metal's LOM on top.
   Bus lengths are solved with the same end corrections as `frequency_plan.py`: claw stub + claw
   capacitance, plus the renderer's unfilleted corners. **Readout resonators R0–R4 keep their drawn
   lengths and CUSTOM_OPTIONS** (your hand tuning). Their frequencies are re-evaluated with the new claw
   loading.
5. **Gate estimate.** CR rate to leading order, ZX = (JΩ/Δ)·α_c/(Δ+α_c) with Δ = f_c − f_t
   (Magesan & Gambetta, PRA 2020). The drive is Ω = 0.5 · min(|Δ|, |Δ+α_c|), capped at 60 MHz, so the
   control is never driven harder than half its distance to either transition. t_CR = 1/(4·ZX) is the
   total CR time of the two echoed halves. t_ECR adds two 40 ns echo π pulses; pulse edges are not included.

## Allocation: why Q4 sits below all four outer qubits

| Arrangement tried (start of the optimiser) | Best detunings from Q4 (MHz) | Yield at σ = 20 MHz |
|---|---|---|
| **all four above Q4 — chosen** | **+45, +100, +161, +220** | **53 %** |
| one below, three above | −50, +57, +112, +168 | 52 % |
| two below, two above | −156, −37, +52, +186 | 37 % |
| three below, one above | −115, −75, −40, +70 | 30 % |
| all four below | −208, −150, −97, −46 | 8 % |

With every outer qubit above Q4, **Q4 is the target of all four ECR gates** and each control (Q0–Q3) has
no other neighbour. Spectator collisions (types 5–7) therefore cannot occur, and Q4 never needs a strong
CR drive. Once any outer qubit sits below Q4, Q4 becomes a control with three spectators, and types 5–7
cost yield. (Without the spectator rules, a two-below/two-above split would have looked best.)

The cost is crowding: four controls share Q4's straddling window, which is only ~260 MHz wide. Each
control lives in one of two sub-windows, split by its own f02/2 line.

![Collision windows](../figures/ecr_collision_windows.png)

## Results (model)

![ECR frequency plan](../figures/ecr_frequency_plan.png)

### Qubits

| Qubit | f01 (GHz) | Bowtie plan | α (MHz) | Pads (µm) | Role | Readout: f (GHz), detuning, χ (LOM) |
|---|---|---|---|---|---|---|
| Q4 | 5.000 | 4.999 | −260 | 486.4 × 108.1 | target of all four | R4 7.203, 2.20 GHz, 0.55 MHz |
| Q0 | 5.044 | 4.601 | −265 | 494.2 × 109.8 | control on C04 (+44 MHz) | R0 6.668, 1.62 GHz, 1.62 MHz |
| Q1 | 5.100 | 4.805 | −272 | 483.6 × 107.5 | control on C41 (+100 MHz) | R1 6.805, 1.71 GHz, 1.64 MHz |
| Q2 | 5.161 | 5.196 | −280 | 475.0 × 105.6 | control on C24 (+160 MHz) | R2 7.504, 2.34 GHz, 1.16 MHz |
| Q3 | 5.220 | 5.402 | −287 | 466.2 × 103.6 | control on C43 (+220 MHz) | R3 7.635, 2.42 GHz, 1.19 MHz |

EJ/EC is 59–64 for every qubit. All five f01 are within 1.3 MHz of their allocation targets.

### Buses

| Bus | Pair | f (GHz) | Bowtie plan | total_length (mm) | Claw width, both ends (µm) | g leaf / g Q4 (MHz) |
|---|---|---|---|---|---|---|
| C04 | Q0–Q4 | 5.800 | 5.750 | 9.617 | 82.2 | 43.2 / 36.2 |
| C41 | Q1–Q4 | 6.050 | 5.900 | 9.188 | 83.9 | 46.6 / 38.5 |
| C24 | Q2–Q4 | 6.300 | 6.200 | 8.820 | 70.9 | 43.2 / 43.1 |
| C43 | Q3–Q4 | 6.550 | 6.500 | 8.472 | 62.9 | 41.5 / 40.6 |

The claws were 125 µm wide (the TransmonPocket6 default). The solver's first step, at 90 µm, already gave
75–185 kHz of ZZ on these pairs, and 125 µm would give more. The narrower claws are what bring each pair
to 50 kHz.

### ECR pairs

| Bus | Control → target | Δ (MHz) | J (MHz) | Static ZZ (kHz) | Ω (MHz) | ZX (MHz) | t_CR (ns) | t_ECR (ns) | Other direction slower by |
|---|---|---|---|---|---|---|---|---|---|
| C04 | Q0 → Q4 | +44 | 2.16 | 49.7 | 21.8 | 1.29 | 194 | 274 | 1.4× |
| C41 | Q1 → Q4 | +100 | 1.96 | 49.8 | 49.9 | 1.55 | 162 | 242 | 2.2× |
| C24 | Q2 → Q4 | +160 | 1.70 | 49.6 | 59.7 | 1.48 | 169 | 249 | 3.8× |
| C43 | Q3 → Q4 | +220 | 1.32 | 49.6 | 33.4 | 0.86 | 290 | 370 | 4.4× |

C04 is limited by its small detuning (Ω ≤ Δ/2), and C43 by the control's nearby f12 (Ω ≤ (|α|−Δ)/2).
Calibrate each ECR in the direction shown: the reverse direction is 1.4–4.4× slower.

### Collision margins and yield

The closest calls at the design point, from [`results/ecr_collision_margins.csv`](../results/ecr_collision_margins.csv):

| Rule | Where | Distance (MHz) | Bound (MHz) | Margin (MHz) |
|---|---|---|---|---|
| 2  f01 = f02/2 | C24: Q2's f02/2 = 5.021 GHz vs Q4 | 20.5 | 4 | 16.5 |
| 1  f01 = f01 | C04: Q0–Q4 | 43.5 | 17 | 26.5 |
| 2  f01 = f02/2 | C41 | 36.4 | 4 | 32.4 |
| L  outer qubits | Q0–Q1 | 56.2 | 17 | 39.2 |
| 3  f01 = f12 | C43: Q3's f12 vs Q4 | 66.9 | 25 | 41.9 |

![Yield](../figures/ecr_yield.png)

| σ (MHz) | 5 | 10 | 15 | 20 | 30 | 40 | 50 |
|---|---|---|---|---|---|---|---|
| chips with no collision | 99 % | 88 % | 71 % | 53 % | 33 % | 25 % | 21 % |

At σ = 20 MHz, the failing chips break down as follows (a chip can fail more than one rule): outer
qubits within 17 MHz 19 %, type 1 16 %, type 2 14 %, type 3 7 %, type 4 1 %. The outer-qubit rule is this
plan's own assumption and it is conservative. Q0–Q3 interact only through Q4 (J²/Δ ≈ 0.1 MHz), so 17 MHz
mainly guards against drive crosstalk. With a 10 MHz bound the yield is 59 %, and with 5 MHz it is 63 %.
**For a useful yield, this plan needs f01 control of about 10 MHz**: from junction-resistance targeting
plus post-fab trimming (e.g. laser annealing), or by accepting re-spins. Because every qubit has the same
junction, a global shift (wafer-to-wafer Lj) moves all qubits together and keeps the detunings. Only the
qubit-to-qubit part of the scatter counts.

### Compared with keeping the bowtie plan's qubit frequencies

The bowtie plan's qubit frequencies on the star, with each coupling set for the same 50 kHz ZZ
(perturbative model, faster direction), from [`results/ecr_vs_bowtie_frequencies.csv`](../results/ecr_vs_bowtie_frequencies.csv):

| Pair | Bowtie-plan Δ (MHz) | t_CR (ns) | ECR-plan Δ (MHz) | t_CR (ns) |
|---|---|---|---|---|
| Q0–Q4 | 398 (outside straddling) | 416 | 44 | 233 |
| Q1–Q4 | 194 | 311 | 100 | 186 |
| Q2–Q4 | 197 | 257 | 160 | 188 |
| Q3–Q4 | 403 (outside straddling) | 396 | 220 | 317 |

Those frequencies fail rule 4 on Q0–Q4 and Q3–Q4, so they score 0 % under the full rule set. Without
rule 4 their hard-collision yield is about the same as the ECR plan's: 72 / 52 / 40 % against
88 / 53 / 33 % at σ = 10 / 20 / 30 MHz. **The re-plan buys gate speed (every pair in the straddling
regime, ~1.5× faster at equal ZZ) and removes Q4 as a CR control. It does not buy collision margin:** the
qubits are packed 4× tighter.

### Readout resonators (kept as drawn)

Their lengths and CUSTOM_OPTIONS are unchanged, but their claw loading changed with the new pads and the
removed side claws. R0's end correction, for example, went from 608 µm to 644 µm.

| Resonator | Bowtie layout (GHz) | Star layout (GHz) | Shift (MHz) | vs original target |
|---|---|---|---|---|
| R0 | 6.723 | **6.668** | −55 | −132 MHz; **32 MHz below the 6.7 GHz band edge** |
| R1 | 6.839 | 6.805 | −34 | −195 MHz |
| R4 | 7.200 | 7.203 | +3 | +3 MHz |
| R2 | 7.494 | 7.504 | +10 | +104 MHz |
| R3 | 7.600 | 7.635 | +35 | +35 MHz |

Every bus stays ≥ 650 MHz from the readout resonators of its two qubits. Readout detunings are now
1.6–2.4 GHz, and χ (LOM) is 1.2–1.6 MHz for Q0–Q3 and 0.55 MHz for Q4. Driving a qubit through its
readout resonator costs 25–30 dB, 20·log10(Δ/g), compared with a direct charge line. This matters more
now, because the CR drive (up to 60 MHz Rabi) goes on the outer qubits through R0–R3.

### Checks

* `check_line_lengths.py --star`: the four buses PASS (≤ 0.5 µm, ≤ 0.3 MHz). R0–R4 are consistent with
  the plan, and OFF TARGET against their original targets as listed above.
* DRC (DEFAULT_RULES + SHAPE_RULES, 12 rules): **0 errors, 0 warnings, no waiver.** The star has no
  enclosed ground islands, so the airbridge waiver of the bowtie layout is no longer needed.
* `build_bowtie_design(*load_ecr_plan(), topology="star")` and `build_bowtie_design_v2(topology="star")`
  draw identical geometry. The bowtie builds are unchanged.

## Limits of these numbers

* **Model, not EM.** f01, g and α come from MoM capacitance (calibrated to Q3D) + LOM. The HFSS
  single-qubit runs of the bowtie read 120–280 MHz above the model, partly because they used
  Lj = 10 nH. This plan lives on 44–220 MHz detunings, so check it in HFSS/Q3D with Lj = 11 nH, on the
  star geometry, before relying on it. The existing `fp_*` Ansys designs are bowtie designs.
* **Collision bounds** are IBM's published values. The outer-qubit rule is an assumption of this plan.
* **CR rate** is leading order, with a simple drive-amplitude rule. Confirm ZX, IX, ZZ during the gate,
  and leakage with a pulse-level simulation of each pair before fixing the detunings.
* **Static ZZ** comes from a Duffing three-mode model of each pair alone. Next-nearest effects through Q4
  are not included.

## Reproduce

```bash
C:/Users/DELL/chip-design/metal-flow/test-env/Scripts/python.exe ecr_frequency_plan.py --targets
C:/Users/DELL/chip-design/metal-flow/test-env/Scripts/python.exe ecr_frequency_plan.py
C:/Users/DELL/chip-design/metal-flow/test-env/Scripts/python.exe check_line_lengths.py --star
```

The full run takes about 4 minutes. Design choices (Q4 frequency, σ, bounds, ZZ target, bus
frequencies, CR drive rule) are constants at the top of `ecr_frequency_plan.py`.
