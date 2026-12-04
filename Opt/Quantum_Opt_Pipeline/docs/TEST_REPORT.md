# Verification, Test & Benchmark Report

**Date:** December 3, 2026  
**Scope:** Multi-type `capacitance_c_sigma_v3` PhysicsNeMo surrogates, coupler-degree (`num_connections`) conditioning, full single-qubit live AWS Palace optimization (`optimization_run`), full 9-qubit active-learning + single-solve Palace $L_j$ calibration campaign (`chip_9q_run`), 2-qubit planar patch crosstalk verification, CLI workflows, and full `pytest` regression suite.

---

## 1. Automated Regression Suite (`pytest`)

Command:

```bash
cd Opt/Quantum_Opt_Pipeline
../../quantum_design_env/.venv/bin/python -m pytest -v
```

| Test Module | Tests Passed | Scope Covered |
| :--- | :---: | :--- |
| [`tests/test_inverse_design.py`](../tests/test_inverse_design.py) | 12 / 12 | Duffing Hamiltonian inversion, Purcell $T_1$, unit parsers, generalized $C_\Sigma$, `optimize_design` API, `show_metrics.py` |
| [`tests/test_multi_type_and_9qubit.py`](../tests/test_multi_type_and_9qubit.py) | 13 / 13 | `select_transmon_type`, all-type CAD creation, grounded/circular $C_\Sigma$, `v3` analytical $E_j$ & $N_c$ conditioning, 10-node graph bounds, $ZZ$/straddling allocator, `calibrate_lj_from_palace`, `extract_patch_crosstalk_matrix`, `active_learning_step`, 9-qubit synthesis |
| [`tests/test_pipeline_units.py`](../tests/test_pipeline_units.py) | 18 / 18 | SBX/polynomial mutation bounds, $\lceil 0.90 \times \text{CPU} \rceil$ MPI cap, LHS + corner sampling, `ln(Ej)` transform, MeshGraphNet MC-Dropout, deduplication, split CSVs, Docker/setup scripts, zero local paths check |
| [`tests/test_workflow_smoke.py`](../tests/test_workflow_smoke.py) | 4 / 4 | Surrogate-only E2E run, early stopping $\le 5\%$, mocked Palace elite verification loop, default pipeline parameters |
| **Total** | **47 / 47** | **100% passing (0 failed, 0 skipped)** |

---

## 2. PhysicsNeMo `v3` (`capacitance_c_sigma_v3`) Holdout & Generalization Audit

In `capacitance_c_sigma_v3`, Josephson energy is evaluated analytically while `MeshGraphNet` predicts logarithmic capacitance conditioned on geometry and coupler count $N_c$:

$$
E_j(L_j) = \frac{\Phi_0^2}{4\pi^2 L_j h}, \qquad \hat{y}_{\text{cap}}(\mathbf{x}, N_c) = \mathcal{F}_\theta(\mathbf{x}_{\text{geom}}, N_c) = \ln \hat{C}_\Sigma, \qquad \hat{E}_c = \frac{e^2}{2 h \exp(\hat{y}_{\text{cap}})}, \qquad \sigma_{E_c} = \sqrt{\frac{1}{T}\sum_{t=1}^{T}\!\left(\hat{E}_c^{(t)} - \bar{E}_c\right)^2}
$$

To eliminate threshold masking from a coarse $\pm 5\%$ band (where $5\%$ corresponds to $10\text{–}43\text{ MHz}$), Table II reports exact **deterministic holdout accuracy across $\le 1\%$, $\le 2\%$, $\le 3\%$, and $\le 5\%$ thresholds**, Train-vs-Test error gaps, and exact duplicate leakage checks across **1,240 AWS Palace 3D FEM runs**:

| Model (`v3`, det. eval) | $N_c$ Sweep | Train+Val / Test | Train $E_c$ Err | Test $E_c$ Err (Max) | Acc $\le 1\%$ | Acc $\le 2\%$ | Acc $\le 3\%$ | Acc $\le 5\%$ | $E_c\ R^2$ | Leak Dupes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`pocket` (1,000-bed)** | $\{1, 4, 5, 6\}$ | 800 / **200** | 0.92% (3.75 MHz) | **0.93%** (3.92 MHz; max 3.34%) | 58.0% | **94.5%** | **99.0%** | 100.0% | 0.9971 | **0** (`min d=0.0208`) |
| **`grounded` (120)** | $\{2, 3\}$ | 96 / **24** | 0.65% (1.47 MHz) | **0.68%** (1.23 MHz; max 1.93%) | **83.3%** | **100.0%** | 100.0% | 100.0% | 0.9987 | **0** (`min d=0.0370`) |
| **`circular` (120)** | $\{1\}$ | 96 / **24** | 1.14% (3.54 MHz) | **1.11%** (3.26 MHz; max 2.45%) | 50.0% | **91.7%** | 100.0% | 100.0% | 0.9965 | **0** (`min d=0.0144`) |

> Under $T=20$ MC-Dropout passes (`training_evaluation.json` / [`validation_1000_summary.json`](../training_run_pocket_1000/validation_1000_summary.json)), ensemble variance yields $E_c\ R^2 = 0.9987$ for `Pocket 1,000` (with one `1`-pad corner at $5.97\%$ error $\to 97.8\%$ within $\le 5\%$ for `1`-pad and $100.0\%$ across `4, 5, 6` pads), `2.77 MHz` MAE on `grounded`, and `2.70 MHz` MAE on `circular`. Analytical $E_j$ error is $0.00\text{ MHz}$ across all splits.

### 2.1 Fresh 1,000-Sample `pocket` Test Bed: Stratified Holdout & Live Palace Validation (`training_run_pocket_1000`)

Generated **1,000 brand-new AWS Palace FEM samples** (`--no-auto-check-old-samples --no-reuse-existing-samples --include-boundary-points --seed 20261203`), balanced identically with **250 samples per connection count** ($N_c \in \{1, 4, 5, 6\}$), trained for 2,000 epochs on `700 train + 100 val`, and evaluated on **200 unseen holdout samples**:

| Connection Count ($N_c$) | Test $N$ | MC Mean $E_c$ MAE | Mean $E_c$ Rel. Err | Max $E_c$ Rel. Err | $E_j$ Acc ($\le 5\%$) | $E_c$ Acc ($\le 5\%$) | $E_c\ R^2$ | Mean MC $\sigma_{E_c}$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1 pad** | 46 | 3.52 MHz | 0.79% | 5.97% | 100.0% | 97.8% | 0.9980 | 11.09 MHz |
| **4 pads** | 54 | 2.70 MHz | 0.73% | 2.17% | 100.0% | **100.0%** | 0.9984 | 9.38 MHz |
| **5 pads** | 55 | 2.06 MHz | **0.60%** | 1.59% | 100.0% | **100.0%** | **0.9991** | 9.44 MHz |
| **6 pads** | 45 | 2.83 MHz | 0.89% | 3.48% | 100.0% | **100.0%** | 0.9984 | 9.79 MHz |

#### Live AWS Palace 3D FEM Verification Across Unseen 1-, 4-, 5-, and 6-Pad Pocket Designs

$$
E_j^* = \frac{(f_Q^* + E_{c,\text{FEM}})^2}{8 E_{c,\text{FEM}}}, \qquad L_j^* = \frac{\Phi_0^2}{4\pi^2 h E_j^*}, \qquad \zeta_{ZZ} = 2J^2\!\left(\frac{1}{\Delta_{uv} - \alpha_v} - \frac{1}{\Delta_{uv} + \alpha_u}\right)
$$

| Design Case | Target ($f_Q$, $E_c$) | Surrogate $E_c$ | Palace FEM $E_c$ | Pre-Cal $E_c$ Err | Pre-Cal $f_Q$ Err | Post-Cal $L_j$ | Post-Cal $f_Q$ Err |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1-Pad Pocket Hub** | 5.00 GHz / 280 MHz | 277.00 MHz | 271.41 MHz | 2.06% | 0.97% | 12.77 nH | **0.000%** |
| **4-Pad Pocket Hub** | 5.80 GHz / 260 MHz | 260.78 MHz | 256.94 MHz | 1.49% | 0.71% | 9.16 nH | **0.000%** |
| **5-Pad Pocket Hub** | 5.10 GHz / 255 MHz | 253.31 MHz | 252.79 MHz | **0.21%** | **0.10%** | 11.54 nH | **0.000%** |
| **6-Pad Pocket Hub** | 4.65 GHz / 230 MHz | 229.70 MHz | 225.87 MHz | 1.70% | 0.80% | 12.42 nH | **0.000%** |

Full validation manifest: [`training_run_pocket_1000/validation_1000_summary.json`](../training_run_pocket_1000/validation_1000_summary.json).

---

## 3. Single-Qubit Live AWS Palace Inverse Design Simulation (`optimization_run`)

Command:

```bash
python optimize.py --transmon-type pocket --num-connections 1 \
    --fq "5.0 GHz" --alpha "280 MHz" --coupling-g "15 MHz" \
    --selection-t1 ">100us" --selection-ratio ">45, <100" \
    --model-checkpoint training_run_pocket/training_data/checkpoints/nemo_surrogate.mdlus \
    --model-data-log training_run_pocket/training_data/active_learning_log.csv \
    --output-root optimization_run --use-palace --palace-elites 1 \
    --generations 15 --population 100 --target-tolerance 0.02
```

- **Convergence:** Converged within `2.0%` target tolerance at **Generation 5** (`best_cost = 0.01419`, `converged_within_tolerance = True`).
- **Live AWS Palace FEM Validation:**
  - `Ej`: **`12437.4 MHz`** vs target `12445.7 MHz` (**`0.07%` error**)
  - `Ec`: **`277.9 MHz`** vs target `280.0 MHz` (**`0.76%` error**)
  - `fQ`: **`4.980 GHz`** vs target `5.000 GHz` (**`0.40%` error**)
  - `Purcell T1`: **`5963.8 us`** (`>= 100.0 us` **PASS**)
  - **Surrogate vs Palace $E_c$ Agreement:** `275.32 MHz` vs `277.87 MHz` (`0.92%` discrepancy)
- **Synthesized Geometry:** `pad_width = 444.82 um`, `pad_height = 78.96 um`, `pad_gap = 11.05 um`, `lj = 13.143 nH` ([optimization_result.json](../optimization_run/optimization_result.json), [final_design.png](../optimization_run/final_design.png)).

---

## 4. Full 9-Qubit Active-Learning + Calibrated Simulation (`chip_9q_run`)

Full heterogeneous $3 \times 3$ synthesis (`pop_size=120`, `generations=25`, `target_tolerance=0.015`, `min_detuning_mhz=60.0`, `active_learning_rounds=1`, `palace_calibrate=True`) completed end-to-end—executing **9 MC-Dropout active-learning Palace solves + 9 single-solve AWS Palace $L_j$ calibrations** (`18` single-qubit FEM solves total)—in **459.3 seconds** (`2 circular`, `4 grounded`, `3 pocket`).

### 4.1 Per-Qubit Pre-Calibration Surrogate Agreement & Post-Calibration Frequency Accuracy

| Qubit | Conns | Auto Type | Pre-Cal $E_c^{\text{surr}}$ | Live Palace $E_c^{\text{FEM}}$ | $E_c$ Surr. Err | Pre-Cal $f_Q$ Err | Calibrated $L_j$ | Target $f_Q$ | Post-Cal $f_Q$ | Post-Cal Err |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Q0** | 1 | `circular` | 248.61 MHz | 240.84 MHz | 3.23% | 1.52% | 12.64 nH | 4.750 GHz | 4.750 GHz | **0.000%** |
| **Q1** | 3 | `grounded` | 185.30 MHz | 185.69 MHz | **0.21%** | 0.10% | 10.71 nH | 4.575 GHz | 4.575 GHz | **0.000%** |
| **Q2** | 2 | `grounded` | 181.53 MHz | 184.09 MHz | 1.39% | 0.67% | 8.08 nH | 5.275 GHz | 5.275 GHz | **0.000%** |
| **Q3** | 4 | `pocket` | 266.77 MHz | 272.52 MHz | 2.11% | 1.01% | 9.66 nH | 5.800 GHz | 5.800 GHz | **0.000%** |
| **Q4** | 5 | `pocket` | 263.51 MHz | 259.42 MHz | 1.57% | 0.74% | 11.81 nH | 5.100 GHz | 5.100 GHz | **0.000%** |
| **Q5** | 4 | `pocket` | 227.76 MHz | 215.58 MHz | 5.65% | 2.65% | 13.23 nH | 4.400 GHz | 4.400 GHz | **0.000%** |
| **Q6** | 2 | `grounded` | 185.33 MHz | 187.41 MHz | 1.11% | 0.53% | 9.38 nH | 4.925 GHz | 4.925 GHz | **0.000%** |
| **Q7** | 3 | `grounded` | 186.85 MHz | 180.63 MHz | 3.44% | 1.65% | 7.01 nH | 5.625 GHz | 5.625 GHz | **0.000%** |
| **Q8** | 1 | `circular` | 273.17 MHz | 269.83 MHz | 1.24% | 0.59% | 10.79 nH | 5.450 GHz | 5.450 GHz | **0.000%** |

> Active learning queried `9` high-uncertainty geometries across the chip (`pocket: 3`, `grounded: 4`, `circular: 2`), and single-solve analytical $L_j$ calibration achieved **`0.000%` target frequency error** across all 9 qubits.

### 4.2 Spectral Separation, Straddling Margin & Static $ZZ$ Crosstalk

- `all_frequencies_distinct`: **`True`** (0 collisions across $\binom{9}{2} = 36$ qubit pairs)
- **Minimum Pairwise Detuning:** `175.0 MHz` (`Q4–Q6`)
- **Maximum Pairwise Span:** `1400.0 MHz` (`Q3–Q5`)
- **Minimum Coupled-Edge Detuning:** `525.0 MHz` (`Q1–Q4`, `Q4–Q7`)
- **Minimum Two-Photon Straddling Margin ($||f_u - f_v| - \bar{\alpha}|$):** `302.45 MHz` (`Q1–Q4`)
- **Peak Estimated Edge Static $ZZ$ (at $J = 5\text{ MHz}$):** `117.41 kHz` (`Q4–Q7`)

---

## 5. Two-Qubit Planar Patch AWS Palace FEM Crosstalk Check

Executed `verify_coupled_patch_palace` on the assembled central hub pair **`Q3` (`pocket`, 4 conns) & `Q4` (`pocket`, 5 conns)** at `2.2 mm` center-to-center pitch (`490,172` global unknowns, `57.11s` wall time):

- **Maxwell Capacitance Matrix Dimension:** `5 x 5`
- **Total Ground Capacitance:** `2917.63 fF`
- **Qubit Island Self-Capacitances:** `113.36 fF` (`Q3`), `113.34 fF` (`Q4`)
- **Max Intra-Qubit Conductor Capacitance:** `48.07 fF`
- **Primary Inter-Qubit Parasitic Capacitance:** **`0.000341 fF`** (`0.34 aF`, confirming strong inter-qubit ground-plane isolation at `2.2 mm` pitch)

---

## 6. CLI & Deliverable Verification

- **Extended 10-Parameter Grounded Optimization (`optimize.py --transmon-type grounded --extended-params --no-palace --generations 10 --population 30`):** Bound all 10 parameters cleanly; converged at Gen 5/10 (`Ej err: 1.35%`, `Ec err: 2.13%`, `fQ = 6.718 GHz`, `alpha = 313.2 MHz`, `T1 = 188.8 us`).
- **Auto-Routing CLI (`--transmon-type auto --num-connections 5` & `--num-connections 1`):** Auto-selected `pocket` (converged Gen 1/10, `Ej err: 4.77%`, `Ec err: 4.92%`) and `circular` (converged Gen 0/10, `Ej err: 1.81%`, `Ec err: 1.06%`).
- **Metrics Reporter (`show_metrics.py`):** Verified ASCII tabular output on live `optimization_run/optimization_result.json` and multi-qubit manifests.
- **Technical Report PDF ([`Quantum_Opt_Pipeline_Report.pdf`](Quantum_Opt_Pipeline_Report.pdf)):** Recompiled with all 6 refreshed 300-DPI figures (`5–8` page spec) and visually verified.
- **Presentation Deck ([`Quantum_Opt_Pipeline_Presentation.pptx`](Quantum_Opt_Pipeline_Presentation.pptx)):** Rebuilt cleanly (`14 slides`, within `12–15` target) and verified via `zipfile.testzip()` and full XML/RELS schema parsing.
