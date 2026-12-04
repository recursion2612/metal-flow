# Quick Start Guide — Quantum Optimization Pipeline

Run an end-to-end multi-type superconducting qubit or 9-qubit chip synthesis workflow in minutes. Execute commands from `Opt/Quantum_Opt_Pipeline/` unless noted otherwise.

---

## 1. Environment Setup

```bash
cd Opt/Quantum_Opt_Pipeline

# Option A: Docker (reproducible container with Palace, Gmsh, PhysicsNeMo)
./setup_env.sh --docker
./run_container.sh pytest -q

# Option B: Native Python 3.11/3.12 virtual environment
./setup_env.sh
source "${QUANTUM_DESIGN_ENV:-../../quantum_design_env}/.venv/bin/activate"
```

---

## 2. Verify Installation (Automated Test Suite)

```bash
python -m pytest -q
```
Expected: **47 passed** verifying transmon type routing, `capacitance_c_sigma_v3` analytical $E_j$ + coupler-conditioned $C_\Sigma$ surrogates, 10-node graph extensions, 9-qubit $ZZ$-aware frequency synthesis, Palace $L_j$ calibration, patch crosstalk extraction, active learning, MPI core bounds, and zero hardcoded paths.

---

## 3. Generate Training Datasets via AWS Palace 3D FEM

Choose an explicit `--transmon-type` (`pocket`, `grounded`, `circular`) or `auto` (selects by `--num-connections` / `--connections-sweep`):

```bash
export PALACE_BIN="/path/to/palace"

# Grounded Xmon across 2-3 connections (60 samples, pinned corners)
python generate_samples.py \
    --output-root training_run_grounded \
    --transmon-type grounded \
    --connections-sweep 2,3 \
    --samples 60 \
    --include-boundary-points \
    --seed 42 \
    --palace-bin "$PALACE_BIN"

# Multi-pad Floating Pocket across 4-6 connections (for central 9-qubit hubs)
python generate_samples.py \
    --output-root training_run_pocket \
    --transmon-type pocket \
    --connections-sweep 1,4,5,6 \
    --samples 48 \
    --include-boundary-points \
    --palace-bin "$PALACE_BIN"

# Circular Concentric (0-1 connections)
python generate_samples.py \
    --output-root training_run_circular \
    --transmon-type circular \
    --num-connections 1 \
    --samples 60 \
    --include-boundary-points \
    --palace-bin "$PALACE_BIN"
```

---

## 4. Train Coupler-Conditioned PhysicsNeMo Surrogates (`v3`)

The default `capacitance` mode evaluates $E_j(L_j)$ analytically (`0.00 MHz` error) and trains `MeshGraphNet` to predict geometric shunt capacitance $\ln(C_\Sigma)$ conditioned on coupler count $N_c$:

```bash
python train_surrogate.py \
    --transmon-type grounded \
    --prediction-mode capacitance \
    --data-log training_run_grounded/training_data/train_samples.csv \
    --test-log training_run_grounded/training_data/test_samples.csv \
    --checkpoint training_run_grounded/training_data/checkpoints/nemo_surrogate.mdlus \
    --epochs 2000 \
    --early-stopping-patience 400 \
    --evaluation-output training_run_grounded/training_data/checkpoints/training_evaluation.json
```

---

## 5. Run Single-Qubit or 9-Qubit Chip Optimization

### Single-Qubit Inverse cQED Design (Auto-Routed by Connection Count)
```bash
python optimize.py \
    --output-root optimization_run \
    --transmon-type auto \
    --num-connections 3 \
    --fq "5.1 GHz" \
    --alpha "185 MHz" \
    --coupling-g "15 MHz" \
    --selection-t1 ">100us" \
    --selection-ratio ">50, <100"
```
> `--num-connections 3` automatically selects `grounded` (Xmon), `0–1` selects `circular`, and `4–6` selects `pocket`.

### Up to 9-Qubit Heterogeneous Chip with Distinct $ZZ$-Safe Frequencies
```bash
python optimize.py \
    --num-qubits 9 \
    --output-root chip_9q_run \
    --population 120 \
    --generations 25 \
    --target-tolerance 0.015 \
    --min-detuning-mhz 60.0 \
    --palace-calibrate \
    --palace-bin "$PALACE_BIN"
```
Add `--no-palace` (omit `--palace-calibrate`) for sub-second surrogate-only prototyping, or `--active-learning-rounds 1` to refine high-uncertainty candidates with live Palace FEM solves.

---

## 6. Inspect Metrics & Rebuild Reports

```bash
# View formatted optimization report for any qubit
python show_metrics.py chip_9q_run/Q0/optimization_result.json

# Regenerate 300-DPI figures, 6-page PDF technical report, and 14-slide PPTX
python scripts/reports/generate_report_figures.py
python scripts/reports/build_report_pdf.py
python scripts/reports/build_presentation_pptx.py
```

---

## Further Reading
- [Pipeline Master Overview](Opt/Quantum_Opt_Pipeline/README.md)
- [Documentation Hub](Opt/Quantum_Opt_Pipeline/docs/README.md)
- [Test & Benchmark Report](Opt/Quantum_Opt_Pipeline/docs/TEST_REPORT.md)
- [Technical Report (PDF)](Opt/Quantum_Opt_Pipeline/docs/Quantum_Opt_Pipeline_Report.pdf)
- [Presentation Deck (PPTX)](Opt/Quantum_Opt_Pipeline/docs/Quantum_Opt_Pipeline_Presentation.pptx)
