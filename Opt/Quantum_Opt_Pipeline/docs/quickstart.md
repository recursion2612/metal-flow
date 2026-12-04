# Quick Start Guide

This guide walks you through running the complete superconducting qubit and multi-qubit processor optimization workflow from start to finish, including **what to expect at each step**.

Execute all commands from `Opt/Quantum_Opt_Pipeline`.

---

## Step 1: Environment Setup

Choose between containerized execution (Docker) or a native virtual environment:

```bash
# Option A: Containerized Execution (Docker)
./setup_env.sh --docker
./run_container.sh pytest -q

# Option B: Native Virtual Environment (Python 3.11/3.12)
./setup_env.sh
source "${QUANTUM_DESIGN_ENV:-../../quantum_design_env}/.venv/bin/activate"
```

### What to Expect
- **Output**: Prepares a lean Python environment with `torch`, `physicsnemo`, `quantum-metal`, `SQDMetal`, and `gmsh`.
- **Verification**: Run `python -m pytest -q` to confirm **47 passing** automated tests.

---

## Step 2: Sample Generation via AWS Palace 3D FEM

Generate verified Maxwell capacitance data across Latin Hypercube sampled geometries and pinned hypercube corners:

```bash
export PALACE_BIN="/path/to/palace"

# Example: Grounded Xmon across 2 and 3 coupler claws (auto-selected for 2-3 connections)
python generate_samples.py \
    --output-root training_run_grounded \
    --transmon-type grounded \
    --connections-sweep 2,3 \
    --samples 60 \
    --include-boundary-points \
    --palace-bin "$PALACE_BIN"
```
> Pass `--transmon-type auto --num-connections N` to route automatically (`0–1` $\to$ `circular`, `2–3` $\to$ `grounded`, `4–6` $\to$ `pocket`), or `--extended-params` to sample all 10 substrate/pocket/coupler variables.

### What to Expect
- **Core Allocation**: Reserves 10% of logical CPU cores for OS stability ($\lceil 0.90 \times \text{cores} \rceil$ OpenMPI ranks).
- **Artifacts Created**: `active_learning_log.csv`, 70/10/20 `train/validation/test_samples.csv`, and `run_metadata.json`. Transient `.vtu` field dumps are auto-pruned.

---

## Step 3: Train Coupler-Conditioned PhysicsNeMo Surrogate (`v3`)

Fit the NVIDIA PhysicsNeMo `MeshGraphNet` surrogate (`--prediction-mode capacitance` by default):

```bash
python train_surrogate.py \
    --transmon-type grounded \
    --data-log training_run_grounded/training_data/train_samples.csv \
    --test-log training_run_grounded/training_data/test_samples.csv \
    --checkpoint training_run_grounded/training_data/checkpoints/nemo_surrogate.mdlus \
    --epochs 2000 \
    --early-stopping-patience 400 \
    --evaluation-output training_run_grounded/training_data/checkpoints/training_evaluation.json
```

### What to Expect
- **Analytical $E_j$ + Geometric $\ln(C_\Sigma)$**: Computes $E_j(L_j)$ analytically (`0.00 MHz` error) while training the GNN on $\ln(C_\Sigma)$ conditioned on coupler count `num_connections`.
- **Type Isolation**: Checkpoints tag `transmon_type` and `model_version` so incompatible weights are never mixed.

---

## Step 4: Optimize Single Qubits or Up to 9-Qubit Processors

### Option A: Single-Qubit Inverse cQED Design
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

### Option B: 9-Qubit Heterogeneous Chip with Non-Colliding Frequencies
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

### What to Expect
- **Automatic Topology Selection**: Assigns `circular`, `grounded`, and `pocket` per qubit connectivity.
- **Spectral Separation & Calibration**: Enforces distinct frequencies, avoids two-photon straddling & static $ZZ$ resonances, and (with `--palace-calibrate`) runs one AWS Palace FEM check per qubit to analytically recalibrate $L_j$ to true $E_{c,\text{FEM}}$.

---

## Step 5: View Metrics & Build Reports

```bash
python show_metrics.py chip_9q_run/Q0/optimization_result.json
python scripts/reports/generate_report_figures.py
python scripts/reports/build_report_pdf.py
python scripts/reports/build_presentation_pptx.py
```
