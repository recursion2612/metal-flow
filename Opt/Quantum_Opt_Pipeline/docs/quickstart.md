# Quick Start Guide

This guide walks you through running the complete transmon optimization workflow from start to finish, including **what to expect at each step**.

Execute all commands from the repository root (`Opt/Quantum_Opt_Pipeline`).

---

## Step 1: Environment Setup

Choose between containerized execution (Docker) or a local virtual environment:

```bash
# Option A: Containerized Execution (Docker)
./setup_env.sh --docker
./run_container.sh pytest -q

# Option B: Native Virtual Environment (Python 3.11/3.12)
./setup_env.sh
source "${QUANTUM_DESIGN_ENV:-../../quantum_design_env}/.venv/bin/activate" 2>/dev/null || \
    source "./quantum_design_env/.venv/bin/activate"
```

### What to Expect
- **Output**: Prepares a lean Python environment with `torch`, `physicsnemo`, `quantum-metal`, `SQDMetal`, and `gmsh`.
- **Verification**: Confirms external tools (`mpirun`, `gmsh`, `palace`) are found or warns if missing.

---

## Step 2: Sample Generation via AWS Palace

Generate training data by running electromagnetic capacitance simulations across Latin Hypercube sampled geometries:

```bash
# Set path to Palace executable (or ensure 'palace' is on PATH)
export PALACE_BIN="/path/to/palace"

python generate_samples.py \
    --output-root training_run \
    --samples 150 \
    --palace-bin "$PALACE_BIN"
```

### What to Expect
- **Core Allocation**: Automatically reserves 10% of logical CPU cores for host OS stability and runs Palace across the remaining cores via OpenMPI.
- **Artifacts Created**:
  - `training_run/training_data/active_learning_log.csv`: Full measured dataset.
  - `training_run/training_data/train_samples.csv`: 70% partition (105 samples).
  - `training_run/training_data/validation_samples.csv`: 10% partition (15 samples).
  - `training_run/training_data/test_samples.csv`: 20% holdout partition (30 samples).
  - `training_run/run_metadata.json`: Audit log containing timestamp, git commit, seed, and Python version.
- **Storage**: Transient 3D Paraview field data (`.vtu`) is automatically pruned, keeping total disk usage under ~11 GB for 150 samples.

---

## Step 3: Surrogate Model Training

Fit the NVIDIA PhysicsNeMo graph neural network surrogate on the measured training partition:

```bash
python train_surrogate.py \
    --data-log training_run/training_data/train_samples.csv \
    --test-log training_run/training_data/test_samples.csv \
    --checkpoint training_run/training_data/checkpoints/nemo_surrogate.mdlus \
    --epochs 2000 \
    --early-stopping-patience 200 \
    --evaluation-output training_run/training_data/checkpoints/training_evaluation.json
```

### What to Expect
- **Model Training**: The network trains on $\log(E_j)$ targets and $\log(L_j)$ features with Monte Carlo dropout.
- **Early Stopping**: Halts training automatically when validation loss stops improving and restores the best checkpoint.
- **Evaluation Output**: Evaluates both internal validation and the untouched 20% holdout test partition (`test_samples.csv`), reporting MAE in MHz and relative accuracy within 5%.
- **Artifacts Created**:
  - `training_data/checkpoints/nemo_surrogate.mdlus`: Model weights.
  - `training_data/checkpoints/nemo_surrogate.state.pt`: Normalization statistics.
  - `training_data/checkpoints/training_evaluation.json`: Full evaluation report.

---

<<<<<<< HEAD
## Step 4: Genetic Algorithm Optimization

Run real-valued Genetic Algorithm optimization to find the best transmon parameters matching target qubit frequencies:

```bash
=======
## Step 4: Genetic Algorithm Optimization & Inverse Design

Run real-valued Genetic Algorithm optimization to find the best transmon parameters matching target qubit frequencies or inverse cQED requirements:

```bash
# Option A: Inverse Design with Multi-Objective Selection Barriers
python optimize.py \
    --output-root optimization_run \
    --model-checkpoint training_run/training_data/checkpoints/nemo_surrogate.mdlus \
    --model-data-log training_run/training_data/train_samples.csv \
    --fq "4.5 GHz" \
    --alpha "220 MHz" \
    --coupling-g "15 MHz" \
    --selection-t1 ">100us" \
    --selection-ratio ">50, <100" \
    --include-readout-pad \
    --show-metrics

# Option B: Direct Hamiltonian Target Optimization
>>>>>>> Akhshat's_Branch
python optimize.py \
    --output-root optimization_run \
    --model-checkpoint training_run/training_data/checkpoints/nemo_surrogate.mdlus \
    --model-data-log training_run/training_data/train_samples.csv \
    --population 100 \
    --generations 20 \
    --palace-bin "$PALACE_BIN"
```

### What to Expect
- **Optimization Process**: Evaluates 100 candidate designs per generation using tournament selection, SBX crossover, and polynomial mutation. By default (`--use-palace`), in each generation the best ranking candidates are simulated with AWS Palace and carried forward as elites into the next generation. For fast surrogate-only evaluation without live FEM solves, add `--no-palace`. Stops early when the best candidate reaches within 5% of target parameters (or up to 20 max generations), simultaneously deleting old generation data to keep disk usage zero.
- **Artifacts Created**:
<<<<<<< HEAD
  - `optimization_run/optimization_result.json`: Summary containing winning parameters (`pad_width`, `pad_height`, `pad_gap`, and $L_j$), predicted frequencies, and verified Palace simulation metrics.
=======
  - `optimization_run/optimization_result.json`: Summary containing winning parameters (`pad_width`, `pad_height`, `pad_gap`, and $L_j$), predicted frequencies, achieved cQED metrics, and verified Palace simulation metrics.
<<<<<<< HEAD
>>>>>>> Akhshat's_Branch
- **Palace Simulation**: Simulated results from Palace are recorded for the best candidate in each generation and for the final winning design.
=======
- **Palace Simulation**: Simulated results from Palace are recorded for the best candidate in each generation and for the final winning design (when `--use-palace` is active).
>>>>>>> Akhshat's_Branch

---

<<<<<<< HEAD
## Step 5: Test Suite Verification
=======
## Step 5: View Performance Metrics Cleanly

Display a clean ASCII performance report summarizing Hamiltonian convergence, Purcell coherence, transmon ratio, and speedup benchmarks:

```bash
# Accepts --result, --result-json, or positional path:
python show_metrics.py --result optimization_run/optimization_result.json
```

---

## Step 6: Test Suite Verification
>>>>>>> Akhshat's_Branch

Run the automated test suite to ensure all unit tests and environment assertions pass:

```bash
python -m pytest -q
```

### What to Expect
<<<<<<< HEAD
- **Result**: All tests passing, confirming math transforms, genetic operators, Palace simulation loop, MPI rules, and script integrity.
=======
- **Result**: All 34 tests passing, confirming inverse design mathematical inversion, Purcell $T_1$ calculations, multi-terminal connection pad differential capacitance, Qiskit Metal LOM parity, genetic operators, Palace simulation loop, MPI rules, zero hardcoded local paths, and script integrity.
>>>>>>> Akhshat's_Branch

---

## Next Steps

- For in-depth configuration options: see the [Pipeline Guide Index](README.md).
- For parameter ranges and sampling controls: see [Sample Generation](sampling.md).
- For GNN architecture and loss curves: see [Surrogate Modeling](surrogate.md).
- For GA objective formulations: see [Genetic Optimization](optimization.md).
