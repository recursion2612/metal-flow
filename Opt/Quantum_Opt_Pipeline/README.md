# Quantum Optimization Pipeline

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![Container](https://img.shields.io/badge/Docker-Ready-2496ED.svg?logo=docker&logoColor=white)](Dockerfile)
[![Solver](https://img.shields.io/badge/Solver-AWS%20Palace-FF9900.svg)](https://awslabs.github.io/palace/)
[![Surrogate](https://img.shields.io/badge/Surrogate-NVIDIA%20PhysicsNeMo-76B900.svg)](https://github.com/NVIDIA/physicsnemo)
[![CAD](https://img.shields.io/badge/CAD-Qiskit%20Metal-6929C4.svg)](https://qiskit-community.github.io/qiskit-metal/)
[![Tests](https://img.shields.io/badge/Tests-34%20Passing-brightgreen.svg)](tests/)

A hybrid CAD and machine learning framework for superconducting transmon qubit design optimization. The pipeline integrates **Qiskit Metal** parameterization, **SQDMetal** + **AWS Palace** finite-element capacitance simulation, an **NVIDIA PhysicsNeMo** surrogate neural network, a **real-valued Genetic Algorithm (GA)**, and an **inverse design synthesis API**.

---

## Design Space & Target Objectives

The optimizer navigates a 4-dimensional geometric and circuit parameter space (or an extended 10-dimensional spatial relationship graph) to match user-defined Hamiltonian energy levels or inverse cQED targets ($f_q \in [4, 6]\text{ GHz}$):

| Parameter Key | Component | Description | Search Range | Physical Unit |
| :--- | :--- | :--- | :---: | :---: |
| `Q1.pad_width` | Transmon | Capacitor pad width | 300.0 to 600.0 | µm |
| `Q1.pad_height` | Transmon | Capacitor pad height | 20.0 to 80.0 | µm |
| `Q1.pad_gap` | Pocket | Gap between pad and ground plane | 10.0 to 40.0 | µm |
| `lj` | Junction | Josephson junction linear inductance | 6.0 to 14.0 | nH |

**Extended 10-Parameter Electromagnetic Graph (`--extended-params`)**:
When enabled, the GNN spatial graph incorporates:
- Substrate chip thickness (`chip.size_z` $\in [300, 1000]\,\mu\text{m}$)
- Ground pocket cavity margins (`pocket_width` $\in [800, 2000]\,\mu\text{m}$, `pocket_height` $\in [500, 1200]\,\mu\text{m}$)
- Readout coupler geometry (`readout_width` $\in [50, 300]\,\mu\text{m}$, `readout_height` $\in [15, 60]\,\mu\text{m}$, `readout_gap` $\in [5, 30]\,\mu\text{m}$)

**Optimization Targets & Inversion Modes**:
- **Direct Hamiltonian Targets**: Josephson energy ($E_j$) and charging energy ($E_c$).
- **Inverse cQED Inversion**: Specify $(f_q^*, \alpha^*, g^*)$ directly; Hamiltonian inversion analytically derives $(E_j^*, E_c^*, C_\Sigma^*, L_j^*)$.
- **Multi-Objective Selection Criteria**: Purcell coherence barriers ($T_1 > 100\,\mu\text{s}$), transmon phase-regime ratio ($50 \le E_j / E_c \le 100$), dispersive shift ($\chi \in [0.5, 5.0]\text{ MHz}$), and charge dispersion suppression.
- **Connection Pads & Generalized $C_\Sigma$**: Integrates readout resonator and coupling bus pads with generalized differential capacitance $C_\Sigma = C_{12} + \frac{C_{1\Sigma} C_{2\Sigma}}{C_{1\Sigma} + C_{2\Sigma}}$, in full parity with Qiskit Metal's internal lumped oscillator model (LOM).

---

## Architecture Flow

```mermaid
flowchart TD
    A["Parameter Bounds (4D Hypercube)"] --> B["Latin Hypercube Sampling (LHS)"]
    B --> C["Qiskit Metal Layout Generation"]
    C --> D["Gmsh 3D Mesh Generation (.msh)"]
    D --> E["AWS Palace Finite-Element Solve (MPI)"]
    E --> F["Extract Maxwell Capacitance Matrix"]
    F --> G["Automated 70/10/20 Dataset Split"]
    G --> H["Train PhysicsNeMo GNN Surrogate (Log-Scale)"]
    H --> I["Real-Valued Genetic Algorithm (GA)"]
    I --> J["Optimal Transmon Geometry"]
    I -.->|"--use-palace validation"| E
```

---

## Project Structure

```text
Opt/Quantum_Opt_Pipeline/
├── generate_samples.py       # Step 2: Parametric LHS sampling & Palace FEM simulations
├── train_surrogate.py        # Step 3: PhysicsNeMo GNN training with early stopping
├── optimize.py               # Step 4: Real-valued Genetic Algorithm optimization
├── pipeline.py               # Active learning & orchestration pipeline
├── setup_environment.sh      # Core environment setup script (native venv & Docker)
├── setup_env.sh              # Portable wrapper for environment setup
├── run_container.sh          # Docker container execution wrapper
├── Dockerfile                # Debian Bookworm lean container specification
├── pyproject.toml            # Project packaging specification
├── requirements-cpu.txt      # Lean CPU dependency requirements
├── requirements.txt          # CUDA-accelerated dependency requirements
├── src/                      # Core pipeline modules
│   ├── cad.py                # Qiskit Metal transmon geometry construction
│   ├── mesh.py               # Gmsh meshing and surface identification
│   ├── palace.py             # Palace config generator and MPI core allocator
│   ├── model.py              # PhysicsNeMo MeshGraphNet GNN architecture
│   └── genetic_algorithm.py  # SBX crossover, polynomial mutation & cost function
├── tests/                    # Automated pytest unit test suite
└── docs/                     # Modular topic documentation guides
```

---

## Quick Start Guide

Navigate to the pipeline directory:

```bash
cd Opt/Quantum_Opt_Pipeline
```

### Step 1: Environment Setup

Choose between containerized execution (Docker) or a local virtual environment:

```bash
# Option A: Containerized (Docker - recommended for reproducibility)
./setup_env.sh --docker
./run_container.sh pytest -q

# Option B: Native Virtual Environment (Python 3.11/3.12)
./setup_env.sh
source "${QUANTUM_DESIGN_ENV:-../../quantum_design_env}/.venv/bin/activate" 2>/dev/null || \
    source "./quantum_design_env/.venv/bin/activate"
```
- **What to expect**: Prepares a lean environment with `torch`, `physicsnemo`, `quantum-metal`, `SQDMetal`, and `gmsh` in 1–2 minutes. Unnecessary bloatware (PySide6/Qt, Jupyter, Ansys) is excluded.

---

### Step 2: Generate Training Samples via Palace

```bash
export PALACE_BIN="/path/to/palace"

python generate_samples.py \
    --output-root training_run \
    --samples 150 \
    --palace-bin "$PALACE_BIN"
```
- **What to expect**: Explores the 4D parameter box via Latin Hypercube Sampling. Reserves 10% of CPU cores for host OS stability and runs Palace across the remaining cores via OpenMPI (~10–15s per sample).
- **Outputs**: Produces `active_learning_log.csv` and auto-splits data into 70% `train_samples.csv`, 10% `validation_samples.csv`, and 20% `test_samples.csv`. Transient 3D field files (`.vtu`) are deleted automatically to save disk space.

---

### Step 3: Train PhysicsNeMo Surrogate

```bash
python train_surrogate.py \
    --data-log training_run/training_data/train_samples.csv \
    --test-log training_run/training_data/test_samples.csv \
    --checkpoint training_run/training_data/checkpoints/nemo_surrogate.mdlus \
    --epochs 2000 \
    --early-stopping-patience 200 \
    --evaluation-output training_run/training_data/checkpoints/training_evaluation.json
```
- **What to expect**: Fits the PhysicsNeMo GNN on $\log(E_j)$ and $\log(L_j)$ in ~15–45s. Stops automatically when validation loss plateaus and restores the best weights.
- **Outputs**: Writes `nemo_surrogate.mdlus`, `nemo_surrogate.state.pt`, and `training_evaluation.json` (reporting relative accuracy within 5%, MAE, and independent test score).

---

### Step 4: Run Optimization (Inverse Design & Direct Modes)

#### Option A: High-Level Python API (`optimize_design`)

Synthesize fabrication layouts directly from high-level circuit specifications:

```python
from pipeline import optimize_design

design = optimize_design(
    params_dict={"fQ": "4.5 GHz", "alpha": "220 MHz", "g": "15 MHz"},
    selection={"T1": ">100us", "ratio": ">50, <100"},
    include_readout_pad=True,
    output_dir="optimization_run"
)
print("Synthesized Geometry:", design["best_parameters"])
```

#### Option B: Inverse Design CLI Workflow

```bash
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
```

#### Option C: Direct Hamiltonian Targets CLI Workflow

```bash
python optimize.py \
    --output-root optimization_run \
    --model-checkpoint training_run/training_data/checkpoints/nemo_surrogate.mdlus \
    --model-data-log training_run/training_data/train_samples.csv \
    --population 100 \
    --generations 20 \
    --palace-bin "$PALACE_BIN"
```
- **What to expect**: Evaluates 100 candidate designs per generation in ~2–5 seconds with real-time surrogate scoring. Variable generation loop automatically terminates as soon as the best candidate reaches within 5% of target parameters (or up to 20 max generations), simultaneously deleting old generation data to keep disk usage zero.
- **Outputs**: Writes winning parameters (`pad_width`, `pad_height`, `pad_gap`, and $L_j$) and predicted frequencies to `optimization_run/optimization_result.json`. Live Palace simulation is enabled by default (`--use-palace`); pass `--no-palace` for surrogate-only evaluation.

---

### Step 5: View Performance Metrics Cleanly

Display a clean ASCII performance report summarizing Hamiltonian convergence, Purcell coherence, transmon ratio, and speedup benchmarks:

```bash
python show_metrics.py --result optimization_run/optimization_result.json
```

---

### Step 6: Run Automated Tests

```bash
python -m pytest -q
```
- **What to expect**: Runs 34 unit and smoke tests in ~7 seconds, verifying inverse design parsing, Hamiltonian inversion, Purcell $T_1$ calculations, multi-terminal $C_\Sigma$ extraction, Qiskit Metal LOM parity, genetic operators, variable stopping, math transforms, MPI bounds, zero hardcoded local paths, and script syntax.

---

## CLI Options Cheatsheet

| Script | Option | Default | Description |
| :--- | :--- | :---: | :--- |
| `optimize.py` | `--fq` | `None` | Target qubit transition frequency (e.g., `'4.5 GHz'`) |
| | `--alpha` | `None` | Target transmon anharmonicity (e.g., `'220 MHz'`) |
| | `--coupling-g` | `None` | Target qubit-resonator coupling strength (e.g., `'15 MHz'`) |
| | `--selection-t1` | `None` | Coherence selection constraint (e.g., `'>100us'`) |
| | `--selection-ratio`| `None` | Transmon ratio constraint (e.g., `'>50, <100'`) |
| | `--include-readout-pad`| `True` | Include auxiliary readout resonator connection pad |
| | `--show-metrics` | `False` | Display formatted performance report table upon completion |
| | `--population` | `100` | Number of candidate designs per GA generation |
| | `--generations` | `20` | Maximum budget of variable generations to evolve |
| | `--target-tolerance` | `0.05` | Early stopping tolerance (stops when within 5% of target params) |
| | `--extended-params` | `False` | Optimize over 10-parameter chip, pocket, and resonator graph |
| | `--use-palace` | `True` | Simulate best ranking candidates with Palace after each generation and evaluate final design |
| | `--no-palace` | `False` | Disable live Palace simulation (surrogate evaluation only) |
| | `--palace-elites` | `1` | Number of best candidates simulated with Palace each generation |
| `show_metrics.py` | `--result`, `--result-json` | auto-detected | Path to `optimization_result.json` (or positional `path`) |
| | `--json` | `False` | Output raw JSON dictionary instead of formatted table |
| `generate_samples.py` | `--samples` | `12` | Number of parametric samples to generate via LHS |
| | `--sample-pool` | `False` | Subsample N verified samples directly from existing simulation pool |
| | `--include-boundary-points` | `False` | Pin $2^4=16$ boundary corner points to prevent extrapolation |
| | `--auto-check-old-samples` | `True` | Search standard directories for existing samples to reuse |
| | `--reuse-existing-samples` | `True` | Reuse Palace simulation results if geometry was already simulated |
| | `--include-old-samples` | `[]` | Additional directories/logs to reuse |
| | `--palace-bin` | system | Path to AWS Palace executable binary |
| `train_surrogate.py` | `--epochs` | `2000` | Maximum number of training epochs |
| | `--early-stopping-patience`| `200` | Epochs without validation improvement before early termination |
| | `--auto-check-old-samples` | `True` | Search standard directories for older samples to include |
| | `--consolidated-output` | `None` | Path to save merged, deduplicated training dataset |
| | `--test-output` | `None` | JSON destination for independent holdout evaluation report |
| `visualize_design.py`| `--result-json`| `None` | Path to optimization_result.json to render layout |
| | `--output` | `final_design.png` | Destination PNG image file |

---

## Documentation

Detailed operational guides, mathematical formulations, and reference manuals are organized by topic in [`docs/`](docs/):

| Document | Topic | Description |
| :--- | :--- | :--- |
| **[Validation & Benchmark Report](VALIDATION_REPORT.md)** | Model Verification | 400-sample pass metrics ($100\%$ $E_j$, $96.2\%$ $E_c$ accuracy) and live 3D Palace FEM validation on arbitrary chips. |
| **[Quick Start Guide](docs/quickstart.md)** | Step-by-Step | Complete end-to-end tutorial with detailed phase expectations and outputs. |
| **[Environment Setup](docs/setup.md)** | Setup & Dependencies | Docker build & run commands, native virtualenv, and lean dependency profile. |
| **[MPI Resource Policy](docs/mpi_policy.md)** | Resource Management | $\lceil 0.90 \times \text{cores} \rceil$ allocation reserving 10% for OS background tasks. |
| **[Sample Generation](docs/sampling.md)** | Design Exploration | Parameter bounds, Latin Hypercube Sampling, and 70/10/20 data partitioning. |
| **[Surrogate Modeling](docs/surrogate.md)** | Neural Network | PhysicsNeMo GNN architecture, log-scale physics transforms, and training. |
| **[Genetic Optimization](docs/optimization.md)** | Design Search | Real-valued GA engine, objective cost function, operators, and Palace validation. |
| **[Troubleshooting Guide](docs/troubleshooting.md)** | Diagnostics & FAQ | Solutions for missing libraries, solver errors, and runtime issues. |
| **[Next Version Roadmap](docs/roadmap.md)** | Research Roadmap | Plans for mesh-aware graph neural networks and physics-informed losses. |
