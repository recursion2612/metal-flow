# Quantum Optimization Pipeline

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![Container](https://img.shields.io/badge/Docker-Ready-2496ED.svg?logo=docker&logoColor=white)](Dockerfile)
[![Solver](https://img.shields.io/badge/Solver-AWS%20Palace-FF9900.svg)](https://awslabs.github.io/palace/)
[![Surrogate](https://img.shields.io/badge/Surrogate-NVIDIA%20PhysicsNeMo-76B900.svg)](https://github.com/NVIDIA/physicsnemo)
[![CAD](https://img.shields.io/badge/CAD-Qiskit%20Metal-6929C4.svg)](https://qiskit-community.github.io/qiskit-metal/)
[![Tests](https://img.shields.io/badge/Tests-47%20Passing-brightgreen.svg)](tests/)

A hybrid CAD and machine learning framework for superconducting transmon qubit design optimization. The pipeline integrates **Qiskit Metal** parameterization, **SQDMetal** + **AWS Palace** finite-element capacitance simulation, **NVIDIA PhysicsNeMo** surrogate neural networks (for `pocket`, `grounded` Xmon, and `circular` concentric qubits), a **real-valued Genetic Algorithm (GA)**, an **inverse design synthesis API**, and a **multi-qubit (up to 9 qubits) non-colliding frequency optimizer**.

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
- **Connection Pads & Generalized $C_\Sigma$**: Integrates readout resonator and coupling bus pads with generalized differential and grounded capacitance extraction, in full parity with Qiskit Metal's internal lumped oscillator model (LOM):

$$
E_j = \frac{\Phi_0^2}{4\pi^2 L_j h}, \qquad E_c = \frac{e^2}{2 C_\Sigma h}, \qquad C_\Sigma^{\text{float}} = |C_{12}| + \frac{C_{1\Sigma} C_{2\Sigma}}{C_{1\Sigma} + C_{2\Sigma}}, \qquad C_\Sigma^{\text{gnd}} = \max_{i \ge 1} |C_{ii}|
$$

---

## Architecture Flow

```mermaid
flowchart TD
    A["Parameter Bounds (4D / 10D EM Graph + N_c)"] --> B["LHS + Corner Sampling"]
    B --> C["Auto-Routed CAD (Circular / Grounded Xmon / Pocket)"]
    C --> D["Gmsh 3D Mesh Generation (.msh)"]
    D --> E["AWS Palace Finite-Element Solve (MPI)"]
    E --> F["Type-Aware Maxwell Capacitance Extraction"]
    F --> G["Automated 70/10/20 Dataset Split"]
    G --> H["Train PhysicsNeMo v3 Surrogate (Analytical Ej + ln C_sigma)"]
    H --> I["Single / 9-Qubit ZZ-Safe Genetic Algorithm"]
    I --> J["Optimal Chip Geometry & Detuning Report"]
    I -.->|"--use-palace / --palace-calibrate"| E
```

---

## Project Structure

```text
Opt/Quantum_Opt_Pipeline/
├── generate_samples.py           # Step 2: Parametric LHS/corner sampling & Palace FEM sweeps
├── train_surrogate.py            # Step 3: PhysicsNeMo GNN training (analytical Ej + ln(C_sigma))
├── optimize.py                   # Step 4: Single & 9-qubit non-colliding GA optimization
├── pipeline.py                   # End-to-end orchestration, sim cache, & cQED inverse design
├── show_metrics.py               # Formatted ASCII performance & Hamiltonian metrics viewer
├── setup_environment.sh          # Core environment setup script (native venv & Docker)
├── setup_env.sh                  # Portable wrapper for environment setup
├── run_container.sh              # Docker container execution wrapper
├── Dockerfile                    # Debian Bookworm lean container specification
├── pyproject.toml                # Project packaging specification
├── requirements-cpu.txt          # Lean CPU dependency requirements
├── requirements.txt              # CUDA-accelerated dependency requirements
├── src/                          # Core library modules
│   ├── cad.py                    # Qiskit Metal multi-type CAD, SQDMetal runner & patch C extraction
│   ├── palace.py                 # Palace config generator, geometry updater & 90% MPI allocator
│   ├── surrogate.py              # PhysicsNeMo MeshGraphNet (v3 C_sigma + Nc + MC-Dropout AL)
│   ├── genetic_algorithm.py      # SBX crossover, polynomial mutation & cost function
│   ├── inverse_design.py         # Closed-form Duffing inversion & Purcell T1 barriers
│   ├── multi_qubit.py            # 1–9 qubit router, ZZ/straddling allocator & Lj calibrator
│   └── pptx_writer.py            # Zero-dependency OOXML 16:9 presentation builder
├── scripts/                      # Organized automation & artifact builders
│   ├── reports/                  # Technical Report PDF, PPTX deck, & 300-DPI figure builders
│   └── utils/                    # Layout visualizer, sample recompute & validation helpers
├── tests/                        # Automated pytest regression suite (47 tests)
└── docs/                         # Topic guides, deliverables, report figures & paper archive
    ├── report_figures/           # High-resolution diagrams & 9-qubit charts
    └── paper/                    # IEEE paper PDF, LaTeX/HTML sources & archival plots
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
    --include-readout-pad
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
python show_metrics.py optimization_run/optimization_result.json
```

---

### Step 6: Run Automated Tests

```bash
python -m pytest -q
```
- **What to expect**: Runs 47 unit, integration, and smoke tests verifying transmon type selection, analytical $E_j$ + coupler-conditioned $C_\Sigma$ surrogates, grounded/circular capacitance extraction, 10-node graph extensions, 9-qubit $ZZ$-aware non-colliding synthesis, Palace $L_j$ calibration, patch crosstalk extraction, active learning, MPI bounds, and zero hardcoded local paths.

---

## CLI Options Cheatsheet

| Script | Option | Default | Description |
| :--- | :--- | :---: | :--- |
| `optimize.py` | `--fq` | `None` | Target qubit transition frequency (e.g., `'4.5 GHz'`) |
| | `--alpha` | `None` | Target transmon anharmonicity (e.g., `'220 MHz'`) |
| | `--coupling-g` | `None` | Target qubit-resonator coupling strength (e.g., `'15 MHz'`) |
| | `--selection-t1` | `None` | Coherence selection constraint (e.g., `'>100us'`) |
| | `--selection-ratio`| `None` | Transmon ratio constraint (e.g., `'>50, <100'`) |
| | `--transmon-type` | `pocket` | Qubit type: `auto`, `pocket`, `grounded` (Xmon), or `circular` |
| | `--num-connections`| `None` | Connection count (triggers automatic transmon selection when `auto`) |
| | `--num-qubits` | `1` | Multi-qubit chip optimization (1 to 9 qubits, non-colliding frequencies) |
| | `--connections` | `None` | Comma-separated connection counts per qubit in multi-qubit mode |
| | `--target-frequencies` | `None` | Comma-separated distinct target GHz frequencies per qubit |
| | `--min-detuning-mhz` | `50.0` | Minimum pairwise frequency spacing enforced in multi-qubit mode |
| | `--palace-calibrate` | `False` | Run 1 AWS Palace FEM check per qubit for analytical $L_j$ calibration |
| | `--active-learning-rounds` | `0` | MC-Dropout uncertainty-driven Palace refinement rounds per qubit |
| | `--include-readout-pad`| `True` | Include auxiliary readout resonator connection pad |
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
| | `--transmon-type` | `pocket` | Qubit type: `auto`, `pocket`, `grounded`, or `circular` |
| | `--num-connections` | `None` | Connection count for automatic type routing and pad creation |
| | `--connections-sweep` | `None` | Comma-separated coupler counts cycled across samples (`1,4,5,6` or `2,3`) |
| | `--extended-params` | `False` | Sample extended 10-parameter design space (`pocket`, `grounded`, or `circular`) |
| | `--sample-pool` | `False` | Subsample N verified samples directly from existing simulation pool |
| | `--include-boundary-points` | `False` | Pin $2^4=16$ boundary corner points to prevent extrapolation |
| | `--auto-check-old-samples` | `True` | Search standard directories for existing samples to reuse |
| | `--reuse-existing-samples` | `True` | Reuse Palace simulation results if geometry was already simulated |
| | `--include-old-samples` | `[]` | Additional directories/logs to reuse |
| | `--palace-bin` | system | Path to AWS Palace executable binary |
| `train_surrogate.py` | `--transmon-type` | `pocket` | Transmon type tag (`pocket`, `grounded`, `circular`) |
| | `--prediction-mode` | `capacitance` | Analytical $E_j$ + $\ln(C_\Sigma)$ (`capacitance`) or direct (`direct`) |
| | `--n-features` | `4` | Input parameter dimension (`4` standard or `10` extended) |
| | `--epochs` | `2000` | Maximum number of training epochs |
| | `--early-stopping-patience`| `200` | Epochs without validation improvement before early termination |
| | `--auto-check-old-samples` | `True` | Search standard directories for older samples to include |
| | `--consolidated-output` | `None` | Path to save merged, deduplicated training dataset |
| | `--test-output` | `None` | JSON destination for independent holdout evaluation report |
| `scripts/utils/visualize_design.py`| `--result-json`| `None` | Path to `optimization_result.json` to render layout |
| | `--output` | `final_design.png` | Destination PNG image file |

---

## Documentation

Detailed operational guides, mathematical formulations, and reference manuals are organized by topic in [`docs/`](docs/):

| Document | Topic | Description |
| :--- | :--- | :--- |
| **[Technical Project Report (PDF)](docs/Quantum_Opt_Pipeline_Report.pdf)** | Full Report (5–8 Pages) | Complete technical report covering multi-type transmons, PhysicsNeMo training, and 9-qubit non-colliding synthesis. |
| **[Project Presentation (PPTX)](docs/Quantum_Opt_Pipeline_Presentation.pptx)** | Slide Deck (14 Slides) | Widescreen presentation detailing procedures, PhysicsNeMo surrogate architecture, and multi-type / 9-qubit results. |
| **[Validation & Benchmark Report](VALIDATION_REPORT.md)** | Model Verification | 400-sample pass metrics ($100\%$ $E_j$, $96.2\%$ $E_c$ accuracy) and live 3D Palace FEM validation on arbitrary chips. |
| **[Test & Benchmark Report](docs/TEST_REPORT.md)** | Full Test & Verification Audit | Automated pytest suite (47 tests), strict $\le 1\% / \le 2\% / \le 5\%$ holdout & leakage audit across 1,240 FEM runs (`Pocket 1,000`: $0.93\%$ mean / $3.34\%$ max err, $R^2=0.9971$), 9-qubit calibration, and 2-qubit patch crosstalk. |
| **[Quick Start Guide](docs/quickstart.md)** | Step-by-Step | Complete end-to-end tutorial (also available at repo root [`QUICKSTART.md`](../../QUICKSTART.md)). |
| **[Environment Setup](docs/setup.md)** | Setup & Dependencies | Docker build & run commands, native virtualenv, and lean dependency profile. |
| **[MPI Resource Policy](docs/mpi_policy.md)** | Resource Management | $\lceil 0.90 \times \text{cores} \rceil$ allocation reserving 10% for OS background tasks. |
| **[Sample Generation](docs/sampling.md)** | Design Exploration | Parameter bounds, Latin Hypercube Sampling, and 70/10/20 data partitioning. |
| **[Surrogate Modeling](docs/surrogate.md)** | Neural Network | PhysicsNeMo GNN architecture, log-scale physics transforms, and training. |
| **[Genetic Optimization](docs/optimization.md)** | Design Search | Real-valued GA engine, objective cost function, operators, and Palace validation. |
| **[Troubleshooting Guide](docs/troubleshooting.md)** | Diagnostics & FAQ | Solutions for missing libraries, solver errors, and runtime issues. |
| **[Next Version Roadmap](docs/roadmap.md)** | Research Roadmap | Plans for mesh-aware graph neural networks and physics-informed losses. |
