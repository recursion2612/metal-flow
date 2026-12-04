# metal-flow: Quantum Optimization Pipeline

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![Container](https://img.shields.io/badge/Docker-Ready-2496ED.svg?logo=docker&logoColor=white)](Opt/Quantum_Opt_Pipeline/Dockerfile)
[![Solver](https://img.shields.io/badge/Solver-AWS%20Palace-FF9900.svg)](https://awslabs.github.io/palace/)
[![Surrogate](https://img.shields.io/badge/Surrogate-NVIDIA%20PhysicsNeMo-76B900.svg)](https://github.com/NVIDIA/physicsnemo)
[![CAD](https://img.shields.io/badge/CAD-Qiskit%20Metal-6929C4.svg)](https://qiskit-community.github.io/qiskit-metal/)
[![Tests](https://img.shields.io/badge/Tests-47%20Passing-brightgreen.svg)](Opt/Quantum_Opt_Pipeline/tests/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

An open-source active-learning and deep surrogate framework for automated superconducting quantum processor and transmon qubit design optimization. The repository integrates **Qiskit Metal** parameterization, **Gmsh** 3D conformal meshing, **AWS Palace** finite-element (FEM) electromagnetic simulations, **NVIDIA PhysicsNeMo** graph neural surrogates (for `pocket`, `grounded` Xmon, and `circular` concentric transmons), a **real-valued Genetic Algorithm (GA)**, an **inverse cQED design synthesis API**, and a **9-qubit non-colliding frequency optimizer**.

---

## Architecture Flow

```mermaid
flowchart TD
    A["Design Space Bounds (4D / 10D Graph + N_c)"] --> B["LHS + Boundary Corner Sampling"]
    B --> C["Multi-Type Qiskit Metal CAD (Auto: Circular / Xmon / Pocket)"]
    C --> D["Gmsh 3D Mesh Generation (.msh)"]
    D --> E["AWS Palace Finite-Element Solve (MPI)"]
    E --> F["Type-Aware Maxwell Capacitance Extraction"]
    F --> G["Stratified 70/10/20 Dataset Partitioning"]
    G --> H["Train PhysicsNeMo v3 Surrogate (Analytical Ej + ln C_sigma)"]
    H --> I["Real-Valued GA + 9-Qubit ZZ/Straddling Solver"]
    I --> J["Optimal 1-9 Qubit Layout & Detuning Matrix"]
    I -.->|"--use-palace / --palace-calibrate"| E
```

---

## Repository Structure

The project is structured into modular components:

```text
metal-flow/
├── Opt/
│   ├── Quantum_Opt_Pipeline/    # Primary transmon optimization pipeline (GNN + GA)
│   │   ├── generate_samples.py  # Parametric LHS sampling & Palace 3D FEM execution
│   │   ├── train_surrogate.py   # PhysicsNeMo GNN training with early stopping
│   │   ├── optimize.py          # Real-valued GA optimization & inverse design engine
│   │   ├── show_metrics.py      # ASCII performance & cQED metrics report generator
│   │   ├── pipeline.py          # Python programmatic orchestration API
│   │   ├── src/                 # Core pipeline CAD, GNN, GA, and Palace modules
│   │   ├── tests/               # Automated pytest unit and smoke test suite (47 tests)
│   │   └── docs/                # Modular documentation guides and research paper
│   ├── frequency_optimiser.py   # Fixed-mesh surrogate-assisted Brent optimizer (PCHIP)
│   └── brentMinimizer.py        # Core 1D Brent root-finding minimization routines
├── src/metal_flow/              # Core metal-flow circuit generation & analysis package
├── notebooks/                   # Interactive Jupyter notebooks for qubit and chip design
├── examples/                    # Standalone runnable demonstration and usage scripts
├── docs/
│   └── frequency_optimizer/     # Dedicated guides and references for frequency optimization
├── data/
│   └── cad/                     # Reference CAD and electromagnetic model archives
├── tutorials/                   # Upstream Qiskit Metal rendering and quantization tutorials
├── pyproject.toml               # Root Python project specification (uv workspace)
└── README.md                    # Repository landing documentation
```

---

## Documentation Index

Explore the comprehensive operational manuals, mathematical derivations, and reference guides:

### 🚀 Transmon Optimization Pipeline (`Opt/Quantum_Opt_Pipeline`)

| Document | Topic | Description |
| :--- | :--- | :--- |
| **[Quick Start Guide](QUICKSTART.md)** | 5-Minute Setup & Run | End-to-end quickstart for single-qubit auto-routing, `v3` training, and 9-qubit synthesis. |
| **[Pipeline Guide](Opt/Quantum_Opt_Pipeline/README.md)** | Master Overview | Complete pipeline manual, multi-type transmon bounds, and CLI cheatsheet. |
| **[Documentation Hub](Opt/Quantum_Opt_Pipeline/docs/README.md)** | Topic Portal | Central documentation index and rapid navigation hub. |
| **[Technical Report (PDF)](Opt/Quantum_Opt_Pipeline/docs/Quantum_Opt_Pipeline_Report.pdf)** | Full Results & Theory | 5–8 page report covering Pocket, Grounded, Circular models and 9-qubit optimization. |
| **[Presentation Deck (PPTX)](Opt/Quantum_Opt_Pipeline/docs/Quantum_Opt_Pipeline_Presentation.pptx)** | Slide Deck | 12–15 slide widescreen presentation on procedures, PhysicsNeMo, and 9-qubit results. |
| **[Validation & Benchmark Report](Opt/Quantum_Opt_Pipeline/VALIDATION_REPORT.md)** | Accuracy & FEM Solves | 400-sample pass metrics ($100\%$ $E_j$, $96.2\%$ $E_c$ accuracy) and live 3D Palace validation on unseen chips. |
| **[Test & Benchmark Report](Opt/Quantum_Opt_Pipeline/docs/TEST_REPORT.md)** | Full Test & Verification | 47 automated tests, strict $\le 1\% / \le 2\% / \le 5\%$ holdout & generalization audit across 1,240 FEM runs (`Pocket 1,000`: $0.93\%$ mean / $3.34\%$ max err, $R^2=0.9971$), single-solve Palace $L_j$ calibration, and 2-qubit patch crosstalk. |
| **[Quick Start Tutorial](Opt/Quantum_Opt_Pipeline/docs/quickstart.md)** | Step-by-Step | Complete end-to-end tutorial with detailed expectations, outputs, and logs at each phase. |
| **[Environment Setup](Opt/Quantum_Opt_Pipeline/docs/setup.md)** | Dependencies & Docker | Containerized Docker execution, native virtual environment, and lean profile. |
| **[MPI Resource Policy](Opt/Quantum_Opt_Pipeline/docs/mpi_policy.md)** | Parallel Execution | Automated $\lceil 0.90 \times \text{cores} \rceil$ allocation preserving 10% for OS background tasks. |
| **[Sample Generation](Opt/Quantum_Opt_Pipeline/docs/sampling.md)** | Design Exploration | Latin Hypercube Sampling, boundary coverage, sample reuse, and 70/10/20 data partitioning. |
| **[Surrogate Modeling](Opt/Quantum_Opt_Pipeline/docs/surrogate.md)** | GNN Architecture | PhysicsNeMo GNN architecture, 10-node physical relationship graphs, and log-scale transforms. |
| **[Genetic Optimization](Opt/Quantum_Opt_Pipeline/docs/optimization.md)** | Design Search | Real-valued GA operators, objective cost function, inverse design, and Palace verification. |
| **[Troubleshooting Guide](Opt/Quantum_Opt_Pipeline/docs/troubleshooting.md)** | Diagnostics & FAQ | Resolutions for missing libraries, solver convergence, and runtime memory optimization. |
| **[Research Roadmap](Opt/Quantum_Opt_Pipeline/docs/roadmap.md)** | Future Architecture | 3D unstructured mesh GNNs with Gmsh tetrahedral cell adjacency and PINN PDE loss terms. |
| **[Research Paper](Opt/Quantum_Opt_Pipeline/docs/paper/RESEARCH_PAPER.md)** | Academic Publication | Full paper on accelerated transmon optimization via physics-informed active learning. |

### 🎛️ Resonator Frequency Optimizer (`Opt/frequency_optimiser.py`)

| Document | Topic | Description |
| :--- | :--- | :--- |
| **[Frequency Optimizer Guide](docs/frequency_optimizer/README.md)** | PCHIP + Brent Method | Guide for tuning CPW resonator trace widths using fixed-mesh surrogate-assisted Brent optimization. |
| **[Quick Reference](docs/frequency_optimizer/QUICK_REFERENCE.md)** | API Cheatsheet | Concise reference table, code snippets, return keys, and troubleshooting tips. |
| **[Implementation Summary](docs/frequency_optimizer/IMPLEMENTATION_SUMMARY.md)** | Technical Architecture | Technical summary of Qiskit Metal CAD integration, SQDMetal eigenmode extraction, and compatibility aliases. |

### 📓 Interactive Notebooks & Examples

| Directory | Topic | Description |
| :--- | :--- | :--- |
| **[Notebooks Directory](notebooks/README.md)** | Interactive Design | 4-qubit processor layout, 2-qubit planar transmon design, and exploratory sandboxes. |
| **[Examples Directory](examples/README.md)** | Standalone Demos | Functional Python demonstration scripts for frequency optimization and surrogate workflows. |

---

## Quick Start Guide

For a dedicated walkthrough, see **[QUICKSTART.md](QUICKSTART.md)** or **[Opt/Quantum_Opt_Pipeline/docs/quickstart.md](Opt/Quantum_Opt_Pipeline/docs/quickstart.md)**.

### 1. Environment Setup

The pipeline requires **Python 3.11 or 3.12** and external binaries (`mpirun`, `gmsh`, `palace`):

```bash
# Clone and navigate to repository
cd metal-flow

# Option A: Containerized Execution (Docker - Recommended)
./Opt/Quantum_Opt_Pipeline/setup_env.sh --docker
./Opt/Quantum_Opt_Pipeline/run_container.sh pytest -q

# Option B: Native Virtual Environment
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# Select CUDA PyTorch when an NVIDIA GPU is available; otherwise CPU wheels
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
  pip install -r Opt/Quantum_Opt_Pipeline/requirements.txt
else
  pip install -r Opt/Quantum_Opt_Pipeline/requirements-cpu.txt
fi

pip install -e "quantum_design_env/quantum-metal[mesh]"
pip install -e quantum_design_env/SQDMetal
pip install -e Opt/Quantum_Opt_Pipeline --no-deps
```

### 2. Generate Training Geometries via Palace FEM

```bash
export PALACE_BIN="/path/to/palace"

python Opt/Quantum_Opt_Pipeline/generate_samples.py \
    --output-root training_run \
    --samples 150 \
    --palace-bin "$PALACE_BIN"
```
* Explores parameter space using Latin Hypercube Sampling.
* Auto-allocates 90% of logical CPU cores to OpenMPI while reserving 10% for OS stability.
* Partitions outputs into 70% training, 10% validation, and 20% holdout test datasets.

### 3. Train PhysicsNeMo GNN Surrogate

```bash
python Opt/Quantum_Opt_Pipeline/train_surrogate.py \
    --data-log training_run/training_data/train_samples.csv \
    --test-log training_run/training_data/test_samples.csv \
    --checkpoint training_run/training_data/checkpoints/nemo_surrogate.mdlus \
    --epochs 2000 \
    --early-stopping-patience 200
```
* Fits the surrogate neural network in log-frequency space ($\log(E_j), \log(L_j)$) in ~15–45 seconds.
* Automatically halts when validation loss plateaus and saves best weights to `.mdlus`.

### 4. Optimize Layout (Inverse Design Mode)

Synthesize fabrication layouts directly from desired circuit quantum electrodynamics (cQED) targets:

```bash
python Opt/Quantum_Opt_Pipeline/optimize.py \
    --model-checkpoint training_run/training_data/checkpoints/nemo_surrogate.mdlus \
    --model-data-log training_run/training_data/train_samples.csv \
    --fq "4.5 GHz" \
    --alpha "220 MHz" \
    --coupling-g "15 MHz" \
    --selection-t1 ">100us" \
    --selection-ratio ">50, <100" \
    --include-readout-pad
```
* Evaluates 100 candidates per generation with real-time surrogate inference (~200 ms).
* By default (`--use-palace`), generation elites and the final winner are validated with AWS Palace 3D FEM.
* Displays a clean ASCII performance table upon completion.

### 5. Run Automated Test Suite

```bash
python -m pytest Opt/Quantum_Opt_Pipeline/tests -q
```
* Executes **47 automated tests** covering inverse design inversion, `v3` analytical $E_j$ + coupler-conditioned $C_\Sigma$ surrogates, 10-node graph extensions, 9-qubit $ZZ$-aware non-colliding synthesis, Palace $L_j$ calibration, patch crosstalk extraction, active learning, MPI bounds, and zero hardcoded paths.

---

## License

This project is licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.
