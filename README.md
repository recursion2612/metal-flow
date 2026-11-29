# metal-flow: Quantum Optimization Pipeline

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![Container](https://img.shields.io/badge/Docker-Ready-2496ED.svg?logo=docker&logoColor=white)](Opt/Quantum_Opt_Pipeline/Dockerfile)
[![Solver](https://img.shields.io/badge/Solver-AWS%20Palace-FF9900.svg)](https://awslabs.github.io/palace/)
[![Surrogate](https://img.shields.io/badge/Surrogate-NVIDIA%20PhysicsNeMo-76B900.svg)](https://github.com/NVIDIA/physicsnemo)
[![CAD](https://img.shields.io/badge/CAD-Qiskit%20Metal-6929C4.svg)](https://qiskit-community.github.io/qiskit-metal/)
[![Tests](https://img.shields.io/badge/Tests-34%20Passing-brightgreen.svg)](Opt/Quantum_Opt_Pipeline/tests/)

A hybrid CAD, finite-element electromagnetic (FEM), and deep learning framework for superconducting quantum processor and transmon qubit design optimization. The repository integrates **Qiskit Metal** parameterization, **SQDMetal** + **AWS Palace** finite-element simulations, an **NVIDIA PhysicsNeMo** neural surrogate, a **real-valued Genetic Algorithm (GA)**, and an **inverse cQED design synthesis API**.

---

## Architecture Flow

```mermaid
flowchart TD
    A["Parameter Bounds (4D Hypercube / 10D Graph)"] --> B["Latin Hypercube Sampling (LHS)"]
    B --> C["Qiskit Metal Layout Generation"]
    C --> D["Gmsh 3D Mesh Generation (.msh)"]
    D --> E["AWS Palace Finite-Element Solve (MPI)"]
    E --> F["Extract Maxwell Capacitance Matrix"]
    F --> G["Automated 70/10/20 Dataset Split"]
    G --> H["Train PhysicsNeMo GNN Surrogate (Log-Scale)"]
    H --> I["Real-Valued Genetic Algorithm (GA)"]
    I --> J["Optimal Transmon Geometry"]
    I -.->|"--use-palace live validation"| E
```

---

## Documentation Index

Explore the complete documentation organized across the project:

### 🚀 Core Quantum Optimization Pipeline (`Opt/Quantum_Opt_Pipeline`)

| Document | Topic | Description |
| :--- | :--- | :--- |
| **[Pipeline Master Guide](Opt/Quantum_Opt_Pipeline/README.md)** | Overview & Cheatsheet | Comprehensive pipeline reference, design bounds, and complete CLI cheatsheet. |
| **[Documentation Hub](Opt/Quantum_Opt_Pipeline/docs/README.md)** | Topic Index | Central documentation portal and index. |
| **[Validation & Benchmark Report](Opt/Quantum_Opt_Pipeline/VALIDATION_REPORT.md)** | Accuracy & FEM Solves | 400-sample pass metrics ($100\%$ $E_j$, $96.2\%$ $E_c$ accuracy) and live 3D Palace validation on unseen chips. |
| **[Quick Start Guide](Opt/Quantum_Opt_Pipeline/docs/quickstart.md)** | Step-by-Step | Complete end-to-end tutorial detailing expected outputs, logs, and artifacts at each step. |
| **[Environment Setup](Opt/Quantum_Opt_Pipeline/docs/setup.md)** | Dependencies & Docker | Containerized Docker setup, native Python virtualenv, and lean dependency configuration. |
| **[MPI Resource Policy](Opt/Quantum_Opt_Pipeline/docs/mpi_policy.md)** | Parallel Execution | Automated $\lceil 0.90 \times \text{cores} \rceil$ allocation reserving 10% for OS background tasks. |
| **[Sample Generation](Opt/Quantum_Opt_Pipeline/docs/sampling.md)** | Design Exploration | Parameter bounds, Latin Hypercube Sampling, boundary corner coverage, and 70/10/20 splits. |
| **[Surrogate Modeling](Opt/Quantum_Opt_Pipeline/docs/surrogate.md)** | GNN Architecture | PhysicsNeMo GNN architecture, 10-node physical electromagnetic graphs, and log-scale physics transforms. |
| **[Genetic Optimization](Opt/Quantum_Opt_Pipeline/docs/optimization.md)** | Design Search | Real-valued GA engine, objective cost formulation, operators, inverse design, and Palace verification. |
| **[Troubleshooting Guide](Opt/Quantum_Opt_Pipeline/docs/troubleshooting.md)** | Diagnostics & FAQ | Solutions for missing binaries, solver divergence, and runtime memory optimization. |
| **[Research Roadmap](Opt/Quantum_Opt_Pipeline/docs/roadmap.md)** | Future Milestones | 3D unstructured mesh GNNs with Gmsh tetrahedral cell adjacency and PINN PDE loss functions. |
| **[Research Paper](Opt/Quantum_Opt_Pipeline/docs/RESEARCH_PAPER.md)** | Academic Paper | Full research paper on accelerated transmon optimization via physics-informed active learning. |

### 🎛️ Resonator Frequency Optimizer (`Opt/frequency_optimiser.py`)

| Document | Topic | Description |
| :--- | :--- | :--- |
| **[Frequency Optimizer Guide](FREQUENCY_OPTIMIZER_GUIDE.md)** | PCHIP + Brent Method | In-depth guide for tuning CPW resonator trace widths using fixed-mesh surrogate-assisted Brent optimization. |
| **[Quick Reference](QUICK_REFERENCE.md)** | API Cheatsheet | Concise reference table, code snippets, return keys, and troubleshooting tips. |
| **[Implementation Summary](IMPLEMENTATION_SUMMARY.md)** | Technical Architecture | Technical summary of Qiskit Metal CAD integration, SQDMetal eigenmode extraction, and compatibility aliases. |

---

## Quick Command Reference

Execute commands from the repository root:

```bash
# 1. Environment Setup (Native Virtualenv)
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r Opt/Quantum_Opt_Pipeline/requirements-cpu.txt
pip install -e "quantum_design_env/quantum-metal[mesh]"
pip install -e quantum_design_env/SQDMetal
pip install -e Opt/Quantum_Opt_Pipeline --no-deps

# 2. Sample Generation (Palace 3D FEM + LHS Exploration)
python Opt/Quantum_Opt_Pipeline/generate_samples.py --output-root run_01 --samples 150

# 3. Train PhysicsNeMo GNN Surrogate
python Opt/Quantum_Opt_Pipeline/train_surrogate.py \
    --data-log run_01/training_data/train_samples.csv \
    --test-log run_01/training_data/test_samples.csv \
    --checkpoint run_01/training_data/checkpoints/nemo_surrogate.mdlus

# 4. Inverse Design Optimization (Target f_q = 4.5 GHz, alpha = 220 MHz)
python Opt/Quantum_Opt_Pipeline/optimize.py \
    --model-checkpoint run_01/training_data/checkpoints/nemo_surrogate.mdlus \
    --model-data-log run_01/training_data/train_samples.csv \
    --fq "4.5 GHz" \
    --alpha "220 MHz" \
    --selection-t1 ">100us" \
    --show-metrics

# 5. Display Clean Performance Table
python Opt/Quantum_Opt_Pipeline/show_metrics.py --result optimization_run/optimization_result.json

# 6. Run Automated Test Suite (34 Passing Tests)
python -m pytest Opt/Quantum_Opt_Pipeline/tests -q
```

---

## Portable Environment Setup

This recipe uses Python 3.11 or 3.12 and installs the checked-out Quantum Metal and CDAC optimizer projects without embedding machine-specific paths. Palace is an external CPU-capable executable; install it with Spack or build it from the [Palace installation guide](https://awslabs.github.io/palace/dev/install/).

```bash
cd /path/to/CDAC
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# Select CUDA-capable PyTorch when an NVIDIA GPU is available; otherwise use CPU wheels.
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
  python -m pip install -r Opt/Quantum_Opt_Pipeline/requirements.txt
else
  python -m pip install -r Opt/Quantum_Opt_Pipeline/requirements-cpu.txt
fi
python -m pip install -e "quantum_design_env/quantum-metal[mesh]"
python -m pip install -e quantum_design_env/SQDMetal
python -m pip install -e Opt/Quantum_Opt_Pipeline --no-deps

# Solver installation
spack install palace
export PALACE_BIN="$(spack location -i palace)/bin/palace"
export PATH="$(dirname "$PALACE_BIN"):$PATH"
which mpirun
which gmsh
"$PALACE_BIN" --help >/dev/null
```

When no usable NVIDIA GPU is detected, `requirements-cpu.txt` selects the official PyTorch CPU wheel index. The optimizer automatically selects Apple MPS, NVIDIA CUDA, or CPU at runtime.

---

## Quantum Processor Architecture

```text
  p0                                                      p1
  |                                                       |
  |                                                       |
  |                                                       |
ctl0  ---  r0  ---  q0-------c01------q1  ---  r1  ---  ctl1
  |                  |                 |                  |
  |                  |                 |                  |
  |                  |                 |                  |
  |                  |                 |                  |
  |                  |                 |                  |
ctl2  ---  r2  ---  q2------c23-------q3  ---  r3  ---  ctl3
  |                                                       |
  |                                                       |
  |                                                       |
  p2                                                      p3
```

### Layout Diagram

![Diagram](design.png)
