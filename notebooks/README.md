# Quantum Design & Simulation Notebooks

This directory contains Jupyter notebooks for interactive quantum processor layout design, circuit parameterization, and electromagnetic simulations using **Qiskit Metal**, **SQDMetal**, and **AWS Palace**.

---

## Notebook Catalog

| Notebook | Purpose | Key Modules |
| :--- | :--- | :--- |
| **`four_qubit_design_simulation.ipynb`** | End-to-end 4-qubit planar transmon processor design, meandered readout resonators, Purcel filters, and live Palace eigenmode frequency optimization using `Opt.frequency_optimiser`. | `qiskit_metal`, `SQDMetal`, `Opt.frequency_optimiser`, `gmsh` |
| **`two_qubit_design.ipynb`** | Two-qubit transmon circuit design, capacitive coupling bus, and planar layout synthesis. | `qiskit_metal`, `SQDMetal` |
| **`exploratory_prototyping.ipynb`** | Prototyping sandbox for testing component overrides, mesh settings, and simulation extraction. | `qiskit_metal`, `gmsh` |

---

## Getting Started

Launch Jupyter from the repository root inside the active Python 3.11/3.12 environment:

```bash
source .venv/bin/activate
jupyter lab notebooks/
```
