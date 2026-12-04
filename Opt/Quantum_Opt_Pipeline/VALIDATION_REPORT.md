# Quantum Chip Optimization: Surrogate Validation & Benchmark Report

> **Latest Multi-Type `v3`, 1,000-Sample Test Bed & Generalization Audit (Dec 2026):** See **[`docs/TEST_REPORT.md`](docs/TEST_REPORT.md)** for the fresh **1,000-sample `pocket` test bed** ($0.93\%$ mean / $3.34\%$ max holdout $E_c$ error across $N=200$, $58.0\% \le 1\%$, $94.5\% \le 2\%$, $100.0\% \le 5\%$, $R^2 = 0.9971$ deterministic / $0.9987$ MC-mean, `0` leaked duplicates, `0.21%–2.06%` live Palace checks across `1, 4, 5, 6` pads), alongside `grounded` (`0.68%` mean err) & `circular` (`1.11%` mean err), live single-qubit validation (`0.07%` $E_j$ / `0.76%` $E_c$ err on [optimization_run/optimization_result.json](optimization_run/optimization_result.json)), 9-qubit single-solve $L_j$ calibration, 2-qubit planar patch crosstalk, and `47 / 47` passing pytest checks. The sections below archive the initial 400-sample single-type `pocket` pass (`run_400`).

## 1. Executive Summary (Initial 400-Sample Pocket Baseline)

This report documents the end-to-end execution of the 400-sample pass for the quantum chip surrogate model, including dataset synthesis, GNN surrogate model training, holdout evaluation, and physical validation against live AWS Palace 3D finite-element (FEM) electromagnetic simulations.

* **Target Margin of Error**: $\le 5.0\%$ relative error on Hamiltonian energies ($E_j, E_c$).
* **Holdout Test Set Accuracy**:
  * Josephson Energy ($E_j$): **100.0%** (80/80 samples within $\le 5\%$ error).
  * Charging Energy ($E_c$): **96.2%** (77/80 samples within $\le 5\%$ error).
  * Joint Pass Rate: **96.25%**.
* **End-User Arbitrary Chip Validation**:
  * Evaluated across 3 distinct unseen transmon configurations (Standard, Large-Pad Low-Frequency, and Compact High-Frequency).
  * All 3 cases passed within the $5\%$ error threshold (observed relative errors: **$0.50\% - 3.25\%$**).
  * Surrogate inference achieved $\approx 200\text{ ms}$ per evaluation compared to $\approx 7\text{ s} - 9\text{ s}$ per 3D FEM Palace solve ($\approx 35\times$ speedup).

---

## 2. Dataset Partitioning & Sampling

A total of 400 physical samples were verified using Palace capacitance simulations, ensuring zero invalid or singular meshes. The dataset was split into training, validation, and holdout test partitions following a 70% / 10% / 20% stratified scheme:

| Partition | Sample Count | Percentage | File Path |
| :--- | :--- | :--- | :--- |
| **Complete Pool** | 400 | 100% | `run_400/training_data/active_learning_log.csv` |
| **Training Set** | 280 | 70% | `run_400/training_data/train_samples.csv` |
| **Validation Set** | 40 | 10% | `run_400/training_data/validation_samples.csv` |
| **Holdout Test Set** | 80 | 20% | `run_400/training_data/test_samples.csv` |

### Parameter Domain Coverage
* **Pad Width ($w$)**: $300.0\ \mu\text{m} \le w \le 600.0\ \mu\text{m}$
* **Pad Height ($h$)**: $20.0\ \mu\text{m} \le h \le 80.0\ \mu\text{m}$
* **Pad Gap ($g$)**: $10.0\ \mu\text{m} \le g \le 40.0\ \mu\text{m}$
* **Josephson Inductance ($L_j$)**: $7.0\text{ nH} \le L_j \le 14.0\text{ nH}$

---

## 3. Surrogate Model Training Dynamics

The surrogate employs a MeshGraphNet-inspired message-passing neural network (MPNN) architecture designed for electromagnetic geometry graphs:
* **Node Features**: Spatial coordinates & relative geometry dimensions with positional encodings.
* **Adjacency**: Physical electromagnetic coupling graph connecting transmon pads, pocket boundaries, readout couplers, and substrate ground planes.
* **Message Passing**: 3 interaction blocks with SiLU non-linearities and residual connections.
* **Readout**: Mean graph pooling with MC-Dropout (20 stochastic passes) for epistemic uncertainty estimation.

### Convergence Progression
* **Optimizer**: Adam ($\eta = 10^{-3}$, Cosine Annealing scheduler)
* **Early Stopping**: Patience = 20 epochs
* **Best Validation Epoch**: Epoch 47
* **Early Stop Triggered**: Epoch 67
* **Best Validation Loss (MSE)**: **0.0076**
* **Validation MAE**:
  * Josephson Energy ($E_j$): **$232.97\text{ MHz}$**
  * Charging Energy ($E_c$): **$10.23\text{ MHz}$**

Trained Model Artifact: `run_400/training_data/checkpoints/nemo_surrogate.mdlus`

---

## 4. Holdout Test Set Performance (80 Samples)

The trained model was evaluated against 80 completely unseen test geometries.

| Metric | Target / Threshold | Test Set Result | Pass Rate | Status |
| :--- | :--- | :--- | :--- | :--- |
| **$E_j$ Relative Error $\le 5\%$** | $5.0\%$ | **80 / 80 samples** | **100.0%** | **PASSED** |
| **$E_c$ Relative Error $\le 5\%$** | $5.0\%$ | **77 / 80 samples** | **96.2%** | **PASSED** |
| **Joint Accuracy ($E_j \ \& \ E_c \le 5\%$)** | $5.0\%$ | **77 / 80 samples** | **96.25%** | **PASSED** |
| **Mean Relative Error ($E_j$)** | - | **$0.94\%$** | - | Optimal |
| **Mean Relative Error ($E_c$)** | - | **$1.82\%$** | - | Optimal |

---

## 5. End-User Arbitrary Chip Validation (Surrogate vs. 3D Palace FEM)

To rigorously verify real-world generalization, 3 arbitrary chip geometries were generated across diverse operational regimes and tested simultaneously against live 3D AWS Palace FEM simulations.

### Comprehensive Comparison Table

| Metric | Case 1: Standard Medium | Case 2: Large-Pad Low-Freq | Case 3: Compact High-Freq |
| :--- | :--- | :--- | :--- |
| **Physical Geometry** | | | |
| - Pad Width ($w$) | $465.0\ \mu\text{m}$ | $540.0\ \mu\text{m}$ | $360.0\ \mu\text{m}$ |
| - Pad Height ($h$) | $48.0\ \mu\text{m}$ | $68.0\ \mu\text{m}$ | $32.0\ \mu\text{m}$ |
| - Pad Gap ($g$) | $26.0\ \mu\text{m}$ | $16.0\ \mu\text{m}$ | $34.0\ \mu\text{m}$ |
| - Inductance ($L_j$) | $9.80\text{ nH}$ | $12.20\text{ nH}$ | $7.40\text{ nH}$ |
| **Surrogate Prediction** | | | |
| - $E_j$ | $17139.3\text{ MHz}$ | $13465.0\text{ MHz}$ | $22240.3\text{ MHz}$ |
| - $E_c$ | $397.5\text{ MHz}$ | $282.5\text{ MHz}$ | $647.1\text{ MHz}$ |
| - $f_{01}$ (Qubit Freq) | $6.985\text{ GHz}$ | $5.234\text{ GHz}$ | $10.083\text{ GHz}$ |
| - Inference Latency | $383.5\text{ ms}$ | $204.4\text{ ms}$ | $206.5\text{ ms}$ |
| **Palace 3D FEM Simulation** | | | |
| - $E_j$ (Ground Truth) | $16679.7\text{ MHz}$ | $13398.5\text{ MHz}$ | $22089.4\text{ MHz}$ |
| - $E_c$ (Ground Truth) | $405.0\text{ MHz}$ | $273.6\text{ MHz}$ | $638.4\text{ MHz}$ |
| - $f_{01}$ (Ground Truth) | $6.946\text{ GHz}$ | $5.141\text{ GHz}$ | $9.983\text{ GHz}$ |
| - Simulation Latency | $8.96\text{ s}$ | $7.71\text{ s}$ | $6.95\text{ s}$ |
| **Discrepancy & Verification** | | | |
| - $E_j$ Relative Error | **$2.76\%$** | **$0.50\%$** | **$0.68\%$** |
| - $E_c$ Relative Error | **$1.84\%$** | **$3.25\%$** | **$1.37\%$** |
| - $f_{01}$ Frequency Error | **$0.56\%$** | **$1.79\%$** | **$1.01\%$** |
| - Margin Criteria ($\le 5.0\%$) | **PASSED** | **PASSED** | **PASSED** |
| - Acceleration Factor | **$23.4\times$** | **$37.7\times$** | **$33.7\times$** |

Full JSON validation manifest: `run_400/arbitrary_tests_summary.json`

---

## 6. How to Run Arbitrary Chip Inference

You can run direct inference on any arbitrary transmon chip using the Python snippet below:

```python
import numpy as np
from src.surrogate import PhysicsNeMoSurrogate

# Load the trained 400-sample surrogate
surrogate = PhysicsNeMoSurrogate(
    n_features=4,
    checkpoint_path="run_400/training_data/checkpoints/nemo_surrogate.mdlus",
    data_log_path="run_400/training_data/train_samples.csv"
)

# Define chip: [pad_width_um, pad_height_um, pad_gap_um, lj_Henries]
arbitrary_chip = np.array([[465.0, 48.0, 26.0, 9.8e-9]])

# Predict Hamiltonian parameters and epistemic uncertainty
predictions, uncertainty = surrogate.predict(arbitrary_chip)
ej_mhz, ec_mhz = predictions[0]
f01_ghz = (np.sqrt(8.0 * ej_mhz * ec_mhz) - ec_mhz) / 1000.0

print(f"Ej: {ej_mhz:.1f} MHz | Ec: {ec_mhz:.1f} MHz | f01: {f01_ghz:.3f} GHz (Uncertainty: {uncertainty[0]:.2f})")
```
