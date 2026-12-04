# PhysicsNeMo Surrogate Modeling

The `train_surrogate.py` script trains a custom Graph Neural Network (GNN) surrogate model backed by **NVIDIA PhysicsNeMo**. The surrogate predicts qubit Hamiltonian parameters $[E_j, E_c]$, bypassing the computational cost of full finite-element simulations during genetic algorithm iterations.

---

## Model Architecture & Physics Transforms

The surrogate is implemented as a `MeshGraphNet`-style graph neural network inheriting from `physicsnemo.Module`:

```mermaid
flowchart LR
    A["Multi-Type Geometry + N_c"] --> B["PhysicsNeMo GNN (ln C_sigma) + MC-Dropout"]
    C["Josephson Inductance Lj"] --> D["Analytical Ej(Lj) [0 MHz Err]"]
    B --> E["Hamiltonian Energies (Ej, Ec in MHz) & Uncertainty sigma"]
    D --> E
```

### 1. Analytical $E_j$ + Capacitance-Only $C_\Sigma$ Formulation (`capacitance_c_sigma_v3`, Default)

$$
E_j(L_j) = \frac{\Phi_0^2}{4\pi^2 L_j h}, \qquad \hat{y}_{\text{cap}}(\mathbf{x}, N_c) = \mathcal{F}_\theta(\mathbf{x}_{\text{geom}}, N_c) = \ln \hat{C}_\Sigma, \qquad \hat{E}_c = \frac{e^2}{2 h \exp(\hat{y}_{\text{cap}})}
$$

- **Analytical Josephson Energy**: Because $E_j$ depends strictly on junction inductance $L_j$, `capacitance` mode evaluates $E_j$ analytically (`0.00 MHz` error) rather than wasting neural capacity regressing a hyperbola.
- **Coupler-Conditioned $\ln(C_\Sigma)$ GNN**: Strips $L_j$ from the geometric graph and appends coupler degree $N_c$ (`num_connections`), training `MeshGraphNet` to predict effective shunt capacitance $\ln(C_\Sigma)$ in $\text{fF}$ before converting analytically to $\hat{E}_c$.
- **Backward Compatibility (`--prediction-mode direct`)**: Supports loading legacy `typed_parameter_nodes_dropout_v2` checkpoints using log-space $\ln(L_j)$ and $\ln(E_j)$ scaling.

### 2. Physical Relationship Graph Architecture (4-Node & Extended Multi-Type Modes)
Scalar geometry parameters and coupler degree are mapped into dense or physical electromagnetic interaction graphs across all three transmon families:
- **4-Node Geometric + Coupler Graph**: Connects the 3 primary geometry dimensions (`pad_*` for Pocket, `cross_*` for Grounded Xmon, `rad_*`/`gap` for Circular Concentric) directly to the coupler-degree node $N_c$ ($K_4$ graph) to capture multi-pad shunting capacitance.
- **Extended 10-Parameter EM Graph (`--extended-params`)**: Supported across all three types (`pocket`, `grounded`, and `circular`), adding substrate thickness (`chip.size_z`), enclosure window, and coupler/claw geometry dimensions.

### 3. Monte Carlo Dropout Uncertainty
Dropout layers ($p=0.10$) remain enabled across $T=20$ stochastic forward passes during inference to quantify predictive variance:

$$
\bar{E}_c = \frac{1}{T}\sum_{t=1}^{T}\hat{E}_c^{(t)}, \qquad \sigma_{E_c}(\mathbf{x}) = \sqrt{\frac{1}{T}\sum_{t=1}^{T}\!\left(\hat{E}_c^{(t)} - \bar{E}_c\right)^2}
$$

### 4. Validation-Based Early Stopping
Training monitors validation loss and terminates when improvement plateaus (default patience: 200 epochs). The checkpoint with the lowest validation loss is restored before saving.

---

## Validation & Multi-Type Benchmarks

For comprehensive validation of surrogate accuracy against live 3D AWS Palace FEM simulations, refer to:
- [`docs/TEST_REPORT.md`](TEST_REPORT.md): Latest `v3` strict holdout benchmarks across **1,240 AWS Palace FEM runs** (`pocket` 1,000-bed: $0.93\%$ mean / $3.34\%$ max $E_c$ err, $94.5\% \le 2\%$, $R^2=0.9971$; `grounded` 120: $0.68\%$ mean err, $100\% \le 2\%$; `circular` 120: $1.11\%$ mean err, $91.7\% \le 2\%$), 9-qubit single-solve $L_j$ calibration, and 2-qubit planar patch crosstalk checks.
- [`VALIDATION_REPORT.md`](../VALIDATION_REPORT.md): 400-sample `pocket` baseline ($100.0\%$ $E_j$ accuracy, $96.2\%$ $E_c$ accuracy $\le 5\%$) plus live 3D AWS Palace validation on unseen arbitrary chip geometries.

---

## Training Execution

Train the surrogate on the 70% partition and evaluate on the 20% holdout test partition:

```bash
python train_surrogate.py \
    --data-log training_run/training_data/train_samples.csv \
    --test-log training_run/training_data/test_samples.csv \
    --checkpoint training_run/training_data/checkpoints/nemo_surrogate.mdlus \
    --epochs 2000 \
    --early-stopping-patience 200 \
    --evaluation-output training_run/training_data/checkpoints/training_evaluation.json
```

### CLI Arguments

| Flag | Default | Description |
| :--- | :---: | :--- |
| `--transmon-type` | `pocket` | Transmon family (`pocket`, `grounded`, `circular`) validating dataset & checkpoint compatibility. |
| `--prediction-mode` | `capacitance` | Formulation: analytical $E_j(L_j)$ + PhysicsNeMo $\ln(C_\Sigma)$ (`capacitance`) or direct `[ln(Ej), Ec]` (`direct`). |
| `--n-features` | `4` | Number of input design parameters (`4` standard or `10` extended graph). |
| `--data-log` | `active_learning_log.csv` | Input training CSV containing measured samples (supports multiple files). |
| `--test-log` | `None` | Independent test CSV evaluated strictly post-training. |
| `--checkpoint` | `nemo_surrogate.mdlus` | Destination path for trained model weights. |
| `--epochs` | `2000` | Maximum number of training epochs. |
| `--early-stopping-patience` | `200` | Epochs without validation improvement before early stopping. |
| `--validation-split` | `0.2` | Fraction reserved internally if evaluating a single CSV. |
| `--accuracy-tolerance-percent`| `5.0` | Relative error tolerance threshold for accuracy score. |
| `--evaluation-output` | `None` | JSON file destination for complete metric report. |
| `--auto-check-old-samples` | `True` | Search standard directories for existing runs to merge into training. |
| `--no-auto-check-old-samples`| `False` | Disable automatic search for older sample runs. |
| `--include-old-samples` | `[]` | Additional directories or CSVs to merge into training dataset. |
| `--consolidated-output` | `None` | Destination path to save the merged, deduplicated training dataset. |
| `--test-output` | `None` | JSON destination for independent test partition evaluation report. |

---

## Checkpoint Artifacts

Upon completion, `train_surrogate.py` writes three complementary artifacts:

```text
training_data/checkpoints/
├── nemo_surrogate.mdlus             # PhysicsNeMo model architecture and weights
├── nemo_surrogate.state.pt          # Normalization bounds, optimizer state, and version tag
└── training_evaluation.json         # Comprehensive metrics report
```

### Evaluation Report Format

`training_evaluation.json` contains quantitative validation and test metrics:

```json
{
  "status": "trained",
  "transmon_type": "grounded",
  "prediction_mode": "capacitance",
  "model_version": "capacitance_c_sigma_v3",
  "sample_count": 96,
  "training_samples": 84,
  "validation_samples": 12,
  "validation_metrics": {
    "ej_mae_mhz": 0.0,
    "ec_mae_mhz": 3.75,
    "ej_accuracy_percent": 100.0,
    "ec_accuracy_percent": 91.7,
    "ec_f1": 1.0
  },
  "independent_test": {
    "sample_count": 24,
    "ej_mae_mhz": 0.0,
    "ec_mae_mhz": 2.77,
    "ej_accuracy_percent": 100.0,
    "ec_accuracy_percent": 100.0,
    "ec_f1": 1.0
  }
}
```
