# Sample Generation & Design Exploration

The `generate_samples.py` script automates parametric exploration of the transmon qubit design space, generating geometries, meshing them in Gmsh, running AWS Palace simulations, and writing partitioned training datasets.

---

## 4-Parameter Multi-Type Design Spaces

The pipeline explores continuous geometric and circuit variables tailored to the selected `--transmon-type` (`pocket`, `grounded`, `circular`, or `auto` resolved via `--num-connections`):

### 1. Floating Pocket (`pocket`, 4–6 connections)
| Index | Parameter Key | Description | Range | Unit |
| :---: | :--- | :--- | :---: | :---: |
| 0 | `Q1.pad_width` | Transmon capacitor pad width | 300.0 to 600.0 | µm |
| 1 | `Q1.pad_height` | Transmon capacitor pad height | 20.0 to 80.0 | µm |
| 2 | `Q1.pad_gap` | Gap between pads | 10.0 to 40.0 | µm |
| 3 | `lj` | Josephson junction linear inductance | 6.0 to 14.0 | nH |

### 2. Grounded Xmon (`grounded`, 2–3 connections)
| Index | Parameter Key | Description | Range | Unit |
| :---: | :--- | :--- | :---: | :---: |
| 0 | `Q1.cross_width` | Cross arm metallization width | 15.0 to 35.0 | µm |
| 1 | `Q1.cross_length` | Cross arm total span length | 100.0 to 240.0 | µm |
| 2 | `Q1.cross_gap` | Gap from cross arm to ground plane | 12.0 to 36.0 | µm |
| 3 | `lj` | Josephson junction linear inductance | 6.0 to 14.0 | nH |

### 3. Circular Concentric (`circular`, 0–1 connections)
| Index | Parameter Key | Description | Range | Unit |
| :---: | :--- | :--- | :---: | :---: |
| 0 | `Q1.rad_o` | Outer ring radius | 200.0 to 320.0 | µm |
| 1 | `Q1.rad_i` | Inner island radius | 70.0 to 130.0 | µm |
| 2 | `Q1.gap` | Annular gap width | 15.0 to 45.0 | µm |
| 3 | `lj` | Josephson junction linear inductance | 6.0 to 14.0 | nH |

Target Hamiltonian energies derived from Maxwell capacitance $\mathbf{C}_{\text{Max}}$ and junction inductance $L_j$:

$$
E_j = \frac{\Phi_0^2}{4\pi^2 L_j h}, \qquad E_c = \frac{e^2}{2 C_\Sigma h}, \qquad C_\Sigma^{\text{float}} = |C_{12}| + \frac{C_{1\Sigma} C_{2\Sigma}}{C_{1\Sigma} + C_{2\Sigma}}, \qquad C_\Sigma^{\text{gnd}} = \max_{i \ge 1} |C_{ii}|
$$

---

## Sampling Techniques

### 1. Randomized Latin Hypercube Sampling (LHS)
To ensure optimal space-filling properties across the 4-dimensional hypercube, samples are selected using Latin Hypercube Sampling. Each dimension is divided into $N$ equal-probability strata, ensuring uniform marginal coverage without clustering.

```bash
python generate_samples.py --output-root run_01 --samples 150
```

### 2. Randomized Entropy Seeds
By default, each invocation draws fresh entropy from NumPy's `SeedSequence` to produce distinct sample plans. For deterministic reproduction, pass an integer seed:

```bash
python generate_samples.py --output-root run_01 --samples 150 --seed 42
```

### 3. Boundary Corner Sampling
To prevent surrogate extrapolation errors when the Genetic Algorithm searches parameter boundaries, pass `--include-boundary-points`. This replaces the first 16 samples ($2^4$) with every permutation of minimum and maximum parameter bounds:

```bash
python generate_samples.py --output-root run_01 --samples 150 --include-boundary-points
```

### 4. Verified Sample Pooling
When previously computed and verified Palace 3D FEM runs exist (e.g. from prior sweeps or benchmark archives), pass `--sample-pool` to uniformly subsample $N$ verified samples directly from the pool:

```bash
python generate_samples.py --output-root run_400 --samples 400 --sample-pool
```
This loads and deduplicates samples across previous runs, extracts a stratified sample set instantly, and skips redundant numerical FEM solving while preserving authentic Palace capacitance results.

### 5. Sample Reuse & Caching
By default, `generate_samples.py` inspects standard directories (`run_*/`, `training_run/`, `results*.zip`) to discover existing simulation samples (`--auto-check-old-samples`, default `True`). If a sampled geometry matches a previously verified simulation within numerical tolerance, the result is reused directly without re-running the solver (`--reuse-existing-samples`, default `True`). Pass `--no-auto-check-old-samples` or `--no-reuse-existing-samples` to enforce fresh solves.

---

## Automated 70/10/20 Partitioning

The generator automatically divides collected samples into three distinct CSV datasets:
- **Training Set (70%)**: Used for fitting surrogate model weights.
- **Validation Set (10%)**: Used for monitoring loss and triggering early stopping.
- **Test Set (20%)**: Held out untouched for final independent model evaluation.

Holdout sample counts are rounded up using `ceil`, and remaining samples are assigned to training. For 150 samples, this produces exactly:
- `105` training samples
- `15` validation samples
- `30` test samples

Custom percentage overrides:
```bash
python generate_samples.py \
    --output-root run_01 \
    --samples 150 \
    --training-percent 70 \
    --validation-percent 10 \
    --test-percent 20
```

---

## Output Files

The generator writes structured data under the designated output directory:

```text
<output-root>/
├── run_metadata.json                          # Audit log (timestamp, git SHA, seed, python version)
├── training_data/
│   ├── active_learning_log.csv                # Complete consolidated dataset
│   ├── sample_splits.csv                      # Manifest recording split assignment per sample
│   ├── train_samples.csv                      # 70% training partition
│   ├── validation_samples.csv                 # 10% validation partition
│   └── test_samples.csv                       # 20% independent test partition
└── data/
    └── palace_runs/
        └── sample_0000/
            ├── sample_0000.msh                # Gmsh 3D conformal mesh
            ├── sample_0000.json               # Palace configuration
            ├── palace.stdout.log              # Solver stdout log
            └── outputFiles/
                ├── terminal-C.csv             # Extracted Maxwell capacitance matrix
                └── out.log                    # Iterative PCG convergence log
```

Transient 3D Paraview field data (`.vtu`) is automatically pruned after capacitance extraction to conserve disk space. To retain visualization fields, pass `--keep-visualization`.

---

## CLI Arguments Reference

| Flag | Default | Description |
| :--- | :---: | :--- |
| `--output-root` | `training_run` | Destination directory for sample files and partitions. |
| `--transmon-type` | `auto` | Transmon family: `pocket`, `grounded`, `circular`, or `auto` (selects by `--num-connections`). |
| `--num-connections` | `4` | Coupler/bus count used when `--transmon-type auto` (`0-1` circular, `2-3` grounded, `4-6` pocket). |
| `--connections-sweep` | `None` | Comma-separated coupler counts cycled across generated samples (e.g. `1,4,5,6` or `2,3`), recording `num_connections` for coupler-conditioned surrogates. |
| `--extended-params` | `False` | Sample over the extended 10-parameter design space (`pocket`, `grounded`, or `circular`). |
| `--samples` | `12` | Total number of parametric samples to generate. |
| `--seed` | `None` | Random seed for deterministic LHS sampling (omitted = fresh entropy). |
| `--training-percent` | `70.0` | Percentage allocated to training dataset. |
| `--validation-percent` | `10.0` | Percentage allocated to validation dataset. |
| `--test-percent` | `20.0` | Percentage allocated to independent holdout test dataset. |
| `--include-boundary-points` | `False` | Pin $2^4=16$ boundary corner points to prevent extrapolation. |
| `--sample-pool` | `False` | Subsample N verified samples directly from existing simulation pool. |
| `--auto-check-old-samples` | `True` | Search standard directories for existing samples to reuse. |
| `--no-auto-check-old-samples`| `False` | Disable automatic discovery of prior sample runs. |
| `--reuse-existing-samples` | `True` | Reuse simulation results if a sampled geometry was already simulated. |
| `--no-reuse-existing-samples`| `False` | Force re-simulation of all sampled points. |
| `--include-old-samples` | `[]` | Explicit directory or CSV paths of prior sample runs to include. |
| `--keep-visualization` | `False` | Retain 3D field meshes (`.vtu`) post-solve. |
| `--mpi-procs` | auto | Number of OpenMPI processes for Palace (defaults to 90% CPU limit). |
| `--palace-bin` | system | Path to AWS Palace executable binary. |
