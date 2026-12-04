# Genetic Algorithm Optimization

The `optimize.py` script executes a real-valued Genetic Algorithm (GA) to discover transmon qubit geometry and circuit parameters that match target Hamiltonian energy levels ($E_j^{\text{target}}, E_c^{\text{target}}$).

---

## Objective Function

Candidates are scored using a normalized quadratic relative-error cost function:

$$
\text{Cost}(x) = \left(\frac{\hat{E}_j(x) - E_j^{\text{target}}}{E_j^{\text{target}}}\right)^2 + \left(\frac{\hat{E}_c(x) - E_c^{\text{target}}}{E_c^{\text{target}}}\right)^2
$$

Where $\hat{E}_j$ and $\hat{E}_c$ are predicted in real time by the frozen PhysicsNeMo surrogate. Inverse cQED synthesis, single-solve Palace calibration, and multi-qubit $ZZ$ avoidance use the analytical relations:

$$
E_j^* = \frac{(f_Q^* + E_c^*)^2}{8 E_c^*}, \qquad L_j^* = \frac{\Phi_0^2}{4\pi^2 h E_j^*}, \qquad T_1^{\text{Purcell}} \approx \frac{(\omega_r^2 - \omega_q^2)^2}{4 \kappa g^2 \omega_q^2}, \qquad \zeta_{ZZ} = 2J^2\!\left(\frac{1}{\Delta_{uv} - \alpha_v} - \frac{1}{\Delta_{uv} + \alpha_u}\right)
$$

The global optimum is $\text{Cost}=0$.

---

## Genetic Operators

The optimization engine uses real-valued continuous genetic operators:

1. **Tournament Selection**: Chooses the fittest individual among 3 randomly selected candidates.
2. **Elitism**: Clones the top 2 fittest candidates directly into the next generation without modification.
3. **Simulated Binary Crossover (SBX)**: Recombines parent parameters continuously with distribution index $\eta_c=15.0$.
4. **Polynomial Mutation**: Applies continuous perturbation with distribution index $\eta_m=20.0$ and mutation probability $p_m = 1/D$ per gene (`0.25` in 4D, `0.10` in 10D, or custom `mutation_rate`). Children are strictly clipped to fabrication bounds.

```mermaid
flowchart LR
    A["Population Candidates"] --> B["PhysicsNeMo v3 Cost + Constraints"]
    B --> C["Palace Elites / Active Learning"]
    C --> D["SBX Selection & Poly Mutation"]
    D --> E["Next Generation"]
    C -.->|"Converged (<= Tol)"| F["1-Solve Palace Lj Calibration & Layout"]
```

---

## Execution Modes

### Mode 1: Full Optimization with Live Palace Simulation (Default)

Evaluates the population with the surrogate, simulates the best ranking candidate(s) using AWS Palace after every generation, passes them as elites to the next iteration, and validates the final winning design:

```bash
python optimize.py \
    --output-root optimization_run \
    --model-checkpoint training_run/training_data/checkpoints/nemo_surrogate.mdlus \
    --model-data-log training_run/training_data/train_samples.csv \
    --population 100 \
    --generations 20 \
    --palace-bin "$PALACE_BIN"
```

### Mode 2: Surrogate-Only Optimization (`--no-palace`)

Evaluates all GA candidates strictly using the neural surrogate without running external finite-element simulations (useful for rapid testing or offline exploration):

```bash
python optimize.py \
    --output-root optimization_run \
    --model-checkpoint training_run/training_data/checkpoints/nemo_surrogate.mdlus \
    --model-data-log training_run/training_data/train_samples.csv \
    --population 100 \
    --generations 20 \
    --no-palace
```

### Mode 3: Inverse Design Mode with Multi-Objective Selection

Synthesizes chip geometry directly from high-level circuit specifications:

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

### Mode 4: Extended 10-Parameter Graph Optimization (`--extended-params`)

Optimizes over the expanded 10-node physical electromagnetic graph, jointly adjusting transmon pads, pocket boundary margins, readout coupler dimensions, and dielectric substrate thickness:

```bash
python optimize.py \
    --output-root optimization_run \
    --transmon-type grounded \
    --model-checkpoint training_run_grounded/training_data/checkpoints/nemo_surrogate.mdlus \
    --model-data-log training_run_grounded/training_data/train_samples.csv \
    --extended-params \
    --fq "4.5 GHz" \
    --alpha "220 MHz"
```

### High-Level Python API (`optimize_design`)

The pipeline can also be called programmatically via Python:

```python
from pipeline import optimize_design

design = optimize_design(
    params_dict={"fQ": "4.5 GHz", "alpha": "220 MHz", "g": "15 MHz"},
    selection={"T1": ">100us", "ratio": ">50, <100"},
    include_readout_pad=True,
    output_dir="optimization_run"
)

print("Synthesized Geometry:", design["best_parameters"])
print("Achieved Frequency:", design["achieved_cQED_metrics"]["fQ_GHz"], "GHz")
print("Purcell Coherence T1:", design["achieved_cQED_metrics"]["purcell_T1_us"], "us")
```

---

## CLI Options Reference

| Argument | Default | Description |
| :--- | :---: | :--- |
| `--output-root` | `run_01` | Destination directory for results and logs |
| `--transmon-type` | `auto` | Transmon topology (`pocket`, `grounded`, `circular`, or `auto`) |
| `--num-connections` | `None` | Connection count for `auto` transmon selection (`0-1` circular, `2-3` grounded, `4-6` pocket) |
| `--num-qubits` | `1` | Optimize a single qubit (`1`) or multi-qubit non-colliding chip (`2..9`) |
| `--connections` | `None` | Comma-separated per-qubit connection counts (e.g. `1,2,2,3,4,3,2,2,1`) |
| `--target-frequencies` | `None` | Comma-separated distinct target frequencies in GHz |
| `--min-detuning-mhz` | `60.0` | Minimum required pairwise frequency detuning $\Delta f$ between chip qubits |
| `--auto-resolve-collisions` | `True` | Automatically shift target frequencies if collisions are detected post-optimization |
| `--palace-calibrate` | `False` | Run one live AWS Palace solve per qubit in multi-qubit mode to analytically calibrate $L_j$ against true $E_{c,\text{FEM}}$ |
| `--active-learning-rounds` | `0` | Number of MC-Dropout uncertainty-guided Palace refinement rounds per qubit |
| `--population` | `100` | Number of candidate designs per GA generation |
| `--generations` | `20` | Maximum generation budget ceiling |
| `--target-tolerance` | `0.05` | Relative error threshold (5%) for early convergence |
| `--ej-target` | `20000.0` | Target Josephson energy $E_j$ in MHz (direct mode) |
| `--ec-target` | `320.0` | Target charging energy $E_c$ in MHz (direct mode) |
| `--use-palace` | `True` | Simulate best elites each generation with Palace and evaluate final winner |
| `--no-palace` | `False` | Disable live Palace solves (surrogate scoring only) |
| `--palace-elites` | `1` | Number of top candidates simulated with Palace per generation |
| `--extended-params` | `False` | Optimize over 10-parameter electromagnetic relationship graph |
| `--include-readout-pad` | `True` | Include readout coupler connection pad in layout |
| `--fq` | `None` | Target qubit transition frequency (e.g., `'4.5 GHz'`) |
| `--alpha` | `None` | Target anharmonicity (e.g., `'220 MHz'`) |
| `--coupling-g` | `None` | Target coupling rate $g$ to readout/bus (e.g., `'15 MHz'`) |
| `--selection-t1` | `>100us` | Minimum Purcell $T_1$ coherence filter |
| `--selection-ratio` | `>50, <100` | Transmon $E_j/E_c$ ratio filter |

---

## Variable Generations & Simultaneous Cleanup

1. **Variable Generations (Target Convergence)**:
   - The `--generations` argument (default: `20`) serves as a maximum budget ceiling.
   - At each generation, the best candidate is evaluated against target Hamiltonian parameters ($E_j^{\text{target}}, E_c^{\text{target}}$).
   - If the relative error of both parameters is within the tolerance threshold (default: `--target-tolerance 0.05` = 5%) and the transmon regime condition ($E_j / E_c \ge 40$) is satisfied, the algorithm terminates early.
2. **Simultaneous Generation Cleanup**:
   - Intermediate generation checkpoints (`generation_XX.json`) and previous transient data are deleted simultaneously each time the GA advances to a new generation.
   - Any stale Palace simulation folders are automatically pruned before final validation, keeping disk usage zero.

---

## Output Manifest

Results are written to `<output-root>/optimization_result.json`:

```json
{
  "transmon_type": "pocket",
  "num_connections": 1,
  "best_parameters": {
    "Q1.pad_width": 444.82,
    "Q1.pad_height": 78.96,
    "Q1.pad_gap": 11.05,
    "lj": 1.314e-08
  },
  "best_metrics_mhz": {
    "Ej": 12437.41,
    "Ec": 277.87
  },
  "predicted_metrics_mhz": {
    "Ej": 12437.41,
    "Ec": 275.32
  },
  "target_metrics_mhz": {
    "Ej": 12445.71,
    "Ec": 280.0
  },
  "relative_error": {
    "Ej": 0.00067,
    "Ec": 0.00762,
    "max_error": 0.00762
  },
  "converged_within_tolerance": true,
  "target_tolerance": 0.02,
  "generations_completed": 5,
  "max_generations": 15,
  "population_size": 100,
  "best_cost": 0.01419,
  "result_source": "Palace validation of frozen surrogate-selected design"
}
```
