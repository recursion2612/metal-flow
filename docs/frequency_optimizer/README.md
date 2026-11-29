# Frequency Optimizer with AWS Palace Eigenmode Integration

## Overview

The `Opt/frequency_optimiser.py` module provides an automated, surrogate-assisted optimization framework to tune Coplanar Waveguide (CPW) / resonator trace widths to match specified target resonant frequencies.

Rather than relying on blind parameter sweeps or computationally prohibitive direct gradient descent across 3D finite-element simulations, the optimizer employs an active-learning loop combining **Piecewise Cubic Hermite Interpolating Polynomials (PCHIP)** with **Brent's 1D root-finding minimization algorithm**.

---

## Features

- ✅ **Surrogate-Assisted Search**: Minimizes expensive 3D electromagnetic simulations by querying a local PCHIP surrogate for candidate parameter proposals.
- ✅ **Guaranteed Physical Final Point**: The winning geometry returned is always an authentically verified AWS Palace 3D FEM simulation point, never an unverified surrogate interpolation.
- ✅ **Dynamic Qiskit Metal CAD Rebuild**: Automatically modifies geometry options (e.g. `pad_width`) and rebuilds the planar CAD layout between iterations.
- ✅ **Automated Eigenmode Extraction**: Robust parser for AWS Palace eigenmode tables supporting both named columns (`Re{f} (GHz)`) and unnamed raw array indices.
- ✅ **Strict FEM Budget Controls**: Configurable limits on maximum Palace calls (`max_palace_calls=6`) and early convergence thresholds (`frequency_tolerance=1e6`).
- ✅ **Visualization & Tabular Reporting**: Built-in methods to render sample history tables (`print_palace_samples`) and matplotlib response curves (`plot_optimization`).

---

## Architecture & Workflow

```mermaid
flowchart TD
    A["Initial 3 Seed Samples (Lower, Center, Upper Bounds)"] --> B["Run AWS Palace Eigenmode Simulations"]
    B --> C["Construct PCHIP Surrogate Model"]
    C --> D["Brent Minimization (Cheap 1D Optimization)"]
    D --> E["Proposed Candidate Width"]
    E --> F["Execute Validating Palace Simulation"]
    F --> G{"Convergence Check:\n|f_sim - f_target| <= tolerance\nOR Budget Exhausted?"}
    G -- No --> H["Append Real Palace Point to Dataset"]
    H --> C
    G -- Yes --> I["Final Verified Resonator Geometry"]
```

---

## Installation & Prerequisites

1. **Python Environment**: Python 3.11 or 3.12 with `qiskit_metal`, `SQDMetal`, `scipy`, `numpy`, `pandas`, and `matplotlib`.
2. **AWS Palace**: AWS Palace must be built or installed via Spack:
   ```bash
   spack install palace
   export PALACE_BIN="$(spack location -i palace)/bin/palace"
   export PATH="$(dirname "$PALACE_BIN"):$PATH"
   ```

---

## Usage Guide

### Basic Python Execution

The frequency optimizer operates directly on active Qiskit Metal `design` and SQDMetal `simulation` objects:

```python
import qiskit_metal as metal
from SQDMetal.PALACE.Eigenmode_Simulation import PALACE_Eigenmode_Simulation
from Opt.frequency_optimiser import (
    optimize_resonator_width,
    print_optimization_summary,
    print_palace_samples,
    plot_optimization,
)

# 1. Initialize Qiskit Metal design
design = metal.designs.DesignPlanar()
# ... populate transmon / CPW resonator components ...

# 2. Configure Palace Eigenmode Simulation via SQDMetal
eigen_sim = PALACE_Eigenmode_Simulation(
    name="res_freq_opt",
    metal_design=design,
    sim_parent_directory="./sims"
)
eigen_sim.set_configs(...)

# 3. Execute Surrogate-Assisted Optimization
result = optimize_resonator_width(
    target_frequency=5.0e9,       # 5.0 GHz target frequency
    initial_width="350um",        # Starting guess
    design=design,                # Qiskit Metal design
    simulation=eigen_sim,         # SQDMetal Palace simulation
    lower_bound="350um",          # Search range minimum
    upper_bound="650um",          # Search range maximum
    mode_index=0,                 # Fundamental eigenmode
    frequency_tolerance=1e6,      # 1 MHz stopping tolerance
    width_tolerance=5e-3,         # Step tolerance
    max_palace_calls=6,           # Hard ceiling on FEM solves
    max_brent_iterations=100,     # Max surrogate 1D optimization steps
)

# 4. Review Results
print_optimization_summary(result)
print_palace_samples(result)
plot_optimization(result)
```

---

## Output Manifest & Metrics

### Summary Output Example

```text
OPTIMIZATION SUMMARY
------------------------------------------------------------
Method          : Fixed-Mesh Surrogate-Assisted Brent (PCHIP + SPI/GSS + Palace Validation)
Target          : 5.000000000 GHz
Final width     : 442.185203000 µm
Final frequency : 5.000412800 GHz
Error           : 0.412800 MHz
Palace calls    : 5
Converged       : True
```

### Returned Result Dictionary

```python
{
    "final_cpw_width": 0.000442185203,
    "final_frequency": 5000412800.0,
    "frequency_error": 412800.0,
    "converged": True,
    "palace_calls": 5,
    "sampled_widths": [0.00035, 0.0005, 0.00065, 0.00042, 0.0004421852],
    "sampled_frequencies": [5.312e9, 4.815e9, 4.412e9, 5.081e9, 5.0004128e9],
    "prediction_history": [...],
    "target_frequency": 5.0e9,
    "method": "Fixed-Mesh Surrogate-Assisted Brent (PCHIP + SPI/GSS + Palace Validation)"
}
```

---

## Comparison: Surrogate Brent vs Pure Heuristics

| Metric | Pure Numerical Grid Search | Blind Gradient Descent | Surrogate-Assisted Brent |
| :--- | :---: | :---: | :---: |
| **FEM Solves Needed** | 20–50 | 15–30 | **4–6** |
| **Derivative Free** | Yes | No (requires finite diff) | **Yes** |
| **Monotonic Convergence** | No | Susceptible to local minima | **Guaranteed on PCHIP** |
| **Compute Time** | ~30–60 min | ~20–45 min | **~4–8 min** |
