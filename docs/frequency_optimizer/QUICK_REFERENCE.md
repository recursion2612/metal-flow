# Frequency Optimizer Quick Reference

Surrogate-assisted 1D Coplanar Waveguide (CPW) / Resonator width optimizer for matching target resonant frequencies using **Qiskit Metal**, **SQDMetal**, and **AWS Palace Eigenmode Simulation**.

---

## Quick Start (Surrogate-Assisted Brent Optimizer)

```python
from Opt.frequency_optimiser import (
    optimize_resonator_width,
    print_optimization_summary,
    print_palace_samples,
    plot_optimization,
)

# Requires active Qiskit Metal design and SQDMetal Palace simulation objects
result = optimize_resonator_width(
    target_frequency=5.0e9,       # Target resonant frequency: 5.0 GHz
    initial_width="350um",        # Initial resonator width guess (supports "um", "mm", or meters)
    design=design,                # Qiskit Metal DesignPlanar object
    simulation=eigen_sim,         # SQDMetal PALACE_Eigenmode_Simulation object
    lower_bound="350um",          # Minimum allowed trace width
    upper_bound="650um",          # Maximum allowed trace width
    mode_index=0,                 # Fundamental eigenmode index (0 = fundamental)
    frequency_tolerance=1e6,      # 1 MHz frequency convergence tolerance
    width_tolerance=5e-3,         # Minimum step width change
    max_palace_calls=6,           # Maximum AWS Palace simulation calls budget
    max_brent_iterations=100,     # Maximum PCHIP surrogate Brent minimization iterations
)

# Output detailed summary and sample history
print_optimization_summary(result)
print_palace_samples(result)

# Display convergence curve (requires matplotlib)
plot_optimization(result)
```

---

## Result Dictionary Keys

```python
result = {
    "method": str,                     # Optimization algorithm descriptor
    "target_frequency": float,          # Desired resonant frequency (Hz)
    "final_cpw_width": float,          # Winning resonator trace width (meters)
    "final_frequency": float,          # Extracted eigenfrequency at winning width (Hz)
    "frequency_error": float,          # Absolute discrepancy |f_final - f_target| (Hz)
    "palace_calls": int,               # Total number of 3D FEM Palace simulations executed
    "converged": bool,                 # Whether error <= frequency_tolerance
    "sampled_widths": list[float],     # All physically evaluated widths (meters)
    "sampled_frequencies": list[float],# Extracted Palace eigenfrequencies for each width (Hz)
    "prediction_history": list,        # PCHIP surrogate predictions across iterations
    "lower_bound": float,              # Search domain minimum (meters)
    "upper_bound": float,              # Search domain maximum (meters)
    "frequency_tolerance": float,      # Frequency stopping criteria (Hz)
    "width_tolerance": float,          # Width step tolerance (meters)
}
```

---

## Core Functions & Helpers

| Function | Purpose | Input | Output |
| :--- | :--- | :--- | :--- |
| `optimize_resonator_width(...)` | Core PCHIP surrogate + Brent minimization loop | Design, simulation, target | `result` dict |
| `print_optimization_summary(result)` | Print formatted final metrics table | `result` dict | Console text |
| `print_palace_samples(result)` | Print iteration-by-iteration simulation history | `result` dict | Formatted table |
| `plot_optimization(result)` | Scatter plot of Palace solves + PCHIP interpolation | `result` dict | Matplotlib figure |
| `compare_frequencies_with_target(result)`| Per-iteration discrepancy analysis | `result` dict | List of dicts |
| `extract_palace_frequency(simulation)` | Parse Re{f} eigenmode table from Palace output | SQDMetal simulation | Frequency in Hz |
| `update_resonator_width(design, width)`| Adjust parameter and rebuild Qiskit Metal CAD | Design, width | Width in meters |

---

## Algorithm Workflow

```mermaid
flowchart TD
    A["Initial 3 Palace Samples (Bounds + Center)"] --> B["Build PCHIP Interpolator"]
    B --> C["Brent 1D Minimization (Cheap Surrogate)"]
    C --> D["Candidate Trace Width"]
    D --> E["AWS Palace Full-Wave Eigenmode Solve"]
    E --> F{"Error <= Tolerance OR Budget Reached?"}
    F -- No --> G["Add Sample & Rebuild PCHIP"]
    G --> C
    F -- Yes --> H["Optimal Design (Guaranteed Real Palace Point)"]
```

---

## Troubleshooting & Best Practices

| Problem | Cause | Solution |
| :--- | :--- | :--- |
| `palace: command not found` | Palace binary not on PATH | Add Spack or local Palace path to `$PATH` or pass `palace_dir` |
| `No module named 'qiskit_metal'` | Active Python lacks Qiskit Metal | Activate `.venv` (Python 3.11/3.12) |
| Non-convergence | Frequency tolerance too tight | Increase `frequency_tolerance` (e.g. 1 MHz to 5 MHz) or increase `max_palace_calls` |
| Out of search bounds | Target freq physically unachievable in width range | Widen `lower_bound` / `upper_bound` or adjust resonator length |
| Empty eigenmode table | Palace simulation failed or divergent mesh | Inspect solver logs in output directory for Gmsh mesh issues |
