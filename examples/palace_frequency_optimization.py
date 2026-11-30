#!/usr/bin/env python3
"""
Example script: Frequency Optimization with AWS Palace Integration

This script demonstrates how to tune resonator trace widths to match
a target eigenmode frequency using the surrogate-assisted Brent optimizer.

Usage:
    python3 palace_optimization_example.py
"""

import sys
from pathlib import Path
import numpy as np

# Add repository root directory to path for imports
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from Opt.frequency_optimiser import (
    optimize_resonator_width,
    print_optimization_summary,
    print_palace_samples,
    plot_optimization,
    compare_frequencies_with_target,
    brent_minimize,
    build_surrogate,
)


def run_standalone_surrogate_demonstration():
    """
    Demonstration 1: Mathematical workflow of PCHIP + Brent optimization
    (Does not require live Qiskit Metal or Palace installation)
    """
    print("\n" + "=" * 80)
    print("DEMO 1: Surrogate-Assisted Brent Optimization Engine")
    print("=" * 80)

    target_freq = 5.0e9  # 5.0 GHz target
    w_min, w_max = 350e-6, 650e-6

    # Analytical toy function simulating inverse frequency relation: f(w) ~ k / sqrt(w)
    def toy_physical_frequency(w):
        # 350 um -> ~5.5 GHz, 650 um -> ~4.5 GHz
        return 5.5e9 - (w - 350e-6) * (1.0e9 / (300e-6))

    print(f"Target Frequency : {target_freq / 1e9:.3f} GHz")
    print(f"Search Bounds    : {w_min*1e6:.1f} µm to {w_max*1e6:.1f} µm")

    # Initial 3 samples
    initial_widths = [w_min, (w_min + w_max) / 2.0, w_max]
    initial_freqs = [toy_physical_frequency(w) for w in initial_widths]

    samples = list(zip(initial_widths, initial_freqs))
    print(f"\nInitial samples: {len(samples)} physical seed points")

    for i in range(4):
        pchip = build_surrogate(samples)
        cost_fn = lambda w: abs(pchip(w) - target_freq)
        w_opt, f_err = brent_minimize(cost_fn, w_min, w_max, max_iterations=50)

        f_real = toy_physical_frequency(w_opt)
        samples.append((w_opt, f_real))
        err_mhz = abs(f_real - target_freq) / 1e6
        print(f"  Step {i+1}: Proposed width = {w_opt*1e6:.3f} µm | Simulated freq = {f_real/1e9:.6f} GHz | Error = {err_mhz:.4f} MHz")
        if err_mhz < 0.1:
            print("  ✓ Converged within tolerance!")
            break

    result = {
        "method": "Surrogate-Assisted Brent (PCHIP + Brent)",
        "target_frequency": target_freq,
        "final_cpw_width": samples[-1][0],
        "final_frequency": samples[-1][1],
        "frequency_error": abs(samples[-1][1] - target_freq),
        "palace_calls": len(samples),
        "converged": True,
        "sampled_widths": [s[0] for s in samples],
        "sampled_frequencies": [s[1] for s in samples],
    }

    print_optimization_summary(result)
    print_palace_samples(result)


def run_full_qiskit_palace_workflow():
    """
    Demonstration 2: Full Qiskit Metal + SQDMetal + AWS Palace optimization workflow
    """
    print("\n" + "=" * 80)
    print("DEMO 2: Live Qiskit Metal + AWS Palace Optimization Workflow")
    print("=" * 80)

    try:
        import qiskit_metal as metal
        from SQDMetal.PALACE.Eigenmode_Simulation import PALACE_Eigenmode_Simulation
    except ImportError as e:
        print(f"Note: Qiskit Metal or SQDMetal not in current environment: {e}")
        print("To run live Palace simulation, execute inside the quantum development virtualenv:")
        print("  source ../quantum_design_env/.venv/bin/activate")
        return

    # 1. Initialize design
    design = metal.designs.DesignPlanar()
    # (Populate components here)

    # 2. Configure Palace simulation
    sim_dir = REPO_ROOT / "sims" / "qubit-cavity-eig-test"
    eigen_sim = PALACE_Eigenmode_Simulation(
        name="qubit-cavity-eig-test",
        metal_design=design,
        sim_parent_directory=str(sim_dir)
    )

    # 3. Run optimization
    result = optimize_resonator_width(
        target_frequency=5.0e9,
        initial_width="350um",
        design=design,
        simulation=eigen_sim,
        lower_bound="350um",
        upper_bound="650um",
        mode_index=0,
        frequency_tolerance=1e6,
        width_tolerance=5e-3,
        max_palace_calls=6,
    )

    print_optimization_summary(result)
    print_palace_samples(result)


if __name__ == "__main__":
    run_standalone_surrogate_demonstration()
    run_full_qiskit_palace_workflow()
