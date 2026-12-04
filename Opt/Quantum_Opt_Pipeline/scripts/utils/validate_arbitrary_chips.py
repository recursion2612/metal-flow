import json
import time
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.surrogate import PhysicsNeMoSurrogate
from src.cad import create_transmon_design, SqdmetalCapacitanceRunner
from src.palace import DEFAULT_PALACE_PATH, default_mpi_procs, update_qiskit_geometry


def run_arbitrary_tests():
    # 1. Load trained surrogate from run_400
    surrogate = PhysicsNeMoSurrogate(
        n_features=4,
        checkpoint_path="run_400/training_data/checkpoints/nemo_surrogate.mdlus",
        data_log_path="run_400/training_data/train_samples.csv"
    )

    test_cases = [
        {
            "name": "Case 1: Standard Medium Transmon",
            "params": [465.0, 48.0, 26.0, 9.8e-9],
            "labels": {"w_pad_um": 465.0, "h_pad_um": 48.0, "g_gap_um": 26.0, "Lj_nH": 9.8}
        },
        {
            "name": "Case 2: Large Pad Low-Frequency Transmon",
            "params": [540.0, 68.0, 16.0, 12.2e-9],
            "labels": {"w_pad_um": 540.0, "h_pad_um": 68.0, "g_gap_um": 16.0, "Lj_nH": 12.2}
        },
        {
            "name": "Case 3: Compact Pad High-Frequency Transmon",
            "params": [360.0, 32.0, 34.0, 7.4e-9],
            "labels": {"w_pad_um": 360.0, "h_pad_um": 32.0, "g_gap_um": 34.0, "Lj_nH": 7.4}
        }
    ]

    design = create_transmon_design()
    runner = SqdmetalCapacitanceRunner(
        output_root="run_400/arbitrary_tests",
        palace_bin=DEFAULT_PALACE_PATH,
        n_procs=min(default_mpi_procs(), 4)
    )
    param_names = ["Q1.pad_width", "Q1.pad_height", "Q1.pad_gap", "lj"]

    print("=" * 80)
    print("RUNNING END-USER VALIDATION TESTS WITH ARBITRARY CHIP VALUES")
    print("=" * 80)

    results = []
    for i, tc in enumerate(test_cases):
        p = np.array(tc["params"])
        
        # Model prediction
        t0_pred = time.time()
        preds, uncert = surrogate.predict(np.array([p]))
        dt_pred = (time.time() - t0_pred) * 1000.0
        ej_pred, ec_pred = preds[0]
        
        # Ground truth Palace FEM solve
        print(f"\n[Test {i+1}/3] {tc['name']}")
        print(f"  Input values : w={p[0]} um, h={p[1]} um, g={p[2]} um, Lj={p[3]*1e9:.2f} nH")
        print(f"  Surrogate    : Ej={ej_pred:.1f} MHz, Ec={ec_pred:.1f} MHz (inference: {dt_pred:.2f} ms, uncert: {uncert[0]:.2f})")
        
        t0_sim = time.time()
        update_qiskit_geometry(design, p, param_names)
        ej_sim, ec_sim = runner.evaluate(design, p, f"arbitrary_test_{i+1}")
        dt_sim = time.time() - t0_sim
        print(f"  Palace FEM   : Ej={ej_sim:.1f} MHz, Ec={ec_sim:.1f} MHz (solve time: {dt_sim:.2f} s)")
        
        ej_err = abs(ej_pred - ej_sim) / ej_sim * 100.0
        ec_err = abs(ec_pred - ec_sim) / ec_sim * 100.0
        
        fq_pred = (np.sqrt(8.0 * ej_pred * ec_pred) - ec_pred) / 1000.0
        fq_sim = (np.sqrt(8.0 * ej_sim * ec_sim) - ec_sim) / 1000.0
        fq_err = abs(fq_pred - fq_sim) / fq_sim * 100.0
        
        print(f"  Errors       : Ej err={ej_err:.2f}%, Ec err={ec_err:.2f}%, f01 err={fq_err:.2f}%")
        status = "PASSED (<= 5% error)" if max(ej_err, ec_err) <= 5.0 else "MARGINAL"
        print(f"  Tolerance    : {status}")
        
        results.append({
            "name": tc["name"],
            "params": tc["labels"],
            "pred": {"Ej_MHz": float(ej_pred), "Ec_MHz": float(ec_pred), "f01_GHz": float(fq_pred)},
            "sim": {"Ej_MHz": float(ej_sim), "Ec_MHz": float(ec_sim), "f01_GHz": float(fq_sim)},
            "errors": {"Ej_err_percent": float(ej_err), "Ec_err_percent": float(ec_err), "f01_err_percent": float(fq_err)},
            "latency": {"surrogate_ms": float(dt_pred), "palace_s": float(dt_sim)},
            "status": status
        })

    summary_path = Path("run_400/arbitrary_tests_summary.json")
    summary_path.write_text(json.dumps(results, indent=2))
    print("\n" + "=" * 80)
    print(f"Validation test summary successfully saved to {summary_path}")
    print("=" * 80)


if __name__ == "__main__":
    run_arbitrary_tests()
