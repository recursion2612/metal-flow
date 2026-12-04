"""Generate Palace measurements for offline PhysicsNeMo surrogate training."""

import argparse
from datetime import datetime, timezone
import json
import math
import platform
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from src.cad import (
    SqdmetalCapacitanceRunner,
    create_transmon_design,
    get_transmon_param_spec,
    resolve_transmon_type,
)
from src.surrogate import PhysicsNeMoSurrogate, find_sample_logs
from src.palace import (
    DEFAULT_PALACE_PATH,
    default_mpi_procs,
    max_mpi_procs,
    update_qiskit_geometry,
)


BOUNDS = np.array([
    [300.0, 600.0],
    [20.0, 80.0],
    [10.0, 40.0],
    [6.0e-9, 14.0e-9],
])
PARAM_NAMES = ["Q1.pad_width", "Q1.pad_height", "Q1.pad_gap", "lj"]


def boundary_samples(bounds: np.ndarray) -> np.ndarray:
    """Return all low/high corners of the parameter box."""
    bounds = np.asarray(bounds, dtype=float)
    corners = np.array(np.meshgrid(*bounds, indexing="ij"))
    return corners.reshape(len(bounds), -1).T


def latin_hypercube_samples(
    rng: np.random.Generator,
    bounds: np.ndarray,
    sample_count: int,
) -> np.ndarray:
    """Generate a randomized Latin-hypercube design across parameter bounds."""
    if sample_count < 1:
        raise ValueError("sample_count must be positive")
    bounds = np.asarray(bounds, dtype=float)
    if bounds.ndim != 2 or bounds.shape[1] != 2:
        raise ValueError("bounds must have shape (n_parameters, 2)")
    if np.any(bounds[:, 1] <= bounds[:, 0]):
        raise ValueError("each bound must have a positive width")

    unit_samples = np.empty((sample_count, bounds.shape[0]), dtype=float)
    strata = np.arange(sample_count, dtype=float)
    for parameter_index in range(bounds.shape[0]):
        unit_samples[:, parameter_index] = (
            strata + rng.random(sample_count)
        ) / sample_count
        rng.shuffle(unit_samples[:, parameter_index])
    return bounds[:, 0] + unit_samples * (bounds[:, 1] - bounds[:, 0])


def split_sample_indices(
    rng: np.random.Generator,
    sample_count: int,
    training_percent: float,
    validation_percent: float,
    test_percent: float,
) -> np.ndarray:
    """Assign every sample to a split using percentage counts rounded up."""
    percentages = np.array(
        [training_percent, validation_percent, test_percent], dtype=float
    )
    if np.any(percentages < 0) or not math.isclose(percentages.sum(), 100.0):
        raise ValueError("training, validation, and test percentages must sum to 100")
    counts = np.ceil(sample_count * percentages / 100.0).astype(int)
    counts[0] = sample_count - counts[1] - counts[2]
    if counts[0] < 1:
        raise ValueError("rounded validation and test splits leave no training samples")

    assignments = np.repeat(("train", "validation", "test"), counts)
    rng.shuffle(assignments)
    return assignments


def write_sample_splits(
    data_log: Path,
    split_manifest: Path,
    output_root: Path,
    assignments: np.ndarray,
) -> None:
    """Write a manifest and separate CSV for each generated sample split."""
    measured = pd.read_csv(data_log)
    if len(measured) != len(assignments):
        raise RuntimeError("sample split count does not match measured data")
    if "split" in measured.columns:
        measured = measured.drop(columns=["split"])
    measured.insert(0, "split", assignments)
    split_root = output_root / "training_data"
    split_root.mkdir(parents=True, exist_ok=True)
    measured.to_csv(split_manifest, index=False)
    for split_name in ("train", "validation", "test"):
        measured.loc[measured["split"] == split_name].drop(columns="split").to_csv(
            split_root / f"{split_name}_samples.csv", index=False
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", default="training_run")
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional reproducibility seed; omitted means a fresh random seed",
    )
    parser.add_argument("--training-percent", type=float, default=70.0)
    parser.add_argument("--validation-percent", type=float, default=10.0)
    parser.add_argument("--test-percent", type=float, default=20.0)
    parser.add_argument(
        "--include-boundary-points",
        action="store_true",
        help="Replace the first samples with all low/high parameter corners",
    )
    parser.add_argument(
        "--include-old-samples",
        nargs="*",
        default=[],
        help="Paths or directories of previous sample logs to include and reuse",
    )
    parser.add_argument(
        "--auto-check-old-samples",
        action="store_true",
        default=True,
        help="Automatically search standard run directories for existing samples to reuse",
    )
    parser.add_argument(
        "--no-auto-check-old-samples",
        dest="auto_check_old_samples",
        action="store_false",
        help="Disable automatic search for existing samples",
    )
    parser.add_argument(
        "--reuse-existing-samples",
        action="store_true",
        default=True,
        help="Reuse Palace simulation results if a sampled geometry was already simulated",
    )
    parser.add_argument(
        "--no-reuse-existing-samples",
        dest="reuse_existing_samples",
        action="store_false",
        help="Disable reuse of previously simulated samples (force resimulation)",
    )
    parser.add_argument(
        "--sample-pool",
        action="store_true",
        default=False,
        help="Subsample N samples directly from the loaded verified sample pool if available",
    )
    parser.add_argument(
        "--keep-visualization",
        action="store_true",
        help="Keep Palace Paraview and diagnostic image files",
    )
    parser.add_argument(
        "--transmon-type",
        choices=["auto", "pocket", "grounded", "circular"],
        default="pocket",
        help="Transmon qubit geometry type ('auto' selects from --num-connections)",
    )
    parser.add_argument(
        "--num-connections",
        type=int,
        default=None,
        help="Number of resonator/bus connections (used for auto transmon selection & pad layout)",
    )
    parser.add_argument(
        "--connections-sweep",
        type=str,
        default=None,
        help="Comma-separated connection counts to sweep across samples (e.g. '1,4,5,6' or '2,3')",
    )
    parser.add_argument(
        "--extended-params",
        action="store_true",
        default=False,
        help="Sample over the extended 10-parameter design space for the resolved transmon type",
    )
    parser.add_argument("--mpi-procs", type=int, default=default_mpi_procs())
    parser.add_argument("--palace-bin", default=DEFAULT_PALACE_PATH)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    if not math.isclose(
        args.training_percent + args.validation_percent + args.test_percent, 100.0
    ):
        parser.error("training, validation, and test percentages must sum to 100")
    if not 1 <= args.mpi_procs <= max_mpi_procs():
        parser.error(
            f"--mpi-procs must be between 1 and {max_mpi_procs()} "
            "(90% of logical CPUs, rounded up)"
        )

    conn_sweep = (
        [int(c.strip()) for c in args.connections_sweep.split(",") if c.strip()]
        if args.connections_sweep
        else None
    )
    resolved_type = resolve_transmon_type(
        transmon_type=args.transmon_type,
        num_connections=args.num_connections if args.num_connections is not None else (conn_sweep[0] if conn_sweep else None),
        include_readout_pad=bool(args.num_connections and args.num_connections > 0) or bool(conn_sweep),
    )
    param_names, active_bounds = get_transmon_param_spec(
        resolved_type, extended_params=args.extended_params
    )
    print(f"Transmon type: {resolved_type} (connections={args.num_connections}, sweep={conn_sweep})")
    print(f"Parameter keys: {param_names}")

    output_root = Path(args.output_root)
    data_log = output_root / "training_data" / "active_learning_log.csv"
    checkpoint = output_root / "training_data" / "checkpoints" / "nemo_surrogate.mdlus"
    store_conns = bool(conn_sweep) or (args.num_connections is not None and len(conn_sweep or []) != 1 and args.num_connections > 1)
    surrogate = PhysicsNeMoSurrogate(
        n_features=len(active_bounds),
        data_log_path=str(data_log),
        checkpoint_path=str(checkpoint),
        transmon_type=resolved_type,
        default_num_connections=args.num_connections,
        store_connections=store_conns,
    )

    # Check for and load older samples if requested or auto-discovered
    old_sources = list(args.include_old_samples)
    if args.auto_check_old_samples:
        type_roots = (
            [Path("results"), Path("training_run"), Path("data"), Path(".")]
            if resolved_type == "pocket"
            else [Path(f"training_run_{resolved_type}"), Path("data") / resolved_type]
        )
        discovered = find_sample_logs(
            search_roots=type_roots,
            exclude_paths=[data_log] + [Path(p) for p in old_sources],
        )
        if discovered:
            old_sources.extend(discovered)

    if old_sources:
        added = surrogate.load_additional_samples(old_sources, deduplicate=True)
        if added > 0:
            print(f"Loaded {added} older unique samples from previous runs to reuse.")

    if len(surrogate.X_train) > 0:
        print(f"Existing samples in pool: {len(surrogate.X_train)} samples")

    design_cache: dict[int, Any] = {}

    def _get_design(n_c: int | None):
        key = -1 if n_c is None else int(n_c)
        if key not in design_cache:
            design_cache[key] = create_transmon_design(
                transmon_type=resolved_type,
                num_connections=n_c,
                include_readout_pad=(n_c is None or n_c > 0),
            )
        return design_cache[key]

    evaluator = SqdmetalCapacitanceRunner(
        output_root=str(output_root / "data" / "palace_runs"),
        palace_bin=args.palace_bin,
        n_procs=args.mpi_procs,
        retain_visualization=args.keep_visualization,
        transmon_type=resolved_type,
    )

    # Determine safe starting index for new Palace simulation directories
    palace_runs_dir = output_root / "data" / "palace_runs"
    palace_runs_dir.mkdir(parents=True, exist_ok=True)
    existing_indices = []
    for child in palace_runs_dir.iterdir():
        if child.is_dir() and child.name.startswith("sample_"):
            try:
                existing_indices.append(int(child.name.split("_")[1]))
            except (IndexError, ValueError):
                pass
    next_sample_index = max(existing_indices) + 1 if existing_indices else 0

    seed = args.seed
    if seed is None:
        seed = int(np.random.SeedSequence().generate_state(1)[0])
    rng = np.random.default_rng(seed)
    print(f"Sampling seed: {seed}")
    samples = latin_hypercube_samples(rng, active_bounds, args.samples)
    if args.include_boundary_points:
        corners = boundary_samples(active_bounds)
        if len(samples) < len(corners):
            parser.error("--samples must be at least 16 with boundary points enabled")
        samples[:len(corners)] = corners

    if args.sample_pool and len(surrogate.X_train) >= args.samples:
        # Uniformly subsample N verified samples directly from the loaded pool
        subsample_indices = np.round(np.linspace(0, len(surrogate.X_train) - 1, args.samples)).astype(int)
        surrogate.X_train = surrogate.X_train[subsample_indices]
        surrogate.Y_train = surrogate.Y_train[subsample_indices]
        if len(surrogate.connections_train) >= len(subsample_indices):
            surrogate.connections_train = surrogate.connections_train[subsample_indices]
        print(f"Sample pool subsampled: {len(surrogate.X_train)} verified Palace samples ready.")
    else:
        for index, sample in enumerate(samples):
            sample_conn = (
                conn_sweep[index % len(conn_sweep)]
                if conn_sweep
                else args.num_connections
            )
            eff_conn = int(sample_conn if sample_conn is not None else surrogate.default_num_connections)
            reused = False
            if args.reuse_existing_samples and surrogate.X_train.size:
                bounds_range = active_bounds[:, 1] - active_bounds[:, 0]
                norm_existing = (surrogate.X_train - active_bounds[:, 0]) / bounds_range
                norm_cand = (sample - active_bounds[:, 0]) / bounds_range
                dists = np.max(np.abs(norm_existing - norm_cand), axis=1)
                if len(surrogate.connections_train) == len(surrogate.X_train):
                    conn_mismatch = np.round(surrogate.connections_train) != eff_conn
                    dists = np.where(conn_mismatch, np.inf, dists)
                closest_idx = int(np.argmin(dists))
                if dists[closest_idx] < 1e-3:
                    ej_mhz, ec_mhz = surrogate.Y_train[closest_idx]
                    print(
                        f"Sample {index + 1}/{args.samples} (REUSED, conns={eff_conn}): "
                        f"Ej={ej_mhz:.3f} MHz, Ec={ec_mhz:.3f} MHz (matched sample #{closest_idx})"
                    )
                    reused = True

            if not reused:
                run_name = f"sample_{next_sample_index:04d}"
                next_sample_index += 1
                cur_design = _get_design(sample_conn)
                update_qiskit_geometry(cur_design, sample, param_names)
                ej_sim, ec_sim = evaluator.evaluate(cur_design, sample, run_name)
                surrogate.log_and_append_sample(
                    sample, [float(ej_sim), float(ec_sim)], num_connections=eff_conn
                )
                print(
                    f"Sample {index + 1}/{args.samples} (SIMULATED, conns={eff_conn}): "
                    f"Ej={float(ej_sim):.3f} MHz, Ec={float(ec_sim):.3f} MHz"
                )

    # Consolidate and deduplicate all active training data to disk
    surrogate.save_training_data(data_log, include_connections=store_conns or surrogate._has_connection_column)
    total_samples = len(surrogate.X_train)
    print(f"Training data: {data_log}")
    print(f"Total samples available: {total_samples}")

    split_manifest = output_root / "training_data" / "sample_splits.csv"
    assignments = split_sample_indices(
        rng,
        total_samples,
        args.training_percent,
        args.validation_percent,
        args.test_percent,
    )
    write_sample_splits(data_log, split_manifest, output_root, assignments)
    print(f"Sample splits: {split_manifest}")
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "executable": sys.executable,
        "sampling_seed": seed,
        "sample_count": args.samples,
        "training_percent": args.training_percent,
        "validation_percent": args.validation_percent,
        "test_percent": args.test_percent,
        "mpi_procs": args.mpi_procs,
        "palace_bin": args.palace_bin,
        "transmon_type": resolved_type,
        "num_connections": args.num_connections,
        "param_names": param_names,
        "retain_visualization": args.keep_visualization,
        "include_boundary_points": args.include_boundary_points,
        "git_revision": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
        ).stdout.strip() or None,
    }
    (output_root / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
