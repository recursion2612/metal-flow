"""Train or resume the PhysicsNeMo surrogate from Palace measurements."""

import argparse

from pathlib import Path
import json

from src.cad import normalize_transmon_type
from src.surrogate import PhysicsNeMoSurrogate, random_seed, find_sample_logs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-log",
        nargs="+",
        default=["training_data/active_learning_log.csv"],
        help="One or more CSV files containing Palace measurements",
    )
    parser.add_argument(
        "--include-old-samples",
        nargs="*",
        default=[],
        help="Directories or CSV files from previous runs to include in training",
    )
    parser.add_argument(
        "--auto-check-old-samples",
        action="store_true",
        default=True,
        help="Automatically check standard directories (results/, training_run/) for older samples",
    )
    parser.add_argument(
        "--no-auto-check-old-samples",
        dest="auto_check_old_samples",
        action="store_false",
        help="Disable automatic search for older sample runs",
    )
    parser.add_argument(
        "--consolidated-output",
        help="Optional path to save the merged, deduplicated training dataset",
    )
    parser.add_argument(
        "--checkpoint",
        default="training_data/checkpoints/nemo_surrogate.mdlus",
        help="PhysicsNeMo .mdlus checkpoint path",
    )
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--early-stopping-patience", type=int, default=200)
    parser.add_argument(
        "--validation-split",
        type=float,
        default=0.2,
        help="Fraction of samples reserved for an unbiased evaluation (default: 0.2)",
    )
    parser.add_argument(
        "--evaluation-seed",
        type=int,
        default=None,
        help="Optional seed for validation selection; omitted means random",
    )
    parser.add_argument(
        "--accuracy-tolerance-percent",
        type=float,
        default=5.0,
        help="Relative error allowed for an accurate prediction (default: 5%%)",
    )
    parser.add_argument("--ej-threshold-mhz", type=float, help="Ej threshold for precision/F1")
    parser.add_argument("--ec-threshold-mhz", type=float, help="Ec threshold for precision/F1")
    parser.add_argument(
        "--evaluation-output",
        help="Optional JSON path for the training and validation report",
    )
    parser.add_argument("--test-log", help="Independent CSV used only for final testing")
    parser.add_argument("--test-output", help="Optional JSON path for the independent test report")
    parser.add_argument(
        "--transmon-type",
        choices=["pocket", "grounded", "circular"],
        default="pocket",
        help="Transmon qubit geometry type for checkpoint tagging and data isolation (default: pocket)",
    )
    parser.add_argument(
        "--prediction-mode",
        choices=["capacitance", "direct"],
        default="capacitance",
        help="Surrogate target formulation: analytical Ej + C_sigma ('capacitance') or direct ('direct')",
    )
    parser.add_argument(
        "--n-features",
        type=int,
        default=4,
        help="Number of input design parameters per sample (4 standard or 10 extended)",
    )
    args = parser.parse_args()
    if (args.ej_threshold_mhz is None) != (args.ec_threshold_mhz is None):
        parser.error("--ej-threshold-mhz and --ec-threshold-mhz must be provided together")

    evaluation_seed = args.evaluation_seed
    if evaluation_seed is None:
        evaluation_seed = random_seed()
    print(f"Evaluation seed: {evaluation_seed}")

    resolved_type = normalize_transmon_type(args.transmon_type)
    data_logs = [Path(p) for p in args.data_log]
    primary_log = data_logs[0]

    surrogate = PhysicsNeMoSurrogate(
        n_features=args.n_features,
        data_log_path=str(primary_log),
        checkpoint_path=args.checkpoint,
        transmon_type=resolved_type,
        prediction_mode=args.prediction_mode,
    )

    old_sample_sources = list(args.include_old_samples)
    if len(data_logs) > 1:
        old_sample_sources.extend(data_logs[1:])

    if args.auto_check_old_samples:
        type_roots = (
            [Path("results"), Path("training_run"), Path("data"), Path(".")]
            if resolved_type == "pocket"
            else [Path(f"training_run_{resolved_type}"), Path("data") / resolved_type]
        )
        discovered = find_sample_logs(
            search_roots=type_roots,
            exclude_paths=[primary_log] + [Path(p) for p in old_sample_sources],
        )
        if discovered:
            old_sample_sources.extend(discovered)

    initial_samples = len(surrogate.X_train)
    if old_sample_sources:
        added = surrogate.load_additional_samples(old_sample_sources, deduplicate=True)
        if added > 0:
            print(f"Discovered and merged {added} older/additional unique samples!")

    print(f"Total training dataset: {len(surrogate.X_train)} measured samples (Primary: {initial_samples})")

    if args.consolidated_output:
        saved_path = surrogate.save_training_data(args.consolidated_output)
        print(f"Saved consolidated training dataset to: {saved_path}")

    if len(surrogate.X_train) < 5:
        raise SystemExit(
            f"Need at least 5 valid Palace samples; found {len(surrogate.X_train)}"
        )
    evaluation = surrogate.fit(
        epochs=args.epochs,
        validation_split=args.validation_split,
        evaluation_seed=evaluation_seed,
        accuracy_tolerance_percent=args.accuracy_tolerance_percent,
        target_thresholds=(args.ej_threshold_mhz, args.ec_threshold_mhz)
        if args.ej_threshold_mhz is not None and args.ec_threshold_mhz is not None
        else None,
        early_stopping_patience=args.early_stopping_patience,
    )
    test_evaluation = None
    if args.test_log:
        test_evaluation = surrogate.evaluate_log(args.test_log)
        evaluation["independent_test"] = test_evaluation
        surrogate.last_evaluation = evaluation
        surrogate._save_checkpoint()
    if args.evaluation_output:
        output_path = Path(args.evaluation_output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
    print(f"Trained on {len(surrogate.X_train)} measured samples")
    print(f"PhysicsNeMo model: {args.checkpoint}")
    print(f"Training state: {surrogate.optimizer_state_path}")
    print(f"Model status: {evaluation['status']}")
    if evaluation.get("validation_metrics"):
        metrics = evaluation["validation_metrics"]
        print(f"Validation MAE: Ej={metrics['ej_mae_mhz']:.3f} MHz, Ec={metrics['ec_mae_mhz']:.3f} MHz")
        print(
            "Validation accuracy: "
            f"Ej={metrics['ej_accuracy_percent']:.1f}%, "
            f"Ec={metrics['ec_accuracy_percent']:.1f}%"
        )
        print(
            "Validation precision/F1: "
            f"Ej={metrics['ej_precision']:.3f}/{metrics['ej_f1']:.3f}, "
            f"Ec={metrics['ec_precision']:.3f}/{metrics['ec_f1']:.3f}"
        )
    if args.evaluation_output:
        print(f"Evaluation report: {args.evaluation_output}")
    if test_evaluation:
        if args.test_output:
            test_output = Path(args.test_output)
            test_output.parent.mkdir(parents=True, exist_ok=True)
            test_output.write_text(json.dumps(test_evaluation, indent=2), encoding="utf-8")
        print(
            "Independent test accuracy: "
            f"Ej={test_evaluation['ej_accuracy_percent']:.1f}%, "
            f"Ec={test_evaluation['ec_accuracy_percent']:.1f}%"
        )


if __name__ == "__main__":
    main()
