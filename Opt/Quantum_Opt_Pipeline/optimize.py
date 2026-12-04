"""Run the default Qiskit Metal + SQDMetal + PhysicsNeMo optimization."""

import argparse

from pipeline import run_pipeline
from src.cad import create_transmon_design, resolve_transmon_type
from src.palace import DEFAULT_PALACE_PATH, default_mpi_procs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", default="run_01")
    parser.add_argument(
        "--palace-bin",
        default=DEFAULT_PALACE_PATH,
    )
    parser.add_argument("--population", type=int, default=100, help="GA population size (default: 100)")
    parser.add_argument(
        "--generations",
        type=int,
        default=20,
        help="Maximum number of variable generations (default: 20)",
    )
    parser.add_argument(
        "--target-tolerance",
        type=float,
        default=0.05,
        help="Target parameter relative tolerance for early stopping (default: 0.05 = 5%%)",
    )
    parser.add_argument(
        "--ej-target",
        type=float,
        default=20000.0,
        help="Target Josephson energy in MHz (default: 20000.0)",
    )
    parser.add_argument(
        "--ec-target",
        type=float,
        default=320.0,
        help="Target charging energy in MHz (default: 320.0)",
    )
    parser.add_argument("--mpi-procs", type=int, default=default_mpi_procs())
    parser.add_argument(
        "--model-checkpoint",
        help="Trained .mdlus checkpoint used for prediction-only optimization",
    )
    parser.add_argument(
        "--model-data-log",
        help="CSV used to restore the samples and normalization for the checkpoint",
    )
    parser.add_argument(
        "--train-surrogate",
        action="store_true",
        help="Opt in to active-learning training during optimization",
    )
    parser.add_argument(
        "--use-palace",
        dest="use_palace",
        action="store_true",
        default=True,
        help="Simulate best ranking candidates with Palace after each generation and evaluate final design (default: True)",
    )
    parser.add_argument(
        "--no-palace",
        dest="use_palace",
        action="store_false",
        help="Disable live Palace simulation (surrogate evaluation only)",
    )
    parser.add_argument(
        "--palace-elites",
        type=int,
        default=1,
        help="Number of best ranking candidates to simulate with Palace each generation (default: 1)",
    )
    # Inverse design arguments
    parser.add_argument(
        "--fq",
        type=str,
        default=None,
        help="Target qubit transition frequency for inverse design (e.g. '4GHz', '5.2 GHz')",
    )
    parser.add_argument(
        "--alpha",
        type=str,
        default=None,
        help="Target anharmonicity for inverse design (e.g. '200MHz', '-220 MHz')",
    )
    parser.add_argument(
        "--coupling-g",
        type=str,
        default=None,
        help="Target coupling rate g to readout/bus (e.g. '10MHz')",
    )
    parser.add_argument(
        "--selection-t1",
        type=str,
        default=">100us",
        help="Selection threshold for Purcell coherence T1 (default: '>100us')",
    )
    parser.add_argument(
        "--selection-ratio",
        type=str,
        default=">50, <100",
        help="Selection bounds for transmon Ej/Ec ratio (default: '>50, <100')",
    )
    parser.add_argument(
        "--include-readout-pad",
        action="store_true",
        default=True,
        help="Include readout connection pad in transmon design (default: True)",
    )
    parser.add_argument(
        "--extended-params",
        action="store_true",
        default=False,
        help="Optimize over extended 10-parameter physical relationship graph (pad, junction, chip thickness, pocket, and readout coupler)",
    )
    parser.add_argument(
        "--transmon-type",
        choices=["auto", "pocket", "grounded", "circular"],
        default=None,
        help="Transmon qubit geometry type ('auto' selects from --num-connections)",
    )
    parser.add_argument(
        "--num-connections",
        type=int,
        default=None,
        help="Number of resonator/coupler connections (triggers auto transmon selection when --transmon-type is omitted or 'auto')",
    )
    parser.add_argument(
        "--num-qubits",
        type=int,
        default=1,
        help="Number of qubits to optimize on a chip (1 to 9, with non-colliding frequencies)",
    )
    parser.add_argument(
        "--connections",
        type=str,
        default=None,
        help="Comma-separated connection counts per qubit for multi-qubit mode (e.g. '1,3,2,4,5,4,2,3,1')",
    )
    parser.add_argument(
        "--target-frequencies",
        type=str,
        default=None,
        help="Comma-separated distinct target frequencies in GHz for multi-qubit mode",
    )
    parser.add_argument(
        "--min-detuning-mhz",
        type=float,
        default=50.0,
        help="Minimum allowed pairwise frequency separation in MHz for multi-qubit optimization (default: 50 MHz)",
    )
    parser.add_argument(
        "--auto-resolve-collisions",
        action="store_true",
        default=False,
        help="Automatically re-allocate colliding user frequencies to staggered distinct frequencies",
    )
    parser.add_argument(
        "--palace-calibrate",
        action="store_true",
        default=False,
        help="Run a single-solve AWS Palace FEM check per qubit to analytically calibrate Lj in multi-qubit mode",
    )
    parser.add_argument(
        "--active-learning-rounds",
        type=int,
        default=0,
        help="Number of uncertainty-driven active learning refinement rounds per qubit in multi-qubit mode",
    )
    args = parser.parse_args()

    from show_metrics import print_metrics

    if args.num_qubits > 1:
        from src.multi_qubit import optimize_multi_qubit_chip, print_multi_qubit_report

        conn_list = (
            [int(x.strip()) for x in args.connections.split(",") if x.strip()]
            if args.connections
            else None
        )
        freq_list = (
            [float(x.strip()) for x in args.target_frequencies.split(",") if x.strip()]
            if args.target_frequencies
            else None
        )
        summary = optimize_multi_qubit_chip(
            num_qubits=args.num_qubits,
            connections=conn_list,
            target_frequencies_ghz=freq_list,
            min_detuning_mhz=args.min_detuning_mhz,
            output_root=args.output_root,
            pop_size=args.population,
            generations=args.generations,
            target_tolerance=args.target_tolerance,
            use_palace=args.use_palace,
            palace_bin=args.palace_bin,
            palace_mpi_procs=args.mpi_procs,
            auto_resolve_collisions=args.auto_resolve_collisions,
            palace_calibrate=args.palace_calibrate,
            active_learning_rounds=args.active_learning_rounds,
            extended_params=args.extended_params,
        )
        print_multi_qubit_report(summary)
        return

    requested_type = args.transmon_type
    if requested_type is None:
        requested_type = "auto" if args.num_connections is not None else "pocket"

    resolved_type = resolve_transmon_type(
        transmon_type=requested_type,
        num_connections=args.num_connections,
        include_readout_pad=args.include_readout_pad,
    )

    if args.fq is not None:
        from pipeline import optimize_design
        params_dict = {"fQ": args.fq}
        if args.alpha:
            params_dict["alpha"] = args.alpha
        if args.coupling_g:
            params_dict["g"] = args.coupling_g
        
        selection = {
            "T1": args.selection_t1,
            "ratio": args.selection_ratio,
        }
        design = optimize_design(
            params_dict=params_dict,
            selection=selection,
            output_root=args.output_root,
            pop_size=args.population,
            generations=args.generations,
            target_tolerance=args.target_tolerance,
            palace_mpi_procs=args.mpi_procs,
            palace_bin=args.palace_bin,
            model_checkpoint=args.model_checkpoint,
            model_data_log=args.model_data_log,
            train_surrogate=args.train_surrogate,
            use_palace=args.use_palace,
            palace_elites=args.palace_elites,
            include_readout_pad=args.include_readout_pad,
            extended_params=args.extended_params,
            transmon_type=resolved_type,
            num_connections=args.num_connections,
        )
        result = design._optimization_result
    else:
        design = create_transmon_design(
            include_readout_pad=args.include_readout_pad,
            transmon_type=resolved_type,
            num_connections=args.num_connections,
        )
        result = run_pipeline(
            design=design,
            output_root=args.output_root,
            pop_size=args.population,
            generations=args.generations,
            target_tolerance=args.target_tolerance,
            ej_target=args.ej_target,
            ec_target=args.ec_target,
            palace_mpi_procs=args.mpi_procs,
            palace_bin=args.palace_bin,
            model_checkpoint=args.model_checkpoint,
            model_data_log=args.model_data_log,
            train_surrogate=args.train_surrogate,
            use_palace=args.use_palace,
            palace_elites=args.palace_elites,
            extended_params=args.extended_params,
            transmon_type=resolved_type,
            num_connections=args.num_connections,
        )

    print("\n")
    print_metrics(result)


if __name__ == "__main__":
    main()
