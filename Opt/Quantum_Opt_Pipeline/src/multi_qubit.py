"""Multi-qubit (up to 9 qubits) heterogeneous processor optimizer and frequency comparator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .cad import (
    SqdmetalCapacitanceRunner,
    create_multi_qubit_design,
    create_transmon_design,
    extract_patch_crosstalk_matrix,
    get_transmon_param_spec,
    resolve_transmon_type,
    select_transmon_type,
)
from .inverse_design import compute_purcell_t1, invert_hamiltonian
from .palace import DEFAULT_PALACE_PATH, E_CHARGE, H_PLANCK, PHI_0, default_mpi_procs, update_qiskit_geometry

MAX_QUBITS = 9


def estimate_zz_crosstalk_khz(
    detuning_mhz: float,
    alpha_u_mhz: float,
    alpha_v_mhz: float,
    j_mhz: float = 5.0,
) -> float:
    """Estimate static residual ZZ crosstalk magnitude (kHz) between two coupled transmons.

    Uses the second-order dispersive transmon formula:
        zeta_zz = 2 * J^2 * (|alpha_u| + |alpha_v|) / ((Delta - |alpha_u|) * (Delta + |alpha_v|))
    where straddling resonances occur cleanly at Delta = |alpha|.
    """
    delta = abs(float(detuning_mhz))
    au = abs(float(alpha_u_mhz))
    av = abs(float(alpha_v_mhz))
    denom = min(abs(delta - au), abs(delta - av)) * (delta + max(au, av))
    denom_exact = abs((delta - au) * (delta + av))
    eff_denom = max(min(denom, denom_exact), 1.0)
    zeta_mhz = abs(2.0 * (float(j_mhz) ** 2) * (au + av) / eff_denom)
    return float(min(zeta_mhz * 1000.0, 50_000.0))


def calibrate_lj_from_palace(
    target_fq_ghz: float,
    palace_ec_mhz: float,
    lj_bounds: tuple[float, float] = (6.0e-9, 14.0e-9),
) -> dict[str, float | bool]:
    """Analytically recalibrate Josephson inductance Lj to match target fQ at true Palace Ec."""
    ec = max(float(palace_ec_mhz), 1e-3)
    fq_mhz = float(target_fq_ghz) * 1000.0
    ej_needed_mhz = ((fq_mhz + ec) ** 2) / (8.0 * ec)
    lj_unclamped = (PHI_0**2) / (4.0 * np.pi**2 * (ej_needed_mhz * 1e6) * H_PLANCK)
    lj_lo, lj_hi = float(lj_bounds[0]), float(lj_bounds[1])
    lj_cal = float(np.clip(lj_unclamped, lj_lo, lj_hi))
    clamped = not (lj_lo <= lj_unclamped <= lj_hi)
    ej_cal_mhz = float(((PHI_0**2) / (4.0 * np.pi**2 * lj_cal * H_PLANCK)) * 1e-6)
    fq_cal_ghz = float((np.sqrt(8.0 * ej_cal_mhz * ec) - ec) / 1000.0)
    return {
        "Lj_calibrated_H": lj_cal,
        "Lj_calibrated_nH": float(lj_cal * 1e9),
        "Ej_calibrated_MHz": ej_cal_mhz,
        "Ec_palace_MHz": float(ec),
        "fQ_calibrated_GHz": fq_cal_ghz,
        "clamped": bool(clamped),
    }


def default_processor_topology(num_qubits: int) -> tuple[list[int], list[tuple[int, int]]]:
    """Return a connected planar topology (connection counts + edges) for 1..9 qubits.

    Connection counts span all three automatic transmon routing regimes when
    multiple qubits are present:
      - <= 1 connection  -> circular (TransmonConcentric)
      - 2..3 connections -> grounded (TransmonCross)
      - >= 4 connections -> pocket (TransmonPocket / TransmonPocket6)
    """
    if not 1 <= num_qubits <= MAX_QUBITS:
        raise ValueError(f"num_qubits must be between 1 and {MAX_QUBITS}; got {num_qubits}")

    if num_qubits == 1:
        return [1], []

    if num_qubits == 9:
        # 3x3 heterogeneous processor:
        # Q0, Q8: 1 connection (circular)
        # Q1, Q7: 3 connections (grounded); Q2, Q6: 2 connections (grounded)
        # Q3, Q5: 4 connections (pocket); Q4: 5 connections (pocket6)
        connections = [1, 3, 2, 4, 5, 4, 2, 3, 1]
        edges = [
            (0, 3),
            (1, 3), (1, 4),
            (2, 5),
            (3, 4), (3, 6),
            (4, 5), (4, 7),
            (5, 7), (5, 8),
        ]
        return connections, edges

    # Build generic planar grid edges + heterogeneous connection budget for 2..8 qubits
    n_cols = int(np.ceil(np.sqrt(num_qubits)))
    edges: list[tuple[int, int]] = []
    deg = [0] * num_qubits
    for idx in range(num_qubits):
        r, c = idx // n_cols, idx % n_cols
        if c + 1 < n_cols and idx + 1 < num_qubits:
            edges.append((idx, idx + 1))
            deg[idx] += 1
            deg[idx + 1] += 1
        if idx + n_cols < num_qubits:
            edges.append((idx, idx + n_cols))
            deg[idx] += 1
            deg[idx + n_cols] += 1

    # Add dedicated readout connection on higher-degree nodes; keep leaf node 0 at 1 connection
    connections = []
    for idx in range(num_qubits):
        if idx == 0 and deg[0] == 1:
            connections.append(1)
        else:
            connections.append(deg[idx] + 1)
    return connections, edges


def allocate_distinct_frequencies(
    num_qubits: int,
    *,
    f_min_ghz: float = 4.40,
    f_max_ghz: float = 5.80,
    min_detuning_mhz: float = 100.0,
    edges: list[tuple[int, int]] | None = None,
    alphas_mhz: list[float] | None = None,
    j_mhz: float = 5.0,
) -> list[float]:
    """Allocate N strictly distinct target frequencies in [f_min_ghz, f_max_ghz].

    Minimizes coupled-edge frequency collisions, two-photon straddling proximity
    (|f_i - f_j| ~= |alpha|), and estimated static residual ZZ crosstalk.
    """
    if not 1 <= num_qubits <= MAX_QUBITS:
        raise ValueError(f"num_qubits must be between 1 and {MAX_QUBITS}; got {num_qubits}")
    if num_qubits == 1:
        return [round((f_min_ghz + f_max_ghz) / 2.0, 4)]

    max_possible_step_mhz = ((f_max_ghz - f_min_ghz) * 1000.0) / max(1, num_qubits - 1)
    if max_possible_step_mhz < min_detuning_mhz:
        raise ValueError(
            f"Cannot fit {num_qubits} qubits in [{f_min_ghz}, {f_max_ghz}] GHz "
            f"with minimum detuning {min_detuning_mhz} MHz"
        )

    ladder = np.linspace(f_min_ghz, f_max_ghz, num_qubits)
    if not edges:
        return [round(float(f), 4) for f in ladder]

    eff_alphas = (
        [abs(float(a)) for a in alphas_mhz]
        if alphas_mhz is not None and len(alphas_mhz) == num_qubits
        else [220.0] * num_qubits
    )

    low = list(ladder[: (num_qubits + 1) // 2])
    high = list(ladder[(num_qubits + 1) // 2 :])
    staggered: list[float] = []
    while low or high:
        if low:
            staggered.append(round(float(low.pop(0)), 4))
        if high:
            staggered.append(round(float(high.pop(0)), 4))

    def _spectral_cost(freqs: list[float]) -> float:
        cost = 0.0
        for u, v in edges:
            det_mhz = abs(freqs[u] - freqs[v]) * 1000.0
            if det_mhz < min_detuning_mhz:
                cost += 1e6 + (min_detuning_mhz - det_mhz) * 1e3
            zz_khz = estimate_zz_crosstalk_khz(det_mhz, eff_alphas[u], eff_alphas[v], j_mhz=j_mhz)
            strad_margin = min(abs(det_mhz - eff_alphas[u]), abs(det_mhz - eff_alphas[v]))
            strad_pen = max(0.0, 50.0 - strad_margin) ** 2
            cost += zz_khz + strad_pen
        return cost

    best = staggered[:]
    best_cost = _spectral_cost(best)
    # Pairwise hill-climbing over graph permutations to steer every coupled edge away from straddling
    for _ in range(30):
        improved = False
        for i in range(num_qubits):
            for j in range(i + 1, num_qubits):
                cand = best[:]
                cand[i], cand[j] = cand[j], cand[i]
                cand_cost = _spectral_cost(cand)
                if cand_cost < best_cost - 1e-6:
                    best = cand
                    best_cost = cand_cost
                    improved = True
        if not improved:
            break

    return best


def validate_distinct_frequencies(
    frequencies_ghz: list[float],
    *,
    min_detuning_mhz: float = 50.0,
) -> None:
    """Ensure all qubit frequencies are strictly distinct with >= min_detuning_mhz spacing."""
    n = len(frequencies_ghz)
    for i in range(n):
        for j in range(i + 1, n):
            detuning_mhz = abs(float(frequencies_ghz[i]) - float(frequencies_ghz[j])) * 1000.0
            if detuning_mhz < min_detuning_mhz:
                raise ValueError(
                    f"Frequency collision between Q{i} ({frequencies_ghz[i]:.4f} GHz) "
                    f"and Q{j} ({frequencies_ghz[j]:.4f} GHz): "
                    f"detuning {detuning_mhz:.2f} MHz < {min_detuning_mhz:.1f} MHz"
                )


def compare_qubit_frequencies(
    qubit_results: list[dict[str, Any]],
    *,
    edges: list[tuple[int, int]] | None = None,
    min_detuning_mhz: float = 50.0,
) -> dict[str, Any]:
    """Compare achieved frequencies across all qubits and verify zero frequency collisions."""
    n = len(qubit_results)
    freqs_ghz = [float(q["achieved_cQED_metrics"]["fQ_GHz"]) for q in qubit_results]
    alphas_mhz = [float(q["achieved_cQED_metrics"]["alpha_MHz"]) for q in qubit_results]
    names = [str(q.get("name", f"Q{i}")) for i, q in enumerate(qubit_results)]

    detuning_matrix_mhz = np.zeros((n, n), dtype=float)
    min_pair_mhz = float("inf")
    max_pair_mhz = 0.0
    closest_pair: tuple[str, str] | None = None
    collisions: list[dict[str, Any]] = []

    for i in range(n):
        for j in range(i + 1, n):
            diff_mhz = abs(freqs_ghz[i] - freqs_ghz[j]) * 1000.0
            detuning_matrix_mhz[i, j] = diff_mhz
            detuning_matrix_mhz[j, i] = diff_mhz
            if diff_mhz < min_pair_mhz:
                min_pair_mhz = diff_mhz
                closest_pair = (names[i], names[j])
            if diff_mhz > max_pair_mhz:
                max_pair_mhz = diff_mhz
            if diff_mhz < min_detuning_mhz:
                collisions.append({
                    "pair": [names[i], names[j]],
                    "detuning_MHz": float(diff_mhz),
                    "threshold_MHz": float(min_detuning_mhz),
                })

    if n < 2:
        min_pair_mhz = 0.0

    edge_detunings: list[dict[str, Any]] = []
    if edges:
        for u, v in edges:
            if 0 <= u < n and 0 <= v < n:
                diff_mhz = abs(freqs_ghz[u] - freqs_ghz[v]) * 1000.0
                avg_alpha = 0.5 * (alphas_mhz[u] + alphas_mhz[v])
                straddling_margin = abs(diff_mhz - avg_alpha)
                zz_khz = estimate_zz_crosstalk_khz(diff_mhz, alphas_mhz[u], alphas_mhz[v])
                edge_detunings.append({
                    "edge": [names[u], names[v]],
                    "detuning_MHz": float(diff_mhz),
                    "straddling_margin_MHz": float(straddling_margin),
                    "zz_crosstalk_kHz": float(zz_khz),
                })

    min_edge_mhz = (
        min(e["detuning_MHz"] for e in edge_detunings) if edge_detunings else min_pair_mhz
    )
    min_straddling_mhz = (
        min(e["straddling_margin_MHz"] for e in edge_detunings) if edge_detunings else 0.0
    )
    max_edge_zz_khz = (
        max(e["zz_crosstalk_kHz"] for e in edge_detunings) if edge_detunings else 0.0
    )

    per_qubit_summary = []
    for i, q in enumerate(qubit_results):
        target_fq = float(q["target_frequency_GHz"])
        achieved_fq = freqs_ghz[i]
        per_qubit_summary.append({
            "name": names[i],
            "transmon_type": q["transmon_type"],
            "num_connections": q["num_connections"],
            "target_fQ_GHz": target_fq,
            "achieved_fQ_GHz": achieved_fq,
            "frequency_error_MHz": float(abs(achieved_fq - target_fq) * 1000.0),
            "frequency_error_percent": float(abs(achieved_fq - target_fq) / target_fq * 100.0),
            "alpha_MHz": alphas_mhz[i],
            "Ej_Ec_ratio": float(q["achieved_cQED_metrics"]["Ej_Ec_ratio"]),
        })

    return {
        "num_qubits": n,
        "all_frequencies_distinct": len(collisions) == 0 and (n < 2 or min_pair_mhz >= min_detuning_mhz),
        "min_detuning_threshold_MHz": float(min_detuning_mhz),
        "min_pairwise_detuning_MHz": float(min_pair_mhz),
        "max_pairwise_detuning_MHz": float(max_pair_mhz),
        "min_coupled_edge_detuning_MHz": float(min_edge_mhz),
        "min_straddling_margin_MHz": float(min_straddling_mhz),
        "max_edge_zz_kHz": float(max_edge_zz_khz),
        "closest_pair": list(closest_pair) if closest_pair else None,
        "collisions": collisions,
        "edge_detunings": edge_detunings,
        "detuning_matrix_MHz": np.round(detuning_matrix_mhz, 2).tolist(),
        "per_qubit_summary": per_qubit_summary,
    }


def optimize_multi_qubit_chip(
    num_qubits: int = 9,
    *,
    connections: list[int] | None = None,
    transmon_types: list[str] | None = None,
    target_frequencies_ghz: list[float] | None = None,
    anharmonicity_mhz: float = 220.0,
    min_detuning_mhz: float = 50.0,
    output_root: str = "multi_qubit_run",
    pop_size: int = 80,
    generations: int = 20,
    target_tolerance: float = 0.025,
    use_palace: bool = False,
    palace_bin: str = DEFAULT_PALACE_PATH,
    palace_mpi_procs: int | None = None,
    checkpoint_map: dict[str, str] | None = None,
    data_log_map: dict[str, str] | None = None,
    auto_resolve_collisions: bool = False,
    palace_calibrate: bool = False,
    active_learning_rounds: int = 0,
    extended_params: bool = False,
) -> dict[str, Any]:
    """Optimize 1 to 9 heterogeneous qubits with automatic type routing, ZZ avoidance, and distinct frequencies."""
    from pipeline import run_pipeline

    if not 1 <= num_qubits <= MAX_QUBITS:
        raise ValueError(f"num_qubits must be between 1 and {MAX_QUBITS}; got {num_qubits}")

    default_conns, default_edges = default_processor_topology(num_qubits)
    if connections is not None:
        if len(connections) != num_qubits:
            raise ValueError(f"connections length ({len(connections)}) must match num_qubits ({num_qubits})")
        effective_conns = [int(c) for c in connections]
    else:
        effective_conns = default_conns

    # Estimate per-qubit physical anharmonicity prior before spectral allocation
    resolved_types_all = [
        resolve_transmon_type(
            transmon_types[idx] if transmon_types else "auto",
            num_connections=effective_conns[idx],
            include_readout_pad=True,
        )
        for idx in range(num_qubits)
    ]
    prior_alphas = [
        185.0 if t == "grounded" else (265.0 if t == "circular" else 255.0)
        for t in resolved_types_all
    ]

    if target_frequencies_ghz is not None:
        if len(target_frequencies_ghz) != num_qubits:
            raise ValueError(
                f"target_frequencies_ghz length ({len(target_frequencies_ghz)}) must match num_qubits ({num_qubits})"
            )
        targets_ghz = [float(f) for f in target_frequencies_ghz]
        if auto_resolve_collisions:
            try:
                validate_distinct_frequencies(targets_ghz, min_detuning_mhz=min_detuning_mhz)
            except ValueError:
                targets_ghz = allocate_distinct_frequencies(
                    num_qubits,
                    min_detuning_mhz=max(min_detuning_mhz, 100.0),
                    edges=default_edges,
                    alphas_mhz=prior_alphas,
                )
        else:
            validate_distinct_frequencies(targets_ghz, min_detuning_mhz=min_detuning_mhz)
    else:
        targets_ghz = allocate_distinct_frequencies(
            num_qubits,
            min_detuning_mhz=max(min_detuning_mhz, 100.0),
            edges=default_edges,
            alphas_mhz=prior_alphas,
        )

    out_dir = Path(output_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    if palace_mpi_procs is None:
        palace_mpi_procs = default_mpi_procs()

    qubit_results: list[dict[str, Any]] = []
    chip_specs: list[dict[str, Any]] = []
    achieved_freqs_ghz: list[float] = []

    for idx in range(num_qubits):
        q_name = f"Q{idx}"
        n_conn = effective_conns[idx]
        req_type = transmon_types[idx] if transmon_types else "auto"
        resolved_type = resolve_transmon_type(
            req_type, num_connections=n_conn, include_readout_pad=True
        )
        fq_target = targets_ghz[idx]
        # Match target anharmonicity to each transmon family's physical Palace domain
        # while ensuring Ej remains comfortably inside the Lj in [6, 14] nH manifold.
        effective_alpha = anharmonicity_mhz
        if resolved_type == "grounded" and effective_alpha > 200.0:
            effective_alpha = 185.0
        elif resolved_type in ("circular", "pocket"):
            preferred = 270.0 if resolved_type == "circular" else 260.0
            if fq_target < 4.70:
                preferred = min(preferred, 215.0)
            elif fq_target < 4.90:
                preferred = min(preferred, 245.0)
            if effective_alpha < preferred:
                effective_alpha = preferred

        ham = invert_hamiltonian(fq_target, effective_alpha)
        param_names, bounds = get_transmon_param_spec(resolved_type, extended_params=extended_params)

        q_design = create_transmon_design(
            transmon_type=resolved_type,
            num_connections=n_conn,
            include_readout_pad=(n_conn > 0),
        )

        ckpt = checkpoint_map.get(resolved_type) if checkpoint_map else None
        dlog = data_log_map.get(resolved_type) if data_log_map else None

        q_out = out_dir / q_name
        res = run_pipeline(
            design=q_design,
            output_root=str(q_out),
            pop_size=pop_size,
            generations=generations,
            target_tolerance=target_tolerance,
            ej_target=ham["Ej_MHz"],
            ec_target=ham["Ec_MHz"],
            palace_mpi_procs=palace_mpi_procs,
            palace_bin=palace_bin,
            model_checkpoint=ckpt,
            model_data_log=dlog,
            use_palace=use_palace,
            min_ratio=45.0,
            max_ratio=120.0,
            extended_params=extended_params,
            transmon_type=resolved_type,
            num_connections=n_conn,
        )

        # Optional active-learning refinement around high-uncertainty design regions
        if active_learning_rounds > 0 and dlog:
            from .surrogate import PhysicsNeMoSurrogate
            runner = SqdmetalCapacitanceRunner(
                output_root=str(q_out / "al_palace"),
                palace_bin=palace_bin,
                n_procs=palace_mpi_procs,
                transmon_type=resolved_type,
            )
            al_surr = PhysicsNeMoSurrogate(
                n_features=len(bounds),
                data_log_path=dlog,
                checkpoint_path=ckpt,
                transmon_type=resolved_type,
                default_num_connections=n_conn,
            )
            rng_al = np.random.default_rng(100 + idx)
            for _ in range(active_learning_rounds):
                best_vec = np.array([res["best_parameters"][k] for k in param_names], dtype=float)
                span = 0.08 * (bounds[:, 1] - bounds[:, 0])
                lo = np.maximum(bounds[:, 0], best_vec - span)
                hi = np.minimum(bounds[:, 1], best_vec + span)
                probe_cands = rng_al.uniform(lo, hi, size=(16, len(bounds)))
                al_surr.active_learning_step(
                    probe_cands, runner.evaluate, q_design, param_names, num_connections=n_conn, max_queries=1
                )
            res = run_pipeline(
                design=q_design,
                output_root=str(q_out),
                pop_size=pop_size,
                generations=generations,
                target_tolerance=target_tolerance,
                ej_target=ham["Ej_MHz"],
                ec_target=ham["Ec_MHz"],
                palace_mpi_procs=palace_mpi_procs,
                palace_bin=palace_bin,
                model_checkpoint=ckpt,
                model_data_log=dlog,
                use_palace=use_palace,
                min_ratio=45.0,
                max_ratio=120.0,
                extended_params=extended_params,
                transmon_type=resolved_type,
                num_connections=n_conn,
            )

        # Optional single-solve AWS Palace analytical Lj calibration
        calibration_info: dict[str, Any] | None = None
        if palace_calibrate:
            cal_runner = SqdmetalCapacitanceRunner(
                output_root=str(q_out / "cal_palace"),
                palace_bin=palace_bin,
                n_procs=palace_mpi_procs,
                transmon_type=resolved_type,
            )
            best_vec = np.array([res["best_parameters"][k] for k in param_names], dtype=float)
            update_qiskit_geometry(q_design, best_vec, param_names)
            _, ec_fem = cal_runner.evaluate(q_design, best_vec, run_name=f"{q_name}_cal")
            lj_bounds = (float(bounds[3, 0]), float(bounds[3, 1]))
            cal = calibrate_lj_from_palace(fq_target, ec_fem, lj_bounds=lj_bounds)
            res["best_parameters"]["lj"] = cal["Lj_calibrated_H"]
            res["best_metrics_mhz"] = {"Ej": cal["Ej_calibrated_MHz"], "Ec": cal["Ec_palace_MHz"]}
            res["achieved_cQED_metrics"]["fQ_GHz"] = cal["fQ_calibrated_GHz"]
            res["achieved_cQED_metrics"]["alpha_MHz"] = cal["Ec_palace_MHz"]
            res["achieved_cQED_metrics"]["Ej_Ec_ratio"] = cal["Ej_calibrated_MHz"] / max(1e-3, cal["Ec_palace_MHz"])
            res["result_source"] = "Single-solve AWS Palace analytical Lj calibration"
            calibration_info = cal
            (q_out / "optimization_result.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

        achieved_fq = float(res["achieved_cQED_metrics"]["fQ_GHz"])
        # Post-optimization frequency collision guard: if stochastic GA converged
        # within min_detuning_mhz of a previously placed qubit, re-optimize with tighter tolerance
        for attempt in range(3):
            too_close = any(
                abs(achieved_fq - prev_f) * 1000.0 < min_detuning_mhz
                for prev_f in achieved_freqs_ghz
            )
            if not too_close:
                break
            nudge_ghz = fq_target + (0.04 * (attempt + 1) * (1 if attempt % 2 == 0 else -1))
            nudge_ham = invert_hamiltonian(max(4.1, nudge_ghz), effective_alpha)
            res = run_pipeline(
                design=q_design,
                output_root=str(q_out),
                pop_size=max(pop_size, 80),
                generations=max(generations, 20),
                target_tolerance=min(target_tolerance, 0.015),
                ej_target=nudge_ham["Ej_MHz"],
                ec_target=nudge_ham["Ec_MHz"],
                palace_mpi_procs=palace_mpi_procs,
                palace_bin=palace_bin,
                model_checkpoint=ckpt,
                model_data_log=dlog,
                use_palace=use_palace,
                min_ratio=45.0,
                max_ratio=120.0,
                transmon_type=resolved_type,
                num_connections=n_conn,
            )
            achieved_fq = float(res["achieved_cQED_metrics"]["fQ_GHz"])
        achieved_freqs_ghz.append(achieved_fq)

        q_entry = {
            "name": q_name,
            "qubit_index": idx,
            "num_connections": n_conn,
            "transmon_type": resolved_type,
            "target_frequency_GHz": fq_target,
            "target_alpha_MHz": effective_alpha,
            "palace_calibration": calibration_info,
            **res,
        }
        qubit_results.append(q_entry)

        # Collect Qiskit Metal options for full multi-qubit chip assembly
        q_opts: dict[str, Any] = {}
        for k, v in res["best_parameters"].items():
            if k.lower() in ("lj", "l_j"):
                continue
            opt_name = k.split(".", 1)[1] if "." in k else k
            q_opts[opt_name] = f"{v:.3f}um"
        chip_specs.append({
            "name": q_name,
            "num_connections": n_conn,
            "transmon_type": resolved_type,
            "options": q_opts,
        })

    # Assemble full multi-qubit Qiskit Metal chip layout
    chip_image_path: str | None = None
    try:
        full_chip_design = create_multi_qubit_design(chip_specs)
        from qiskit_metal import view
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig = view(full_chip_design)
        png_file = out_dir / f"chip_{num_qubits}q_layout.png"
        fig.savefig(str(png_file), bbox_inches="tight", dpi=300)
        plt.close(fig)
        chip_image_path = str(png_file)
    except Exception:
        chip_image_path = None

    freq_comparison = compare_qubit_frequencies(
        qubit_results,
        edges=default_edges,
        min_detuning_mhz=min_detuning_mhz,
    )

    type_counts: dict[str, int] = {}
    for q in qubit_results:
        t = q["transmon_type"]
        type_counts[t] = type_counts.get(t, 0) + 1

    summary = {
        "num_qubits": num_qubits,
        "coupling_edges": [list(e) for e in default_edges],
        "transmon_type_distribution": type_counts,
        "frequency_comparison": freq_comparison,
        "qubits": qubit_results,
        "chip_layout_image": chip_image_path,
    }

    manifest_path = out_dir / "multi_qubit_result.json"
    manifest_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    summary["manifest_path"] = str(manifest_path)
    return summary


def print_multi_qubit_report(summary: dict[str, Any]) -> None:
    """Print an aligned ASCII multi-qubit optimization and frequency comparison report."""
    comp = summary["frequency_comparison"]
    print("\n" + "=" * 96)
    print(f"MULTI-QUBIT PROCESSOR OPTIMIZATION REPORT ({summary['num_qubits']} QUBITS)")
    print("=" * 96)
    print(f"Type Distribution    : {summary['transmon_type_distribution']}")
    print(f"Frequencies Distinct : {'PASS' if comp['all_frequencies_distinct'] else 'COLLISION DETECTED'}")
    print(f"Min Pairwise Detuning: {comp['min_pairwise_detuning_MHz']:.2f} MHz (Closest: {comp['closest_pair']})")
    print(f"Max Pairwise Detuning: {comp['max_pairwise_detuning_MHz']:.2f} MHz")
    print(f"Min Straddling Margin: {comp.get('min_straddling_margin_MHz', 0.0):.2f} MHz | Max Edge ZZ: {comp.get('max_edge_zz_kHz', 0.0):.1f} kHz")
    print("-" * 96)
    print(
        f"{'Qubit':<6} | {'Conns':>5} | {'Type':<10} | {'Target fQ':>10} | "
        f"{'Achieved fQ':>11} | {'Error':>8} | {'Alpha':>9} | {'Ej/Ec':>7}"
    )
    print("-" * 96)
    for row in comp["per_qubit_summary"]:
        print(
            f"{row['name']:<6} | {row['num_connections']:>5} | {row['transmon_type']:<10} | "
            f"{row['target_fQ_GHz']:>7.3f} GHz | {row['achieved_fQ_GHz']:>8.3f} GHz | "
            f"{row['frequency_error_MHz']:>5.1f} MHz | {row['alpha_MHz']:>6.1f} MHz | "
            f"{row['Ej_Ec_ratio']:>7.2f}"
        )
    print("=" * 96)


def verify_coupled_patch_palace(
    qubit_specs: list[dict[str, Any]],
    *,
    output_root: str | Path = "chip_patch_verify",
    run_name: str = "patch_2q",
    palace_bin: str = DEFAULT_PALACE_PATH,
    palace_mpi_procs: int | None = None,
    pitch_mm: float = 2.2,
) -> dict[str, Any]:
    """Run live AWS Palace 3D FEM on a multi-qubit planar patch to quantify inter-qubit crosstalk."""
    patch_design = create_multi_qubit_design(qubit_specs, pitch_mm=pitch_mm, margin_mm=1.6)
    runner = SqdmetalCapacitanceRunner(
        output_root=str(output_root),
        palace_bin=palace_bin,
        n_procs=palace_mpi_procs or default_mpi_procs(),
        transmon_type="pocket",
        retain_visualization=False,
    )
    mat = runner.run_capacitance_matrix(patch_design, run_name=run_name)
    stats = extract_patch_crosstalk_matrix(mat, num_qubits=len(qubit_specs))
    return {
        "qubit_names": [q.get("name", f"Q{i}") for i, q in enumerate(qubit_specs)],
        "pitch_mm": pitch_mm,
        **stats,
    }
