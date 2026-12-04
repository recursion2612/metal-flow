"""Tests for transmon types, automatic connection-based selection, and 9-qubit optimization."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest

from src.cad import (
    TRANSMON_TYPES,
    create_multi_qubit_design,
    create_transmon_design,
    extract_patch_crosstalk_matrix,
    extract_transmon_c_sigma,
    get_transmon_param_spec,
    resolve_transmon_type,
    select_transmon_type,
)
from src.multi_qubit import (
    MAX_QUBITS,
    allocate_distinct_frequencies,
    calibrate_lj_from_palace,
    compare_qubit_frequencies,
    default_processor_topology,
    estimate_zz_crosstalk_khz,
    optimize_multi_qubit_chip,
    validate_distinct_frequencies,
)


def test_select_transmon_type_by_connection_count():
    assert select_transmon_type(0) == "circular"
    assert select_transmon_type(1) == "circular"
    assert select_transmon_type(2) == "grounded"
    assert select_transmon_type(3) == "grounded"
    assert select_transmon_type(4) == "pocket"
    assert select_transmon_type(5) == "pocket"
    assert select_transmon_type(6) == "pocket"

    with pytest.raises(ValueError):
        select_transmon_type(-1)


def test_resolve_transmon_type():
    assert resolve_transmon_type("auto", num_connections=1) == "circular"
    assert resolve_transmon_type("auto", num_connections=2) == "grounded"
    assert resolve_transmon_type("auto", num_connections=5) == "pocket"
    assert resolve_transmon_type("xmon") == "grounded"
    assert resolve_transmon_type("concentric") == "circular"
    assert resolve_transmon_type("pocket") == "pocket"


def test_cad_creates_all_transmon_types():
    pytest.importorskip("qiskit_metal")

    d_circ = create_transmon_design(transmon_type="auto", num_connections=1)
    assert d_circ._transmon_type == "circular"
    assert "rad_o" in d_circ.components["Q1"].options

    d_gnd = create_transmon_design(transmon_type="auto", num_connections=3)
    assert d_gnd._transmon_type == "grounded"
    assert "cross_length" in d_gnd.components["Q1"].options
    assert len(d_gnd.components["Q1"].options.connection_pads) == 3

    d_pkt6 = create_transmon_design(transmon_type="auto", num_connections=5)
    assert d_pkt6._transmon_type == "pocket"
    assert len(d_pkt6.components["Q1"].options.connection_pads) == 5


def test_extract_c_sigma_grounded_and_circular():
    # Grounded Xmon: terminal 1 is island, C_11 is total self-capacitance
    mat_grounded_2x2 = np.array([
        [1.18e-12, -1.82e-13],
        [-1.82e-13, 1.87e-13],
    ])
    c_gnd = extract_transmon_c_sigma(mat_grounded_2x2, transmon_type="grounded")
    assert np.isclose(c_gnd, 1.87e-13)

    # Grounded Xmon with 2 couplers (4x4 matrix): still uses island self-capacitance C_11
    mat_grounded_4x4 = np.array([
        [1.37e-12, -1.66e-13, -1.06e-13, -9.91e-14],
        [-1.66e-13, 1.72e-13, -9.2e-16, -7.8e-16],
        [-1.06e-13, -9.2e-16, 1.07e-13, -6.0e-18],
        [-9.91e-14, -7.8e-16, -6.0e-18, 1.00e-13],
    ])
    c_gnd_4 = extract_transmon_c_sigma(mat_grounded_4x4, transmon_type="grounded")
    assert np.isclose(c_gnd_4, 1.72e-13)

    # Circular concentric: 3x3 floating differential capacitance
    mat_circ = np.array([
        [1.03e-12, -54.4e-15, -21.6e-15],
        [-54.4e-15, 137.4e-15, -62.9e-15],
        [-21.6e-15, -62.9e-15, 96.9e-15],
    ])
    c_circ = extract_transmon_c_sigma(mat_circ, transmon_type="circular")
    expected = 62.9e-15 + (54.4e-15 * 21.6e-15) / (54.4e-15 + 21.6e-15)
    assert np.isclose(c_circ, expected)


def test_surrogate_transmon_type_isolation(tmp_path: Path):
    pytest.importorskip("physicsnemo")
    from src.surrogate import PhysicsNeMoSurrogate

    csv_path = tmp_path / "train.csv"
    ckpt_path = tmp_path / "model.mdlus"
    surr = PhysicsNeMoSurrogate(
        n_features=4,
        data_log_path=csv_path,
        checkpoint_path=ckpt_path,
        transmon_type="grounded",
    )
    _, bounds = get_transmon_param_spec("grounded")
    rng = np.random.default_rng(7)
    for _ in range(8):
        x = rng.uniform(bounds[:, 0], bounds[:, 1])
        surr.log_and_append_sample(x, [18000.0, 180.0])
    surr.fit(epochs=5, validation_split=0.2, evaluation_seed=7)

    # Loading with matching type succeeds
    reloaded = PhysicsNeMoSurrogate(
        n_features=4,
        data_log_path=csv_path,
        checkpoint_path=ckpt_path,
        transmon_type="grounded",
    )
    assert reloaded.is_trained is True

    # Loading with mismatched type rejects checkpoint rather than silently mixing physics
    mismatched = PhysicsNeMoSurrogate(
        n_features=4,
        data_log_path=csv_path,
        checkpoint_path=ckpt_path,
        transmon_type="circular",
    )
    assert mismatched.is_trained is False


def test_distinct_frequency_allocation_and_collision_rejection():
    conns, edges = default_processor_topology(9)
    assert len(conns) == 9
    assert set(select_transmon_type(c) for c in conns) == set(TRANSMON_TYPES)

    freqs = allocate_distinct_frequencies(9, edges=edges)
    assert len(freqs) == 9
    validate_distinct_frequencies(freqs, min_detuning_mhz=100.0)

    # Duplicate / colliding frequencies must be rejected
    with pytest.raises(ValueError, match="Frequency collision"):
        validate_distinct_frequencies([4.5, 4.5, 5.0], min_detuning_mhz=50.0)
    with pytest.raises(ValueError, match="Frequency collision"):
        validate_distinct_frequencies([4.50, 4.52, 5.00], min_detuning_mhz=50.0)

    # Cannot exceed 9 qubits
    with pytest.raises(ValueError):
        allocate_distinct_frequencies(10)
    assert MAX_QUBITS == 9


def test_optimize_nine_qubits_heterogeneous_end_to_end(tmp_path: Path, monkeypatch):
    pytest.importorskip("physicsnemo")
    from src.surrogate import PhysicsNeMoSurrogate
    from src.inverse_design import invert_hamiltonian

    # Mock surrogate prediction using exact physical Ej from Lj and interpolated Ec
    def mock_predict(self, population):
        n = len(population)
        lj = np.maximum(population[:, 3], 1e-12)
        phi0 = 2.067833848e-15
        h = 6.62607015e-34
        ej = (phi0**2 / (4.0 * np.pi**2 * lj * h)) * 1e-6
        # Provide tunable Ec inside [150, 350] MHz based on param_0..2
        if self.transmon_type == "grounded":
            ec = np.clip(320.0 - 0.85 * population[:, 1], 120.0, 260.0)
        elif self.transmon_type == "circular":
            ec = np.clip(450.0 - 0.90 * population[:, 0], 150.0, 350.0)
        else:
            ec = np.clip(550.0 - 0.65 * population[:, 0], 160.0, 400.0)
        return np.column_stack([ej, ec]), np.zeros(n)

    monkeypatch.setattr(PhysicsNeMoSurrogate, "predict", mock_predict)

    summary = optimize_multi_qubit_chip(
        num_qubits=9,
        output_root=str(tmp_path / "chip_9q"),
        pop_size=60,
        generations=12,
        use_palace=False,
    )

    assert summary["num_qubits"] == 9
    assert len(summary["qubits"]) == 9
    assert set(summary["transmon_type_distribution"].keys()) == set(TRANSMON_TYPES)
    comp = summary["frequency_comparison"]
    assert comp["all_frequencies_distinct"] is True
    assert comp["min_pairwise_detuning_MHz"] >= 50.0
    assert len(comp["detuning_matrix_MHz"]) == 9
    assert (tmp_path / "chip_9q" / "multi_qubit_result.json").exists()


def test_create_multi_qubit_design_up_to_nine():
    pytest.importorskip("qiskit_metal")
    conns, _ = default_processor_topology(9)
    specs = [{"name": f"Q{i}", "num_connections": c} for i, c in enumerate(conns)]
    design = create_multi_qubit_design(specs)
    assert len(design.components) == 9
    with pytest.raises(ValueError):
        create_multi_qubit_design([{"name": f"Q{i}"} for i in range(10)])


def test_surrogate_capacitance_v3_analytical_ej_and_connection_conditioning(tmp_path: Path):
    pytest.importorskip("physicsnemo")
    from src.surrogate import PhysicsNeMoSurrogate

    csv_path = tmp_path / "pocket_multi.csv"
    ckpt_path = tmp_path / "pocket_multi.mdlus"
    surr = PhysicsNeMoSurrogate(
        n_features=4,
        data_log_path=csv_path,
        checkpoint_path=ckpt_path,
        transmon_type="pocket",
        prediction_mode="capacitance",
        connection_conditioned=True,
        store_connections=True,
    )
    _, bounds = get_transmon_param_spec("pocket")
    rng = np.random.default_rng(123)
    for idx in range(24):
        x = rng.uniform(bounds[:, 0], bounds[:, 1])
        n_conn = 1 if idx < 12 else 5
        ej_true = float(PhysicsNeMoSurrogate._lj_to_ej_mhz(x[3]))
        # Higher coupler degree systematically lowers Ec via higher shunting C_sigma
        ec_true = float(np.clip(520.0 - 0.5 * x[0] - 12.0 * (n_conn - 1), 180.0, 500.0))
        surr.log_and_append_sample(x, [ej_true, ec_true], num_connections=n_conn)

    ev = surr.fit(epochs=80, validation_split=0.2, evaluation_seed=11)
    assert ev["model_version"] == "capacitance_c_sigma_v3"
    assert ev["train_metrics"]["ej_mae_mhz"] < 1e-6
    assert ev["train_metrics"]["ej_accuracy_percent"] == 100.0

    probe = np.array([[450.0, 50.0, 20.0, 9.0e-9]])
    c1, _ = surr.predict_capacitance(probe, n_mc_samples=5, num_connections=1)
    c5, _ = surr.predict_capacitance(probe, n_mc_samples=5, num_connections=5)
    assert c1.shape == (1,) and c5.shape == (1,)
    # 5-connection loading should predict noticeably larger capacitance than 1-connection
    assert float(c5[0]) > float(c1[0])


def test_extended_10node_params_and_meshgraphnet_for_all_types():
    pytest.importorskip("physicsnemo")
    import torch
    from src.surrogate import MeshGraphNet

    for t in TRANSMON_TYPES:
        names, bounds = get_transmon_param_spec(t, extended_params=True)
        assert len(names) == 10
        assert bounds.shape == (10, 2)
        assert np.all(bounds[:, 1] > bounds[:, 0])

    for n_nodes in (3, 4, 9, 10, 11):
        net = MeshGraphNet(in_features=n_nodes, out_features=1, hidden_dim=16, n_layers=2)
        out = net(torch.randn(2, n_nodes))
        assert out.shape == (2, 1)


def test_zz_crosstalk_and_straddling_aware_frequency_allocator():
    # Near-straddling should yield higher ZZ crosstalk than well-detuned spacing
    zz_straddle = estimate_zz_crosstalk_khz(221.0, 220.0, 220.0, j_mhz=5.0)
    zz_detuned = estimate_zz_crosstalk_khz(480.0, 220.0, 220.0, j_mhz=5.0)
    assert zz_straddle > zz_detuned * 5.0

    conns, edges = default_processor_topology(9)
    alphas = [265.0 if c <= 1 else (185.0 if c <= 3 else 255.0) for c in conns]
    freqs = allocate_distinct_frequencies(9, edges=edges, alphas_mhz=alphas)
    validate_distinct_frequencies(freqs, min_detuning_mhz=100.0)

    dummy_qubits = [
        {
            "name": f"Q{i}",
            "transmon_type": select_transmon_type(conns[i]),
            "num_connections": conns[i],
            "target_frequency_GHz": freqs[i],
            "achieved_cQED_metrics": {"fQ_GHz": freqs[i], "alpha_MHz": alphas[i], "Ej_Ec_ratio": 75.0},
        }
        for i in range(9)
    ]
    comp = compare_qubit_frequencies(dummy_qubits, edges=edges, min_detuning_mhz=50.0)
    assert comp["all_frequencies_distinct"] is True
    assert "max_edge_zz_kHz" in comp
    assert "min_straddling_margin_MHz" in comp
    assert all("zz_crosstalk_kHz" in e for e in comp["edge_detunings"])


def test_calibrate_lj_from_palace_exact_match():
    # For Ec=225 MHz and target fQ=5.000 GHz: Ej_req = (5225)^2 / (8*225) = 15167.01 MHz
    cal = calibrate_lj_from_palace(5.000, 225.0)
    assert abs(cal["fQ_calibrated_GHz"] - 5.000) < 1e-4
    assert cal["clamped"] is False
    assert 6.0 < cal["Lj_calibrated_nH"] < 14.0


def test_extract_patch_crosstalk_matrix_and_active_learning(tmp_path: Path):
    pytest.importorskip("physicsnemo")
    from src.surrogate import PhysicsNeMoSurrogate

    mat_4x4 = np.array([
        [2.0e-12, -8.0e-14, -7.5e-14, -2.0e-14],
        [-8.0e-14, 1.1e-13, -1.5e-15, -3.0e-16],
        [-7.5e-14, -1.5e-15, 9.5e-14, -4.0e-16],
        [-2.0e-14, -3.0e-16, -4.0e-16, 4.0e-14],
    ])
    stats = extract_patch_crosstalk_matrix(mat_4x4, num_qubits=2)
    assert stats["matrix_dim"] == 4
    assert np.isclose(stats["primary_inter_qubit_crosstalk_fF"][0], 1.5)

    # Active learning step queries high-uncertainty point and logs it
    csv_path = tmp_path / "al.csv"
    ckpt_path = tmp_path / "al.mdlus"
    surr = PhysicsNeMoSurrogate(n_features=4, data_log_path=csv_path, checkpoint_path=ckpt_path)
    calls = []

    def fake_eval(design, vec, run_name):
        calls.append(run_name)
        return float(PhysicsNeMoSurrogate._lj_to_ej_mhz(vec[3])), 280.0

    class _DummyComp:
        options = {"pad_width": "450um", "pad_height": "40um", "pad_gap": "20um"}

    class _DummyDesign:
        components = {"Q1": _DummyComp()}
        def rebuild(self):
            pass

    cands = np.array([[450.0, 40.0, 20.0, 9.0e-9], [460.0, 45.0, 22.0, 10.0e-9]])
    report = surr.active_learning_step(cands, fake_eval, _DummyDesign(), ["Q1.pad_width", "Q1.pad_height", "Q1.pad_gap", "lj"], max_queries=1)
    assert report["queries_executed"] == 1
    assert len(surr.X_train) == 1
    assert len(calls) == 1
