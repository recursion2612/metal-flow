"""Generate publication-grade 300-DPI figures for the Report and PPTX presentation."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.path import Path as MplPath

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import torch
from src.cad import create_multi_qubit_design, create_transmon_design, get_transmon_param_spec
from src.multi_qubit import default_processor_topology
from src.surrogate import PhysicsNeMoSurrogate

FIG_DIR = ROOT / "docs" / "report_figures"


def compute_strict_audit_metrics(runs: list[tuple[str, str, Path]]) -> dict[str, dict]:
    """Compute strict <=1%, <=2%, <=5% accuracies, Train-vs-Test gap, R^2, and leak check."""
    results: dict[str, dict] = {}
    for key, ttype, run_dir in runs:
        train_df = pd.concat([
            pd.read_csv(run_dir / "training_data/train_samples.csv"),
            pd.read_csv(run_dir / "training_data/validation_samples.csv"),
        ], ignore_index=True)
        test_df = pd.read_csv(run_dir / "training_data/test_samples.csv")
        eval_json = json.loads((run_dir / "training_data/checkpoints/training_evaluation.json").read_text())
        pcols = [c for c in train_df.columns if c.startswith("param_")]
        _, bounds = get_transmon_param_spec(ttype, extended_params=False)
        span = bounds[:3, 1] - bounds[:3, 0]

        X_tr = train_df[pcols].to_numpy(float)
        X_te = test_df[pcols].to_numpy(float)
        c_tr = train_df["num_connections"].to_numpy(float) if "num_connections" in train_df else np.ones(len(X_tr))
        c_te = test_df["num_connections"].to_numpy(float) if "num_connections" in test_df else np.ones(len(X_te))
        y_ec_tr = train_df["Ec_MHz"].to_numpy(float)
        y_ec_te = test_df["Ec_MHz"].to_numpy(float)

        geom_tr = (X_tr[:, :3] - bounds[:3, 0]) / span
        geom_te = (X_te[:, :3] - bounds[:3, 0]) / span
        dupes = 0
        min_d = float("inf")
        for i in range(len(geom_te)):
            mask = np.abs(c_tr - c_te[i]) < 0.5
            if np.any(mask):
                md = float(np.min(np.max(np.abs(geom_tr[mask] - geom_te[i]), axis=1)))
                min_d = min(min_d, md)
                if md < 1e-4:
                    dupes += 1

        surr = PhysicsNeMoSurrogate(
            n_features=len(pcols),
            data_log_path=str(run_dir / "training_data/active_learning_log.csv"),
            checkpoint_path=str(run_dir / "training_data/checkpoints/nemo_surrogate.mdlus"),
            transmon_type=ttype,
        )
        surr.model.eval()

        def _det_ec(X: np.ndarray, conns: np.ndarray) -> np.ndarray:
            xt = surr._build_model_inputs(X, num_connections=conns)
            xn = (xt - surr.x_min) / (surr.x_max - surr.x_min)
            with torch.no_grad():
                pn = surr.model(torch.tensor(xn, dtype=torch.float32).to(surr.device)).cpu().numpy()
            return surr._decode_raw_predictions(pn, X)[:, 1]

        pred_tr = _det_ec(X_tr, c_tr)
        pred_te = _det_ec(X_te, c_te)
        rel_tr = np.abs(pred_tr - y_ec_tr) / y_ec_tr * 100.0
        rel_te = np.abs(pred_te - y_ec_te) / y_ec_te * 100.0
        ss_res = float(np.sum((y_ec_te - pred_te) ** 2))
        ss_tot = float(np.sum((y_ec_te - np.mean(y_ec_te)) ** 2))

        results[key] = {
            "transmon_type": ttype,
            "train_val_n": int(len(X_tr)),
            "test_n": int(len(X_te)),
            "exact_duplicates": dupes,
            "min_geom_dist": round(min_d, 4),
            "train_ec_mae_mhz": float(np.mean(np.abs(pred_tr - y_ec_tr))),
            "train_ec_mean_rel_pct": float(np.mean(rel_tr)),
            "test_ec_mae_mhz": float(np.mean(np.abs(pred_te - y_ec_te))),
            "test_ec_mean_rel_pct": float(np.mean(rel_te)),
            "test_ec_median_rel_pct": float(np.median(rel_te)),
            "test_ec_p95_rel_pct": float(np.percentile(rel_te, 95)),
            "test_ec_max_rel_pct": float(np.max(rel_te)),
            "test_ec_acc_1pct": float(np.mean(rel_te <= 1.0) * 100.0),
            "test_ec_acc_2pct": float(np.mean(rel_te <= 2.0) * 100.0),
            "test_ec_acc_3pct": float(np.mean(rel_te <= 3.0) * 100.0),
            "test_ec_acc_5pct": float(np.mean(rel_te <= 5.0) * 100.0),
            "test_ec_r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0,
            "mc_eval_ec_mae_mhz": float(eval_json["independent_test"]["ec_mae_mhz"]),
            "mc_eval_ec_f1": float(eval_json["independent_test"]["ec_f1"]),
        }
    return results


def _plot_qiskit_polys(ax, design, title: str, subtitle: str, accent: str) -> None:
    """Render actual Qiskit Metal shapely polygons and paths onto a matplotlib axis."""
    sx = float(str(design.chips.main.size["size_x"]).replace("mm", ""))
    sy = float(str(design.chips.main.size["size_y"]).replace("mm", ""))
    ax.add_patch(
        patches.Rectangle(
            (-sx / 2, -sy / 2), sx, sy,
            facecolor="#E2E8F0", edgecolor="#64748B", linewidth=0.8, zorder=0
        )
    )

    def _draw_table(tbl):
        if tbl is None or tbl.empty:
            return
        for _, row in tbl.iterrows():
            geom = row["geometry"]
            if geom is None or geom.is_empty:
                continue
            if geom.geom_type in ("LineString", "MultiLineString"):
                width = float(row.get("width", 0.01) or 0.01)
                geom = geom.buffer(width / 2.0, cap_style=2)
            geoms = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
            for g in geoms:
                if g.is_empty or not hasattr(g, "exterior"):
                    continue
                if row.get("subtract", False):
                    x, y = g.exterior.xy
                    ax.fill(x, y, facecolor="#FFFFFF", edgecolor="#94A3B8", linewidth=0.5, zorder=1)
                else:
                    ext = np.asarray(g.exterior.coords)
                    verts = [ext]
                    codes = [np.full(len(ext), MplPath.LINETO, dtype=np.uint8)]
                    codes[0][0] = MplPath.MOVETO
                    codes[0][-1] = MplPath.CLOSEPOLY
                    for interior in g.interiors:
                        hole = np.asarray(interior.coords)
                        verts.append(hole)
                        hc = np.full(len(hole), MplPath.LINETO, dtype=np.uint8)
                        hc[0] = MplPath.MOVETO
                        hc[-1] = MplPath.CLOSEPOLY
                        codes.append(hc)
                    compound = MplPath(np.vstack(verts), np.concatenate(codes))
                    ax.add_patch(
                        patches.PathPatch(
                            compound,
                            facecolor=accent,
                            edgecolor="#0F172A",
                            linewidth=0.6,
                            alpha=0.92,
                            zorder=2,
                        )
                    )

    _draw_table(design.qgeometry.tables.get("poly"))
    _draw_table(design.qgeometry.tables.get("path"))

    ax.set_aspect("equal")
    ax.set_title(f"{title}\n{subtitle}", fontsize=9.5, fontweight="bold", color="#0F172A", pad=6)
    ax.set_xlabel("X (mm)", fontsize=8)
    ax.set_ylabel("Y (mm)", fontsize=8)
    ax.tick_params(labelsize=7.5)


def make_transmon_types_figure() -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), dpi=300)

    d_circ = create_transmon_design(transmon_type="circular", num_connections=1, chip_size_x="2.0mm", chip_size_y="1.6mm")
    d_gnd = create_transmon_design(transmon_type="grounded", num_connections=3, chip_size_x="2.0mm", chip_size_y="1.6mm")
    d_pkt = create_transmon_design(transmon_type="pocket", num_connections=5, chip_size_x="2.0mm", chip_size_y="1.6mm")

    _plot_qiskit_polys(axes[0], d_circ, "Circular (TransmonConcentric)", "Auto-selected for 0–1 connections", "#0284C7")
    _plot_qiskit_polys(axes[1], d_gnd, "Grounded Xmon (TransmonCross)", "Auto-selected for 2–3 connections", "#0D9488")
    _plot_qiskit_polys(axes[2], d_pkt, "Floating Pocket (TransmonPocket6)", "Auto-selected for 4–6 connections", "#4F46E5")

    for ax in axes:
        ax.set_xlim(-1.0, 1.0)
        ax.set_ylim(-0.8, 0.8)

    plt.tight_layout()
    out = FIG_DIR / "fig_transmon_types.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def make_model_comparison_figure(audit_by_type: dict[str, dict]) -> Path:
    """Plot strict <=1%, <=2%, <=5% Ec accuracy and Train-vs-Test generalization gap."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    types = ["pocket", "grounded", "circular"]
    labels = ["Pocket (1000-bed)\n(1,4,5,6 pads)", "Grounded (120)\n(Xmon Cross)", "Circular (120)\n(Concentric)"]

    acc_1 = [float(audit_by_type[t]["test_ec_acc_1pct"]) for t in types]
    acc_2 = [float(audit_by_type[t]["test_ec_acc_2pct"]) for t in types]
    acc_5 = [float(audit_by_type[t]["test_ec_acc_5pct"]) for t in types]

    tr_mean = [float(audit_by_type[t]["train_ec_mean_rel_pct"]) for t in types]
    te_mean = [float(audit_by_type[t]["test_ec_mean_rel_pct"]) for t in types]
    te_max = [float(audit_by_type[t]["test_ec_max_rel_pct"]) for t in types]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.7), dpi=300)
    x = np.arange(len(types))
    w = 0.25

    b1 = ax1.bar(x - w, acc_1, width=w, color="#0F2942", label=r"$E_c$ Acc. ($\leq 1\%$ err)")
    b2 = ax1.bar(x, acc_2, width=w, color="#0284C7", label=r"$E_c$ Acc. ($\leq 2\%$ err)")
    b3 = ax1.bar(x + w, acc_5, width=w, color="#0D9488", label=r"$E_c$ Acc. ($\leq 5\%$ err)")
    ax1.axhline(90.0, color="#DC2626", linestyle="--", linewidth=1.0, label="90% Target Benchmark")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.3)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Untouched Holdout Accuracy (%)", fontsize=8.8)
    ax1.set_title(r"Strict $E_c$ Accuracy Across Error Tolerances", fontsize=9.5, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=7.2)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    for bar in list(b1) + list(b2) + list(b3):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.6, fontweight="bold")

    bt = ax2.bar(x - w, tr_mean, width=w, color="#64748B", label=r"Train Mean Rel. $E_c$ Err (%)")
    bm = ax2.bar(x, te_mean, width=w, color="#0D9488", label=r"Test Mean Rel. $E_c$ Err (%)")
    bx = ax2.bar(x + w, te_max, width=w, color="#D97706", label=r"Test Max Rel. $E_c$ Err (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.3)
    ax2.set_ylabel(r"Relative Charging Energy Error $|\hat{E}_c - E_c| / E_c$ (%)", fontsize=8.5)
    ylim2 = max(max(te_max) * 1.32, 4.5)
    ax2.set_ylim(0, ylim2)
    ax2.set_title(r"Train vs. Holdout Test $E_c$ Generalization Gap", fontsize=9.5, fontweight="bold")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper right", fontsize=7.2)

    for bar in list(bt) + list(bm) + list(bx):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + ylim2 * 0.02, f"{h:.2f}%", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color="#0F172A")

    plt.tight_layout()
    out = FIG_DIR / "fig_model_comparison.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def make_nine_qubit_figures(summary_9q: dict) -> tuple[Path, Path]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    comp = summary_9q["frequency_comparison"]
    rows = comp["per_qubit_summary"]
    edges = summary_9q["coupling_edges"]

    # Figure A: 3x3 Topology Graph + Actual Qiskit Metal 9-Qubit Chip Layout
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=300)

    type_colors = {"circular": "#0284C7", "grounded": "#0D9488", "pocket": "#4F46E5"}
    coords = {i: (i % 3, 2 - (i // 3)) for i in range(9)}

    for u, v in edges:
        x1, y1 = coords[u]
        x2, y2 = coords[v]
        ax1.plot([x1, x2], [y1, y2], color="#64748B", linewidth=2.2, zorder=1)
        det = abs(rows[u]["achieved_fQ_GHz"] - rows[v]["achieved_fQ_GHz"]) * 1000.0
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax1.text(
            mx, my, f"{det:.0f} MHz",
            fontsize=6.5, color="#0F172A", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.6),
            zorder=2,
        )

    ax1.set_aspect("equal")
    for i, r in enumerate(rows):
        cx, cy = coords[i]
        t = r["transmon_type"]
        circ = patches.Circle((cx, cy), radius=0.32, facecolor=type_colors[t], edgecolor="#0F172A", linewidth=1.6, zorder=3)
        ax1.add_patch(circ)
        short_t = {"circular": "CIRC", "grounded": "XMON", "pocket": "POCK"}.get(t, t[:4].upper())
        ax1.text(
            cx, cy + 0.09, f"{r['name']} ({short_t})",
            color="white", fontsize=7.5, fontweight="bold", ha="center", va="center", zorder=4,
        )
        ax1.text(
            cx, cy - 0.03, f"{r['achieved_fQ_GHz']:.3f} GHz",
            color="#F8FAFC", fontsize=7.0, ha="center", va="center", zorder=4,
        )
        ax1.text(
            cx, cy - 0.14, f"conns = {r['num_connections']}",
            color="#CBD5E1", fontsize=6.4, ha="center", va="center", zorder=4,
        )

    legend_handles = [
        patches.Patch(color="#0284C7", label="Circular (0–1 conn)"),
        patches.Patch(color="#0D9488", label="Grounded Xmon (2–3 conn)"),
        patches.Patch(color="#4F46E5", label="Floating Pocket (4–6 conn)"),
    ]
    ax1.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=3, fontsize=7.2)
    ax1.set_xlim(-0.55, 2.55)
    ax1.set_ylim(-0.55, 2.55)
    ax1.set_xticks([])
    ax1.set_yticks([])
    ax1.set_title("9-Qubit Heterogeneous Topology & Edge Detunings", fontsize=9.5, fontweight="bold")

    # Right: Render actual 9-qubit Qiskit Metal CAD polygons
    chip_specs = []
    for q in summary_9q["qubits"]:
        q_opts = {}
        for k, v in q["best_parameters"].items():
            if k.lower() in ("lj", "l_j"):
                continue
            opt_name = k.split(".", 1)[1] if "." in k else k
            q_opts[opt_name] = f"{v:.3f}um"
        chip_specs.append({
            "name": q["name"],
            "num_connections": q["num_connections"],
            "transmon_type": q["transmon_type"],
            "options": q_opts,
        })
    full_design = create_multi_qubit_design(chip_specs, pitch_mm=2.2, margin_mm=1.6)
    _plot_qiskit_polys(ax2, full_design, "Synthesized 9-Qubit Chip Layout (Qiskit Metal)", "3x3 Heterogeneous Die (7.6 mm x 7.6 mm)", "#0F2942")

    plt.tight_layout()
    out_topo = FIG_DIR / "fig_9qubit_topology_and_chip.png"
    plt.savefig(out_topo, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure B: Frequency Allocation & Pairwise Detuning Matrix
    fig2, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(10.5, 4.1), dpi=300)

    q_names = [r["name"] for r in rows]
    targets = [r["target_fQ_GHz"] for r in rows]
    achieved = [r["achieved_fQ_GHz"] for r in rows]
    colors = [type_colors[r["transmon_type"]] for r in rows]

    idx = np.arange(len(rows))
    ax_l.scatter(idx, targets, marker="o", s=65, facecolors="none", edgecolors="#DC2626", linewidths=1.5, label="Target Frequency", zorder=4)
    ax_l.bar(idx, achieved, width=0.55, color=colors, alpha=0.88, edgecolor="#0F172A", linewidth=0.7, label="Achieved Frequency", zorder=3)
    for i, (t_f, a_f) in enumerate(zip(targets, achieved)):
        ax_l.text(i, max(a_f, t_f) + 0.10, f"{a_f:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#0F172A")
    ax_l.set_xticks(idx)
    ax_l.set_xticklabels([f"{r['name']}\n({r['transmon_type'][:4]})" for r in rows], fontsize=7.5)
    ax_l.set_ylim(3.5, 6.4)
    ax_l.set_ylabel("Qubit Transition Frequency $f_{01}$ (GHz)", fontsize=8.5)
    ax_l.set_title("Non-Colliding Frequency Allocation Across 9 Qubits", fontsize=9.5, fontweight="bold")
    ax_l.grid(axis="y", linestyle=":", alpha=0.5)
    ax_l.legend(loc="lower right", fontsize=7.5)

    det_mat = np.array(comp["detuning_matrix_MHz"], dtype=float)
    im = ax_r.imshow(det_mat, cmap="YlGnBu", interpolation="nearest")
    ax_r.set_xticks(idx)
    ax_r.set_yticks(idx)
    ax_r.set_xticklabels(q_names, fontsize=7.5)
    ax_r.set_yticklabels(q_names, fontsize=7.5)
    for i in range(len(q_names)):
        for j in range(len(q_names)):
            val = det_mat[i, j]
            txt_col = "white" if val > np.max(det_mat) * 0.55 else "#0F172A"
            ax_r.text(j, i, f"{val:.0f}" if i != j else "—", ha="center", va="center", fontsize=6.5, color=txt_col, fontweight="bold" if i != j else "normal")
    cbar = fig2.colorbar(im, ax=ax_r, fraction=0.046, pad=0.04)
    cbar.set_label(r"Pairwise Detuning $|f_i - f_j|$ (MHz)", fontsize=8)
    ax_r.set_title(f"Pairwise Detuning Matrix (Min = {comp['min_pairwise_detuning_MHz']:.1f} MHz)", fontsize=9.5, fontweight="bold")

    plt.tight_layout()
    out_freq = FIG_DIR / "fig_9qubit_frequency_comparison.png"
    plt.savefig(out_freq, dpi=300, bbox_inches="tight")
    plt.close(fig2)

    return out_topo, out_freq


def make_physicsnemo_architecture_figure() -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10.2, 2.75), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 2.75)
    ax.axis("off")

    boxes = [
        (0.2, 0.55, 2.0, 1.55, "#EFF6FF", "#1D4ED8", "1. Inputs & Exact Physics\n\n• 3D / 9D Geometry + $N_c$\n• Type: Pocket / Xmon / Circ.\n• Analytical $E_j(L_j)$ [0 err]\n• Min-Max Norm $[0, 1]$"),
        (2.45, 0.55, 2.0, 1.55, "#F0FDFA", "#0F766E", "2. Graph Construction\n\n• Features: $[x_{\\mathrm{norm}},\\, i/(D-1)]$\n• $K_4$ Dense / 11-Node EM\n• Coupler Degree Edges\n• Bidirectional Coupling"),
        (4.75, 0.55, 2.15, 1.55, "#EEF2FF", "#4338CA", "3. PhysicsNeMo MPNN\n\n• Edge + Node MLPs (SiLU)\n• 3 Message-Passing Layers\n• Mean Pool Residual\n• MC-Dropout ($p = 0.10$)"),
        (7.2, 0.55, 2.55, 1.55, "#FFFBEB", "#B45309", "4. Inference & Calibration\n\n• Output: $\\ln(\\hat{C}_{\\Sigma,\\mathrm{fF}})$\n• $\\hat{E}_c = e^2 / (2\\hat{C}_\\Sigma h)$\n• Epistemic Std $\\sigma_{E_c}$ ($T=20$)\n• + 1-Solve Palace $L_j^*$ Calib."),
    ]
    for bx, by, bw, bh, fc, ec, txt in boxes:
        rect = patches.FancyBboxPatch(
            (bx, by), bw, bh,
            boxstyle="round,pad=0.08,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, linewidth=1.6,
        )
        ax.add_patch(rect)
        lines = txt.split("\n")
        ax.text(bx + bw / 2, by + bh - 0.16, lines[0], ha="center", va="top", fontsize=8.8, fontweight="bold", color=ec)
        ax.text(bx + 0.10, by + bh - 0.44, "\n".join(lines[2:]), ha="left", va="top", fontsize=7.8, color="#0F172A", linespacing=1.35)

    for ax_x in [2.16, 4.46, 6.96]:
        ax.annotate("", xy=(ax_x + 0.22, 1.32), xytext=(ax_x - 0.04, 1.32),
                    arrowprops=dict(arrowstyle="->", lw=2.0, color="#334155"))

    ax.text(5.0, 2.48, "NVIDIA PhysicsNeMo MeshGraphNet Surrogate Pipeline", ha="center", va="center", fontsize=11, fontweight="bold", color="#0F172A")
    ax.text(5.0, 0.20, "Training: AdamW (lr=1e-3, wd=1e-4) | Early Stopping on Validation Loss | Speedup > 150,000x vs AWS Palace 3D FEM",
            ha="center", va="center", fontsize=8.0, style="italic", color="#475569")

    plt.tight_layout()
    out = FIG_DIR / "fig_physicsnemo_architecture.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def make_calibration_and_zz_figure(summary_9q: dict, palace_verif: dict) -> Path:
    """Plot pre-calibration v3 surrogate Ec / post-calibration fQ errors and static edge ZZ crosstalk."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    comp = summary_9q["frequency_comparison"]
    rows = comp["per_qubit_summary"]
    edges = comp.get("edge_detunings", [])

    q_names = [r["name"] for r in rows]
    ec_errs = [float(palace_verif[q]["surrogate_vs_palace_Ec_err_percent"]) for q in q_names]
    fq_pre_errs = [float(palace_verif[q]["pre_cal_surr_vs_palace_fq_err_percent"]) for q in q_names]
    fq_cal_errs = [float(palace_verif[q]["fq_err_percent"]) for q in q_names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 3.45), dpi=300)
    x = np.arange(len(q_names)) * 1.15
    w = 0.30

    b1 = ax1.bar(x - w, ec_errs, width=w, color="#0284C7", label=r"Pre-Cal $E_c$ Surr. vs Palace (%)")
    b2 = ax1.bar(x, fq_pre_errs, width=w, color="#D97706", label=r"Pre-Cal $f_Q$ Surr. vs Palace (%)")
    ax1.bar(x + w, fq_cal_errs, width=w, color="#0D9488", label=r"Post-Cal $f_Q$ vs Target (%)")
    ax1.axhline(2.0, color="#DC2626", linestyle="--", lw=1.0, label="2.0% Design Margin")
    ax1.set_xticks(x)
    ax1.set_xticklabels(q_names, fontsize=8)
    ax1.set_ylim(0, max(max(ec_errs), 2.5) * 1.50)
    ax1.set_ylabel("Relative Discrepancy (%)", fontsize=8.5)
    ax1.set_title("9-Qubit Surrogate Agreement & Single-Solve Calibration", fontsize=9.5, fontweight="bold")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=6.8)
    for bar in b1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() * 0.45, h + 0.08, f"{h:.2f}", ha="center", va="bottom", fontsize=5.8, color="#0369A1", fontweight="bold")
    for bar in b2:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() * 0.65, h + 0.08, f"{h:.2f}", ha="center", va="bottom", fontsize=5.8, color="#B45309", fontweight="bold")

    e_labels = [f"{e['edge'][0]}–{e['edge'][1]}" for e in edges]
    zz_vals = [float(e.get("zz_crosstalk_kHz", 0.0)) for e in edges]
    straddle_vals = [float(e.get("straddling_margin_MHz", 0.0)) for e in edges]
    ex = np.arange(len(edges))
    ax2.bar(ex, zz_vals, width=0.45, color="#4F46E5", alpha=0.88, label=r"Est. Static $ZZ$ (kHz, left)")
    ax2.set_xticks(ex)
    ax2.set_xticklabels(e_labels, rotation=32, ha="right", fontsize=7.3)
    ax2.set_ylabel(r"Estimated Static $ZZ$ Shift (kHz)", fontsize=8.5, color="#4F46E5")
    ax2.set_ylim(0, max(max(zz_vals, default=120.0) * 1.38, 50.0))
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    ax2_r = ax2.twinx()
    ax2_r.plot(ex, straddle_vals, color="#0D9488", marker="o", lw=1.6, ms=4.5, label="Straddling Margin (MHz, right)")
    ax2_r.set_ylabel("Two-Photon Straddling Margin (MHz)", fontsize=8.5, color="#0D9488")
    ax2_r.set_ylim(0, max(max(straddle_vals, default=500.0) * 1.25, 200.0))
    ax2.set_title("Coupled-Edge Static ZZ Crosstalk & Straddling Margin", fontsize=9.5, fontweight="bold")

    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=7.0)

    plt.tight_layout()
    out = FIG_DIR / "fig_9qubit_calibration_and_zz.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


if __name__ == "__main__":
    make_transmon_types_figure()
    make_physicsnemo_architecture_figure()
    pocket_dir = (
        ROOT / "training_run_pocket_1000"
        if (ROOT / "training_run_pocket_1000/training_data/checkpoints/training_evaluation.json").exists()
        else ROOT / "training_run_pocket"
    )
    audit = compute_strict_audit_metrics([
        ("pocket", "pocket", pocket_dir),
        ("grounded", "grounded", ROOT / "training_run_grounded"),
        ("circular", "circular", ROOT / "training_run_circular"),
    ])
    (FIG_DIR / "surrogate_audit_metrics.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    make_model_comparison_figure(audit)
    res_9q = ROOT / "chip_9q_run/multi_qubit_result.json"
    verif_9q = ROOT / "chip_9q_run/palace_verification.json"
    if res_9q.exists():
        s9 = json.loads(res_9q.read_text())
        make_nine_qubit_figures(s9)
        if verif_9q.exists():
            make_calibration_and_zz_figure(s9, json.loads(verif_9q.read_text()))
    print(f"All report figures written to {FIG_DIR}")
