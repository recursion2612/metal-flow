"""Build a 12-15 slide widescreen 16:9 PowerPoint presentation (.pptx)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.pptx_writer import Paragraph, PresentationBuilder, TextRun

DOCS_DIR = ROOT / "docs"
FIG_DIR = DOCS_DIR / "report_figures"
EQ_DIR = FIG_DIR / "equations"
PPTX_PATH = DOCS_DIR / "Quantum_Opt_Pipeline_Presentation.pptx"


def _render_eq_png(tex: str, name: str, *, width_in: float = 5.4, height_in: float = 0.70, fontsize: float = 13.5, facecolor: str = "#F0F9FF") -> Path:
    """Render a crisp 300-DPI LaTeX equation PNG via matplotlib mathtext for PPTX slides."""
    EQ_DIR.mkdir(parents=True, exist_ok=True)
    out = EQ_DIR / f"{name}.png"
    fig = plt.figure(figsize=(width_in, height_in), dpi=300)
    fig.patch.set_facecolor(facecolor)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor(facecolor)
    ax.axis("off")
    ax.text(0.5, 0.5, tex, ha="center", va="center", fontsize=fontsize, color="#0F172A")
    fig.savefig(out, dpi=300, facecolor=facecolor)
    plt.close(fig)
    return out

NAVY = "0F2942"
DARK_BLUE = "1E3A5F"
CYAN = "0284C7"
TEAL = "0D9488"
INDIGO = "4F46E5"
SLATE = "334155"
MUTED = "64748B"
LIGHT_BG = "F8FAFC"
CARD_BORDER = "CBD5E1"
WHITE = "FFFFFF"


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _add_header(pb: PresentationBuilder, slide, title: str, subtitle: str, slide_num: int, total_slides: int) -> None:
    pb.add_rect(slide, 0.0, 0.0, 13.333, 0.98, fill_color=NAVY)
    pb.add_rect(slide, 0.0, 0.98, 13.333, 0.06, fill_color=CYAN)
    pb.add_textbox(
        slide, 0.45, 0.10, 11.8, 0.50,
        [Paragraph([TextRun(title, size_pt=22, bold=True, color=WHITE)])],
        margin_lr_in=0.0, margin_tb_in=0.0,
    )
    pb.add_textbox(
        slide, 0.45, 0.56, 11.8, 0.35,
        [Paragraph([TextRun(subtitle, size_pt=12, italic=True, color="BAE6FD")])],
        margin_lr_in=0.0, margin_tb_in=0.0,
    )
    # Footer bar
    pb.add_rect(slide, 0.0, 7.12, 13.333, 0.38, fill_color="F1F5F9")
    pb.add_textbox(
        slide, 0.45, 7.17, 9.0, 0.28,
        [Paragraph([TextRun("Quantum Optimization Pipeline  |  Qiskit Metal • AWS Palace • NVIDIA PhysicsNeMo • GA", size_pt=9.5, color=MUTED)])],
        margin_lr_in=0.0, margin_tb_in=0.0,
    )
    pb.add_textbox(
        slide, 11.4, 7.17, 1.5, 0.28,
        [Paragraph([TextRun(f"Slide {slide_num} / {total_slides}", size_pt=9.5, bold=True, color=NAVY)], align="r")],
        margin_lr_in=0.0, margin_tb_in=0.0,
    )


def _bullets(items: list[tuple[str, str]], size_pt: float = 12.5) -> list[Paragraph]:
    ps = []
    for lead, body in items:
        runs = []
        if lead:
            runs.append(TextRun(f"{lead}: ", size_pt=size_pt, bold=True, color=NAVY))
        runs.append(TextRun(body, size_pt=size_pt, color="1E293B"))
        ps.append(Paragraph(runs, bullet=True, space_after_pt=6.0, line_spacing=1.18))
    return ps


def build_presentation() -> Path:
    audit_metrics = _load_json(ROOT / "docs/report_figures/surrogate_audit_metrics.json")
    summary_9q = _load_json(ROOT / "chip_9q_run/multi_qubit_result.json")
    palace_verif = _load_json(ROOT / "chip_9q_run/palace_verification.json")
    patch_verif = _load_json(ROOT / "chip_9q_run/patch_verification.json")
    comp_9q = summary_9q["frequency_comparison"]

    eq_float = _render_eq_png(r"$C_\Sigma = |C_{12}| + \dfrac{C_{1\Sigma} C_{2\Sigma}}{C_{1\Sigma} + C_{2\Sigma}}$", "eq_float", width_in=5.55, height_in=0.72, fontsize=13.0, facecolor="#F0F9FF")
    eq_gnd = _render_eq_png(r"$C_\Sigma = C_{kk}, \quad k = \arg\max_{i \geq 1} |C_{ii}|, \quad E_c = \dfrac{e^2}{2 C_\Sigma h}$", "eq_gnd", width_in=5.55, height_in=0.72, fontsize=12.5, facecolor="#F0FDFA")
    eq_v3 = _render_eq_png(r"$\hat{y}_{\mathrm{cap}} = \ln \hat{C}_\Sigma(\mathbf{x}_{\mathrm{geom}}, N_c), \quad E_j(L_j) = \dfrac{\Phi_0^2}{4\pi^2 L_j h}, \quad \sigma_{E_c} = \mathrm{std}_{t=1..T}(\hat{E}_c^{(t)})$", "eq_v3", width_in=11.8, height_in=0.68, fontsize=13.0, facecolor="#F0F9FF")
    eq_inv = _render_eq_png(r"$E_j^* = \dfrac{(f_Q^* + E_{c,\mathrm{FEM}})^2}{8 E_{c,\mathrm{FEM}}}, \quad L_j^* = \dfrac{\Phi_0^2}{4\pi^2 h E_j^*}, \quad \zeta_{ZZ} = 2J^2\!\left(\dfrac{1}{\Delta_{uv}-\alpha_v}-\dfrac{1}{\Delta_{uv}+\alpha_u}\right)$", "eq_inv", width_in=11.8, height_in=0.68, fontsize=12.5, facecolor="#F0FDFA")

    pb = PresentationBuilder()
    total_slides = 14

    # -------------------------------------------------------------------------
    # SLIDE 1: Title Slide
    # -------------------------------------------------------------------------
    s1 = pb.add_slide(bg_color=NAVY, notes="Opening title slide covering project motivation, team, and full open-source stack.")
    pb.add_rect(s1, 0.0, 0.0, 0.25, 7.5, fill_color=CYAN)
    pb.add_textbox(
        s1, 0.85, 1.05, 11.6, 0.45,
        [Paragraph([TextRun("CDAC  •  MIT WORLD PEACE UNIVERSITY, PUNE", size_pt=13, bold=True, color="38BDF8")])],
    )
    pb.add_textbox(
        s1, 0.85, 1.65, 11.6, 1.85,
        [Paragraph([TextRun("Accelerated Multi-Type Transmon Optimization & 9-Qubit Frequency Synthesis", size_pt=34, bold=True, color=WHITE)], line_spacing=1.15)],
    )
    pb.add_textbox(
        s1, 0.85, 3.55, 11.6, 0.90,
        [Paragraph([TextRun("Physics-Informed NVIDIA PhysicsNeMo Surrogates, Automatic Connection-Based Qubit Routing, and AWS Palace 3D FEM Verification", size_pt=16, color="CBD5E1")], line_spacing=1.25)],
    )
    pb.add_rect(s1, 0.85, 4.75, 11.4, 0.04, fill_color=CYAN)
    pb.add_textbox(
        s1, 0.85, 5.05, 11.6, 0.95,
        [
            Paragraph([TextRun("Team: Akhshat Kampassi  •  Aditya Palkhe  •  Abhyuday Mishra", size_pt=14, bold=True, color=WHITE)], space_after_pt=6),
            Paragraph([TextRun("Stack: Qiskit Metal  |  SQDMetal  |  Gmsh 3D  |  AWS Palace (MPI)  |  NVIDIA PhysicsNeMo  |  Real-Valued GA", size_pt=12, color="94A3B8")]),
        ],
    )

    # -------------------------------------------------------------------------
    # SLIDE 2: Problem Statement & Classical Bottleneck
    # -------------------------------------------------------------------------
    s2 = pb.add_slide(notes="Explain the 30-120s FEM bottleneck, multi-type qubit requirements, and multi-qubit frequency crowding.")
    _add_header(pb, s2, "Problem Statement & Design Bottlenecks", "Why multi-qubit superconducting design needs physics-informed AI surrogates", 2, total_slides)
    pb.add_textbox(
        s2, 0.55, 1.30, 6.0, 5.4,
        [Paragraph([TextRun("Three Core Engineering Challenges", size_pt=16, bold=True, color=NAVY)], space_after_pt=10)]
        + _bullets([
            ("3D FEM Compute Bottleneck", "Full-wave electrostatic solves (Palace/HFSS) take seconds to minutes per geometry. Exploring 2,000+ GA candidates across 9 qubits becomes prohibitive."),
            ("Heterogeneous Connectivity Needs", "A single transmon geometry cannot serve every chip role: leaf qubits need low-crosstalk circular pads, while central hubs require 4–6 couplers."),
            ("Multi-Qubit Frequency Crowding", "Adjacent qubits sharing identical or straddling frequencies suffer severe ZZ crosstalk and microwave gate collisions."),
            ("Capacitance Pitfall", "Naive extraction of ground-plane self-capacitance C_00 (~1 pF) pins Ec near 19.5 MHz regardless of pad geometry."),
        ], size_pt=13),
        fill_color=LIGHT_BG, line_color=CARD_BORDER, rounded=True, margin_lr_in=0.18, margin_tb_in=0.15,
    )
    pb.add_table(
        s2, 6.85, 1.35, 5.95, 3.6,
        headers=["Design Dimension", "Traditional FEM Flow", "Our Automated Pipeline"],
        rows=[
            ["Eval Latency", "2 s – 120 s / geometry", "0.18 ms (>150,000x faster)"],
            ["Qubit Geometries", "Manual fixed template", "Auto-routed (Circular/Xmon/Pocket)"],
            ["Max Chip Scale", "Manual 1–2 qubit tuning", "Automated up to 9 qubits (3x3)"],
            ["Freq Separation", "Ad-hoc manual detuning", "Enforced non-colliding synthesis"],
            ["FEM Verification", "Every single candidate", "Targeted elites & winners only"],
        ],
        col_widths_in=[1.65, 2.05, 2.25], font_size_pt=10.5,
    )
    pb.add_textbox(
        s2, 6.85, 5.20, 5.95, 1.50,
        [
            Paragraph([TextRun("Target Objective", size_pt=13, bold=True, color=CYAN)], space_after_pt=4),
            Paragraph([TextRun("Synthesize heterogeneous 1–9 qubit superconducting layouts from cQED specs (fQ, alpha, g) with verified <5% FEM discrepancy and zero frequency collisions.", size_pt=12, color=SLATE)]),
        ],
        fill_color="F0F9FF", line_color=CYAN, rounded=True, margin_lr_in=0.15, margin_tb_in=0.10,
    )

    # -------------------------------------------------------------------------
    # SLIDE 3: End-to-End Pipeline Procedure
    # -------------------------------------------------------------------------
    s3 = pb.add_slide(notes="Walk through the 6-stage automated procedure from LHS sampling to Palace verification.")
    _add_header(pb, s3, "End-to-End Automated Optimization Procedure", "Six modular stages connecting CAD, MPI finite-element electrostatics, PhysicsNeMo, and GA", 3, total_slides)
    stages = [
        ("1. Topology & Type Routing", "Inspect connection count N_c.\nAuto-select Circular (<=1),\nGrounded Xmon (2-3), or\nPocket (4-6).", CYAN),
        ("2. LHS + Boundary Sampling", "Latin Hypercube Sampling\nacross 4D/10D bounds +\npinned 2^4 = 16 corners.\nSample reuse cache.", TEAL),
        ("3. Gmsh + AWS Palace FEM", "SQDMetal conformal 3D\nmesh + OpenMPI Palace\n(ceil(0.9 * CPU) ranks)\n-> terminal-C.csv.", NAVY),
        ("4. Capacitance & Energy", "Floating diff C_sigma or\ngrounded island C_11.\nCompute Ec (MHz) and\nEj (MHz) with LOM parity.", INDIGO),
        ("5. PhysicsNeMo Training", "70/10/20 split.\nln(Lj) & ln(Ej) transforms.\n3-layer MeshGraphNet +\nMC-Dropout (p=0.10).", "7C3AED"),
        ("6. GA & Multi-Qubit Solve", "Inverse cQED inversion.\nSBX + poly mutation.\n9-qubit distinct freq\n+ live Palace check.", "B45309"),
    ]
    for idx, (st_title, st_body, col) in enumerate(stages):
        col_idx = idx % 3
        row_idx = idx // 3
        bx = 0.55 + col_idx * 4.18
        by = 1.35 + row_idx * 2.75
        pb.add_rect(s3, bx, by, 3.85, 0.42, fill_color=col)
        pb.add_textbox(
            s3, bx, by + 0.04, 3.85, 0.36,
            [Paragraph([TextRun(st_title, size_pt=12.5, bold=True, color=WHITE)], align="ctr")],
        )
        pb.add_textbox(
            s3, bx, by + 0.42, 3.85, 1.95,
            [Paragraph([TextRun(st_body, size_pt=12, color=SLATE)], line_spacing=1.25)],
            fill_color=LIGHT_BG, line_color=CARD_BORDER, margin_lr_in=0.14, margin_tb_in=0.14,
        )

    # -------------------------------------------------------------------------
    # SLIDE 4: Transmon Types & Auto-Selection
    # -------------------------------------------------------------------------
    s4 = pb.add_slide(notes="Show Qiskit Metal CAD renders for Circular, Grounded Xmon, and Floating Pocket6.")
    _add_header(pb, s4, "Transmon Types & Automatic Connection-Based Selection", "Added --transmon-type (auto | pocket | grounded | circular) & --num-connections", 4, total_slides)
    pb.add_image(s4, FIG_DIR / "fig_transmon_types.png", 0.50, 1.18, 12.33, 3.95)
    pb.add_table(
        s4, 0.50, 5.22, 12.33, 1.72,
        headers=["Connections (N_c)", "Auto-Selected Type", "Qiskit Metal Class", "Tunable 4D Parameter Bounds", "Primary Processor Role"],
        rows=[
            ["0 – 1", "circular", "TransmonConcentric", "rad_o [200,320], rad_i [70,130], gap [15,45] um, lj [6,14] nH", "Peripheral / low-crosstalk radial qubit"],
            ["2 – 3", "grounded", "TransmonCross (Xmon)", "cross_width [15,35], cross_length [100,240], cross_gap [12,36] um", "Edge/corner qubit with 3 orthogonal claws"],
            ["4 – 6", "pocket", "TransmonPocket / Pocket6", "pad_width [300,600], pad_height [20,80], pad_gap [10,40] um", "High-connectivity central routing hub"],
        ],
        col_widths_in=[1.35, 1.45, 2.15, 4.38, 3.00], font_size_pt=10.0,
    )

    # -------------------------------------------------------------------------
    # SLIDE 5: Capacitance Extraction Physics
    # -------------------------------------------------------------------------
    s5 = pb.add_slide(notes="Detail the Maxwell capacitance matrix extraction difference between floating and grounded transmons.")
    _add_header(pb, s5, "Electrostatic Physics: Floating vs. Grounded Extraction", "Resolving ground-plane poisoning across heterogeneous qubit topologies", 5, total_slides)
    pb.add_textbox(
        s5, 0.55, 1.35, 5.95, 4.45,
        [Paragraph([TextRun("1. Floating Differential Model (Pocket & Circular)", size_pt=15, bold=True, color=CYAN)], space_after_pt=8)]
        + _bullets([
            ("Terminal Indexing", "Idx 0 = Ground plane; Idx 1, 2 = Pad 1 & Pad 2 (or Outer Ring & Inner Disk); Idx 3..M-1 = Coupling pads."),
            ("Ground-Plane Pitfall", "Using C_00 (~1.0 pF) pins Ec = 19.5 MHz regardless of pad geometry."),
            ("Coupler Shunting Sum", "C_1S = C_1g + sum C_1j; C_2S = C_2g + sum C_2j across all coupling ports."),
            ("Verified LOM Parity", "Matches Qiskit Metal extract_transmon_coupled_Noscillator."),
        ], size_pt=12.0),
        fill_color=LIGHT_BG, line_color=CARD_BORDER, rounded=True, margin_lr_in=0.18, margin_tb_in=0.14,
    )
    pb.add_image(s5, eq_float, 0.72, 5.95, 5.60, 0.74)
    pb.add_textbox(
        s5, 6.80, 1.35, 5.95, 4.45,
        [Paragraph([TextRun("2. Grounded Island Model (Xmon Cross)", size_pt=15, bold=True, color=TEAL)], space_after_pt=8)]
        + _bullets([
            ("Terminal Indexing", "Idx 0 = Ground plane; Idx 1..M-1 = Cross island and claw couplers on W/N/E arms."),
            ("Diagonal Isolation", "Argmax over diagonal entries C_ii isolates the cross island regardless of claw terminal ordering."),
            ("Automatic Type Dispatch", "SqdmetalCapacitanceRunner passes transmon_type to extract_transmon_c_sigma() so grounded matrices never mis-index as floating."),
            ("Expanded FEM Coverage", "Verified across 1,240 AWS Palace FEM runs: fresh 1,000-sample Pocket (1–6 pads), Grounded Xmon (120, 2–3 claws), Circular (120)."),
        ], size_pt=12.0),
        fill_color=LIGHT_BG, line_color=CARD_BORDER, rounded=True, margin_lr_in=0.18, margin_tb_in=0.14,
    )
    pb.add_image(s5, eq_gnd, 6.97, 5.95, 5.60, 0.74)

    # -------------------------------------------------------------------------
    # SLIDE 6: NVIDIA PhysicsNeMo Architecture
    # -------------------------------------------------------------------------
    s6 = pb.add_slide(notes="Deep dive into PhysicsNeMo MeshGraphNet architecture, message passing, and MC-Dropout.")
    _add_header(pb, s6, "NVIDIA PhysicsNeMo Surrogate Architecture", "MeshGraphNet-style message-passing neural network with MC-Dropout uncertainty", 6, total_slides)
    pb.add_image(s6, FIG_DIR / "fig_physicsnemo_architecture.png", 0.55, 1.15, 12.23, 3.05)
    pb.add_image(s6, eq_v3, 0.55, 4.25, 12.23, 0.70)
    pb.add_textbox(
        s6, 0.55, 5.02, 6.0, 1.92,
        [Paragraph([TextRun("Graph Formulation", size_pt=14, bold=True, color=NAVY)], space_after_pt=5)]
        + _bullets([
            ("K_4 & 11-Node Topologies", "Dense 4-node (core geometry + N_c) or 11-node (extended params + N_c) bidirectional EM coupling graph."),
            ("Node Embeddings", "Normalized parameter value concatenated with positional index tag [x_norm, i/(D-1)]."),
        ], size_pt=11.0),
        fill_color=LIGHT_BG, line_color=CARD_BORDER, rounded=True, margin_lr_in=0.14, margin_tb_in=0.08,
    )
    pb.add_textbox(
        s6, 6.78, 5.02, 6.0, 1.92,
        [Paragraph([TextRun("Physics-Informed Capacitance v3 & UQ", size_pt=14, bold=True, color=INDIGO)], space_after_pt=5)]
        + _bullets([
            ("Analytical Ej + Neural ln(C_sigma)", "Exact analytical Ej(Lj) paired with 3-layer MeshGraphNet (hidden_dim=64, SiLU) predicting ln(C_sigma)."),
            ("MC-Dropout & Active Learning", "p=0.10 dropout over T=20 passes quantifies sigma_Ec to guide targeted Palace active learning."),
        ], size_pt=11.0),
        fill_color=LIGHT_BG, line_color=CARD_BORDER, rounded=True, margin_lr_in=0.14, margin_tb_in=0.08,
    )

    # -------------------------------------------------------------------------
    # SLIDE 7: Physics-Informed Training Procedure
    # -------------------------------------------------------------------------
    s7 = pb.add_slide(notes="Explain logarithmic physics transforms, type-isolated checkpoints, and training pipeline.")
    _add_header(pb, s7, "PhysicsNeMo Training Procedure & Log-Space Transforms", "Linearizing hyperbolic quantum scaling and isolating checkpoints by transmon type", 7, total_slides)
    pb.add_textbox(
        s7, 0.55, 1.35, 6.05, 5.4,
        [Paragraph([TextRun("Physics-Informed Capacitance v3 Conditioning", size_pt=15, bold=True, color=NAVY)], space_after_pt=8)]
        + _bullets([
            ("Exact Josephson Separation", "Ej = Phi0^2 / (4 pi^2 Lj h) is computed analytically (0 MHz error on unclipped junctions), eliminating hyperbolic fitting error."),
            ("Logarithmic Capacitance Target", "MeshGraphNet predicts ln(C_sigma_fF) conditioned on geometry + normalized coupler count N_c."),
            ("Unit Min-Max Normalization", "All transformed features and targets are scaled strictly to [0, 1] using training-split statistics only."),
            ("Type-Safe Checkpointing", "Saved .state.pt embeds transmon_type, prediction_mode='capacitance', and v3/v2 schema compatibility."),
        ], size_pt=12.5),
        fill_color=LIGHT_BG, line_color=CARD_BORDER, rounded=True, margin_lr_in=0.18, margin_tb_in=0.14,
    )
    pb.add_table(
        s7, 6.85, 1.35, 5.90, 5.4,
        headers=["Training Hyperparameter", "Configured Value"],
        rows=[
            ["Architecture Version", "capacitance_c_sigma_v3 (v2 fallback)"],
            ["Optimizer & Loss", "AdamW (lr=1e-3, wd=1e-4) / ln(C_sigma) MSE"],
            ["Dataset Partitioning", "70% Train / 10% Validation / 20% Test"],
            ["Sampling Strategy", "Latin Hypercube + Boundary Corners + N_c Sweep"],
            ["Early Stopping", "Patience = 400–800 epochs (best val restored)"],
            ["Hardware Acceleration", "Auto-select: Apple MPS -> CUDA -> CPU"],
            ["Separate Trained Models", "pocket (1,000), grounded (120), circular (120)"],
            ["Deduplication / Caching", "Scale-invariant + N_c-aware (tol 1e-4)"],
        ],
        col_widths_in=[2.50, 3.40], font_size_pt=11.0,
    )

    # -------------------------------------------------------------------------
    # SLIDE 8: Multi-Type Model Training Results
    # -------------------------------------------------------------------------
    s8 = pb.add_slide(notes="Present real holdout test accuracy and MAE across Pocket, Grounded, and Circular surrogates.")
    _add_header(pb, s8, "Results: Strict Multi-Type PhysicsNeMo Benchmarks", "Untouched holdout error distributions (<=1%, <=2%, <=5%) & Train-vs-Test gap (0 duplicates)", 8, total_slides)
    pb.add_image(s8, FIG_DIR / "fig_model_comparison.png", 0.55, 1.18, 12.23, 3.85)
    def _s8_row(label: str, a: dict) -> list[str]:
        return [
            label,
            f"{a['train_val_n']} / {a['test_n']}",
            f"{a['train_ec_mean_rel_pct']:.2f}% ({a['train_ec_mae_mhz']:.2f} MHz)",
            f"{a['test_ec_mean_rel_pct']:.2f}% ({a['test_ec_mae_mhz']:.2f} MHz)",
            f"{a['test_ec_max_rel_pct']:.2f}%",
            f"{a['test_ec_acc_1pct']:.1f}%",
            f"{a['test_ec_acc_2pct']:.1f}%",
            f"{a['test_ec_acc_5pct']:.1f}%",
            f"{a['test_ec_r2']:.4f}",
        ]
    pb.add_table(
        s8, 0.45, 5.15, 12.43, 1.78,
        headers=["Model (v3)", "Train+Val / Test", "Train Ec Err", "Test Ec Err", "Max Err", "Acc <=1%", "Acc <=2%", "Acc <=5%", "Ec R^2"],
        rows=[
            _s8_row("Pocket (1,000-bed)", audit_metrics["pocket"]),
            _s8_row("Grounded (Xmon)", audit_metrics["grounded"]),
            _s8_row("Circular (Ring)", audit_metrics["circular"]),
        ],
        col_widths_in=[1.85, 1.35, 1.85, 1.85, 0.95, 1.10, 1.10, 1.10, 1.28], font_size_pt=9.5,
    )

    # -------------------------------------------------------------------------
    # SLIDE 9: Inverse Design & Genetic Algorithm Procedure
    # -------------------------------------------------------------------------
    s9 = pb.add_slide(notes="Explain inverse cQED inversion and genetic algorithm optimization operators.")
    _add_header(pb, s9, "Inverse cQED Design & Genetic Algorithm Engine", "Synthesizing physical layouts directly from target frequency, anharmonicity, and coherence", 9, total_slides)
    pb.add_textbox(
        s9, 0.55, 1.30, 5.95, 4.70,
        [Paragraph([TextRun("Analytical Hamiltonian Inversion", size_pt=15, bold=True, color=NAVY)], space_after_pt=8)]
        + _bullets([
            ("High-Level cQED Inputs", "Users specify (fQ, alpha, g) and coherence barriers (T1 > 100 us, 50 <= Ej/Ec <= 100)."),
            ("Closed-Form Duffing Inversion", "Derives exact Ec* = |alpha|, Ej*, C_sigma*, and Lj* from target cQED Hamiltonian."),
            ("Exterior Barrier Penalties", "Cost function penalizes violations of Ej/Ec ratio, Purcell T1, and dispersive shift chi."),
            ("Variable Early Stopping", "GA terminates immediately once relative error <= tol and physical regime checks pass."),
        ], size_pt=12.0),
        fill_color=LIGHT_BG, line_color=CARD_BORDER, rounded=True, margin_lr_in=0.18, margin_tb_in=0.14,
    )
    pb.add_textbox(
        s9, 6.80, 1.30, 5.95, 4.70,
        [Paragraph([TextRun("Real-Valued Continuous GA Operators", size_pt=15, bold=True, color=TEAL)], space_after_pt=8)]
        + _bullets([
            ("Population & Elitism", "Pop size = 100–120 candidates; top 2 elites cloned directly per generation."),
            ("Tournament Selection", "k = 3 tournament selection preserves diversity while driving convergence."),
            ("Simulated Binary Crossover (SBX)", "Continuous recombination with eta_c = 15.0, crossover rate = 0.90."),
            ("Polynomial Mutation & Live Palace", "eta_m = 20.0, rate = 1/D, clipped to bounds + live Palace FEM elite & Lj checks."),
        ], size_pt=12.0),
        fill_color=LIGHT_BG, line_color=CARD_BORDER, rounded=True, margin_lr_in=0.18, margin_tb_in=0.14,
    )
    pb.add_image(s9, eq_inv, 0.55, 6.12, 12.23, 0.72)

    # -------------------------------------------------------------------------
    # SLIDE 10: Scaling to 9 Qubits (Topology & CAD Layout)
    # -------------------------------------------------------------------------
    s10 = pb.add_slide(notes="Show the 3x3 heterogeneous 9-qubit topology and generated Qiskit Metal chip layout.")
    _add_header(pb, s10, "Scaling to 9 Qubits: Heterogeneous Processor Topology", "Automatic transmon routing across a 3x3 planar coupling lattice (Q0–Q8)", 10, total_slides)
    pb.add_image(s10, FIG_DIR / "fig_9qubit_topology_and_chip.png", 0.50, 1.22, 12.33, 4.95)
    pb.add_textbox(
        s10, 0.50, 6.26, 12.33, 0.72,
        [Paragraph([
            TextRun("Heterogeneous 9-Qubit Mix:  ", size_pt=12.5, bold=True, color=NAVY),
            TextRun(
                f"Circular = {summary_9q['transmon_type_distribution'].get('circular', 0)} qubits (Q0, Q8: 1 conn)   |   "
                f"Grounded Xmon = {summary_9q['transmon_type_distribution'].get('grounded', 0)} qubits (Q1, Q2, Q6, Q7: 2–3 conns)   |   "
                f"Floating Pocket = {summary_9q['transmon_type_distribution'].get('pocket', 0)} qubits (Q3, Q4, Q5: 4–5 conns)",
                size_pt=12.0, color=SLATE,
            ),
        ], align="ctr")],
        fill_color="F0F9FF", line_color=CYAN, rounded=True, margin_lr_in=0.12, margin_tb_in=0.12,
    )

    # -------------------------------------------------------------------------
    # SLIDE 11: Non-Colliding Frequency Allocation & Heatmap
    # -------------------------------------------------------------------------
    s11 = pb.add_slide(notes="Highlight distinct frequencies across all 9 qubits and pairwise detuning matrix.")
    _add_header(pb, s11, "Results: 9-Qubit Frequency Separation & Comparison", "Zero identical frequencies; bipartite staggering avoids resonance and straddling collisions", 11, total_slides)
    pb.add_image(s11, FIG_DIR / "fig_9qubit_frequency_comparison.png", 0.50, 1.22, 12.33, 4.75)
    pb.add_textbox(
        s11, 0.50, 6.10, 12.33, 0.85,
        [Paragraph([
            TextRun("Collision Verification:  ", size_pt=12.5, bold=True, color=TEAL),
            TextRun(
                f"All Distinct = {comp_9q['all_frequencies_distinct']}  |  "
                f"Min Pairwise = {comp_9q['min_pairwise_detuning_MHz']:.1f} MHz ({comp_9q['closest_pair'][0]}–{comp_9q['closest_pair'][1]})  |  "
                f"Min Straddling Margin = {comp_9q.get('min_straddling_margin_MHz', 0.0):.1f} MHz  |  "
                f"Max Static ZZ = {comp_9q.get('max_edge_zz_kHz', 0.0):.1f} kHz",
                size_pt=11.5, color=SLATE,
            ),
        ], align="ctr")],
        fill_color="F0FDFA", line_color=TEAL, rounded=True, margin_lr_in=0.12, margin_tb_in=0.14,
    )

    # -------------------------------------------------------------------------
    # SLIDE 12: 9-Qubit Detailed Verification Table
    # -------------------------------------------------------------------------
    s12 = pb.add_slide(notes="Detailed per-qubit breakdown of all 9 synthesized qubits and Palace FEM verification.")
    _add_header(pb, s12, "Results: 9-Qubit Synthesis & Live Palace FEM Check", "Per-qubit targets, achieved frequencies, anharmonicities, and FEM verification errors", 12, total_slides)
    tbl_rows = []
    for r in comp_9q["per_qubit_summary"]:
        pf = palace_verif.get(r["name"], {})
        fem_cell = f"{pf['palace_fQ_GHz']:.3f} GHz ({pf['fq_err_percent']:.2f}%)" if pf else "Surrogate"
        tbl_rows.append([
            r["name"],
            str(r["num_connections"]),
            r["transmon_type"].capitalize(),
            f"{r['target_fQ_GHz']:.3f} GHz",
            f"{r['achieved_fQ_GHz']:.3f} GHz",
            f"{r['frequency_error_MHz']:.1f} MHz",
            f"{r['alpha_MHz']:.1f} MHz",
            f"{r['Ej_Ec_ratio']:.1f}",
            fem_cell,
        ])
    pb.add_table(
        s12, 0.45, 1.20, 12.43, 5.05,
        headers=["Qubit", "Conns", "Auto Type", "Target fQ", "Achieved fQ", "Error", "Alpha", "Ej/Ec", "Palace Cal. FEM (Err)"],
        rows=tbl_rows,
        col_widths_in=[0.85, 0.85, 1.35, 1.45, 1.45, 1.25, 1.25, 1.05, 2.93],
        font_size_pt=10.5,
    )
    patch_q = " & ".join(patch_verif.get("qubit_names", ["Q3", "Q4"]))
    raw_xtalk = patch_verif.get("primary_inter_qubit_crosstalk_fF", 0.0)
    patch_xtalk_ff = float(raw_xtalk[0]) if isinstance(raw_xtalk, list) and raw_xtalk else float(raw_xtalk or 0.0)
    pb.add_textbox(
        s12, 0.45, 6.35, 12.43, 0.62,
        [Paragraph([
            TextRun("2-Qubit Planar Patch FEM Verification:  ", size_pt=12.0, bold=True, color=INDIGO),
            TextRun(
                f"{patch_q} at {patch_verif.get('pitch_mm', 2.2):.1f} mm pitch ({patch_verif.get('matrix_dim', 0)}-terminal matrix)  |  "
                f"Peak Inter-Qubit Parasitic Cap = {patch_xtalk_ff:.4f} fF  |  "
                f"Ground Cap = {patch_verif.get('ground_cap_fF', 0.0):.1f} fF",
                size_pt=11.5, color=SLATE,
            ),
        ], align="ctr")],
        fill_color="EEF2FF", line_color=INDIGO, rounded=True, margin_lr_in=0.10, margin_tb_in=0.10,
    )

    # -------------------------------------------------------------------------
    # SLIDE 13: Speedup, MPI Policy & Test Verification
    # -------------------------------------------------------------------------
    s13 = pb.add_slide(notes="Summarize computational acceleration, MPI 90% core policy, and 42 passing automated tests.")
    _add_header(pb, s13, "Computational Speedup & Engineering Verification", "Production-grade parallelization, sample caching, and automated test coverage", 13, total_slides)
    pb.add_table(
        s13, 0.55, 1.35, 12.23, 2.65,
        headers=["Benchmark Metric", "Direct AWS Palace 3D FEM", "PhysicsNeMo + GA Pipeline", "Speedup / Impact"],
        rows=[
            ["Single Design Evaluation", "1.7 s – 120 s (type dependent)", "0.18 ms (MC-Dropout tensor)", "> 150,000x acceleration"],
            ["9-Qubit Chip Optimization", "~4–24 hours (exhaustive)", "< 25 seconds + FEM validation", "> 1,000x campaign speedup"],
            ["MPI Resource Allocation", "Manual core count", "Auto ceil(0.90 x CPUs)", "10% OS headroom preserved"],
            ["Storage & Sample Reuse", "70–80 MB .vtu per sample", "Auto-pruned + CSV deduplication", "Zero redundant FEM solves"],
        ],
        col_widths_in=[2.7, 3.1, 3.3, 3.13], font_size_pt=11.0,
    )
    pb.add_textbox(
        s13, 0.55, 4.25, 12.23, 2.55,
        [Paragraph([TextRun("Automated Software Verification Suite (47 / 47 Passing)", size_pt=15, bold=True, color=NAVY)], space_after_pt=8)]
        + _bullets([
            ("Multi-Type, v3 & 9-Qubit Tests (13 tests)", "Validates select_transmon_type, capacitance_c_sigma_v3, ZZ/straddling allocation, 1-solve Lj calibration, patch crosstalk extraction, and 9-qubit synthesis."),
            ("Inverse Design & LOM Parity (12 tests)", "Verifies Duffing Hamiltonian inversion, Purcell T1, multi-terminal C_sigma, and show_metrics display."),
            ("Core Pipeline & Environment (22 tests)", "Tests SBX/mutation bounds, 90% MPI rule, LHS strata, log transforms, Docker/setup scripts, and zero hardcoded paths."),
        ], size_pt=12.0),
        fill_color=LIGHT_BG, line_color=CARD_BORDER, rounded=True, margin_lr_in=0.18, margin_tb_in=0.14,
    )

    # -------------------------------------------------------------------------
    # SLIDE 14: Conclusions & Roadmap
    # -------------------------------------------------------------------------
    s14 = pb.add_slide(notes="Closing summary of deliverables and next-version 3D mesh-aware GNN roadmap.")
    _add_header(pb, s14, "Conclusions & Next-Generation Roadmap", "From heterogeneous 9-qubit design to chip-scale 3D mesh-aware surrogates", 14, total_slides)
    pb.add_textbox(
        s14, 0.55, 1.35, 5.95, 5.4,
        [Paragraph([TextRun("Key Accomplishments", size_pt=15, bold=True, color=NAVY)], space_after_pt=8)]
        + _bullets([
            ("Coupler-Conditioned v3 Surrogates", "Trained capacitance_c_sigma_v3 models across 1,240 FEM runs: Pocket 1,000-bed (0.93% mean err, 94.5% <=2% err, R^2=0.9971), Xmon (120), Circular (120)."),
            ("Single-Solve Palace Lj Calibration", "Eliminates residual frequency drift via 1 FEM solve per qubit solving exact Lj* = Phi0^2 / (4 pi^2 Ej* h)."),
            ("ZZ & Straddling-Safe 9-Qubit Solver", "Jointly enforces distinct frequencies, two-photon straddling margins, and low static ZZ crosstalk on 3x3 chips."),
            ("Clean Modular Repo & Docs", "Organized scripts/reports, scripts/utils, docs/paper, QUICKSTART.md, and 47/47 passing pytest coverage."),
        ], size_pt=12.5),
        fill_color=LIGHT_BG, line_color=CARD_BORDER, rounded=True, margin_lr_in=0.18, margin_tb_in=0.14,
    )
    pb.add_textbox(
        s14, 6.80, 1.35, 5.95, 5.4,
        [Paragraph([TextRun("Future Research Roadmap", size_pt=15, bold=True, color=CYAN)], space_after_pt=8)]
        + _bullets([
            ("3D Tetrahedral Mesh GNNs", "Ingest Gmsh volumetric node coordinates, boundary labels, and dielectric tags directly into PhysicsNeMo MeshGraphNet."),
            ("Full Multi-Qubit Matrix Prediction", "Scale patch crosstalk prediction to full 9x9 mutual capacitance matrices from chip-scale GDS geometries."),
            ("Physics-Informed PDE Losses", "Add capacitance symmetry, positive-semidefinite, and electrostatic boundary residual penalties."),
            ("Coupled Eigenmode Co-Design", "Jointly optimize qubit islands with meandered CPW readout resonators and Purcell filters in Palace."),
        ], size_pt=12.5),
        fill_color="F0F9FF", line_color=CYAN, rounded=True, margin_lr_in=0.18, margin_tb_in=0.14,
    )

    out = pb.save(PPTX_PATH)
    with zipfile.ZipFile(out, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Corrupted entry in PPTX zip: {bad}")
    print(f"Presentation generated: {out} ({len(pb.slides)} slides, {out.stat().st_size / 1024:.1f} KB)")
    return out


if __name__ == "__main__":
    build_presentation()
