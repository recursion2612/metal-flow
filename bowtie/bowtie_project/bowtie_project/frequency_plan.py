"""Frequency plan for the bowtie chip.

Two modes:

  python frequency_plan.py            EVALUATE the layout as drawn (default).  Keeps the qubit
                                      pads and every total_length of results/frequency_plan.json,
                                      applies bowtie_design.CUSTOM_OPTIONS, and reports each
                                      element's frequency next to the planned one.
  python frequency_plan.py --solve    RE-SOLVE: choose pads and total_lengths so every element
                                      lands on TARGETS again.  Overwrites the lengths.

"Planned" always means results/frequency_plan_baseline.json, the plan of record from before the
hand tuning.  It is never overwritten, so the deviations stay visible.

Writes results/frequency_plan.json|csv plus figures/*.png.  About 3 min to evaluate; the qubit
sweep used by --solve is cached in results/qubit_sweep.csv.

Method and assumptions: docs/02_frequency_plan.md
"""
from __future__ import annotations

import json
import logging
import math
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)

import matplotlib  # noqa: E402

if __name__ == "__main__":      # headless when run as a script; keep the notebook's inline backend
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.interpolate import RectBivariateSpline  # noqa: E402
from scipy.optimize import brentq  # noqa: E402
from shapely.geometry import Point  # noqa: E402
from shapely.ops import nearest_points, unary_union  # noqa: E402

from qiskit_metal.renderers.renderer_ansys.ansys_renderer import good_fillet_idxs  # noqa: E402

import freq_models as fm  # noqa: E402
from bowtie_design import (COUPLER_ENDS, COUPLERS, CUSTOM_OPTIONS, LINE_N, QUBITS,  # noqa: E402
                           RESONATOR_QUBIT, RESONATORS, build_bowtie_design, rendered_length_mm,
                           unfilleted_corners)

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
FIG = HERE / "figures"
Q3D_DIR = HERE.parents[1]          # .../bowtie  (holds Q0/ and Q1/ from bowtie.ipynb)
PLAN_JSON = RES / "frequency_plan.json"
BASELINE_JSON = RES / "frequency_plan_baseline.json"   # plan of record, never overwritten

# ----------------------------------------------------------------------------
# Targets
# ----------------------------------------------------------------------------
BANDS = {"qubit": (4.5, 5.5), "coupler": (5.6, 6.6), "resonator": (6.7, 7.7)}
TARGETS = {
    # qubits: hub Q4 at band centre, neighbours at +-200/+-400 MHz
    "Q0": 4.60, "Q1": 4.80, "Q4": 5.00, "Q2": 5.20, "Q3": 5.40,
    # couplers: ordered by the higher of their two qubits (keeps qubit-bus detuning ~0.75-1.1 GHz)
    "C04": 5.75, "C41": 5.90, "C02": 6.05, "C24": 6.20, "C13": 6.35, "C43": 6.50,
    # readout: f_r = f_q + 2.2 GHz for every qubit (equal detuning -> similar chi)
    "R0": 6.80, "R1": 7.00, "R4": 7.20, "R2": 7.40, "R3": 7.60,
}
LJ_NH = 11.0      # same junction on every qubit (value used for Q0 in bowtie.ipynb LOM)
CJ_FF = 2.0       # junction capacitance used in bowtie.ipynb LOM
H_MIN = 8.0       # MoM minimum panel size (um); 2.5 um inside narrow-gap zones
BASE_PAD = (450.0, 100.0)  # original pad_width, pad_height (um); pads are scaled from it

COLORS = dict(qubit="#2a78d6", coupler="#eb6834", resonator="#1baf7a")  # reference palette slots 1-3
INK, INK2, SURF = "#0b0b0b", "#52514e", "#fcfcfb"


def klass(name):
    return "qubit" if name.startswith("Q") else ("coupler" if name.startswith("C") else "resonator")


def bus_freqs(q, freqs=TARGETS):
    """Coupler frequencies in the alphabetical order of the qubit's bus nets."""
    out = []
    pins = sorted(p for p in PIN_CACHE[q] if p.startswith("bus_"))
    for p in pins:
        other = p.split("_")[1]
        c = next(c for c, ends in COUPLER_ENDS.items() if set(ends) == {q, other})
        out.append(freqs[c])
    return out


PIN_CACHE: dict = {}


# ----------------------------------------------------------------------------
# 1. Calibrate the MoM capacitance model against the existing Q3D runs
# ----------------------------------------------------------------------------
def user_lom_configs(d):
    """Re-create the geometry bowtie.ipynb simulated in Q3D (cells 13 and 31)."""
    for q in ["Q0", "Q1"]:
        o = d.components[q].options
        o.pocket_width = "650 um"; o.pocket_height = "650 um"
        o.pad_width = "490 um"; o.pad_height = "150 um"; o.pad_gap = "30 um"
        for pin in o.connection_pads:
            o.connection_pads[pin].cpw_extend = "150 um"
    o = d.components["Q0"].options.connection_pads
    o.readout.pad_gap = "40 um"; o.bus_Q2.pad_gap = "30 um"; o.bus_Q4.pad_gap = "35 um"
    o.readout.pad_width = "90 um"; o.bus_Q2.pad_width = "70 um"; o.bus_Q4.pad_width = "70 um"
    o = d.components["Q1"].options.connection_pads
    o.readout.pad_gap = "40 um"; o.bus_Q3.pad_gap = "30 um"; o.bus_Q4.pad_gap = "35 um"
    d.rebuild()


def calibrate():
    d = build_bowtie_design()
    user_lom_configs(d)
    runs = {"Q0": dict(lj=11.0, fr=6.9), "Q1": dict(lj=9.5, fr=6.3)}   # as run in bowtie.ipynb
    out = {}
    for q, r in runs.items():
        q3d = pd.read_csv(Q3D_DIR / q / f"{q}_cap_matrix.csv", index_col=0)
        mom = fm.mom_capacitance(fm.qubit_nets_for_lom(d, q), h_min=H_MIN, h_max=16 * H_MIN)
        lq = fm.lom_from_matrix(q3d, r["lj"], CJ_FF, r["fr"], [6.0, 6.5])
        lm = fm.lom_from_matrix(mom, r["lj"], CJ_FF, r["fr"], [6.0, 6.5])
        cq_q3d = 19.3685 / (lq["EC"] / 1e3)
        cq_mom = 19.3685 / (lm["EC"] / 1e3)
        out[q] = dict(fQ_q3d=lq["fQ"], fQ_mom_raw=lm["fQ"], Cq_q3d_fF=cq_q3d, Cq_mom_fF=cq_mom,
                      ratio=cq_q3d / cq_mom, n_panels=mom.attrs["n_panels"], _mom=mom, _q3d=q3d, **r)
    scale = float(np.mean([v["ratio"] for v in out.values()]))
    # leave-one-out check: calibrate on one, predict the other
    for src, dst in [("Q0", "Q1"), ("Q1", "Q0")]:
        m = out[dst]["_mom"] * out[src]["ratio"]
        out[dst][f"fQ_pred_from_{src}"] = fm.lom_from_matrix(m, out[dst]["lj"], CJ_FF, out[dst]["fr"], [6.0, 6.5])["fQ"]
    for v in out.values():
        v.pop("_mom"); v.pop("_q3d")
    return scale, out


# ----------------------------------------------------------------------------
# 2. Qubit pad sweep (two families: 3-claw Q0..Q3 are mirror images, Q4 has 5 claws)
# ----------------------------------------------------------------------------
SWEEP_W = {"Q0": [400, 450, 500, 550, 590], "Q4": [430, 470, 510, 550, 590]}  # Q4 claws overlap below ~415 um
SWEEP_H = [80, 110, 140, 170, 200]


def qubit_sweep(scale):
    path = RES / "qubit_sweep.csv"
    if path.exists():
        df = pd.read_csv(path)
        if np.isclose(df["cal_scale"].iloc[0], scale, rtol=1e-6) and np.isclose(df["Lj_nH"].iloc[0], LJ_NH):
            return df
    d = build_bowtie_design()
    rows = []
    for q in ["Q0", "Q4"]:
        for w in SWEEP_W[q]:
            for h in SWEEP_H:
                o = d.components[q].options
                o.pad_width = f"{w} um"; o.pad_height = f"{h} um"
                d.components[q].rebuild()
                m = fm.mom_capacitance(fm.qubit_nets_for_lom(d, q), h_min=H_MIN, h_max=16 * H_MIN) * scale
                r = fm.lom_from_matrix(m, LJ_NH, CJ_FF, 7.0, None)
                rows.append(dict(family=q, pad_width_um=w, pad_height_um=h, fQ_ghz=r["fQ"],
                                 EC_mhz=r["EC"], alpha_mhz=r["alpha"], cal_scale=scale, Lj_nH=LJ_NH))
                print(f"  sweep {q} {w}x{h}: f01={r['fQ']:.3f} GHz", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


def spline_for(df, fam):
    sub = df[df.family == fam].pivot(index="pad_width_um", columns="pad_height_um", values="fQ_ghz")
    return RectBivariateSpline(sub.index.values.astype(float), sub.columns.values.astype(float), sub.values)


def pads_for(spl, f_target, s_lo, s_hi):
    """Scale the original 450x100 um pad uniformly by s until f01 = f_target."""
    g = lambda s: float(spl(BASE_PAD[0] * s, BASE_PAD[1] * s)[0, 0]) - f_target  # noqa: E731
    s = brentq(g, s_lo, s_hi)
    return s, round(BASE_PAD[0] * s), round(BASE_PAD[1] * s)


def qubit_lom(d, q, scale, freqs=TARGETS):
    """LOM for one qubit; freqs = the readout/bus frequencies its g and chi are computed with."""
    m = fm.mom_capacitance(fm.qubit_nets_for_lom(d, q), h_min=H_MIN, h_max=16 * H_MIN) * scale
    readout = next(r for r, qq in RESONATOR_QUBIT.items() if qq == q)
    r = fm.lom_from_matrix(m, LJ_NH, CJ_FF, freqs[readout], bus_freqs(q, freqs),
                           readout_quarter_wave=LINE_N[readout] == 4)
    return r, m


# ----------------------------------------------------------------------------
# 3. line end corrections (open ends: stub + capacitance; shorted ends: stub only)
# ----------------------------------------------------------------------------
def claw_end(d, q, pin, f_ghz, scale):
    """Electrical length added by a qubit connection pad: CPW stub (claw -> pin)
    plus the claw paddle's capacitance (to qubit pad + pocket ground)."""
    stub = fm.connector_stub_length_um(d, q, pin)
    nets = fm.qubit_nets_for_lom(d, q)
    m = fm.mom_capacitance(nets, h_min=H_MIN, h_max=16 * H_MIN) * scale
    c_pad = float(m.loc[f"{pin}_connector_pad_{q}", f"{pin}_connector_pad_{q}"])
    dl_cap = fm.end_cap_length_mm(c_pad, f_ghz) * 1e3
    return dict(kind="qubit claw", where=f"{q}.{pin}", stub_um=stub, c_end_fF=c_pad,
                cap_um=dl_cap, total_um=stub + dl_cap)


def clt_end(d, clt, f_ghz):
    """CoupledLineTee secondary line (down_length + coupling_length, one fillet if it fits).
    Shorted stub (lambda/4 readout): the line simply continues to the short.
    Open stub: + ~4 fF extra loading from the 4 um coupling gap to the feedline."""
    t = d.qgeometry.tables["path"]
    cid = d.components[clt].id
    row = t[(t.component == cid) & (t["name"] == "second_cpw")].iloc[0]
    fillet = float(d.components[clt].p.fillet) * 1e3
    coords = list(row.geometry.coords)
    corners = len(good_fillet_idxs(coords, float(row["fillet"]), precision=d.template_options.PRECISION,
                                   isclosed=False))
    length = float(row.geometry.length) * 1e3 - (2 - math.pi / 2) * fillet * corners
    if not d.components[clt].p.open_termination:
        return dict(kind="CLT shorted stub", where=clt, stub_um=length, c_end_fF=0.0, cap_um=0.0,
                    total_um=length)
    c_c = 0.02 * float(d.components[clt].p.coupling_length) * 1e3   # fF, rough
    dl_cap = fm.end_cap_length_mm(c_c, f_ghz) * 1e3
    return dict(kind="CLT open stub", where=clt, stub_um=length, c_end_fF=c_c, cap_um=dl_cap,
                total_um=length + dl_cap)


def launchpad_end(d, lp, f_ghz, scale):
    """Unbonded LaunchpadWirebond: 30 um lead + taper + 80x80 um pad, treated as a
    lumped capacitance after the lead."""
    nets = fm.qubit_conductors(d, lp, merge_all=True)
    m = fm.mom_capacitance(nets, h_min=H_MIN, h_max=16 * H_MIN) * scale
    lead = float(d.components[lp].p.lead_length) * 1e3
    c_line = 1.0 / (fm.cpw_v_ph() * fm.cpw_z0()) * 1e15 * 1e-6      # fF/um
    c_lp = float(m.loc[lp, lp]) - c_line * lead
    dl_cap = fm.end_cap_length_mm(c_lp, f_ghz) * 1e3
    return dict(kind="launchpad (unbonded)", where=lp, stub_um=lead, c_end_fF=c_lp, cap_um=dl_cap,
                total_um=lead + dl_cap)


OPEN_END_UM = (fm.CPW_W_UM + 2 * fm.CPW_S_UM) / 4      # fringing of a CPW open end with endcap


# ----------------------------------------------------------------------------
# 4. Collision checks between qubits
# ----------------------------------------------------------------------------
NEIGHBOURS = [tuple(sorted(e)) for e in COUPLER_ENDS.values()]


def collision_table(qinfo):
    rows = []
    names = sorted(qinfo)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            fa, fb = qinfo[a]["fQ_ghz"] * 1e3, qinfo[b]["fQ_ghz"] * 1e3
            aa, ab = qinfo[a]["alpha_mhz"], qinfo[b]["alpha_mhz"]
            nb = tuple(sorted((a, b))) in NEIGHBOURS
            row = dict(pair=f"{a}-{b}", relation="coupled" if nb else "share Q4 (spectator)",
                       detuning_mhz=abs(fa - fb))
            if nb:
                # 01 of one vs 12 of the other (type 3) and vs 02/2 (type 2)
                row["min |f01 - f12_other| MHz"] = min(abs(fa - (fb + ab)), abs(fb - (fa + aa)))
                row["min |f01 - f02/2_other| MHz"] = min(abs(fa - (fb + ab / 2)), abs(fb - (fa + aa / 2)))
            rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 5. Figures
# ----------------------------------------------------------------------------
def _style(ax):
    ax.set_facecolor(SURF)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK)
    ax.grid(axis="x", color="#e4e3df", lw=0.8)
    ax.set_axisbelow(True)


def _moved(e):
    """Did this element move away from the planned frequency (beyond rounding)?"""
    return abs(e["deviation_mhz"]) >= 1.0


def plot_allocation(plan, path):
    order = ([q for q in sorted(TARGETS, key=TARGETS.get) if klass(q) == "qubit"] +
             [c for c in sorted(TARGETS, key=TARGETS.get) if klass(c) == "coupler"] +
             [r for r in sorted(TARGETS, key=TARGETS.get) if klass(r) == "resonator"])
    fig, ax = plt.subplots(figsize=(13.5, 7.4), facecolor=SURF)
    _style(ax)
    y = {n: len(order) - 1 - i for i, n in enumerate(order)}
    for kls, (lo, hi) in BANDS.items():
        rows = [y[n] for n in order if klass(n) == kls]
        ax.axvspan(lo, hi, color=COLORS[kls], alpha=0.10, lw=0)
        ax.text((lo + hi) / 2, len(order) - 0.15, f"{kls.capitalize()} band\n{lo:.1f}–{hi:.1f} GHz",
                ha="center", va="bottom", fontsize=10, color=INK, fontweight="bold")
        ax.plot([lo, lo], [min(rows) - 0.5, max(rows) + 0.5], color=COLORS[kls], lw=1, alpha=0.5)
        ax.plot([hi, hi], [min(rows) - 0.5, max(rows) + 0.5], color=COLORS[kls], lw=1, alpha=0.5)
    for n in order:
        e = plan[n]
        f, fp_ = e["f_pred_ghz"], e["f_planned_ghz"]
        c = COLORS[klass(n)]
        ax.plot([BANDS[klass(n)][0], f], [y[n], y[n]], color=c, lw=2, alpha=0.35, solid_capstyle="round")
        if _moved(e):
            ax.plot(fp_, y[n], "o", ms=10, mfc=SURF, mec=c, mew=2, zorder=3)
        ax.plot(f, y[n], "o", ms=9, mfc=c, mec=SURF, mew=2, zorder=4)
        if klass(n) == "qubit":
            detail = f"{e['pad_width_um']}×{e['pad_height_um']} µm pads"
        else:
            detail = f"L = {e['total_length_mm']:.3f} mm  (λ/{e['line_n']})"
        moved = f"   planned {fp_:.2f}, {e['deviation_mhz']:+.0f} MHz" if _moved(e) else ""
        ax.text(max(f, fp_) + 0.05, y[n], f"{f:.2f} GHz{moved}   {detail}", va="center", fontsize=9, color=INK,
                fontweight="bold" if _moved(e) else "normal")
    ax.set_yticks([y[n] for n in order])
    ax.set_yticklabels(order, fontsize=10, fontweight="bold")
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(4.4, 9.5)
    ax.set_ylim(-0.8, len(order) + 0.9)
    ax.set_xlabel("Frequency (GHz)", color=INK)
    ax.set_title("Bowtie frequency plan: current layout vs previously planned frequencies",
                 loc="left", fontsize=12, color=INK, pad=28)
    handles = [plt.Line2D([], [], marker="o", ls="", ms=9, mfc=INK2, mec=SURF, mew=2, label="Current layout"),
               plt.Line2D([], [], marker="o", ls="", ms=10, mfc=SURF, mec=INK2, mew=2,
                          label="Previously planned (shown where it differs)")]
    ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=9)
    fig.text(0.01, 0.01, "Qubits: MoM capacitance (calibrated to Q3D) + qiskit-metal LOM, Lj = 11 nH.  "
             "Couplers λ/2, R0–R3 λ/4 (shorted at the CLT), R4 λ/2; εeff from conformal mapping, incl. end loading.",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=160, facecolor=SURF)
    plt.close(fig)


def _f_label(e):
    """Current frequency, plus the planned one when it differs."""
    txt = f"{e['f_pred_ghz']:.2f} GHz"
    if _moved(e):
        txt += f"\nplanned {e['f_planned_ghz']:.2f} ({e['deviation_mhz']:+.0f} MHz)"
    return txt


def plot_graph(plan, path):
    pos = {"Q0": (-1, 1), "Q2": (-1, -1), "Q4": (0, 0), "Q1": (1, 1), "Q3": (1, -1)}
    stub = {"Q0": (-1, 1), "Q2": (-1, -1), "Q4": (0, 1), "Q1": (1, 1), "Q3": (1, -1)}
    fig, ax = plt.subplots(figsize=(9, 7), facecolor=SURF)
    ax.set_facecolor(SURF)
    for c, (a, b) in COUPLER_ENDS.items():
        (x1, y1), (x2, y2) = pos[a], pos[b]
        ax.plot([x1, x2], [y1, y2], color=COLORS["coupler"], lw=3, zorder=1, solid_capstyle="round")
        ax.text((x1 + x2) / 2, (y1 + y2) / 2, f"{c}\n{_f_label(plan[c])}", ha="center",
                va="center", fontsize=9.5, color=INK,
                bbox=dict(boxstyle="round,pad=0.25", fc=SURF, ec=COLORS["coupler"], lw=1.2))
    for r, q in RESONATOR_QUBIT.items():
        x, yy = pos[q]
        dx, dy = np.array(stub[q], float) / np.linalg.norm(stub[q])
        x2, y2 = x + 0.75 * dx, yy + 0.75 * dy
        ax.plot([x, x2], [yy, y2], ls=(0, (4, 2)), lw=2.5, color=COLORS["resonator"], zorder=1)
        ax.plot(x2, y2, "o", ms=9, mfc=SURF, mec=COLORS["resonator"], mew=2, zorder=2)
        va = "bottom" if dy >= 0 else "top"
        ax.text(x2, y2 + (0.1 if dy >= 0 else -0.1), f"{r}\n{_f_label(plan[r])}",
                ha="center", va=va, fontsize=9.5, color=INK)
    for q, (x, yy) in pos.items():
        ax.plot(x, yy, "o", ms=40, mfc="#dbe9fb", mec=COLORS["qubit"], mew=2.5, zorder=3)
        ax.text(x, yy + 0.03, q, ha="center", va="center", fontsize=13, fontweight="bold", color=INK, zorder=4)
        ax.text(x, yy - 0.26, _f_label(plan[q]), ha="center", va="top", fontsize=9.5,
                color=INK, zorder=4, bbox=dict(boxstyle="round,pad=0.15", fc=SURF, ec="none"))
    handles = [plt.Line2D([], [], marker="o", ls="", ms=10, mfc="#dbe9fb", mec=COLORS["qubit"], mew=2, label="Qubit f01"),
               plt.Line2D([], [], color=COLORS["coupler"], lw=3, label="Coupler (λ/2 bus)"),
               plt.Line2D([], [], color=COLORS["resonator"], lw=2.5, ls=(0, (4, 2)), marker="o", mfc=SURF,
                          mec=COLORS["resonator"], label="Readout resonator (R0–R3 λ/4, R4 λ/2)")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=False, fontsize=9.5)
    ax.set_title("Bowtie connectivity: current frequencies (planned shown where they differ)",
                 fontsize=12, color=INK, loc="left")
    ax.set_aspect("equal"); ax.margins(0.18); ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=SURF)
    plt.close(fig)


# Label positions (mm) in the free space around the layout, so no label sits on the geometry.
LAYOUT_LABELS = {
    "Q0": (-4.75, 2.05), "C02": (-4.75, 0.0), "Q2": (-4.75, -2.05),
    "Q1": (4.75, 2.05), "C13": (4.75, 0.0), "Q3": (4.75, -2.05),
    "R0": (-3.0, 4.75), "C04": (-1.2, 4.3), "R4": (0.62, 4.75), "C41": (1.2, 4.3), "R1": (3.0, 4.75),
    "R2": (-3.0, -4.75), "C24": (-1.2, -4.3), "Q4": (0.0, -4.75), "C43": (1.2, -4.3), "R3": (3.0, -4.75),
}


def _leader_tip(d, name, label_xy):
    """The point of the component's geometry nearest its label (pocket for a qubit, trace for a route)."""
    cid = d.components[name].id
    geoms = []
    for t in ("path", "poly"):
        tb = d.qgeometry.tables[t]
        geoms += list(tb[tb.component == cid].geometry)
    tip = nearest_points(unary_union(geoms), Point(label_xy))[0]
    return tip.x, tip.y


def plot_layout(d, plan, path, title="Bowtie chip: current layout (CUSTOM_OPTIONS applied)"):
    from qiskit_metal import view
    fig = view(d, figsize=(11, 11), title=title)
    ax = fig.axes[0]
    for n, xy in LAYOUT_LABELS.items():
        ax.annotate(f"{n}  {_f_label(plan[n])}", xy=_leader_tip(d, n, xy), xytext=xy, fontsize=8.5, color=INK,
                    ha="center", va="center", fontweight="bold" if _moved(plan[n]) else "normal",
                    arrowprops=dict(arrowstyle="-", color=COLORS[klass(n)], lw=0.9, shrinkA=0, shrinkB=0),
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=COLORS[klass(n)], lw=1.3))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------
# Solving (only used with --solve)
# ----------------------------------------------------------------------------
def solve_qubit_pads(scale):
    """Pad sizes that put each qubit on its TARGET: sweep + spline + Newton on the real geometry."""
    sweep = qubit_sweep(scale)
    spl = {"Q0": spline_for(sweep, "Q0"), "Q4": spline_for(sweep, "Q4")}
    lim = {"Q0": (400 / 450, 590 / 450), "Q4": (430 / 450, 590 / 450)}
    pads = {}
    for q in QUBITS:
        fam = "Q4" if q == "Q4" else "Q0"
        _, w, h = pads_for(spl[fam], TARGETS[q], *lim[fam])
        pads[q] = [w, h]
    d = build_bowtie_design({q: dict(pad_width=f"{w} um", pad_height=f"{h} um") for q, (w, h) in pads.items()})
    for q in QUBITS:
        PIN_CACHE[q] = list(d.components[q].pins)
    for q in QUBITS:   # verify each qubit individually; Newton correction on the scale factor
        fam = "Q4" if q == "Q4" else "Q0"
        for it in range(2):
            r, _ = qubit_lom(d, q, scale)
            err = r["fQ"] - TARGETS[q]
            if abs(err) < 0.004:
                break
            s_now = pads[q][0] / BASE_PAD[0]
            df_ds = (float(spl[fam](BASE_PAD[0] * (s_now + 1e-3), BASE_PAD[1] * (s_now + 1e-3))[0, 0]) -
                     float(spl[fam](BASE_PAD[0] * s_now, BASE_PAD[1] * s_now)[0, 0])) / 1e-3
            s_new = s_now - err / df_ds
            pads[q] = [round(BASE_PAD[0] * s_new), round(BASE_PAD[1] * s_new)]
            o = d.components[q].options
            o.pad_width = f"{pads[q][0]} um"; o.pad_height = f"{pads[q][1]} um"
            d.components[q].rebuild()
    return pads


def solve_route_lengths(qpads, need):
    """total_length of each route so that the AS-RENDERED line has length need[route].

    The renderers skip fillets next to short leads, so the drawn line is longer than
    QRoute.length:  rendered = total_length + k * (2 - pi/2) * fillet,  k = unfilleted
    corners, and k itself depends on the meander RouteMeander picks.  Try
    total_length = need - k * excess for k = 0, 1, ... and keep the first k the meander
    actually reproduces (QRoute met total_length AND rendered == need)."""
    d = build_bowtie_design(qpads, {n: f"{L:.3f}mm" for n, L in need.items()})
    lengths = {}
    for n in COUPLERS + RESONATORS:
        comp = d.components[n]
        excess = (2 - math.pi / 2) * float(comp.p.fillet)
        for k in range(8):
            L = round(need[n] - k * excess, 3)
            comp.options.total_length = f"{L:.3f}mm"
            comp.rebuild()
            if abs(float(comp.length) - L) < 0.0006 and abs(rendered_length_mm(d, n) - need[n]) < 0.0006:
                lengths[n] = L
                break
        else:
            raise RuntimeError(f"{n}: RouteMeander cannot draw a route of {need[n]:.3f} mm with this layout")
    return lengths


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main(solve: bool = False):
    """Evaluate the layout as drawn (default), or re-solve pads and lengths to the targets."""
    t0 = time.time()
    RES.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
    eps_eff = fm.cpw_eps_eff()
    v = fm.cpw_v_ph(eps_eff)
    print(f"mode: {'RE-SOLVE to targets' if solve else 'EVALUATE the layout as drawn'}")
    print(f"CPW 10/6 um on {fm.H_SUB_UM:.0f} um Si (eps_r={fm.EPS_R_SI}): eps_eff={eps_eff:.4f}, "
          f"v={v:.4e} m/s, Z0={fm.cpw_z0():.2f} ohm")

    # 1. calibration --------------------------------------------------------
    scale, cal = calibrate()
    print(f"[1] MoM->Q3D capacitance scale = {scale:.4f}")
    for q, c in cal.items():
        print(f"    {q}: Q3D f01={c['fQ_q3d']:.4f}  raw MoM={c['fQ_mom_raw']:.4f}  "
              f"Cq Q3D={c['Cq_q3d_fF']:.2f} fF MoM={c['Cq_mom_fF']:.2f} fF")
    print(f"    leave-one-out: Q1 from Q0 {cal['Q1']['fQ_pred_from_Q0']:.4f} (Q3D {cal['Q1']['fQ_q3d']:.4f}), "
          f"Q0 from Q1 {cal['Q0']['fQ_pred_from_Q1']:.4f} (Q3D {cal['Q0']['fQ_q3d']:.4f})")

    # 2. geometry to evaluate -----------------------------------------------
    current = json.loads(PLAN_JSON.read_text())["plan"] if PLAN_JSON.exists() else None
    if solve or current is None:
        pads = solve_qubit_pads(scale)
    else:
        pads = {q: [current[q]["pad_width_um"], current[q]["pad_height_um"]] for q in QUBITS}
    qpads = {q: dict(pad_width=f"{w} um", pad_height=f"{h} um") for q, (w, h) in pads.items()}
    d = build_bowtie_design(qpads)
    for q in QUBITS:
        PIN_CACHE[q] = list(d.components[q].pins)

    # 3. routes -------------------------------------------------------------
    ends = {}
    for c, (qa, qb) in COUPLER_ENDS.items():
        ends[c] = [claw_end(d, qa, f"bus_{qb}", TARGETS[c], scale), claw_end(d, qb, f"bus_{qa}", TARGETS[c], scale)]
    for r, q in RESONATOR_QUBIT.items():
        first = claw_end(d, q, "readout", TARGETS[r], scale)
        second = launchpad_end(d, "r4_lp", TARGETS[r], scale) if r == "R4" else clt_end(d, f"CLT_{q}", TARGETS[r])
        ends[r] = [first, second]
    # as-rendered route each line would need to sit exactly on its target
    need = {n: fm.line_length_mm(TARGETS[n], LINE_N[n], eps_eff) - sum(e["total_um"] for e in ends[n]) / 1e3
            for n in COUPLERS + RESONATORS}
    if solve or current is None:
        lengths = solve_route_lengths(qpads, need)
    else:
        lengths = {n: current[n]["total_length_mm"] for n in COUPLERS + RESONATORS}
    d = build_bowtie_design(qpads, {n: f"{L:.3f}mm" for n, L in lengths.items()})
    rinfo = {}
    for n in COUPLERS + RESONATORS:
        drawn = float(d.components[n].length)
        rendered = rendered_length_mm(d, n)
        dl = sum(e["total_um"] for e in ends[n]) / 1e3
        k = LINE_N[n]
        open_ends_isolated = 2 if k == 2 else 1      # lambda/4: start open, far end shorted
        f_in = fm.line_freq_ghz(rendered + dl, k, eps_eff)
        f_iso = fm.line_freq_ghz(rendered + open_ends_isolated * OPEN_END_UM / 1e3, k, eps_eff)
        rinfo[n] = dict(target_ghz=TARGETS[n], line_n=k, line_type=f"lambda/{k}",
                        total_length_mm=lengths[n], drawn_length_mm=drawn,
                        rendered_length_mm=rendered, unfilleted_corners=unfilleted_corners(d, n),
                        end_corrections=ends[n], dL_total_um=dl * 1e3, f_pred_ghz=f_in,
                        f_isolated_route_ghz=f_iso, route_for_target_mm=need[n],
                        original_length_mm=10.0 if n in COUPLERS else 22.0,
                        original_f_isolated_ghz=fm.halfwave_freq_ghz((10.0 if n in COUPLERS else 22.0)
                                                                     + 2 * OPEN_END_UM / 1e3, eps_eff))
        print(f"[3] {n} (lambda/{k}): total_length={lengths[n]:.3f} mm (QRoute {drawn:.3f}, as rendered {rendered:.3f}, "
              f"{rinfo[n]['unfilleted_corners']} unfilleted corners), dL={dl * 1e3:.0f} um -> "
              f"in-situ {f_in:.3f} GHz, isolated-route {f_iso:.3f} GHz")
        if abs(drawn - lengths[n]) > 0.002:
            print(f"    WARNING: {n} QRoute length differs from requested by {(drawn - lengths[n]) * 1e3:.1f} um")

    # 4. qubits: g and chi use the frequencies the lines actually have ---------------
    actual = {**TARGETS, **{n: rinfo[n]["f_pred_ghz"] for n in rinfo}}
    qinfo = {}
    for q in QUBITS:
        r, m = qubit_lom(d, q, scale, actual)
        m.to_csv(RES / f"{q}_cap_matrix_model.csv")
        qinfo[q] = dict(target_ghz=TARGETS[q], pad_width_um=pads[q][0], pad_height_um=pads[q][1],
                        fQ_ghz=r["fQ"], EC_mhz=r["EC"], EJ_ghz=r["EJ"], alpha_mhz=r["alpha"],
                        EJ_over_EC=r["EJ"] * 1e3 / r["EC"], g_readout_mhz=abs(r["gbus"][0]),
                        chi_readout_mhz=abs(r["chi_in_MHz"][0]), g_bus_mhz=[abs(x) for x in r["gbus"][1:]])
        print(f"[4] {q}: pads {pads[q][0]}x{pads[q][1]} um -> f01={r['fQ']:.3f} GHz (target {TARGETS[q]:.2f}), "
              f"EC={r['EC']:.0f} MHz, alpha={r['alpha']:.0f} MHz, EJ/EC={qinfo[q]['EJ_over_EC']:.0f}")

    # 5. planned vs now, checks ---------------------------------------------
    plan = {}
    for q, v_ in qinfo.items():
        plan[q] = dict(klass="qubit", f_pred_ghz=v_["fQ_ghz"], **v_)
    for n, v_ in rinfo.items():
        plan[n] = dict(klass=klass(n), **v_)
    baseline = json.loads(BASELINE_JSON.read_text())["plan"] if BASELINE_JSON.exists() else {}
    for n, e in plan.items():
        lo, hi = BANDS[e["klass"]]
        e["in_band"] = bool(lo <= e["f_pred_ghz"] <= hi)
        e["margin_to_band_edge_mhz"] = min(e["f_pred_ghz"] - lo, hi - e["f_pred_ghz"]) * 1e3
        b = baseline.get(n, {})
        e["f_planned_ghz"] = b.get("f_pred_ghz", e["target_ghz"])
        e["deviation_mhz"] = (e["f_pred_ghz"] - e["f_planned_ghz"]) * 1e3
        if "dL_total_um" in e and "dL_total_um" in b:
            e["dL_total_planned_um"] = b["dL_total_um"]
        if "total_length_mm" in e and "total_length_mm" in b:
            e["total_length_planned_mm"] = b["total_length_mm"]
    for r, q in RESONATOR_QUBIT.items():
        plan[r]["detuning_to_qubit_ghz"] = plan[r]["f_pred_ghz"] - plan[q]["f_pred_ghz"]
    coll = collision_table(qinfo)
    fl = sorted(plan.items(), key=lambda kv: kv[1]["f_pred_ghz"])
    min_sep = min((b[1]["f_pred_ghz"] - a[1]["f_pred_ghz"], a[0], b[0]) for a, b in zip(fl, fl[1:]))
    print(f"[5] all in band: {all(e['in_band'] for e in plan.values())}; closest pair overall: "
          f"{min_sep[1]}/{min_sep[2]} {min_sep[0] * 1e3:.0f} MHz")
    print(f"{'':5s}{'planned':>9s}{'now':>9s}{'dev MHz':>9s}{'edge MHz':>10s}")
    for n, e in fl:
        print(f"{n:5s}{e['f_planned_ghz']:9.3f}{e['f_pred_ghz']:9.3f}{e['deviation_mhz']:+9.1f}"
              f"{e['margin_to_band_edge_mhz']:10.0f}")
    print(coll.round(0).to_string(index=False))

    # 6. save --------------------------------------------------------------------
    meta = dict(
        created_by="frequency_plan.py", mode="solve" if solve else "evaluate",
        baseline=BASELINE_JSON.name, eps_r=fm.EPS_R_SI, h_sub_um=fm.H_SUB_UM, cpw="10 um / 6 um",
        eps_eff=eps_eff, v_ph_m_per_s=v, z0_ohm=fm.cpw_z0(), Lj_nH=LJ_NH, Cj_fF=CJ_FF,
        mom_h_min_um=H_MIN, mom_to_q3d_scale=scale, calibration=cal, bands_ghz=BANDS,
        pad_rule="pad_width, pad_height = s * (450 um, 100 um); s solved per qubit",
        open_end_um=OPEN_END_UM, line_n=LINE_N, custom_options=CUSTOM_OPTIONS,
        line_types="couplers lambda/2 (open-open); R0-R3 lambda/4 (open at claw, shorted CLT stub); "
                   "R4 lambda/2 (open at claw, unbonded launchpad)",
    )
    PLAN_JSON.write_text(json.dumps(dict(meta=meta, plan=plan), indent=2, default=float))
    tab = []
    for n, e in plan.items():
        tab.append(dict(element=n, klass=e["klass"], line_type=e.get("line_type"), target_ghz=e["target_ghz"],
                        planned_ghz=round(e["f_planned_ghz"], 4), predicted_ghz=round(e["f_pred_ghz"], 4),
                        deviation_mhz=round(e["deviation_mhz"], 1), in_band=e["in_band"],
                        margin_to_band_edge_mhz=round(e["margin_to_band_edge_mhz"], 1),
                        pad_width_um=e.get("pad_width_um"), pad_height_um=e.get("pad_height_um"),
                        total_length_mm=e.get("total_length_mm"),
                        rendered_length_mm=round(e["rendered_length_mm"], 4) if "rendered_length_mm" in e else None,
                        route_for_target_mm=round(e["route_for_target_mm"], 4) if "route_for_target_mm" in e else None,
                        isolated_route_ghz=round(e["f_isolated_route_ghz"], 4) if "f_isolated_route_ghz" in e else None,
                        EC_mhz=round(e["EC_mhz"], 1) if "EC_mhz" in e else None,
                        alpha_mhz=round(e["alpha_mhz"], 1) if "alpha_mhz" in e else None))
    pd.DataFrame(tab).sort_values("predicted_ghz").to_csv(RES / "frequency_plan.csv", index=False)
    coll.to_csv(RES / "qubit_collision_check.csv", index=False)

    plot_allocation(plan, FIG / "frequency_plan.png")
    plot_graph(plan, FIG / "bowtie_frequency_graph.png")
    plot_layout(d, plan, FIG / "bowtie_freqplan_layout.png")
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main(solve="--solve" in sys.argv[1:])
