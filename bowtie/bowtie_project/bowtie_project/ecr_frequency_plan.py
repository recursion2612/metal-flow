"""ECR (echoed cross-resonance) frequency plan for the star-topology chip.

The star layout is the bowtie with the side buses C02 and C13 removed (their ~600 MHz qubit
detuning made CR gates ~1 us long).  Q4 is the hub; each outer qubit couples to Q4 through its
own lambda/2 bus.  All qubits stay fixed-frequency (one 11 nH junction each).

    python ecr_frequency_plan.py              full run: allocate, realise in the layout, evaluate
    python ecr_frequency_plan.py --targets    allocation only (no layout, ~1 min)

Steps
  1. alpha(f)    with one junction for every qubit, alpha follows f01 (fit to results/qubit_sweep.csv)
  2. allocation  Q4 at F_HUB; the outer-qubit frequencies maximise the share of chips with no
                 frequency collision when every f01 scatters by SIGMA_DESIGN (Monte Carlo).
                 In every pair the higher-frequency qubit is the CR control (straddling regime).
                 Rules: COLLISION_BOUNDS, after the collision types of Hertzberg et al.,
                 npj Quantum Information (2021), plus a rule that keeps outer qubits apart.
  3. buses       bus frequencies BUS_FREQS; each bus's coupling is set (through its claw width)
                 so the pair's static ZZ is ZZ_TARGET_KHZ
  4. layout      star layout: pad scale per qubit and claw width per bus solved together on the
                 real geometry (MoM capacitance calibrated to Q3D + qiskit-metal LOM); bus lengths
                 solved with end corrections; readout resonators R0..R4 kept as drawn
  5. evaluate    f01 / alpha / g / chi, dressed ZZ, CR rate and ECR time per pair, collision
                 margins, Monte Carlo yield vs sigma, DRC

Writes results/ecr_frequency_plan.json|csv, results/ecr_pairs.csv, results/ecr_collision_margins.csv,
results/ecr_yield.csv, results/ecr_drc_report.txt and figures/ecr_*.png.
Method and assumptions: docs/04_ecr_frequency_plan.md.  Use the test-env interpreter.
"""
from __future__ import annotations

import itertools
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

if __name__ == "__main__":      # headless when run as a script
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

import freq_models as fm  # noqa: E402
import frequency_plan as fp  # noqa: E402
from bowtie_design import (COUPLER_ENDS, ECR_PLAN_JSON, LINE_N, QUBITS, RESONATOR_QUBIT,  # noqa: E402
                           RESONATORS, build_bowtie_design, couplers_for, load_freq_plan,
                           rendered_length_mm, unfilleted_corners)

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
FIG = HERE / "figures"
OLD_PLAN_JSON = RES / "frequency_plan.json"       # bowtie plan (6 buses): source of the as-drawn readouts

STAR = couplers_for("star")                       # C04, C41, C24, C43
HUB = "Q4"
LEAVES = ["Q0", "Q1", "Q2", "Q3"]
BUS_OF = {q: next(c for c in STAR if q in COUPLER_ENDS[c]) for q in LEAVES}

# ----------------------------------------------------------------------------
# Design choices (edit here)
# ----------------------------------------------------------------------------
F_HUB = 5.00                 # GHz, Q4 (band centre; R4 stays 2.2 GHz above it)
SIGMA_DESIGN = 20.0          # MHz, f01 scatter the allocation is optimised for
SIGMAS = [5, 10, 15, 20, 30, 40, 50]
N_MC_OPT, N_MC = 20_000, 200_000
# Collision bounds (MHz).  1-7 follow the collision types of Hertzberg et al. 2021 (IBM's values,
# set for their devices: treat them as placeholders until re-derived for this chip's J);
# "leaf" is added here: outer qubits share Q4 and the left/right feedlines.
COLLISION_BOUNDS = dict(t1=17.0, t2=4.0, t3=25.0, t5=17.0, t6=25.0, t7=17.0, leaf=17.0)
ZZ_TARGET_KHZ = 50.0         # static ZZ of every coupled pair
BUS_FREQS = [5.80, 6.05, 6.30, 6.55]  # GHz, coupler band 5.6-6.6, >= 250 MHz apart
MIN_BUS_READOUT_MHZ = 300.0  # a bus stays this far from the readout resonators of its qubits
KAPPA = 0.5                  # CR drive Omega = KAPPA * min(|Delta|, |Delta + alpha_c|) ...
OMEGA_MAX_MHZ = 60.0         # ... capped here
T_PI_NS = 40.0               # each of the two echo pi pulses on the control
PAD_RES_UM = 0.1             # pad / claw drawing resolution
CLAW_W0_UM, CLAW_W_LIMITS = 90.0, (30.0, 160.0)
DFDW_MHZ_PER_UM = -0.32      # f01 change per um of one bus claw's width (probe: 125 -> 90 um, Q1 and Q4)

LJ_NH, CJ_FF, H_MIN = fp.LJ_NH, fp.CJ_FF, fp.H_MIN
COLORS, INK, INK2, SURF = fp.COLORS, fp.INK, fp.INK2, fp.SURF
RULE_NAMES = {
    "t1": "1  f01 = f01 (pair)",
    "t2": "2  f01 = f02/2 (pair)",
    "t3": "3  f01 = f12 (pair)",
    "t4": "4  target below the control's f12",
    "t5": "5  spectator f01 = target f01",
    "t6": "6  spectator f12 = target f01",
    "t7": "7  control f02 = target f01 + spectator f01",
    "leaf": "L  outer qubits within 17 MHz",
}


# ----------------------------------------------------------------------------
# 1. alpha(f) for a fixed junction
# ----------------------------------------------------------------------------
def alpha_fit():
    """alpha(f01) polynomial (MHz vs GHz).  With EJ fixed, f01 and alpha are both set by EC, so
    one curve serves every qubit family."""
    sw = pd.read_csv(RES / "qubit_sweep.csv")
    return np.polyfit(sw.fQ_ghz, sw.alpha_mhz, 2)


# ----------------------------------------------------------------------------
# 2. collision rules, Monte Carlo yield, allocation
# ----------------------------------------------------------------------------
def neighbours():
    nb = {q: [] for q in QUBITS}
    for c in STAR:
        a, b = COUPLER_ENDS[c]
        nb[a].append(b)
        nb[b].append(a)
    return nb


def pair_roles(f):
    """(control, target) of each bus: the higher-frequency qubit is the CR control."""
    out = {}
    for c in STAR:
        a, b = COUPLER_ENDS[c]
        out[c] = (a, b) if f[a] > f[b] else (b, a)
    return out


def margins(F, A, roles, B=COLLISION_BOUNDS):
    """Margin (MHz) to every collision condition; negative = collision.

    F: {qubit: f01 in MHz (scalar or array)}; A: {qubit: alpha in MHz}; roles: {bus: (control,
    target)}, the DESIGN roles (kept when the scatter reorders a pair).  Spectators are the
    control's other neighbours."""
    nb = neighbours()
    out = {}
    for bus, (j, k) in roles.items():
        fj, fk, aj, ak = F[j], F[k], A[j], A[k]
        out[("t1", bus)] = np.abs(fj - fk) - B["t1"]
        out[("t2", bus)] = np.minimum(np.abs(fj + aj / 2 - fk), np.abs(fk + ak / 2 - fj)) - B["t2"]
        out[("t3", bus)] = np.minimum(np.abs(fj + aj - fk), np.abs(fk + ak - fj)) - B["t3"]
        out[("t4", bus)] = fk - (fj + aj)
        for i in nb[j]:
            if i == k:
                continue
            fi, ai = F[i], A[i]
            out[("t5", f"{bus}/{i}")] = np.abs(fi - fk) - B["t5"]
            out[("t6", f"{bus}/{i}")] = np.abs(fi + ai - fk) - B["t6"]
            out[("t7", f"{bus}/{i}")] = np.abs(2 * fj + aj - fk - fi) - B["t7"]
    for x, y in itertools.combinations(LEAVES, 2):
        out[("leaf", f"{x}-{y}")] = np.abs(F[x] - F[y]) - B["leaf"]
    return out


def mc_yield(f_mhz, A, sigma, n=N_MC, seed=7, breakdown=False, skip=()):
    """Share of chips with no collision when every f01 gets independent N(0, sigma) scatter
    (junction spread moves EJ, so alpha ~ -EC stays at its design value).  skip: rules to ignore."""
    rng = np.random.default_rng(seed)
    F = {q: f_mhz[q] + rng.normal(0.0, sigma, n) for q in QUBITS}
    m = {key: v for key, v in margins(F, A, pair_roles(f_mhz)).items() if key[0] not in skip}
    bad = np.stack([v < 0 for v in m.values()])
    y = 1.0 - bad.any(axis=0).mean()
    if not breakdown:
        return y
    per_rule = {}
    for (rule, _), v in m.items():
        per_rule[rule] = per_rule.get(rule, np.zeros(n, bool)) | (v < 0)
    return y, {r: float(v.mean()) for r, v in per_rule.items()}


def allocate(P, f_hub=F_HUB, sigma=SIGMA_DESIGN):
    """Outer-qubit f01 (MHz) maximising the collision-free yield; Q4 fixed at f_hub.

    Nelder-Mead on the 4 detunings from several starts (common random numbers, so the objective
    is deterministic).  The sorted frequencies go to Q0 < Q1 < Q2 < Q3, the order of their
    readout resonators, which keeps the readout detunings similar."""
    f4 = f_hub * 1e3
    a4 = abs(np.polyval(P, f_hub))

    def design(x):
        fl = np.sort(np.asarray(x)) + f4
        f = dict(zip(LEAVES, fl), **{HUB: f4})
        return f, {q: float(np.polyval(P, f[q] / 1e3)) for q in QUBITS}

    def obj(x):
        f, A = design(x)
        return -mc_yield(f, A, sigma, N_MC_OPT, seed=11)

    starts = [[-0.70, -0.30, 0.30, 0.75], [-0.45, -0.15, 0.25, 0.75], [-0.30, 0.17, 0.36, 0.75],
              [0.17, 0.36, 0.64, 0.83], [-0.75, -0.30, -0.15, 0.30], [-0.83, -0.64, -0.36, -0.17]]
    runs = []
    for s in starts:
        r = minimize(obj, np.array(s) * a4, method="Nelder-Mead",
                     options=dict(xatol=0.5, fatol=1e-5, maxiter=600))
        runs.append((r.fun, np.sort(r.x), s))
        print(f"  start {s}: detunings {np.round(np.sort(r.x))} MHz -> yield {-r.fun:.3f} "
              f"(sigma {sigma:.0f} MHz)", flush=True)
    best = min(runs, key=lambda t: t[0])
    f, _ = design(np.round(best[1]))
    return {q: float(v) for q, v in f.items()}, [dict(start=s, detunings_mhz=x.round(1).tolist(), yield_=-v)
                                                 for v, x, s in runs]


# ----------------------------------------------------------------------------
# 3. pair physics: J, static ZZ, CR rate
# ----------------------------------------------------------------------------
def j_eff(fa, fb, fc, ga, gb):
    """Bus-mediated exchange (MHz), with the counter-rotating terms."""
    return ga * gb / 2 * (1 / (fa - fc) + 1 / (fb - fc) - 1 / (fa + fc) - 1 / (fb + fc))


def dressed_pair(fa, fb, fc, aa, ab, ga, gb, nq=4, nc=4):
    """Two Duffing transmons + one bus mode, full (non-RWA) capacitive coupling, all in MHz.

    Returns static ZZ = E11 - E10 - E01 + E00 and the dressed f01 of each qubit."""
    a = np.diag(np.sqrt(np.arange(1, nq)), 1)
    c = np.diag(np.sqrt(np.arange(1, nc)), 1)
    iq, ic = np.eye(nq), np.eye(nc)
    A = np.kron(np.kron(a, iq), ic)
    B = np.kron(np.kron(iq, a), ic)
    C = np.kron(np.kron(iq, iq), c)
    na, nb, ncc = A.T @ A, B.T @ B, C.T @ C
    H = (fa * na + aa / 2 * (na @ na - na) + fb * nb + ab / 2 * (nb @ nb - nb) + fc * ncc
         + ga * (A + A.T) @ (C + C.T) + gb * (B + B.T) @ (C + C.T))
    E, V = np.linalg.eigh(H)

    def lev(i, j):
        return E[np.argmax(np.abs(V[(i * nq + j) * nc, :]) ** 2)]

    e00 = lev(0, 0)
    return lev(1, 1) - lev(1, 0) - lev(0, 1) + e00, lev(1, 0) - e00, lev(0, 1) - e00


def zz_per_j2(fa, fb, aa, ab):
    """Perturbative static ZZ / J^2 (1/MHz) of two transmons (Delta = fa - fb)."""
    d = fa - fb
    return 2 * (1 / (d - ab) - 1 / (d + aa))


def cr_rate(fc, ft, ac, J):
    """Leading-order CR: Omega (MHz) from the KAPPA rule and |ZX| (MHz), ZX = J Omega/Delta *
    alpha_c / (Delta + alpha_c), Delta = f_control - f_target (Magesan & Gambetta, PRA 2020)."""
    d = fc - ft
    omega = min(KAPPA * min(abs(d), abs(d + ac)), OMEGA_MAX_MHZ)
    return omega, abs(J * omega / d * ac / (d + ac))


def equal_zz_speed(f, A, label):
    """CR speed of every pair when its coupling is set for |ZZ| = ZZ_TARGET_KHZ (perturbative),
    in the faster CR direction: compares qubit allocations on equal idle-error terms."""
    rows = []
    for c in STAR:
        a, b = COUPLER_ENDS[c]
        J = math.sqrt(ZZ_TARGET_KHZ / 1e3 / abs(zz_per_j2(f[a], f[b], A[a], A[b])))
        j, k = max([(a, b), (b, a)], key=lambda r: cr_rate(f[r[0]], f[r[1]], A[r[0]], J)[1])
        om, zx = cr_rate(f[j], f[k], A[j], J)
        rows.append(dict(allocation=label, bus=c, pair=f"{a}-{b}", abs_detuning_mhz=abs(f[a] - f[b]),
                         J_mhz=J, control=j, cr_omega_mhz=om, zx_mhz=zx, t_cr_ns=1e3 / (4 * zx),
                         straddling=bool(abs(f[j] - f[k]) < -A[j] and f[j] > f[k])))
    return rows


def assign_buses(f_ghz, readout_f):
    """Bus frequency per bus: the pair needing the largest J (smallest ZZ per J^2) gets the
    nearest bus, subject to every bus staying MIN_BUS_READOUT_MHZ from its qubits' readouts."""
    need = {c: 1 / abs(zz_per_j2(f_ghz[COUPLER_ENDS[c][0]] * 1e3, f_ghz[COUPLER_ENDS[c][1]] * 1e3,
                                 -250, -250)) for c in STAR}            # ~ J^2 for a fixed ZZ
    best, best_key = None, None
    for perm in itertools.permutations(BUS_FREQS):
        asg = dict(zip(STAR, perm))
        sep = min(abs(asg[c] - readout_f[r]) * 1e3 for c in STAR for q in COUPLER_ENDS[c]
                  for r, qq in RESONATOR_QUBIT.items() if qq == q)
        order = sum(1 for x, y in itertools.combinations(STAR, 2)
                    if (need[x] - need[y]) * (asg[x] - asg[y]) < 0)      # concordant pairs
        key = (min(sep, MIN_BUS_READOUT_MHZ), order)
        if best_key is None or key > best_key:
            best, best_key = asg, key
    return best, best_key[0]


# ----------------------------------------------------------------------------
# 4. layout: pads + claws, then bus lengths
# ----------------------------------------------------------------------------
def _round(x):
    return round(round(x / PAD_RES_UM) * PAD_RES_UM, 4)


def pads_of(s):
    return {q: dict(pad_width=f"{_round(fp.BASE_PAD[0] * s[q])} um", pad_height=f"{_round(fp.BASE_PAD[1] * s[q])} um")
            for q in QUBITS}


def claws_of(w):
    """CUSTOM_OPTIONS-format bus-claw options: the same claw width at both ends of a bus."""
    out = {}
    for c in STAR:
        a, b = COUPLER_ENDS[c]
        for q, other in [(a, b), (b, a)]:
            out.setdefault(q, {})[f"connection_pads.bus_{other}.pad_width"] = f"{_round(w[c])} um"
    return out


def qubit_matrix(d, q, scale):
    return fm.mom_capacitance(fm.qubit_nets_for_lom(d, q), h_min=H_MIN, h_max=16 * H_MIN) * scale


def qubit_lom(m, q, f_lines):
    """LOM of one qubit from its Maxwell matrix; f_lines = line frequencies (GHz) for g and chi."""
    readout = next(r for r, qq in RESONATOR_QUBIT.items() if qq == q)
    buses = sorted(n for n in m.index if n.startswith("bus_"))
    cs = [next(c for c in STAR if set(COUPLER_ENDS[c]) == {q, n.split("_connector_pad_")[0][4:]}) for n in buses]
    r = fm.lom_from_matrix(m, LJ_NH, CJ_FF, f_lines[readout], [f_lines[c] for c in cs],
                           readout_quarter_wave=LINE_N[readout] == 4)
    return r, {c: abs(x) for c, x in zip(cs, r["gbus"][1:])}


def evaluate_qubits(d, scale, f_lines):
    out = {}
    for q in QUBITS:
        m = qubit_matrix(d, q, scale)
        r, g = qubit_lom(m, q, f_lines)
        out[q] = dict(m=m, lom=r, g=g)
    return out


def pair_zz(ev, f_lines):
    """Dressed ZZ (kHz) of each bus pair from a qubit evaluation."""
    zz = {}
    for c in STAR:
        a, b = COUPLER_ENDS[c]
        ra, rb = ev[a]["lom"], ev[b]["lom"]
        z, _, _ = dressed_pair(ra["fQ"] * 1e3, rb["fQ"] * 1e3, f_lines[c] * 1e3, ra["alpha"], rb["alpha"],
                               ev[a]["g"][c], ev[b]["g"][c])
        zz[c] = abs(z) * 1e3
    return zz


def solve_pads_and_claws(targets, f_lines, scale, base_lengths, max_it=10):
    """Newton/secant on (pad scale per qubit, claw width per bus) until every f01 is within
    1.5 MHz of its target and every |ZZ| within 2 % of ZZ_TARGET_KHZ."""
    sweep = fp.qubit_sweep(scale)
    spl = {"Q0": fp.spline_for(sweep, "Q0"), "Q4": fp.spline_for(sweep, "Q4")}
    s, dfds = {}, {}
    for q in QUBITS:
        fam = "Q4" if q == HUB else "Q0"
        lo, hi = (430 / 450, 590 / 450) if q == HUB else (400 / 450, 590 / 450)
        s[q] = fp.pads_for(spl[fam], targets[q], lo, hi)[0]
        f = lambda x: float(spl[fam](fp.BASE_PAD[0] * x, fp.BASE_PAD[1] * x)[0, 0])  # noqa: E731
        dfds[q] = (f(s[q] + 1e-3) - f(s[q])) / 1e-3
    w = {c: CLAW_W0_UM for c in STAR}
    dlog = {c: 3.0 for c in STAR}           # d ln|ZZ| / d ln w (g ~ w^0.8 -> ZZ ~ w^3.2), then secant
    prev = None
    for it in range(1, max_it + 1):
        d = build_bowtie_design(pads_of(s), base_lengths, topology="star", bus_claw_options=claws_of(w))
        ev = evaluate_qubits(d, scale, f_lines)
        fq = {q: ev[q]["lom"]["fQ"] for q in QUBITS}
        zz = pair_zz(ev, f_lines)
        ferr = {q: (fq[q] - targets[q]) * 1e3 for q in QUBITS}
        zerr = {c: zz[c] / ZZ_TARGET_KHZ - 1 for c in STAR}
        print(f"  it {it}: f01 err MHz " + " ".join(f"{q} {ferr[q]:+.1f}" for q in QUBITS) +
              " | ZZ kHz " + " ".join(f"{c} {zz[c]:.1f}" for c in STAR) +
              " | claw um " + " ".join(f"{c} {w[c]:.1f}" for c in STAR), flush=True)
        if all(abs(e) < 1.5 for e in ferr.values()) and all(abs(e) < 0.02 for e in zerr.values()):
            break
        if prev is not None:                 # secant updates of the sensitivities
            for q in QUBITS:
                ds = s[q] - prev["s"][q]
                if abs(ds) > 2e-4:
                    est = (fq[q] - prev["fq"][q]) / ds
                    if est < 0:
                        dfds[q] = est
            for c in STAR:
                dl = math.log(w[c] / prev["w"][c])
                if abs(dl) > 0.01:
                    est = (math.log(zz[c]) - math.log(prev["zz"][c])) / dl
                    if 0.5 < est < 8:
                        dlog[c] = est
        prev = dict(s=dict(s), w=dict(w), fq=fq, zz=zz)
        w_old = dict(w)
        for c in STAR:
            step = -math.log(zz[c] / ZZ_TARGET_KHZ) / dlog[c]
            w[c] = float(np.clip(w[c] * math.exp(np.clip(step, -0.4, 0.4)), *CLAW_W_LIMITS))
        for q in QUBITS:
            # predicted f01 shift from this step's claw changes, so the pad step does not fight it
            df_claws = sum(DFDW_MHZ_PER_UM * (w[c] - w_old[c]) for c in STAR if q in COUPLER_ENDS[c]) / 1e3
            s[q] -= (fq[q] - targets[q] + df_claws) / dfds[q]
    return s, w


def claw_end(d, m, q, pin, f_ghz):
    """End correction of a qubit claw: CPW stub + claw capacitance (from the qubit's matrix)."""
    stub = fm.connector_stub_length_um(d, q, pin)
    c_pad = float(m.loc[f"{pin}_connector_pad_{q}", f"{pin}_connector_pad_{q}"])
    dl = fm.end_cap_length_mm(c_pad, f_ghz) * 1e3
    return dict(kind="qubit claw", where=f"{q}.{pin}", stub_um=stub, c_end_fF=c_pad, cap_um=dl, total_um=stub + dl)


def solve_bus_lengths(pads, claws, base_lengths, need):
    """total_length of each bus so that the AS-RENDERED line is need[bus] (see frequency_plan)."""
    d = build_bowtie_design(pads, {**base_lengths, **{n: f"{L:.3f}mm" for n, L in need.items()}},
                            topology="star", bus_claw_options=claws)
    lengths = {}
    for n in STAR:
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
            raise RuntimeError(f"{n}: RouteMeander cannot draw {need[n]:.3f} mm in the star layout")
    return lengths


# ----------------------------------------------------------------------------
# 5. design-rule check
# ----------------------------------------------------------------------------
def run_drc(d):
    from qiskit_metal.validation import DEFAULT_RULES, SHAPE_RULES, validate
    rules = list({id(r): r for r in [*DEFAULT_RULES, *SHAPE_RULES]}.values())
    rep = validate(d, rules=rules)
    text = str(rep)
    (RES / "ecr_drc_report.txt").write_text(text, encoding="utf-8")
    return rep, text


# ----------------------------------------------------------------------------
# 6. figures
# ----------------------------------------------------------------------------
def plot_windows(f, A, path, sigma=SIGMA_DESIGN):
    """One row per pair: x = f_outer - f_Q4; forbidden zones of that pair (hatched) and, where Q4
    is the control, the spectator zones set by the other outer qubits (dotted)."""
    roles = pair_roles(f)
    B = COLLISION_BOUNDS
    f4, a4 = f[HUB], A[HUB]
    fig, ax = plt.subplots(figsize=(12, 5.6), facecolor=SURF)
    fp._style(ax)
    order = sorted(LEAVES, key=lambda q: f[q])
    xl = (-330, 330)
    for row, q in enumerate(order):
        y = len(order) - 1 - row
        aq = A[q]
        bus = BUS_OF[q]
        j, k = roles[bus]
        # x = f_q - f4; alphas are negative
        zones = [(-B["t1"], B["t1"]),                              # 1: f01 = f01
                 (-aq / 2 - B["t2"], -aq / 2 + B["t2"]),           # 2: f_q + alpha_q/2 = f4
                 (a4 / 2 - B["t2"], a4 / 2 + B["t2"]),             # 2: f4 + alpha4/2 = f_q
                 (-aq - B["t3"], -aq + B["t3"]),                   # 3: f_q + alpha_q = f4
                 (a4 - B["t3"], a4 + B["t3"])]                     # 3: f4 + alpha4 = f_q
        if j == q:      # 4: outer qubit is the control -> Q4 must sit above its f12
            zones.append((-aq, xl[1]))
        else:           # 4: Q4 is the control -> the outer qubit must sit above Q4's f12
            zones.append((xl[0], a4))
        for lo, hi in zones:
            lo, hi = max(lo, xl[0]), min(hi, xl[1])
            ax.fill_between([lo, hi], y - 0.32, y + 0.32, facecolor="#d9d8d4", edgecolor=INK2,
                            hatch="////", lw=0.0, zorder=1)
        if j == HUB:    # spectator rules: other neighbours of Q4
            for i in LEAVES:
                if i == q:
                    continue
                for c0, bd in [(f[i] - f4, B["t5"]), (f[i] + A[i] - f4, B["t6"]),
                               (2 * f4 + a4 - f[i] - f4, B["t7"])]:
                    lo, hi = max(c0 - bd, xl[0]), min(c0 + bd, xl[1])
                    if hi > lo:
                        ax.fill_between([lo, hi], y - 0.32, y + 0.32, facecolor="none", edgecolor=INK2,
                                        hatch="...", lw=0.0, zorder=1)
        x0 = f[q] - f4
        ax.errorbar([x0], [y], xerr=[[sigma], [sigma]], fmt="o", ms=9, color=COLORS["qubit"],
                    mfc=COLORS["qubit"], mec=SURF, mew=2, capsize=4, lw=1.6, zorder=4)
        ctrl = "control" if j == q else "target"
        ax.text(x0, y + 0.42, f"{q} {f[q] / 1e3:.3f} GHz ({x0:+.0f} MHz, {ctrl})", ha="center",
                va="bottom", fontsize=9, color=INK)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"{BUS_OF[q]}\n{q}–{HUB}" for q in reversed(order)], fontsize=10)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(*xl)
    ax.set_ylim(-0.7, len(order) - 0.1 + 0.55)
    ax.set_xlabel(f"f01(outer qubit) − f01(Q4)   (MHz),  Q4 = {f4 / 1e3:.3f} GHz", color=INK)
    ax.set_title("ECR pairs: design point (± σ = 20 MHz) against the collision zones", loc="left",
                 fontsize=12, color=INK, pad=22)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor="#d9d8d4", edgecolor=INK2, hatch="////", lw=0,
                             label="pair collision (types 1–4)")]
    if any(j == HUB for j, _ in roles.values()):
        handles.append(plt.Rectangle((0, 0), 1, 1, facecolor="none", edgecolor=INK2, hatch="...", lw=0,
                                     label="spectator collision, Q4 as control (types 5–7)"))
    else:
        ax.text(0.0, 1.01, "Q4 is the target of every pair, so no CR control has a spectator (types 5–7 cannot occur).",
                transform=ax.transAxes, ha="left", va="bottom", fontsize=9, color=INK2)
    handles.append(plt.Line2D([], [], marker="o", ls="", ms=9, mfc=COLORS["qubit"], mec=SURF, mew=2,
                              label="design f01 ± σ"))
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=3, frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=SURF)
    plt.close(fig)


def plot_allocation(plan, path):
    names = [n for n in sorted(plan, key=lambda n: plan[n]["f_pred_ghz"])]
    order = ([n for n in names if n.startswith("Q")] + [n for n in names if n.startswith("C")] +
             [n for n in names if n.startswith("R")])
    fig, ax = plt.subplots(figsize=(13, 6.6), facecolor=SURF)
    fp._style(ax)
    y = {n: len(order) - 1 - i for i, n in enumerate(order)}
    for kls, (lo, hi) in fp.BANDS.items():
        rows = [y[n] for n in order if fp.klass(n) == kls]
        ax.axvspan(lo, hi, color=COLORS[kls], alpha=0.10, lw=0)
        ax.text((lo + hi) / 2, len(order) - 0.15, f"{kls.capitalize()} band\n{lo:.1f}–{hi:.1f} GHz",
                ha="center", va="bottom", fontsize=10, color=INK, fontweight="bold")
    for n in order:
        e = plan[n]
        c = COLORS[fp.klass(n)]
        f, f0 = e["f_pred_ghz"], e.get("f_bowtie_plan_ghz")
        ax.plot([fp.BANDS[fp.klass(n)][0], f], [y[n], y[n]], color=c, lw=2, alpha=0.35, solid_capstyle="round")
        moved = f0 is not None and abs(f - f0) * 1e3 >= SHOW_WAS_MHZ
        if moved:
            ax.plot(f0, y[n], "o", ms=10, mfc=SURF, mec=c, mew=2, zorder=3)
        ax.plot(f, y[n], "o", ms=9, mfc=c, mec=SURF, mew=2, zorder=4)
        if n.startswith("Q"):
            detail = f"{e['pad_width_um']}×{e['pad_height_um']} µm pads, α = {e['alpha_mhz']:.0f} MHz"
        elif n.startswith("C"):
            detail = f"L = {e['total_length_mm']:.3f} mm, claws {e['claw_width_um']} µm"
        else:
            detail = f"L = {e['total_length_mm']:.3f} mm (as drawn)"
        was = f"   was {f0:.3f}" if moved else ""
        ax.text(max(f, f0 or f) + 0.05, y[n], f"{f:.3f} GHz{was}   {detail}", va="center", fontsize=9, color=INK)
    ax.set_yticks([y[n] for n in order])
    ax.set_yticklabels(order, fontsize=10, fontweight="bold")
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(4.4, 9.8)
    ax.set_ylim(-0.8, len(order) + 0.9)
    ax.set_xlabel("Frequency (GHz)", color=INK)
    ax.set_title("Star (ECR) frequency plan vs the 6-bus bowtie plan", loc="left", fontsize=12, color=INK, pad=28)
    handles = [plt.Line2D([], [], marker="o", ls="", ms=9, mfc=INK2, mec=SURF, mew=2, label="ECR plan (star)"),
               plt.Line2D([], [], marker="o", ls="", ms=10, mfc=SURF, mec=INK2, mew=2,
                          label="Bowtie plan (shown where it differs by ≥ 5 MHz)")]
    ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=9)
    fig.text(0.01, 0.01, "C02 and C13 are removed.  Qubits: MoM capacitance (calibrated to Q3D) + LOM, Lj = 11 nH.  "
             "Readout resonators keep their drawn lengths.", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=160, facecolor=SURF)
    plt.close(fig)


def plot_yield(ytab, old_ytab, path):
    fig, ax = plt.subplots(figsize=(7.5, 4.4), facecolor=SURF)
    fp._style(ax)
    ax.grid(axis="y", color="#e4e3df", lw=0.8)
    s = [r["sigma_mhz"] for r in ytab]
    yv = [100 * r["yield"] for r in ytab]
    ax.plot(s, yv, color=COLORS["qubit"], lw=2, marker="o", ms=8, mfc=COLORS["qubit"], mec=SURF, mew=2, zorder=3)
    for x, v in zip(s, yv):
        if x in (10, 20, 30, 50):
            ax.annotate(f"{v:.0f} %", (x, v), xytext=(0, 9), textcoords="offset points", ha="center",
                        fontsize=9, color=INK)
    old = max(r["yield"] for r in old_ytab) * 100
    o20 = next(r["yield_without_rule_4"] for r in old_ytab if r["sigma_mhz"] == 20) * 100
    ax.text(0.98, 0.95, f"Bowtie-plan qubit frequencies on the star: {old:.0f} % (Q0–Q4 and Q3–Q4 sit\n"
            f"outside the straddling window, rule 4); {o20:.0f} % at σ = 20 MHz without rule 4",
            transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color=INK2)
    ax.set_xlabel("f01 scatter σ per qubit (MHz)", color=INK)
    ax.set_ylabel("chips with no collision (%)", color=INK)
    ax.set_ylim(0, 105)
    ax.set_title("ECR plan: collision-free yield vs junction spread", loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=SURF)
    plt.close(fig)


STAR_LABELS = {**{k: v for k, v in fp.LAYOUT_LABELS.items() if k not in ("C02", "C13")},
               # two-line labels: keep the bus boxes clear of the R4 / Q4 boxes
               "C04": (-1.25, 4.05), "C41": (1.25, 4.05), "C24": (-1.25, -4.05), "C43": (1.25, -4.05)}
SHOW_WAS_MHZ = 5.0           # show the bowtie-plan frequency only when it differs by at least this


def plot_layout(d, plan, path):
    from qiskit_metal import view
    fig = view(d, figsize=(11, 11), title="Star layout for ECR gates (C02, C13 removed)")
    ax = fig.axes[0]
    for n, xy in STAR_LABELS.items():
        e = plan[n]
        f0 = e.get("f_bowtie_plan_ghz")
        moved = f0 and abs(e["f_pred_ghz"] - f0) * 1e3 >= SHOW_WAS_MHZ
        txt = f"{n}  {e['f_pred_ghz']:.3f} GHz" + (f"\nwas {f0:.3f}" if moved else "")
        ax.annotate(txt, xy=fp._leader_tip(d, n, xy), xytext=xy, fontsize=8.5, color=INK, ha="center", va="center",
                    arrowprops=dict(arrowstyle="-", color=COLORS[fp.klass(n)], lw=0.9, shrinkA=0, shrinkB=0),
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=COLORS[fp.klass(n)], lw=1.3))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main(targets_only: bool = False):
    t0 = time.time()
    RES.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    old = json.loads(OLD_PLAN_JSON.read_text())
    scale = old["meta"]["mom_to_q3d_scale"]                 # MoM -> Q3D calibration of frequency_plan.py
    eps_eff = fm.cpw_eps_eff()
    P = alpha_fit()
    print(f"[1] alpha(f) fit (Lj = {LJ_NH} nH): alpha(5.0 GHz) = {np.polyval(P, 5.0):.0f} MHz;  "
          f"MoM->Q3D scale {scale:.4f}")

    # 2. allocation ---------------------------------------------------------------
    print(f"[2] allocation: Q4 = {F_HUB:.3f} GHz, maximise yield at sigma = {SIGMA_DESIGN:.0f} MHz")
    f_alloc, runs = allocate(P)
    targets = {q: f_alloc[q] / 1e3 for q in QUBITS}
    A_t = {q: float(np.polyval(P, targets[q])) for q in QUBITS}
    roles = pair_roles(f_alloc)
    print("    targets: " + ", ".join(f"{q} {targets[q]:.3f}" for q in sorted(QUBITS, key=targets.get)) +
          "  | CR control per bus: " + ", ".join(f"{c} {roles[c][0]}->{roles[c][1]}" for c in STAR))
    readout_f = {r: old["plan"][r]["f_pred_ghz"] for r in RESONATORS}
    bus_f, bus_ro_sep = assign_buses(targets, readout_f)
    print("    buses: " + ", ".join(f"{c} {bus_f[c]:.2f}" for c in STAR) +
          f"  (closest bus-readout of a shared qubit {bus_ro_sep:.0f} MHz)")
    for c in STAR:
        a, b = COUPLER_ENDS[c]
        jt = math.sqrt(ZZ_TARGET_KHZ / 1e3 / abs(zz_per_j2(f_alloc[a], f_alloc[b], A_t[a], A_t[b])))
        print(f"    {c}: J for |ZZ| = {ZZ_TARGET_KHZ:.0f} kHz ~ {jt:.2f} MHz (perturbative)")
    if targets_only:
        y = {s: mc_yield(f_alloc, A_t, s) for s in SIGMAS}
        print("    yield: " + ", ".join(f"sigma {s}: {v:.3f}" for s, v in y.items()))
        return

    # 3-4. layout -------------------------------------------------------------------
    pads0, lengths0 = load_freq_plan()
    base_lengths = {r: lengths0[r] for r in RESONATORS}          # readouts as drawn
    f_lines = {**readout_f, **bus_f}
    print("[3] pads + bus claws (MoM + LOM, ~40 s per iteration)")
    s, w = solve_pads_and_claws(targets, f_lines, scale, {**base_lengths, **{c: lengths0[c] for c in STAR}})
    pads = pads_of(s)
    claws = claws_of(w)
    w_r = {c: _round(w[c]) for c in STAR}
    d = build_bowtie_design(pads, {**base_lengths, **{c: lengths0[c] for c in STAR}}, topology="star",
                            bus_claw_options=claws)
    mats = {q: qubit_matrix(d, q, scale) for q in QUBITS}
    ends = {}
    for c in STAR:
        a, b = COUPLER_ENDS[c]
        ends[c] = [claw_end(d, mats[a], a, f"bus_{b}", bus_f[c]), claw_end(d, mats[b], b, f"bus_{a}", bus_f[c])]
    for r, q in RESONATOR_QUBIT.items():
        first = claw_end(d, mats[q], q, "readout", readout_f[r])
        second = fp.launchpad_end(d, "r4_lp", readout_f[r], scale) if r == "R4" else fp.clt_end(d, f"CLT_{q}", readout_f[r])
        ends[r] = [first, second]
    need = {c: fm.line_length_mm(bus_f[c], 2, eps_eff) - sum(e["total_um"] for e in ends[c]) / 1e3 for c in STAR}
    print("[4] bus lengths")
    bus_len = solve_bus_lengths(pads, claws, base_lengths, need)
    lengths = {**{r: float(base_lengths[r].replace("mm", "")) for r in RESONATORS}, **bus_len}
    d = build_bowtie_design(pads, {n: f"{L:.3f}mm" for n, L in lengths.items()}, topology="star",
                            bus_claw_options=claws)

    # 5. evaluate ---------------------------------------------------------------------
    rinfo = {}
    for n in STAR + RESONATORS:
        rendered = rendered_length_mm(d, n)
        dl = sum(e["total_um"] for e in ends[n]) / 1e3
        k = LINE_N[n]
        f_in = fm.line_freq_ghz(rendered + dl, k, eps_eff)
        f_t = bus_f[n] if n in STAR else old["plan"][n]["target_ghz"]   # readouts: their original target
        rinfo[n] = dict(klass=fp.klass(n), line_n=k, line_type=f"lambda/{k}", target_ghz=f_t,
                        route_for_target_mm=fm.line_length_mm(f_t, k, eps_eff) - dl,
                        deviation_from_target_mhz=(f_in - f_t) * 1e3,
                        total_length_mm=lengths[n], drawn_length_mm=float(d.components[n].length),
                        rendered_length_mm=rendered, unfilleted_corners=unfilleted_corners(d, n),
                        end_corrections=ends[n], dL_total_um=dl * 1e3, f_pred_ghz=f_in,
                        f_isolated_route_ghz=fm.line_freq_ghz(rendered + (2 if k == 2 else 1) * fp.OPEN_END_UM / 1e3,
                                                              k, eps_eff),
                        f_bowtie_plan_ghz=old["plan"][n]["f_pred_ghz"],
                        total_length_bowtie_plan_mm=old["plan"][n]["total_length_mm"])
        if n in STAR:
            rinfo[n]["claw_width_um"] = w_r[n]
    f_act = {**{n: rinfo[n]["f_pred_ghz"] for n in rinfo}}
    ev = evaluate_qubits(d, scale, f_act)
    qinfo = {}
    for q in QUBITS:
        r = ev[q]["lom"]
        ro = next(rr for rr, qq in RESONATOR_QUBIT.items() if qq == q)
        g_ro = abs(r["gbus"][0])
        det = (f_act[ro] - r["fQ"]) * 1e3
        qinfo[q] = dict(klass="qubit", target_ghz=targets[q], f_pred_ghz=r["fQ"], fQ_ghz=r["fQ"],
                        pad_width_um=float(pads[q]["pad_width"].split()[0]),
                        pad_height_um=float(pads[q]["pad_height"].split()[0]),
                        EC_mhz=r["EC"], EJ_ghz=r["EJ"], alpha_mhz=r["alpha"], EJ_over_EC=r["EJ"] * 1e3 / r["EC"],
                        g_readout_mhz=g_ro, chi_readout_mhz=abs(r["chi_in_MHz"][0]),
                        readout=ro, readout_detuning_mhz=det,
                        drive_via_readout_suppression_db=20 * math.log10(det / g_ro),
                        g_bus_mhz=ev[q]["g"], f_bowtie_plan_ghz=old["plan"][q]["f_pred_ghz"],
                        pad_width_bowtie_plan_um=old["plan"][q]["pad_width_um"],
                        pad_height_bowtie_plan_um=old["plan"][q]["pad_height_um"])
        ev[q]["m"].to_csv(RES / f"ecr_{q}_cap_matrix_model.csv")
    fq = {q: qinfo[q]["fQ_ghz"] * 1e3 for q in QUBITS}
    aq = {q: qinfo[q]["alpha_mhz"] for q in QUBITS}
    roles = pair_roles(fq)
    pairs = []
    for c in STAR:
        j, k = roles[c]
        a, b = COUPLER_ENDS[c]
        ga, gb = ev[a]["g"][c], ev[b]["g"][c]
        J = j_eff(fq[a], fq[b], f_act[c] * 1e3, ga, gb)
        zz, fa_d, fb_d = dressed_pair(fq[a], fq[b], f_act[c] * 1e3, aq[a], aq[b], ga, gb)
        omega, zx = cr_rate(fq[j], fq[k], aq[j], J)
        omega_r, zx_r = cr_rate(fq[k], fq[j], aq[k], J)
        t_cr = 1e3 / (4 * zx)
        pairs.append(dict(bus=c, pair=f"{a}-{b}", control=j, target=k, f_bus_ghz=f_act[c],
                          detuning_control_minus_target_mhz=fq[j] - fq[k], alpha_control_mhz=aq[j],
                          g_bus_a_mhz=ga, g_bus_b_mhz=gb, J_mhz=abs(J), zz_dressed_khz=zz * 1e3,
                          zz_perturbative_khz=zz_per_j2(fq[a], fq[b], aq[a], aq[b]) * J ** 2 * 1e3,
                          cr_omega_mhz=omega, zx_mhz=zx, t_cr_ns=t_cr, t_ecr_ns=t_cr + 2 * T_PI_NS,
                          zx_reverse_mhz=zx_r, reverse_slower_by=zx / zx_r,
                          claw_width_um=w_r[c]))
    pairs_df = pd.DataFrame(pairs)
    mg = margins({q: np.array([fq[q]]) for q in QUBITS}, aq, roles)
    mg_rows = [dict(rule=RULE_NAMES[r], where=wh, margin_mhz=float(v[0]),
                    distance_mhz=float(v[0]) + (COLLISION_BOUNDS.get(r, 0.0)))
               for (r, wh), v in mg.items()]
    mg_df = pd.DataFrame(mg_rows).sort_values("margin_mhz")
    ytab = []
    for sg in SIGMAS:
        y, br = mc_yield(fq, aq, sg, breakdown=True)
        ytab.append(dict(sigma_mhz=sg, **{"yield": y}, **{f"fail_{r}": br.get(r, 0.0) for r in RULE_NAMES}))
    oldf = {q: old["plan"][q]["f_pred_ghz"] * 1e3 for q in QUBITS}
    olda = {q: old["plan"][q]["alpha_mhz"] for q in QUBITS}
    old_ytab = [dict(sigma_mhz=sg, **{"yield": mc_yield(oldf, olda, sg)},
                     yield_without_rule_4=mc_yield(oldf, olda, sg, skip=("t4",))) for sg in SIGMAS]
    old_mg = margins({q: np.array([oldf[q]]) for q in QUBITS}, olda, pair_roles(oldf))
    old_viol = sorted({f"{RULE_NAMES[r]} ({wh})" for (r, wh), v in old_mg.items() if v[0] < 0})
    vs_prev = pd.DataFrame(equal_zz_speed(oldf, olda, "bowtie-plan qubit frequencies") +
                           equal_zz_speed(fq, aq, "ECR plan"))

    plan = {**qinfo, **rinfo}
    for n, e in plan.items():
        lo, hi = fp.BANDS[e["klass"]]
        e["in_band"] = bool(lo <= e["f_pred_ghz"] <= hi)
        e["margin_to_band_edge_mhz"] = min(e["f_pred_ghz"] - lo, hi - e["f_pred_ghz"]) * 1e3
    for r, q in RESONATOR_QUBIT.items():
        plan[r]["detuning_to_qubit_ghz"] = plan[r]["f_pred_ghz"] - plan[q]["f_pred_ghz"]

    rep, drc_text = run_drc(d)

    # report --------------------------------------------------------------------------
    print("[5] qubits")
    for q in sorted(QUBITS, key=lambda x: fq[x]):
        e = qinfo[q]
        print(f"    {q}: f01 {e['fQ_ghz']:.4f} (target {targets[q]:.3f}), alpha {e['alpha_mhz']:.0f}, "
              f"pads {e['pad_width_um']}x{e['pad_height_um']} um, readout {e['readout']} "
              f"{f_act[e['readout']]:.3f} GHz (det {e['readout_detuning_mhz']:.0f} MHz, chi {e['chi_readout_mhz']:.2f} MHz)")
    for n in STAR + RESONATORS:
        e = rinfo[n]
        print(f"    {n}: {e['f_pred_ghz']:.4f} GHz, total_length {e['total_length_mm']:.3f} mm"
              + (f", claws {e['claw_width_um']} um" if n in STAR else " (as drawn)"))
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(pairs_df[["bus", "control", "target", "detuning_control_minus_target_mhz", "J_mhz", "zz_dressed_khz",
                        "cr_omega_mhz", "zx_mhz", "t_cr_ns", "t_ecr_ns", "reverse_slower_by", "claw_width_um"]]
              .round(2).to_string(index=False))
        print("    closest collisions:\n" + mg_df.head(8).round(1).to_string(index=False))
        print("    yield: " + ", ".join(f"sigma {r['sigma_mhz']}: {r['yield']:.3f}" for r in ytab))
    print(f"    bowtie-plan qubit frequencies on the star: yield {max(r['yield'] for r in old_ytab):.3f} "
          f"(violates {old_viol}); without rule 4: " +
          ", ".join(f"sigma {r['sigma_mhz']}: {r['yield_without_rule_4']:.3f}" for r in old_ytab))
    with pd.option_context("display.width", 250):
        print("    equal-ZZ comparison (|ZZ| = %.0f kHz, perturbative):\n" % ZZ_TARGET_KHZ +
              vs_prev[["allocation", "bus", "abs_detuning_mhz", "J_mhz", "control", "t_cr_ns", "straddling"]]
              .round(1).to_string(index=False))
    print(f"[6] DRC: ok={rep.ok}, errors={len(rep.errors)}, warnings={len(rep.warnings)}")

    # save ------------------------------------------------------------------------------
    meta = dict(
        created_by="ecr_frequency_plan.py", topology="star", removed_couplers=["C02", "C13"],
        couplers=STAR, hub=HUB, f_hub_ghz=F_HUB, sigma_design_mhz=SIGMA_DESIGN, collision_bounds_mhz=COLLISION_BOUNDS,
        rule_names=RULE_NAMES, cr_control_rule="higher-frequency qubit of each pair",
        zz_target_khz=ZZ_TARGET_KHZ, bus_freqs_ghz=bus_f, kappa=KAPPA, omega_max_mhz=OMEGA_MAX_MHZ, t_pi_ns=T_PI_NS,
        alpha_fit_coeffs=P.tolist(), allocation_runs=runs, targets_ghz=targets,
        bus_claw_options=claws, claw_width_um=w_r, pad_resolution_um=PAD_RES_UM,
        Lj_nH=LJ_NH, Cj_fF=CJ_FF, mom_to_q3d_scale=scale, eps_eff=eps_eff, mom_h_min_um=H_MIN,
        eps_r=fm.EPS_R_SI, h_sub_um=fm.H_SUB_UM, cpw="10 um / 6 um", line_n={n: LINE_N[n] for n in STAR + RESONATORS},
        readouts="kept as drawn (total_length from results/frequency_plan.json, CUSTOM_OPTIONS applied)",
        bowtie_plan=OLD_PLAN_JSON.name, bowtie_plan_yield=old_ytab, bowtie_plan_violations=old_viol,
        drc_ok=bool(rep.ok), drc_errors=len(rep.errors), drc_warnings=len(rep.warnings),
    )
    ECR_PLAN_JSON.write_text(json.dumps(dict(meta=meta, plan=plan, pairs=pairs, yield_vs_sigma=ytab,
                                             collision_margins=mg_rows,
                                             equal_zz_vs_bowtie_frequencies=vs_prev.to_dict("records")),
                                        indent=2, default=float))
    tab = [dict(element=n, klass=e["klass"], f_ghz=round(e["f_pred_ghz"], 4),
                bowtie_plan_ghz=round(e["f_bowtie_plan_ghz"], 4),
                change_mhz=round((e["f_pred_ghz"] - e["f_bowtie_plan_ghz"]) * 1e3, 1),
                pad_width_um=e.get("pad_width_um"), pad_height_um=e.get("pad_height_um"),
                alpha_mhz=round(e["alpha_mhz"], 1) if "alpha_mhz" in e else None,
                total_length_mm=e.get("total_length_mm"), claw_width_um=e.get("claw_width_um"),
                in_band=e["in_band"]) for n, e in plan.items()]
    pd.DataFrame(tab).sort_values("f_ghz").to_csv(RES / "ecr_frequency_plan.csv", index=False)
    pairs_df.to_csv(RES / "ecr_pairs.csv", index=False)
    mg_df.to_csv(RES / "ecr_collision_margins.csv", index=False)
    pd.DataFrame(ytab).to_csv(RES / "ecr_yield.csv", index=False)
    vs_prev.to_csv(RES / "ecr_vs_bowtie_frequencies.csv", index=False)

    plot_windows(fq, aq, FIG / "ecr_collision_windows.png")
    plot_allocation(plan, FIG / "ecr_frequency_plan.png")
    plot_yield(ytab, old_ytab, FIG / "ecr_yield.png")
    plot_layout(d, plan, FIG / "ecr_star_layout.png")
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main(targets_only="--targets" in sys.argv[1:])
