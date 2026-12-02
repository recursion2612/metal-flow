"""Fast frequency estimators used for the bowtie frequency plan.

Two models, both reading geometry straight from the qiskit-metal design:

1. ``cpw_*``  -- CPW line resonators: couplers are lambda/2 (open-open),
   readout resonators lambda/4 (open at the qubit claw, shorted at the far end)
   f = v_ph / (n * L_eff),  n = 2 or 4,   v_ph = c / sqrt(eps_eff)
   eps_eff from qiskit-metal's conformal-mapping CPW calculator
   (``qiskit_metal.analyses.em.cpw_calculations.guided_wavelength``).

2. ``qubit_*`` -- quasi-static Method-of-Moments (MoM) capacitance solver
   for a single TransmonPocket6 (pads + connection pads + local ground),
   followed by qiskit-metal's own LOM routine
   (``extract_transmon_coupled_Noscillator``) to get f01 / EC / alpha.
   The substrate (finite silicon slab, vacuum above and below) is included
   exactly through an image-charge series.  The raw MoM matrix is scaled by
   per-entry-type calibration factors fitted to an existing Q3D run
   (see ``calibrate_against_q3d``).

These are *design-time estimates* for choosing dimensions; the HFSS / Q3D
designs created by ``populate_ansys.py`` are the verification step.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import shapely
from scipy.linalg import lu_factor, lu_solve
from shapely import affinity
from shapely.geometry import box
from shapely.ops import unary_union

EPS0 = 8.8541878128e-12
C0 = 299_792_458.0
PHI0 = 2.067833848e-15
H_PLANCK = 6.62607015e-34
E_CHARGE = 1.602176634e-19

# Material / stack used by qiskit-metal's Ansys renderers for this design
EPS_R_SI = 11.9          # Ansys 'silicon' (room temperature value)
H_SUB_UM = 280.0         # design.chips.main.size.size_z = -280um
CPW_W_UM, CPW_S_UM = 10.0, 6.0


# =============================================================================
# 1. CPW line model (lambda/2 couplers, lambda/4 readout)
# =============================================================================
def cpw_eps_eff(freq_hz: float = 7e9, w_um: float = CPW_W_UM, s_um: float = CPW_S_UM,
                h_um: float = H_SUB_UM, eps_r: float = EPS_R_SI) -> float:
    """Quasi-static effective permittivity of the CPW (PEC, zero thickness)."""
    from qiskit_metal.analyses.em.cpw_calculations import guided_wavelength
    _, sqrt_eff, _ = guided_wavelength(freq_hz, w_um * 1e-6, s_um * 1e-6, h_um * 1e-6, 1e-12, eps_r)
    return float(sqrt_eff ** 2)


def cpw_v_ph(eps_eff: float | None = None) -> float:
    return C0 / math.sqrt(eps_eff if eps_eff is not None else cpw_eps_eff())


def cpw_z0(w_um: float = CPW_W_UM, s_um: float = CPW_S_UM, eps_eff: float | None = None) -> float:
    """CPW characteristic impedance (thick substrate conformal mapping)."""
    from scipy.special import ellipk
    k = w_um / (w_um + 2 * s_um)
    kp = math.sqrt(1 - k * k)
    eeff = eps_eff if eps_eff is not None else cpw_eps_eff()
    return 30 * math.pi / math.sqrt(eeff) * ellipk(kp ** 2) / ellipk(k ** 2)


def line_freq_ghz(l_eff_mm: float, n: int, eps_eff: float | None = None) -> float:
    """Fundamental of a CPW resonator of electrical length L_eff = lambda/n.
    n = 2: open-open (lambda/2, couplers);  n = 4: open-short (lambda/4, readout)."""
    return cpw_v_ph(eps_eff) / (n * l_eff_mm * 1e-3) / 1e9


def line_length_mm(f_ghz: float, n: int, eps_eff: float | None = None) -> float:
    """Electrical length lambda/n (mm) of a CPW resonator with fundamental f."""
    return cpw_v_ph(eps_eff) / (n * f_ghz * 1e9) * 1e3


def halfwave_freq_ghz(l_eff_mm: float, eps_eff: float | None = None) -> float:
    return line_freq_ghz(l_eff_mm, 2, eps_eff)


def halfwave_length_mm(f_ghz: float, eps_eff: float | None = None) -> float:
    return line_length_mm(f_ghz, 2, eps_eff)


def end_cap_length_mm(c_end_fF: float, f_ghz: float, eps_eff: float | None = None) -> float:
    """Extra electrical length of an open end loaded by capacitance C_end:
    tan(beta*dL) = omega*Z0*C_end."""
    v = cpw_v_ph(eps_eff)
    z0 = cpw_z0(eps_eff=eps_eff)
    w = 2 * math.pi * f_ghz * 1e9
    beta = w / v
    return math.atan(w * z0 * c_end_fF * 1e-15) / beta * 1e3


def connector_stub_length_um(design, qubit: str, pin: str) -> float:
    """Length of the CPW stub inside a TransmonPocket6 from the claw to the pin
    (part of the resonator in the real chip, absent in an isolated route sim)."""
    t = design.qgeometry.tables["path"]
    cid = design.components[qubit].id
    row = t[(t.component == cid) & (t["name"] == f"{pin}_wire")].iloc[0]
    return float(row.geometry.length) * 1e3


# =============================================================================
# 2. Qubit MoM capacitance model
# =============================================================================
def _to_um(g):
    return affinity.scale(g, 1000.0, 1000.0, origin=(0, 0))


def qubit_conductors(design, qname: str, buffer_um: float = 200.0,
                     open_all_pins: bool = True, merge_all: bool = False,
                     exclude: tuple = ()) -> dict:
    """Return {net_name: shapely polygon (um)} for one component as Q3D would
    see it when rendered alone with every pin left open (endcaps) and a ground
    plane = component bounding box + 0.2 mm buffer (Q3D default).

    Net names follow the qiskit-metal/Q3D convention, e.g. ``pad_top_Q0``,
    ``bus_Q2_connector_pad_Q0``, ``ground_main_plane``.

    Args:
        merge_all: put all metal of the component in a single net named after
            the component (used for launchpads).
        exclude: qgeometry element names to drop (e.g. ``'readout_wire'`` to
            keep only the claw paddle of a connection pad).
    """
    comp = design.components[qname]
    cid = comp.id
    tpoly = design.qgeometry.tables["poly"]
    tpath = design.qgeometry.tables["path"]
    metal: dict[str, list] = {}
    subtract = []
    for _, r in tpoly[tpoly.component == cid].iterrows():
        if r["name"] in exclude:
            continue
        g = _to_um(r.geometry)
        if bool(r["subtract"]):
            subtract.append(g)
        else:
            net = qname if merge_all else f"{r['name']}_{qname}"
            metal.setdefault(net, []).append(g)
    for _, r in tpath[tpath.component == cid].iterrows():
        g = _to_um(r.geometry)
        poly = g.buffer(float(r["width"]) * 1e3 / 2, cap_style="flat", join_style="mitre")
        if bool(r["subtract"]):
            subtract.append(poly)
        elif r["name"] in exclude:
            continue
        else:
            base = r["name"][: -len("_wire")] if r["name"].endswith("_wire") else r["name"]
            net = qname if merge_all else f"{base}_connector_pad_{qname}"
            metal.setdefault(net, []).append(poly)
    if open_all_pins:
        for pname, pin in comp.pins.items():
            w, gap = float(pin["width"]) * 1e3, float(pin["gap"]) * 1e3
            mid = np.asarray(pin["middle"], float) * 1e3
            nrm = np.asarray(pin["normal"], float)
            c = mid + nrm * gap / 2
            if abs(nrm[0]) > abs(nrm[1]):
                subtract.append(box(c[0] - gap / 2, c[1] - (w / 2 + gap), c[0] + gap / 2, c[1] + (w / 2 + gap)))
            else:
                subtract.append(box(c[0] - (w / 2 + gap), c[1] - gap / 2, c[0] + (w / 2 + gap), c[1] + gap / 2))
    sub = unary_union(subtract)
    nets = {k: unary_union(v) for k, v in metal.items()}
    minx, miny, maxx, maxy = unary_union(list(nets.values()) + [sub]).bounds
    dom = box(minx - buffer_um, miny - buffer_um, maxx + buffer_um, maxy + buffer_um)
    nets["ground_main_plane"] = dom.difference(sub)
    return dict(sorted(nets.items()))


def gap_zones(nets: dict, max_gap_um: float = 40.0, h_local: float = 2.5, ground: str = "ground_main_plane"):
    """Refinement zones over every narrow gap between two different (non-ground)
    conductors: pad-pad, pad-claw, claw-claw.  The strongest fields sit there."""
    names = [n for n in nets if n != ground]
    zones = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            d = nets[a].distance(nets[b])
            if d < max_gap_um:
                r = d + 10.0
                z = nets[a].buffer(r, join_style="mitre").intersection(nets[b].buffer(r, join_style="mitre"))
                if not z.is_empty:
                    zones.append((z, h_local))
    return zones


def mesh_conductors(nets: dict, h_min: float = 6.0, h_max: float = 96.0, grade: float = 1.0,
                    zones: list | None = None):
    """Graded quadtree mesh that conforms to the conductor edges.

    A square cell is refined while it is larger than h_min and closer than
    grade*size to any conductor edge.  Leaf cells that still straddle an edge
    are clipped against every net polygon, so each panel is the exact
    (axis-aligned) rectangle of metal it covers -- no edge is moved by the
    mesh, which matters for the 20 um pad gap.

    Returns panel centres (um), widths, heights (um), net index, net names.
    """
    names = list(nets)
    geoms = [nets[n] for n in names]
    for g in geoms:
        shapely.prepare(g)
    edges = unary_union([g.boundary for g in geoms])
    shapely.prepare(edges)
    minx, miny, maxx, maxy = unary_union(geoms).bounds
    s0 = h_min * 2 ** math.ceil(math.log2(h_max / h_min))
    for zg, _ in zones or []:
        shapely.prepare(zg)
    nx, ny = math.ceil((maxx - minx) / s0), math.ceil((maxy - miny) / s0)
    gx, gy = np.meshgrid(minx + s0 * (np.arange(nx) + 0.5), miny + s0 * (np.arange(ny) + 0.5))
    cx, cy, s = gx.ravel(), gy.ravel(), np.full(gx.size, s0)
    ox, oy, ow, oh, on = [], [], [], [], []
    while cx.size:
        pts = shapely.points(cx, cy)
        d = shapely.distance(pts, edges)
        floor = np.full(cx.size, h_min)
        for zg, hz in zones or []:
            inz = shapely.distance(pts, zg) < s * 0.7072
            floor[inz] = np.minimum(floor[inz], hz)
        refine = ((s > floor + 1e-9) & (d < grade * s)) | (s > h_max + 1e-9)
        leaf = ~refine
        lx, ly, ls, ld = cx[leaf], cy[leaf], s[leaf], d[leaf]
        straddle = ld < ls * 0.7072
        # (a) interior leaves: whole cell belongs to the net containing its centre
        ix, iy, isz = lx[~straddle], ly[~straddle], ls[~straddle]
        lab = np.full(ix.size, -1)
        for k, g in enumerate(geoms):
            m = (lab < 0) & shapely.contains_xy(g, ix, iy)
            lab[m] = k
        keep = lab >= 0
        ox.append(ix[keep]); oy.append(iy[keep]); ow.append(isz[keep]); oh.append(isz[keep]); on.append(lab[keep])
        # (b) boundary leaves: clip against each net -> rectangle pieces
        bx, by, bs = lx[straddle], ly[straddle], ls[straddle]
        if bx.size:
            boxes = shapely.box(bx - bs / 2, by - bs / 2, bx + bs / 2, by + bs / 2)
            for k, g in enumerate(geoms):
                inter = shapely.intersection(boxes, g)
                area = shapely.area(inter)
                m = area > 0.02 * bs * bs
                if not m.any():
                    continue
                b = shapely.bounds(inter[m])
                ox.append((b[:, 0] + b[:, 2]) / 2); oy.append((b[:, 1] + b[:, 3]) / 2)
                ow.append(b[:, 2] - b[:, 0]); oh.append(b[:, 3] - b[:, 1]); on.append(np.full(m.sum(), k))
        rx, ry, rs = cx[refine], cy[refine], s[refine] / 2
        q = rs / 2
        cx = np.concatenate([rx - q, rx + q, rx - q, rx + q])
        cy = np.concatenate([ry - q, ry - q, ry + q, ry + q])
        s = np.concatenate([rs] * 4)
    return (np.concatenate(ox), np.concatenate(oy), np.concatenate(ow), np.concatenate(oh),
            np.concatenate(on), names)


def _rect_integral(u0, v0, wa, hb):
    """Integral of 1/r over a wa x hb rectangle centred at (u0, v0), seen from the origin."""
    ha, hh = wa / 2, hb / 2

    def F(u, v):
        au, av = np.abs(u), np.abs(v)
        t1 = np.where(au > 0, u * np.arcsinh(v / np.where(au > 0, au, 1)), 0.0)
        t2 = np.where(av > 0, v * np.arcsinh(u / np.where(av > 0, av, 1)), 0.0)
        return t1 + t2
    return (F(u0 + ha, v0 + hh) - F(u0 - ha, v0 + hh) - F(u0 + ha, v0 - hh) + F(u0 - ha, v0 - hh))


def mom_capacitance(nets: dict, eps_r: float = EPS_R_SI, h_sub_um: float = H_SUB_UM,
                    h_min: float = 6.0, h_max: float = 96.0, grade: float = 1.0,
                    max_panels: int = 9000, zones: list | str | None = "auto") -> pd.DataFrame:
    """Maxwell capacitance matrix (fF) of zero-thickness conductors lying on top
    of a dielectric slab (eps_r, thickness h_sub) with vacuum above and below.

    Collocation MoM with piecewise-constant charge on rectangular panels; the
    1/r self/near terms are integrated exactly, far terms use the panel centre.
    Green's function of the slab (image series, K = (eps_r-1)/(eps_r+1)):
        G(r) = 1/(4 pi eps0 eps_eff) [ 1/r + sum_m K^(2m-1)(1+K) / sqrt(r^2 + (2 m h)^2) ]
    """
    if zones == "auto":
        zones = gap_zones(nets)
    cx, cy, pw, ph, lab, names = mesh_conductors(nets, h_min, h_max, grade, zones)
    n = cx.size
    if n > max_panels:
        raise MemoryError(f"{n} panels > max_panels={max_panels}; increase h_min")
    x, y = cx * 1e-6, cy * 1e-6
    wa, hb = pw * 1e-6, ph * 1e-6
    area = wa * hb
    size = np.maximum(wa, hb)
    K = (eps_r - 1) / (eps_r + 1)
    eeff = (eps_r + 1) / 2
    hm = h_sub_um * 1e-6
    span = math.hypot(x.max() - x.min(), y.max() - y.min())
    rr = np.linspace(0, span * 1.001 + 1e-9, 4000)
    mm = np.arange(1, 200)
    cm = K ** (2 * mm - 1) * (1 + K)
    gimg = (cm[None, :] / np.sqrt(rr[:, None] ** 2 + (2 * mm[None, :] * hm) ** 2)).sum(1)
    P = np.empty((n, n))
    blk = max(1, int(2.5e6 // n))                 # rows per block (~20 MB temporaries)
    for i0 in range(0, n, blk):
        i1 = min(n, i0 + blk)
        dxb = x[None, :] - x[i0:i1, None]
        dyb = y[None, :] - y[i0:i1, None]
        rho = np.hypot(dxb, dyb)
        with np.errstate(divide="ignore"):
            pb = area[None, :] / rho
        bi, bj = np.nonzero(rho < 3.0 * np.maximum(size[i0:i1, None], size[None, :]))
        pb[bi, bj] = _rect_integral(dxb[bi, bj], dyb[bi, bj], wa[bj], hb[bj])
        pb += np.interp(rho, rr, gimg) * area[None, :]
        P[i0:i1] = pb
    P /= 4 * math.pi * EPS0 * eeff
    lu = lu_factor(P, overwrite_a=True, check_finite=False)
    k = len(names)
    V = np.zeros((n, k))
    V[np.arange(n), lab] = 1.0
    sigma = lu_solve(lu, V, check_finite=False)
    Q = np.zeros((k, k))
    np.add.at(Q, lab, sigma * area[:, None])
    Q = 0.5 * (Q + Q.T) * 1e15                  # fF, symmetrised
    df = pd.DataFrame(Q, index=names, columns=names)
    df.attrs["n_panels"] = n
    return df


def qubit_nets_for_lom(design, qname: str) -> dict:
    """Qubit conductors for the f01 model: pads, claw paddles and local ground.
    The CPW leads from the claws to the pins are left out (their ground channel
    stays cut): LOM treats the claws as grounded, so the leads only change
    claw-to-ground capacitance, and their 6 um gaps would dominate the mesh."""
    wires = tuple(f"{p}_wire" for p in design.components[qname].pins)
    return qubit_conductors(design, qname, exclude=wires)


# ---------------------------------------------------------------------------
# Calibration against Q3D
# ---------------------------------------------------------------------------
def _entry_type(a: str, b: str) -> str:
    def kind(n):
        if n.startswith("pad_"):
            return "pad"
        if n.startswith("ground"):
            return "gnd"
        return "claw"
    ka, kb = sorted([kind(a), kind(b)])
    return "diag_" + ka if a == b else f"{ka}-{kb}"


def calibrate_against_q3d(mom: pd.DataFrame, q3d: pd.DataFrame) -> dict:
    """Ratio Q3D/MoM averaged per entry type (pad-pad, pad-gnd, claw-pad, ...)."""
    ratios: dict[str, list] = {}
    for a in mom.index:
        for b in mom.columns:
            if a not in q3d.index or b not in q3d.columns:
                continue
            mv, qv = mom.loc[a, b], q3d.loc[a, b]
            if a != b and abs(qv) < 1.0:   # skip tiny parasitic couplings
                continue
            ratios.setdefault(_entry_type(a, b), []).append(qv / mv)
    return {k: float(np.mean(v)) for k, v in ratios.items()}


def apply_calibration(mom: pd.DataFrame, cal: dict) -> pd.DataFrame:
    """Scale every matrix entry by the calibration factor of its type."""
    out = mom.copy()
    for a in out.index:
        for b in out.columns:
            if a != b:
                out.loc[a, b] = mom.loc[a, b] * cal.get(_entry_type(a, b), 1.0)
    for a in out.index:
        out.loc[a, a] = mom.loc[a, a] * cal.get(_entry_type(a, a), 1.0)
    return out


# ---------------------------------------------------------------------------
# LOM (qiskit-metal's own routine) on a capacitance matrix
# ---------------------------------------------------------------------------
def lom_from_matrix(cmat_fF: pd.DataFrame, lj_nH: float, cj_fF: float = 2.0,
                    f_readout_ghz: float = 7.0, f_bus_ghz: list | None = None,
                    readout_quarter_wave: bool = False) -> dict:
    """Run qiskit-metal's extract_transmon_coupled_Noscillator on a Maxwell
    matrix whose nets are ordered alphabetically (bus..., ground, pad_bot,
    pad_top, readout), exactly as LOManalysis does after a Q3D run.

    readout_quarter_wave: the readout resonator is lambda/4 (buses stay lambda/2);
    passed to qiskit-metal as ``res_L4_corr`` (order: readout, bus1, ...).  It only
    changes g / chi, not f01."""
    import contextlib
    import io

    from qiskit_metal.analyses.quantization.lumped_capacitive import (
        extract_transmon_coupled_Noscillator,
    )
    df = cmat_fF.loc[sorted(cmat_fF.index), sorted(cmat_fF.columns)]
    nbus = sum(n.startswith("bus_") for n in df.index)
    n_cpads = nbus + 1
    fb = list(f_bus_ghz) if f_bus_ghz is not None else [6.0] * nbus
    from qiskit_metal.analyses.quantization.constants import Ic_from_Lj
    ic = Ic_from_Lj(lj_nH, "nH", "A")
    with contextlib.redirect_stdout(io.StringIO()):
        res = extract_transmon_coupled_Noscillator(
            df.values * 1e-15, ic, cj_fF * 1e-15, n_cpads, fb, f_readout_ghz,
            res_L4_corr=([1] + [0] * nbus) if readout_quarter_wave else None,
            g_scale=1, print_info=False, _warn_placeholder_q=False)
    return dict(fQ=float(res["fQ"]), EC=float(res["EC"]), EJ=float(res["EJ"]),
                alpha=float(res["alpha"]), gbus=np.asarray(res["gbus"]).tolist(),
                chi_in_MHz=np.asarray(res["chi_in_MHz"]).tolist())


def ej_ghz(lj_nH: float) -> float:
    return (PHI0 / (2 * math.pi)) ** 2 / (lj_nH * 1e-9) / H_PLANCK / 1e9
