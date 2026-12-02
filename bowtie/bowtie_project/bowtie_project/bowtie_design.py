"""Bowtie 5-qubit chip layout (qiskit-metal).

This is a parameterised copy of the "Main design" cells (3-7) of
``bowtie.ipynb``.  The topology, qubit positions, coupler meanders and CPW
dimensions are unchanged; the frequency-planning knobs are arguments:

* ``qubit_pads``    -> ``pad_width`` / ``pad_height`` of each TransmonPocket6
* ``route_lengths`` -> ``total_length`` of every coupler (C**) and resonator (R*)

Layout changes for lambda/4 readout resonators R0..R3 (see LINE_N and the
constants below; worked out in bowtie_meander_drc.ipynb):
the CoupledLineTee coupled stubs are shorted (``open_termination=False``); the
feedlines (launchpads + CLTs) move from x = +-5 mm to +-FEEDLINE_X_MM so a
3.2-3.8 mm lambda/4 route has room to meander; the CLTs sit at y = +-CLT_Y_MM;
R0..R3 meander with a 100 um pitch / 45 um fillet (asymmetry 0); R4 uses a
70 um fillet.  The last two keep qiskit-metal's DRC (validate) free of
short-segment findings.  R4 stays lambda/2.

CUSTOM_OPTIONS holds the user's hand tuning on top of that (meanders, leads, CLT
geometry, launchpad y positions); it wins over the constants.

``build_bowtie_design(notebook_layout=True)`` reproduces the notebook's original
main design exactly (all pads 450 um x 100 um, couplers 10 mm, resonators 22 mm).
``build_bowtie_design(*load_freq_plan())`` builds the frequency-planned chip
from ``results/frequency_plan.json`` (written by ``frequency_plan.py``, see
``docs/02_frequency_plan.md``).

``build_bowtie_design_v2()`` builds that same final layout with no arguments.  It has
no notebook-layout path and takes per-qubit junction values.  It sits next to
``build_bowtie_design`` so the two can be compared.
"""
from __future__ import annotations

import json
import warnings
from functools import lru_cache
from pathlib import Path

from qiskit_metal import Dict, designs
from qiskit_metal.qlibrary.couplers.coupled_line_tee import CoupledLineTee
from qiskit_metal.qlibrary.qubits.transmon_pocket_6 import TransmonPocket6
from qiskit_metal.qlibrary.terminations.launchpad_wb_driven import LaunchpadWirebondDriven
from qiskit_metal.qlibrary.tlines.meandered import RouteMeander
from qiskit_metal.qlibrary.tlines.straight_path import RouteStraight

QUBITS = ["Q0", "Q1", "Q2", "Q3", "Q4"]
COUPLERS = ["C02", "C13", "C04", "C41", "C24", "C43"]
RESONATORS = ["R0", "R1", "R2", "R3", "R4"]

# Which qubits each coupler joins (start pin component, end pin component).
COUPLER_ENDS = {
    "C02": ("Q0", "Q2"), "C13": ("Q1", "Q3"), "C04": ("Q0", "Q4"),
    "C41": ("Q1", "Q4"), "C24": ("Q2", "Q4"), "C43": ("Q3", "Q4"),
}
# Which qubit each readout resonator reads out.
RESONATOR_QUBIT = {"R0": "Q0", "R1": "Q1", "R2": "Q2", "R3": "Q3", "R4": "Q4"}

# Line type of every route: L = lambda_g / n
#   couplers : lambda/2 (claw - claw, open - open)
#   R0..R3   : lambda/4 (open at the qubit claw, shorted at the CoupledLineTee:
#              open_termination=False)
#   R4       : lambda/2 (open at the claw, open on the unbonded launchpad r4_lp) --
#              kept as the one exception by the user's choice (2026-11-04)
LINE_N = {**{c: 2 for c in COUPLERS}, "R0": 4, "R1": 4, "R2": 4, "R3": 4, "R4": 2}

# Coupler topologies.  "bowtie" is the original chip.  "star" (2026-11-23, for ECR /
# cross-resonance gates) drops the two side buses C02 and C13 because their ~600 MHz qubit
# detuning made CR far too slow: Q4 is the hub, coupled to Q0..Q3, and each outer qubit loses
# the claw that fed its side bus.  See ecr_frequency_plan.py and docs/04_ecr_frequency_plan.md.
TOPOLOGIES = {"bowtie": COUPLERS, "star": ["C04", "C41", "C24", "C43"]}
SIDE_CLAWS = {"Q0": "bus_Q2", "Q2": "bus_Q0", "Q1": "bus_Q3", "Q3": "bus_Q1"}   # removed in "star"

# The star layout's bus-claw geometry (which sets each bus coupling) is chosen by
# ecr_frequency_plan.py and stored in results/ecr_frequency_plan.json -> load_ecr_bus_claws().


def couplers_for(topology: str = "bowtie") -> list:
    """The couplers present in a topology ("bowtie" or "star")."""
    if topology not in TOPOLOGIES:
        raise ValueError(f"unknown topology {topology!r}; expected one of {sorted(TOPOLOGIES)}")
    return list(TOPOLOGIES[topology])


def _claws(qubit: str, pads: Dict, topology: str) -> Dict:
    """A qubit's connection_pads for the topology: "star" drops the side-bus claw."""
    if topology == "star":
        pads.pop(SIDE_CLAWS.get(qubit), None)
    return pads

# Layout changes vs bowtie.ipynb needed for the lambda/4 readout resonators.
# A lambda/4 at 6.8-7.6 GHz is only 3.2-3.8 mm of route; with the feedlines at
# x = +-5 mm the qubit-to-CLT distance (~3 mm) leaves no room to meander, so the
# feedlines (launchpads + CLTs) sit at x = +-FEEDLINE_X_MM and the R0..R3
# meanders use a tighter pitch / fillet (see bowtie_meander_drc.ipynb).
FEEDLINE_X_MM = 3.6       # feedline x = +-3.6 mm (notebook: +-5.0 mm)
CLT_Y_MM = 2.8            # CoupledLineTee pos_y = +-2.8 mm (notebook: +-3.0 mm); at 2.8 the
                          # meander baseline meets the CLT pin with no short jog (DRC clean)
CLT_SHORTED = True        # coupled stub grounded -> lambda/4 (notebook default: open)
RES_ASYMMETRY_UM = 0      # R0..R3 meander asymmetry (notebook: +-700 um)
RES_SPACING_UM = 100      # R0..R3 meander pitch (notebook: 200 um)
RES_FILLET_UM = 45        # R0..R3 fillet (notebook: 99 um)
R4_FILLET_UM = 70         # R4 fillet (notebook: 99 um; at 7.3 mm its end meander segments are
                          # 162 um, too short for 2 x 99 um -> DRC short-segment)

# Hand-tuned per-component options (made by the user in bowtie_frequency_plan.ipynb,
# 2026-11-05).  Applied on top of the layout, after all components exist and before the
# rebuild, so they take precedence over the constants above.  Keys are dotted option
# paths: "meander.spacing" -> design.components[name].options.meander.spacing.
CUSTOM_OPTIONS = {
    # R0 / Q0 readout
    "R0": {"meander.spacing": "240 um", "meander.asymmetry": "-100 um",
           "lead.start_straight": "200 um", "lead.end_straight": "50 um", "hfss_wire_bonds":True},
    "CLT_Q0": {"pos_y": "2.6 mm", "coupling_length": "300 um", "down_length": "50 um", "mirror": True},
    # R1 / Q1 readout
    "R1": {"lead.start_straight": "200 um", "lead.end_straight": "0 um",
           "meander.spacing": "220 um", "meander.asymmetry": "100 um", "hfss_wire_bonds":True},
    "CLT_Q1": {"coupling_length": "300 um"},
    # R2 / Q2 readout
    "R2": {"meander.spacing": "240 um", "meander.asymmetry": "70 um", "hfss_wire_bonds":True},
    "CLT_Q2": {"pos_y": "-2.6 mm", "down_length": "50 um", "mirror": False},
    # R3 / Q3 readout
    "R3": {"meander.spacing": "240 um", "lead.start_straight": "100 um", "lead.end_straight": "0 um",
           "meander.asymmetry": "-200 um", "hfss_wire_bonds":True},
    "CLT_Q3": {"down_length": "100 um"},
    # launchpads pulled in from y = +-5 mm
    "TL_0_IN": {"pos_y": "3.7 mm"},
    "TL_1_IN": {"pos_y": "3.7 mm"},
    "TL_0_OUT": {"pos_y": "-3.7 mm"},
    "TL_1_OUT": {"pos_y": "-3.7 mm"},
    "r4_lp": {"pos_y": "3.7 mm"},
    # R4 readout
    "R4": {"lead.start_straight": "750 um", "lead.end_straight": "750 um", "hfss_wire_bonds":True},
}

# ----------------------------------------------------------------------------
# Original values in bowtie.ipynb (main design cells)
# ----------------------------------------------------------------------------
ORIGINAL_QUBIT_PADS = {q: dict(pad_width="450 um", pad_height="100 um") for q in QUBITS}
ORIGINAL_ROUTE_LENGTHS = {**{c: "10mm" for c in COUPLERS}, **{r: "22mm" for r in RESONATORS}}

# Josephson inductance assumed for every qubit (same junction on every qubit;
# qubit frequencies are separated with pad geometry only).
LJ_NH = 11.0

FREQ_PLAN_JSON = Path(__file__).resolve().parent / "results" / "frequency_plan.json"
ECR_PLAN_JSON = Path(__file__).resolve().parent / "results" / "ecr_frequency_plan.json"


def load_freq_plan(path: str | Path = FREQ_PLAN_JSON):
    """Pad sizes and route lengths chosen by frequency_plan.py.

    Returns:
        (qubit_pads, route_lengths) ready for ``build_bowtie_design``.
    """
    plan = json.loads(Path(path).read_text())["plan"]
    pads = {q: dict(pad_width=f"{plan[q]['pad_width_um']} um", pad_height=f"{plan[q]['pad_height_um']} um")
            for q in QUBITS}
    lengths = {r: f"{plan[r]['total_length_mm']:.3f}mm" for r in COUPLERS + RESONATORS}
    return pads, lengths


def load_ecr_plan(path: str | Path = ECR_PLAN_JSON):
    """Pad sizes and route lengths of the star-topology ECR plan (ecr_frequency_plan.py).

    Returns:
        (qubit_pads, route_lengths) for ``build_bowtie_design(..., topology="star")``.
    """
    plan = json.loads(Path(path).read_text())["plan"]
    pads = {q: dict(pad_width=f"{plan[q]['pad_width_um']} um", pad_height=f"{plan[q]['pad_height_um']} um")
            for q in QUBITS}
    lengths = {r: f"{plan[r]['total_length_mm']:.3f}mm" for r in couplers_for("star") + RESONATORS}
    return pads, lengths


def load_ecr_bus_claws(path: str | Path = ECR_PLAN_JSON) -> dict:
    """Bus-claw options of the star layout (CUSTOM_OPTIONS format) from the ECR plan.

    Without a plan file the claws keep the TransmonPocket6 default (125 um wide), with a warning."""
    path = Path(path)
    if not path.exists():
        warnings.warn(f"{path.name} not found: star bus claws keep the default 125 um width", stacklevel=2)
        return {}
    return json.loads(path.read_text())["meta"]["bus_claw_options"]


def apply_custom_options(design, custom: dict | None = None) -> None:
    """Set the dotted option paths of ``custom`` (default CUSTOM_OPTIONS); does not rebuild."""
    for comp, opts in (CUSTOM_OPTIONS if custom is None else custom).items():
        for path, value in opts.items():
            node = design.components[comp].options
            *parents, leaf = path.split(".")
            for key in parents:
                node = node[key]
            node[leaf] = value


def build_bowtie_design(qubit_pads: dict | None = None,
                        route_lengths: dict | None = None,
                        hfss_inductance: str | None = None,
                        hfss_capacitance: str | None = None,
                        notebook_layout: bool = False,
                        use_custom_options: bool = True,
                        topology: str = "bowtie",
                        bus_claw_options: dict | None = None):
    """Build the bowtie chip.

    Args:
        qubit_pads: {qubit: dict(pad_width=..., pad_height=...)}; missing
            qubits keep the original 450 um x 100 um pads.
        route_lengths: {route: 'x.xxmm'}; missing routes keep the original
            lengths.
        hfss_inductance / hfss_capacitance: if given (e.g. 'Lj' / 'Cj'), set
            on every qubit junction so HFSS uses those design variables.
        notebook_layout: True gives the bowtie.ipynb layout (feedlines at x = +-5 mm,
            CLTs at y = +-3.0 mm, open CLT stubs, 200 um / 99 um resonator meanders;
            resonator asymmetry as set in res_asym below).  False (default) uses the
            lambda/4-readout layout described in the module docstring.
        use_custom_options: apply CUSTOM_OPTIONS on top of the lambda/4-readout layout
            (default True).  False gives that layout without the hand tuning.  Ignored
            when notebook_layout is True.
        topology: "bowtie" (default, 6 buses) or "star" (C02/C13 and their claws removed).
        bus_claw_options: star only; bus-claw options in CUSTOM_OPTIONS format, applied after
            CUSTOM_OPTIONS.  None uses load_ecr_bus_claws().

    Returns:
        designs.DesignPlanar

    Frequency-plan layout:  ``build_bowtie_design(*load_freq_plan())``
    ECR star layout:        ``build_bowtie_design(*load_ecr_plan(), topology="star")``
    Notebook original:      ``build_bowtie_design(notebook_layout=True)``
    """
    couplers_for(topology)          # validates the name
    if topology == "star" and notebook_layout:
        raise ValueError("topology='star' needs the lambda/4-readout layout (notebook_layout=False)")
    pads = dict(ORIGINAL_QUBIT_PADS)
    pads.update(qubit_pads or {})
    lengths = dict(ORIGINAL_ROUTE_LENGTHS)
    lengths.update(route_lengths or {})

    # --- Cell 1: design skeleton -------------------------------------------
    design = designs.DesignPlanar()
    design.overwrite_enabled = True
    design.chips.main.size["size_x"] = "11mm"
    design.chips.main.size["size_y"] = "11mm"
    design.chips.main.size["size_z"] = "-280um"

    # --- Cell 2: qubits (TransmonPocket6) -----------------------------------
    arm = "2 mm"
    common = dict(pad_gap="20 um")

    def qopts(name, **kw):
        o = Dict(**kw, **common, **pads[name])
        if hfss_inductance is not None:
            o.hfss_inductance = hfss_inductance
        if hfss_capacitance is not None:
            o.hfss_capacitance = hfss_capacitance
        return o

    TransmonPocket6(design, "Q0", options=qopts(
        "Q0", pos_x=f"-{arm}", pos_y=f"{arm}", orientation=90,
        connection_pads=_claws("Q0", Dict(
            bus_Q4=Dict(loc_W=-1, loc_H=-1),
            bus_Q2=Dict(loc_W=-1, loc_H=+1),
            readout=Dict(loc_W=+1, loc_H=+1),
        ), topology)))
    TransmonPocket6(design, "Q1", options=qopts(
        "Q1", pos_x=f"{arm}", pos_y=f"{arm}", orientation=-90,
        connection_pads=_claws("Q1", Dict(
            readout=Dict(loc_W=-1, loc_H=+1),
            bus_Q3=Dict(loc_W=+1, loc_H=+1),
            bus_Q4=Dict(loc_W=+1, loc_H=-1),
        ), topology)))
    TransmonPocket6(design, "Q2", options=qopts(
        "Q2", pos_x=f"-{arm}", pos_y=f"-{arm}", orientation=-90,
        connection_pads=_claws("Q2", Dict(
            readout=Dict(loc_W=+1, loc_H=-1),
            bus_Q0=Dict(loc_W=-1, loc_H=-1),
            bus_Q4=Dict(loc_W=-1, loc_H=+1),
        ), topology)))
    TransmonPocket6(design, "Q3", options=qopts(
        "Q3", pos_x=f"{arm}", pos_y=f"-{arm}", orientation=90,
        connection_pads=_claws("Q3", Dict(
            readout=Dict(loc_W=-1, loc_H=-1),
            bus_Q1=Dict(loc_W=+1, loc_H=-1),
            bus_Q4=Dict(loc_W=+1, loc_H=+1),
        ), topology)))
    TransmonPocket6(design, "Q4", options=qopts(
        "Q4", pos_x="0mm", pos_y="0mm", orientation=0,
        connection_pads=Dict(
            bus_Q0=Dict(loc_W=-1, loc_H=+1),
            bus_Q1=Dict(loc_W=+1, loc_H=+1),
            bus_Q2=Dict(loc_W=-1, loc_H=-1),
            bus_Q3=Dict(loc_W=+1, loc_H=-1),
            readout=Dict(loc_W=+0, loc_H=+1),
        )))

    # --- Cell 4: qubit-qubit couplers (meandered) ----------------------------
    to_q4_meander_common = Dict(trace_width="10um", trace_gap="6um", fillet="69um",
                                meander=Dict(spacing="200um"),
                                lead=Dict(start_straight="600um", end_straight="0um"))

    def side_meander_opts(jog_start, jog_end, asym):
        js, je = Dict(), Dict()
        js[0] = [jog_start, "300um"]
        je[0] = [jog_end, "300um"]
        return Dict(
            advanced=Dict(avoid_collision="true"),
            meander=Dict(spacing="300um", asymmetry=asym),
            snap="true",
            lead=Dict(start_straight="0.2mm", end_straight="0.2mm",
                      start_jogged_extension=js, end_jogged_extension=je),
            fillet="99 um",
        )

    if topology == "bowtie":          # the star topology has no side buses
        RouteMeander(design, "C02", options=Dict(
            pin_inputs=Dict(start_pin=Dict(component="Q0", pin="bus_Q2"),
                            end_pin=Dict(component="Q2", pin="bus_Q0")),
            total_length=lengths["C02"], **side_meander_opts("R", "L", "-100um")))
        RouteMeander(design, "C13", options=Dict(
            pin_inputs=Dict(start_pin=Dict(component="Q1", pin="bus_Q3"),
                            end_pin=Dict(component="Q3", pin="bus_Q1")),
            total_length=lengths["C13"], **side_meander_opts("L", "R", "100um")))

    for name, (qa, pa), (qb, pb) in [
        ("C04", ("Q0", "bus_Q4"), ("Q4", "bus_Q0")),
        ("C41", ("Q1", "bus_Q4"), ("Q4", "bus_Q1")),
        ("C24", ("Q2", "bus_Q4"), ("Q4", "bus_Q2")),
        ("C43", ("Q3", "bus_Q4"), ("Q4", "bus_Q3")),
    ]:
        RouteMeander(design, name, options=Dict(
            pin_inputs=Dict(start_pin=Dict(component=qa, pin=pa),
                            end_pin=Dict(component=qb, pin=pb)),
            total_length=lengths[name], asymmetry="0um", **to_q4_meander_common))

    # --- Cell 5: launchpads + feedlines with CoupledLineTees ---------------
    lp_opts = Dict(trace_width="10um", trace_gap="6um", lead_length="30um")
    fx = "5mm" if notebook_layout else f"{FEEDLINE_X_MM}mm"      # feedline x position
    LaunchpadWirebondDriven(design, "TL_0_IN", options=Dict(pos_x=f"-{fx}", pos_y="5mm", orientation="270", **lp_opts))
    LaunchpadWirebondDriven(design, "TL_0_OUT", options=Dict(pos_x=f"-{fx}", pos_y="-5mm", orientation="90", **lp_opts))
    LaunchpadWirebondDriven(design, "TL_1_IN", options=Dict(pos_x=fx, pos_y="5mm", orientation="270", **lp_opts))
    LaunchpadWirebondDriven(design, "TL_1_OUT", options=Dict(pos_x=fx, pos_y="-5mm", orientation="90", **lp_opts))

    tee_opts = Dict(prime_width="10um", prime_gap="6um", second_width="10um", second_gap="6um",
                    coupling_space="4um", coupling_length="200um", fillet="49um")
    if notebook_layout:
        clt_y = "3mm"
    else:
        clt_y = f"{CLT_Y_MM}mm"
        tee_opts.open_termination = not CLT_SHORTED   # shorted coupled stub -> lambda/4 readout
    CoupledLineTee(design, "CLT_Q0", options=Dict(pos_x=f"-{fx}", pos_y=clt_y, orientation="90", mirror=False, **tee_opts))
    CoupledLineTee(design, "CLT_Q2", options=Dict(pos_x=f"-{fx}", pos_y=f"-{clt_y}", orientation="90", mirror=False, **tee_opts))
    CoupledLineTee(design, "CLT_Q1", options=Dict(pos_x=fx, pos_y=clt_y, orientation="270", mirror=False, **tee_opts))
    CoupledLineTee(design, "CLT_Q3", options=Dict(pos_x=fx, pos_y=f"-{clt_y}", orientation="270", mirror=False, **tee_opts))

    feed_opts = Dict(trace_width="10um", trace_gap="6um", fillet="0um", hfss_wire_bonds=True)
    for name, (ca, pa), (cb, pb) in [
        ("TL_0_seg1", ("TL_0_IN", "tie"), ("CLT_Q0", "prime_end")),
        ("TL_0_seg2", ("CLT_Q0", "prime_start"), ("CLT_Q2", "prime_end")),
        ("TL_0_seg3", ("CLT_Q2", "prime_start"), ("TL_0_OUT", "tie")),
        ("TL_1_seg1", ("TL_1_IN", "tie"), ("CLT_Q1", "prime_start")),
        ("TL_1_seg2", ("CLT_Q1", "prime_end"), ("CLT_Q3", "prime_start")),
        ("TL_1_seg3", ("CLT_Q3", "prime_end"), ("TL_1_OUT", "tie")),
    ]:
        RouteStraight(design, name, options=Dict(
            pin_inputs=Dict(start_pin=Dict(component=ca, pin=pa),
                            end_pin=Dict(component=cb, pin=pb)), **feed_opts))

    # --- Cell 6: readout resonators -----------------------------------------
    res_opts = Dict(trace_width="10um", trace_gap="6um",
                    fillet="99um" if notebook_layout else f"{RES_FILLET_UM}um",
                    lead=Dict(start_straight="60um", end_straight="60um"))
    res_spacing = "200um" if notebook_layout else f"{RES_SPACING_UM}um"
    res_asym = 100
    for name, q, clt, asym in [("R0", "Q0", "CLT_Q0", f"-{res_asym}um"), ("R1", "Q1", "CLT_Q1", f"{res_asym}um"),
                               ("R2", "Q2", "CLT_Q2", f"{res_asym}um"), ("R3", "Q3", "CLT_Q3", f"-{res_asym}um")]:
        if not notebook_layout:
            asym = f"{RES_ASYMMETRY_UM}um"
        RouteMeander(design, name, options=Dict(
            pin_inputs=Dict(start_pin=Dict(component=q, pin="readout"),
                            end_pin=Dict(component=clt, pin="second_end")),
            total_length=lengths[name], meander=Dict(spacing=res_spacing, asymmetry=asym), **res_opts))

    LaunchpadWirebondDriven(design, "r4_lp", options=Dict(pos_x="0mm", pos_y="5mm", orientation="-90",
                                                    trace_width="10um", trace_gap="6um", lead_length="30um"))
    RouteMeander(design, "R4", options=Dict(
        pin_inputs=Dict(start_pin=Dict(component="Q4", pin="readout"),
                        end_pin=Dict(component="r4_lp", pin="tie")),
        total_length=lengths["R4"], trace_width="10um", trace_gap="6um",
        fillet="99um" if notebook_layout else f"{R4_FILLET_UM}um",
        lead=Dict(start_straight="1500um", end_straight="0um")))

    if use_custom_options and not notebook_layout:
        apply_custom_options(design)
    if topology == "star":
        apply_custom_options(design, load_ecr_bus_claws() if bus_claw_options is None else bus_claw_options)
    design.rebuild()
    return design


# Junction values build_bowtie_design_v2 uses for a qubit it gets no value for.
DEFAULT_JJ_INDUCTANCE = "10nH"
DEFAULT_JJ_CAPACITANCE = 0


@lru_cache(maxsize=1)
def _unit_registry():
    from pint import UnitRegistry
    return UnitRegistry()


def _si_value(value, unit: str) -> float | None:
    """'10nH' -> 1e-08, '2 fF' -> 2e-15, 0 -> 0.0, converted to ``unit`` (henry or farad).

    The pyaedt renderers do arithmetic on the aedt_* options (``inductance * 1e9``), so those
    must be plain numbers, while the hfss_* and q3d_* options take strings.  Returns None
    for a design-variable name such as 'Lj', which has no value here.
    """
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if text.isidentifier():
        return None
    try:
        return float(text)
    except ValueError:
        magnitude = _unit_registry().Quantity(text).to(unit).magnitude
        return float(f"{magnitude:.12g}")           # drop binary noise: 1e-08, not 1.0000000000000002e-08


def _junction_options(qubit: str, hfss_inductance, hfss_capacitance, q3d_inductance, q3d_capacitance) -> dict:
    """The hfss_*, q3d_* and matching aedt_* junction options of one qubit."""
    options = {}
    for tool, quantity, unit, values, default in [
        ("hfss", "inductance", "henry", hfss_inductance, DEFAULT_JJ_INDUCTANCE),
        ("hfss", "capacitance", "farad", hfss_capacitance, DEFAULT_JJ_CAPACITANCE),
        ("q3d", "inductance", "henry", q3d_inductance, DEFAULT_JJ_INDUCTANCE),
        ("q3d", "capacitance", "farad", q3d_capacitance, DEFAULT_JJ_CAPACITANCE),
    ]:
        value = (values or {}).get(qubit, default)
        options[f"{tool}_{quantity}"] = value
        si = _si_value(value, unit)
        if si is None:
            warnings.warn(f"{qubit}: {tool}_{quantity}={value!r} is a design variable, so "
                          f"aedt_{tool}_{quantity} keeps its default value.", stacklevel=2)
        else:
            options[f"aedt_{tool}_{quantity}"] = si
    return options


def build_bowtie_design_v2(qubit_pads: dict | None = None,
                           route_lengths: dict | None = None,
                           hfss_inductance: Dict | None = None,
                           hfss_capacitance: Dict | None = None,
                           q3d_inductance: Dict | None = None,
                           q3d_capacitance: Dict | None = None,
                           use_custom_options: Dict | None = None,
                           topology: str = "bowtie",
                           bus_claw_options: dict | None = None):
    """Build the bowtie chip.  With no arguments this is the final layout: the frequency
    plan's pads and lengths with CUSTOM_OPTIONS applied.

    ``topology="star"`` builds the ECR layout instead: C02/C13 and their claws removed, pads
    and lengths from results/ecr_frequency_plan.json (qubit_pads / route_lengths still
    override), and the plan's bus claws (or ``bus_claw_options``) applied after the custom options.

    Args:
        qubit_pads: {qubit: dict(pad_width=..., pad_height=...)}; missing qubits keep the
            frequency plan's pads (results/frequency_plan.json).
        route_lengths: {route: 'x.xxmm'}; missing routes keep the frequency plan's lengths.
        hfss_inductance: {'Q1': '10nH', ...}.  Qubits left out, or all of them if None, get
            '10nH'.  This sets aedt_hfss_inductance too, as a number in henries.
        hfss_capacitance: {'Q1': '2fF', ...}.  Qubits left out, or all of them if None, get 0.
            This sets aedt_hfss_capacitance too, as a number in farads.
        q3d_inductance / q3d_capacitance: same as the hfss ones, for q3d_* and aedt_q3d_*.
        use_custom_options: custom options to apply to the layout, in the CUSTOM_OPTIONS
            format.  None applies CUSTOM_OPTIONS; {} applies none.

    A design-variable name such as 'Lj' also works as an inductance or capacitance value.  It
    reaches hfss_* or q3d_*, but aedt_* needs a number and keeps its default (with a warning).

    Returns:
        designs.DesignPlanar
    """
    for given, known in [(qubit_pads, QUBITS), (route_lengths, couplers_for(topology) + RESONATORS),
                         (hfss_inductance, QUBITS), (hfss_capacitance, QUBITS),
                         (q3d_inductance, QUBITS), (q3d_capacitance, QUBITS)]:
        unknown = sorted(set(given or {}) - set(known))
        if unknown:
            raise ValueError(f"unknown names {unknown}; expected some of {known}")

    planned_pads, planned_lengths = load_ecr_plan() if topology == "star" else load_freq_plan()
    pads = {**planned_pads, **(qubit_pads or {})}
    lengths = {**planned_lengths, **(route_lengths or {})}

    # --- design skeleton ----------------------------------------------------
    design = designs.DesignPlanar()
    design.overwrite_enabled = True
    design.chips.main.size["size_x"] = "7.8mm"
    design.chips.main.size["size_y"] = "7.8mm"
    design.chips.main.size["size_z"] = "-280um"

    # --- qubits (TransmonPocket6) -------------------------------------------
    arm = "2 mm"
    common = dict(pad_gap="20 um")

    def qopts(name, **kw):
        return Dict(**kw, **common, **pads[name],
                    **_junction_options(name, hfss_inductance, hfss_capacitance,
                                        q3d_inductance, q3d_capacitance))

    TransmonPocket6(design, "Q0", options=qopts(
        "Q0", pos_x=f"-{arm}", pos_y=f"{arm}", orientation=90,
        connection_pads=_claws("Q0", Dict(
            bus_Q4=Dict(loc_W=-1, loc_H=-1),
            bus_Q2=Dict(loc_W=-1, loc_H=+1),
            readout=Dict(loc_W=+1, loc_H=+1),
        ), topology)))
    TransmonPocket6(design, "Q1", options=qopts(
        "Q1", pos_x=f"{arm}", pos_y=f"{arm}", orientation=-90,
        connection_pads=_claws("Q1", Dict(
            readout=Dict(loc_W=-1, loc_H=+1),
            bus_Q3=Dict(loc_W=+1, loc_H=+1),
            bus_Q4=Dict(loc_W=+1, loc_H=-1),
        ), topology)))
    TransmonPocket6(design, "Q2", options=qopts(
        "Q2", pos_x=f"-{arm}", pos_y=f"-{arm}", orientation=-90,
        connection_pads=_claws("Q2", Dict(
            readout=Dict(loc_W=+1, loc_H=-1),
            bus_Q0=Dict(loc_W=-1, loc_H=-1),
            bus_Q4=Dict(loc_W=-1, loc_H=+1),
        ), topology)))
    TransmonPocket6(design, "Q3", options=qopts(
        "Q3", pos_x=f"{arm}", pos_y=f"-{arm}", orientation=90,
        connection_pads=_claws("Q3", Dict(
            readout=Dict(loc_W=-1, loc_H=-1),
            bus_Q1=Dict(loc_W=+1, loc_H=-1),
            bus_Q4=Dict(loc_W=+1, loc_H=+1),
        ), topology)))
    TransmonPocket6(design, "Q4", options=qopts(
        "Q4", pos_x="0mm", pos_y="0mm", orientation=0,
        connection_pads=Dict(
            bus_Q0=Dict(loc_W=-1, loc_H=+1),
            bus_Q1=Dict(loc_W=+1, loc_H=+1),
            bus_Q2=Dict(loc_W=-1, loc_H=-1),
            bus_Q3=Dict(loc_W=+1, loc_H=-1),
            readout=Dict(loc_W=+0, loc_H=+1),
        )))

    # --- qubit-qubit couplers (meandered) -----------------------------------
    to_q4_meander_common = Dict(trace_width="10um", trace_gap="6um", fillet="69um",
                                meander=Dict(spacing="200um"),
                                lead=Dict(start_straight="600um", end_straight="0um"))

    def side_meander_opts(jog_start, jog_end, asym):
        js, je = Dict(), Dict()
        js[0] = [jog_start, "300um"]
        je[0] = [jog_end, "300um"]
        return Dict(
            advanced=Dict(avoid_collision="true"),
            meander=Dict(spacing="300um", asymmetry=asym),
            snap="true",
            lead=Dict(start_straight="0.2mm", end_straight="0.2mm",
                      start_jogged_extension=js, end_jogged_extension=je),
            fillet="99 um",
        )

    if topology == "bowtie":          # the star topology has no side buses
        RouteMeander(design, "C02", options=Dict(
            pin_inputs=Dict(start_pin=Dict(component="Q0", pin="bus_Q2"),
                            end_pin=Dict(component="Q2", pin="bus_Q0")),
            total_length=lengths["C02"], **side_meander_opts("R", "L", "-100um")))
        RouteMeander(design, "C13", options=Dict(
            pin_inputs=Dict(start_pin=Dict(component="Q1", pin="bus_Q3"),
                            end_pin=Dict(component="Q3", pin="bus_Q1")),
            total_length=lengths["C13"], **side_meander_opts("L", "R", "100um")))

    for name, (qa, pa), (qb, pb) in [
        ("C04", ("Q0", "bus_Q4"), ("Q4", "bus_Q0")),
        ("C41", ("Q1", "bus_Q4"), ("Q4", "bus_Q1")),
        ("C24", ("Q2", "bus_Q4"), ("Q4", "bus_Q2")),
        ("C43", ("Q3", "bus_Q4"), ("Q4", "bus_Q3")),
    ]:
        RouteMeander(design, name, options=Dict(
            pin_inputs=Dict(start_pin=Dict(component=qa, pin=pa),
                            end_pin=Dict(component=qb, pin=pb)),
            total_length=lengths[name], asymmetry="0um", **to_q4_meander_common))

    # --- launchpads + feedlines with CoupledLineTees ------------------------
    lp_opts = Dict(trace_width="10um", trace_gap="6um", lead_length="30um")
    fx = f"{FEEDLINE_X_MM}mm"      # feedline x position
    LaunchpadWirebondDriven(design, "TL_0_IN", options=Dict(pos_x=f"-{fx}", pos_y="5mm", orientation="270", **lp_opts))
    LaunchpadWirebondDriven(design, "TL_0_OUT", options=Dict(pos_x=f"-{fx}", pos_y="-5mm", orientation="90", **lp_opts))
    LaunchpadWirebondDriven(design, "TL_1_IN", options=Dict(pos_x=fx, pos_y="5mm", orientation="270", **lp_opts))
    LaunchpadWirebondDriven(design, "TL_1_OUT", options=Dict(pos_x=fx, pos_y="-5mm", orientation="90", **lp_opts))

    tee_opts = Dict(prime_width="10um", prime_gap="6um", second_width="10um", second_gap="6um",
                    coupling_space="4um", coupling_length="200um", fillet="49um",
                    open_termination=not CLT_SHORTED)   # shorted coupled stub -> lambda/4 readout
    clt_y = f"{CLT_Y_MM}mm"
    CoupledLineTee(design, "CLT_Q0", options=Dict(pos_x=f"-{fx}", pos_y=clt_y, orientation="90", mirror=False, **tee_opts))
    CoupledLineTee(design, "CLT_Q2", options=Dict(pos_x=f"-{fx}", pos_y=f"-{clt_y}", orientation="90", mirror=False, **tee_opts))
    CoupledLineTee(design, "CLT_Q1", options=Dict(pos_x=fx, pos_y=clt_y, orientation="270", mirror=False, **tee_opts))
    CoupledLineTee(design, "CLT_Q3", options=Dict(pos_x=fx, pos_y=f"-{clt_y}", orientation="270", mirror=False, **tee_opts))

    feed_opts = Dict(trace_width="10um", trace_gap="6um", fillet="0um")
    for name, (ca, pa), (cb, pb) in [
        ("TL_0_seg1", ("TL_0_IN", "tie"), ("CLT_Q0", "prime_end")),
        ("TL_0_seg2", ("CLT_Q0", "prime_start"), ("CLT_Q2", "prime_end")),
        ("TL_0_seg3", ("CLT_Q2", "prime_start"), ("TL_0_OUT", "tie")),
        ("TL_1_seg1", ("TL_1_IN", "tie"), ("CLT_Q1", "prime_start")),
        ("TL_1_seg2", ("CLT_Q1", "prime_end"), ("CLT_Q3", "prime_start")),
        ("TL_1_seg3", ("CLT_Q3", "prime_end"), ("TL_1_OUT", "tie")),
    ]:
        RouteStraight(design, name, options=Dict(
            pin_inputs=Dict(start_pin=Dict(component=ca, pin=pa),
                            end_pin=Dict(component=cb, pin=pb)), **feed_opts))

    # --- readout resonators -------------------------------------------------
    res_opts = Dict(trace_width="10um", trace_gap="6um", fillet=f"{RES_FILLET_UM}um",
                    lead=Dict(start_straight="60um", end_straight="60um"))
    for name, q, clt in [("R0", "Q0", "CLT_Q0"), ("R1", "Q1", "CLT_Q1"),
                         ("R2", "Q2", "CLT_Q2"), ("R3", "Q3", "CLT_Q3")]:
        RouteMeander(design, name, options=Dict(
            pin_inputs=Dict(start_pin=Dict(component=q, pin="readout"),
                            end_pin=Dict(component=clt, pin="second_end")),
            total_length=lengths[name],
            meander=Dict(spacing=f"{RES_SPACING_UM}um", asymmetry=f"{RES_ASYMMETRY_UM}um"), **res_opts))

    LaunchpadWirebondDriven(design, "r4_lp", options=Dict(pos_x="0mm", pos_y="5mm", orientation="-90",
                                                    trace_width="10um", trace_gap="6um", lead_length="30um"))
    RouteMeander(design, "R4", options=Dict(
        pin_inputs=Dict(start_pin=Dict(component="Q4", pin="readout"),
                        end_pin=Dict(component="r4_lp", pin="tie")),
        total_length=lengths["R4"], trace_width="10um", trace_gap="6um", fillet=f"{R4_FILLET_UM}um",
        lead=Dict(start_straight="1500um", end_straight="0um")))

    apply_custom_options(design, use_custom_options)
    if topology == "star":
        apply_custom_options(design, load_ecr_bus_claws() if bus_claw_options is None else bus_claw_options)
    design.rebuild()
    return design


def unfilleted_corners(design, name: str) -> int:
    """Corners of a route that the Ansys/GDS renderers cannot fillet (an adjacent
    segment is shorter than the fillet radius, e.g. next to a 60 um lead)."""
    from qiskit_metal.renderers.renderer_ansys.ansys_renderer import good_fillet_idxs
    c = design.components[name]
    tb = design.qgeometry.tables["path"]
    row = tb[(tb.component == c.id) & (~tb["subtract"])].iloc[0]
    coords = list(row.geometry.coords)
    fillet = float(row["fillet"])
    if not fillet:
        return 0
    good = good_fillet_idxs(coords, fillet, precision=design.template_options.PRECISION, isclosed=False)
    return (len(coords) - 2) - len(good)


def rendered_length_mm(design, name: str) -> float:
    """Centre-line length of the route as actually drawn in Ansys (and GDS).

    ``QRoute.length`` assumes every corner is filleted; the renderers skip corners
    whose neighbouring segments are too short, and each skipped corner is
    (2 - pi/2) * fillet longer than a filleted one."""
    import math
    c = design.components[name]
    return float(c.length) + unfilleted_corners(design, name) * (2 - math.pi / 2) * float(c.p.fillet)


def route_report(design) -> dict:
    """Requested, QRoute and as-rendered length (mm) of every coupler/resonator."""
    out = {}
    for name in [n for n in COUPLERS if n in design.components] + RESONATORS:
        c = design.components[name]
        out[name] = dict(requested_mm=float(c.p.total_length), qroute_length_mm=float(c.length),
                         unfilleted_corners=unfilleted_corners(design, name),
                         rendered_mm=rendered_length_mm(design, name))
    return out
