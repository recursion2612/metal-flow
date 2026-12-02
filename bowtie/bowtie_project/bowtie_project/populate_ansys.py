"""Populate the open Ansys project "Bowtie" with the frequency-plan verification designs.

For every element ONLY that element is rendered (not the whole chip):

    qubit   Q0..Q4   -> fp_<Q>_eigenmode_hfss   (HFSS eigenmode, junction = lumped L 'Lj', C 'Cj')
                     -> fp_<Q>_capacitance_q3d  (Q3D capacitance matrix, for LOM)
    coupler C**      -> fp_<C>_eigenmode_hfss   (HFSS eigenmode, lambda/2: both ends open)
    readout R0..R3   -> fp_<R>_eigenmode_hfss   (HFSS eigenmode, lambda/4: start open, end shorted)
    readout R4       -> fp_R4_eigenmode_hfss    (HFSS eigenmode, lambda/2: both ends open)

Each design gets its geometry, its design variables and an analysis setup, but is
NOT analysed.  The qiskit-metal renderer is closed after every design (COM
handles released); the Ansys project itself stays open and is NOT saved.

Safety:
  * attaches to the project by name (PROJECT below), never "whatever is active";
  * a design whose name already exists in the project is skipped, never cleaned
    (setup.reuse_selected_design = False, so qiskit-metal cannot wipe a design);
  * nothing is solved, nothing is saved, no existing design is touched.

Usage:
    python populate_ansys.py --list        # read-only: show designs in the project
    python populate_ansys.py               # create all missing fp_* designs
    python populate_ansys.py Q0 R3         # only these elements
    python populate_ansys.py --redraw R2   # rebuild an existing fp_* design in place (after a plan change)
"""
from __future__ import annotations

import json
import logging
import re
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

from qiskit_metal import Dict  # noqa: E402
from qiskit_metal.analyses.simulation import EigenmodeSim, LumpedElementsSim  # noqa: E402

from bowtie_design import (COUPLERS, LINE_N, LJ_NH, QUBITS, RESONATORS,  # noqa: E402
                           build_bowtie_design, load_freq_plan)

# ---------------------------------------------------------------------------
# Compatibility fix: fillet vertex order (AEDT 2025 R2 + pyEPR)
# ---------------------------------------------------------------------------
# qiskit-metal computes which polyline vertices may be filleted (good_fillet_idxs)
# and pyEPR's HfssModeler._fillet maps index i -> GetVertexIDsFromObject()[i].
# AEDT 2025 R2 returns those IDs in REVERSE drawing order, so whenever the
# filletable set is not symmetric (e.g. short leads at one end) the fillets land
# on the mirrored corners: either Parasolid fails ("cant_blend_vertex") or, worse,
# the route is silently drawn with wrong fillets.  The patch below remembers the
# polyline coordinates and maps indices by geometry (forward or reversed order).
import numpy as np  # noqa: E402
import pyEPR.ansys as _ea  # noqa: E402
import qiskit_metal.renderers.renderer_ansys.ansys_renderer as _ar  # noqa: E402

_LAST_COORDS: dict = {}
_orig_good_fillet_idxs = _ar.good_fillet_idxs
_orig_fillet = _ea.HfssModeler._fillet


def _good_fillet_idxs_recording(coords, fradius, precision=9, isclosed=False):
    _LAST_COORDS["coords"] = np.asarray([c[:2] for c in coords], float)
    _LAST_COORDS["closed"] = isclosed
    return _orig_good_fillet_idxs(coords, fradius, precision=precision, isclosed=isclosed)


def _fillet_by_geometry(self, radius, vertex_index, obj):
    coords, closed = _LAST_COORDS.pop("coords", None), _LAST_COORDS.pop("closed", True)
    vids = list(self._modeler.GetVertexIDsFromObject(obj))
    if coords is None or closed or len(vids) != len(coords) or len(coords) < 3:
        return _orig_fillet(self, radius, vertex_index, obj)
    q = np.array([[float(v) for v in self._modeler.GetVertexPosition(int(i))[:2]] for i in vids])

    def shape(a):  # scale/offset-free signature of the vertex sequence
        d = np.diff(a, axis=0)
        return d / np.linalg.norm(d, axis=1, keepdims=True)
    fwd = np.abs(shape(q) - shape(coords)).max()
    rev = np.abs(shape(q) - shape(coords[::-1])).max()
    n = len(coords)
    idx = vertex_index if isinstance(vertex_index, list) else [vertex_index]
    if rev < fwd:
        idx = [n - 1 - i for i in idx]
    return _orig_fillet(self, radius, idx, obj)


_ar.good_fillet_idxs = _good_fillet_idxs_recording
_ea.HfssModeler._fillet = _fillet_by_geometry

HERE = Path(__file__).resolve().parent
PROJECT = "Bowtie"
PREFIX = "fp_"
CJ = "2 fF"
LOG = HERE / "results" / "ansys_population_log.json"

PLAN = json.loads((HERE / "results" / "frequency_plan.json").read_text())["plan"]

# ---------------------------------------------------------------------------
# Setups (rendered into the designs, not run)
# ---------------------------------------------------------------------------
def qubit_eig_setup(q):
    return Dict(name="Setup", reuse_selected_design=False, reuse_setup=True,
                min_freq_ghz=3, n_modes=2, max_delta_f=0.1, max_passes=40, min_passes=2,
                min_converged=2, pct_refinement=30, basis_order=-1,
                vars=Dict(Lj=f"{LJ_NH:g} nH", Cj=CJ))


def qubit_q3d_setup(q):
    # Same solver settings as the Q0/Q1 LOM runs in bowtie.ipynb, freq = planned f01
    return Dict(name="Setup", reuse_selected_design=False, reuse_setup=True,
                freq_ghz=round(PLAN[q]["target_ghz"], 2), save_fields=True, enabled=True,
                max_passes=40, min_passes=2, min_converged_passes=2, percent_error=0.02,
                percent_refinement=30, auto_increase_solution_order=True,
                solution_order="Highest", solver_type="Iterative")


def route_eig_setup(r):
    return Dict(name="Setup", reuse_selected_design=False, reuse_setup=True,
                min_freq_ghz=4, n_modes=2, max_delta_f=0.1, max_passes=40, min_passes=2,
                min_converged=2, pct_refinement=30, basis_order=-1, vars=Dict())


def jobs(design, only=None):
    out = []
    for q in QUBITS:
        opens = [(q, p) for p in design.components[q].pins]
        out.append(dict(element=q, kind="eigenmode", name=f"{PREFIX}{q}_eigenmode", components=[q],
                        open_terminations=opens, setup=qubit_eig_setup(q)))
        out.append(dict(element=q, kind="capacitive", name=f"{PREFIX}{q}_capacitance", components=[q],
                        open_terminations=opens, setup=qubit_q3d_setup(q)))
    for r in COUPLERS + RESONATORS:
        # lambda/2: both ends open.  lambda/4: only 'start' (qubit claw end) open -- qiskit-metal
        # shorts every pin that is not listed, which is exactly the grounded far end.
        opens = [(r, "start"), (r, "end")] if LINE_N[r] == 2 else [(r, "start")]
        out.append(dict(element=r, kind="eigenmode", name=f"{PREFIX}{r}_eigenmode", components=[r],
                        open_terminations=opens, setup=route_eig_setup(r)))
    if only:
        out = [j for j in out if j["element"] in only]
    return out


# ---------------------------------------------------------------------------
# Ansys helpers
# ---------------------------------------------------------------------------
def list_project_designs():
    """Read-only: names of open projects and the designs of PROJECT."""
    import pyEPR.ansys as ea
    app = ea.HfssApp()
    desk = app.get_app_desktop()
    projects = desk.get_project_names()
    designs = None
    if PROJECT in projects:
        proj = desk.get_project_by_name(PROJECT) if hasattr(desk, "get_project_by_name") else None
        if proj is None:
            proj = next(p for p in desk.get_projects() if p.name == PROJECT)
        designs = proj.get_design_names()
        proj.release()
    desk.release(); app.release()
    ea.release()
    return projects, designs


def find_existing(job, existing):
    """The design already made for this job, whatever _vN suffix a reserved name forced on it."""
    suffix = "_hfss" if job["kind"] == "eigenmode" else "_q3d"
    pattern = re.compile(rf"^{re.escape(job['name'])}(_v\d+)?{suffix}$")
    return next((d for d in existing if pattern.match(d)), None)


def populate_one(design, job):
    sim = (EigenmodeSim(design, "hfss") if job["kind"] == "eigenmode" else LumpedElementsSim(design, "q3d"))
    sim.renderer.options["project_name"] = PROJECT
    sim.renderer.options["project_path"] = None
    sim.setup.update(job["setup"])
    if job["kind"] == "eigenmode":
        sim.setup.vars = Dict(job["setup"].vars)  # no default Lj/Cj on junction-free routes
    redraw = bool(job.get("redraw"))
    if redraw:
        # in-place redraw is only ever allowed on our own fp_* designs
        assert job["name"].startswith(PREFIX), job["name"]
        sim.setup.reuse_selected_design = True    # qiskit-metal: activate design, clear it, re-render
    sim.start()                                   # connect qiskit-metal renderer to Ansys (COM)
    try:
        assert sim.renderer.pinfo.project_name == PROJECT, sim.renderer.pinfo.project_name
        expected = job["name"] + ("_hfss" if job["kind"] == "eigenmode" else "_q3d")
        msgs_before = set()
        if expected in sim.renderer.pinfo.project.get_design_names():
            msgs_before = set(sim.renderer.pinfo.desktop._desktop.GetMessages(PROJECT, expected, 0))
        vars_ = sim.setup.vars if job["kind"] == "eigenmode" else Dict()
        render = dict(solution_type=job["kind"], vars_to_initialize=vars_, selection=job["components"],
                      open_pins=job["open_terminations"], box_plus_buffer=True)
        if redraw:
            assert expected in sim.renderer.pinfo.project.get_design_names(), expected
        # AEDT keeps the name of a design deleted in this session reserved until the project is
        # saved; InsertDesign then returns nothing and pyEPR raises AttributeError.  Move on to
        # the next free name (_v2, _v3, ...); a reserved name leaves nothing behind.
        for attempt in [None, *range(2, 10)]:
            try:
                design_name = sim._render(name=job["name"] if attempt is None else f"{job['name']}_v{attempt}",
                                          **render)
                break
            except AttributeError:
                if redraw or attempt == 9:
                    raise
        if job["kind"] == "eigenmode":
            setup_name = sim.renderer.initialize_eigenmode(**sim.setup)      # creates setup only
        else:
            setup_name = sim.renderer.initialize_cap_extract(**sim.setup)    # creates setup only
        objects = list(sim.renderer.pinfo.get_all_object_names())
        errors = [m for m in sim.renderer.pinfo.desktop._desktop.GetMessages(PROJECT, design_name, 0)
                  if "[error]" in m and m not in msgs_before]
        if errors:
            raise RuntimeError(f"AEDT reported errors while building {design_name}:\n" + "\n".join(errors))
    finally:
        try:
            sim.close()                           # close the renderer, NOT the Ansys project
        except AssertionError:
            pass                                  # renderer never connected; nothing to close
    return design_name, setup_name, objects


def main(argv):
    logging.getLogger("pyEPR").setLevel(logging.WARNING)
    projects, existing = list_project_designs()
    print(f"Open Ansys projects: {projects}")
    if existing is None:
        sys.exit(f"Project '{PROJECT}' is not open in Ansys Electronics Desktop - nothing done.")
    print(f"Designs already in '{PROJECT}' ({len(existing)}): {existing}")
    if "--list" in argv:
        return

    only = [a for a in argv if not a.startswith("--")]
    pads, lengths = load_freq_plan()
    design = build_bowtie_design(pads, lengths, hfss_inductance="Lj", hfss_capacitance="Cj")
    log = json.loads(LOG.read_text()) if LOG.exists() else []
    log = [e for e in log if e.get("design") in existing]     # forget designs deleted in AEDT
    for job in jobs(design, only):
        found = find_existing(job, existing)
        if found:
            if "--redraw" not in argv:
                print(f"  skip {found}: already in project (use --redraw to rebuild an fp_* design in place)")
                continue
            job["name"] = found.rsplit("_", 1)[0]             # keep its current name, minus _hfss/_q3d
            job["redraw"] = True
        t0 = time.time()
        name, setup, nobj = populate_one(design, job)
        dt = time.time() - t0
        verb = "redrew  " if job.get("redraw") else "created"
        print(f"  {verb} {name:32s} setup '{setup}'  {len(nobj):3d} objects  ({dt:.0f} s)  renderer closed")
        log = [e for e in log if e.get("design") != name]
        log.append(dict(design=name, element=job["element"], kind=job["kind"], setup=setup,
                        n_objects=len(nobj), objects=nobj, components=job["components"],
                        open_terminations=[list(t) for t in job["open_terminations"]],
                        setup_values={k: (dict(v) if isinstance(v, dict) else v) for k, v in job["setup"].items()},
                        created=time.strftime("%Y-%m-%d %H:%M:%S")))
        LOG.write_text(json.dumps(log, indent=2))
        existing.append(name)
    _, after = list_project_designs()
    print(f"Designs now in '{PROJECT}' ({len(after)}). Project NOT saved - save it from AEDT when happy.")


if __name__ == "__main__":
    main(sys.argv[1:])
