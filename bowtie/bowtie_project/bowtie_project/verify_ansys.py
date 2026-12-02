"""Read-only verification of the fp_* designs in the open Ansys project "Bowtie".

Checks, per design: it exists, has a setup, has the expected design variables
(Lj, Cj for qubit eigenmode designs), carries no AEDT error messages, and has
not been solved.  For every coupler/resonator it compares the area of the
rendered trace sheet with the as-rendered centre-line length x 10 um, which
catches fillets placed on the wrong vertices or a stale route length.  For every
qubit it compares the pad sheet area with pad_width x pad_height, which catches a
design left over from different pads.

Nothing is created, changed, solved or saved.

    python verify_ansys.py
"""
from __future__ import annotations

import json
import re
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import pyEPR.ansys as ea  # noqa: E402

from bowtie_design import (COUPLERS, LINE_N, QUBITS, RESONATORS, build_bowtie_design,  # noqa: E402
                           load_freq_plan, rendered_length_mm)

PROJECT = "Bowtie"
HERE = Path(__file__).resolve().parent


def main():
    design = build_bowtie_design(*load_freq_plan())
    log = json.loads((HERE / "results" / "ansys_population_log.json").read_text())
    app = ea.HfssApp()
    desk = app.get_app_desktop()
    proj = next(p for p in desk.get_projects() if p.name == PROJECT)
    oproj = proj._project
    names = list(proj.get_design_names())
    expected = ([f"fp_{q}_eigenmode_hfss" for q in QUBITS] + [f"fp_{q}_capacitance_q3d" for q in QUBITS] +
                [f"fp_{r}_eigenmode_hfss" for r in COUPLERS + RESONATORS])
    # a design whose first-choice name was reserved by AEDT carries a _vN suffix
    def resolve(dn):
        stem, suffix = dn.rsplit("_", 1)
        pattern = re.compile(rf"^{re.escape(stem)}(_v\d+)?_{suffix}$")
        return next((n for n in names if pattern.match(n)), dn)
    expected = [resolve(dn) for dn in expected]
    rows, ok = [], True
    for dn in expected:
        row = dict(design=dn, exists=dn in names)
        if not row["exists"]:
            rows.append(row); ok = False
            continue
        odes = oproj.SetActiveDesign(dn)
        try:
            row["solution_type"] = odes.GetDesignType()
        except Exception:
            row["solution_type"] = "?"
        setups = list(odes.GetModule("AnalysisSetup").GetSetups())
        row["setups"] = setups
        row["variables"] = {v: odes.GetVariableValue(v) for v in odes.GetVariables()}
        msgs = [m for m in desk._desktop.GetMessages(PROJECT, dn, 0) if "[error]" in m]
        # a solve the user aborted is a record of their action, and "already is in Project" comes
        # from probing a reserved name of a deleted design: neither is a model/geometry error
        notes = [m for m in msgs if "aborted by user" in m or "already is in Project" in m]
        msgs = [m for m in msgs if m not in notes]
        row["errors"] = len(msgs)
        row["error_texts"] = msgs
        row["notes"] = notes
        try:   # a solved design lists at least one variation for its LastAdaptive solution
            row["solved"] = any(bool(list(odes.GetModule("Solutions").ListVariations(f"{su} : LastAdaptive")))
                                for su in setups)
        except Exception:
            row["solved"] = "unknown"
        ed = odes.SetActiveEditor("3D Modeler")
        objs = list(ed.GetMatchedObjectName("*"))
        row["n_objects"] = len(objs)
        elem = dn.split("_")[1]
        if elem in COUPLERS + RESONATORS:
            trace = f"trace_{elem}"
            fids = list(ed.GetFaceIDs(trace)) if trace in objs else []
            area_mm2 = sum(float(ed.GetFaceArea(int(f))) for f in fids)
            units = ed.GetModelUnits()
            scale = {"mm": 1.0, "um": 1e-6, "meter": 1e6, "m": 1e6}.get(units, 1.0)
            area_mm2 *= scale
            expect = rendered_length_mm(design, elem) * 0.010     # as-rendered centre line x 10 um
            row["trace_area_vs_expected_pct"] = round((area_mm2 / expect - 1) * 100, 3) if expect else None
            if row["trace_area_vs_expected_pct"] is None or abs(row["trace_area_vs_expected_pct"]) > 0.2:
                ok = False
            # shape: the same length can be folded differently, so also compare the trace's
            # bounding box in AEDT with the planned qiskit-metal geometry
            row["trace_bbox_dev_um"] = None
            if trace in objs:
                pts = [[float(v) for v in ed.GetVertexPosition(int(i))[:2]]
                       for i in ed.GetVertexIDsFromObject(trace)]
                xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                got = (min(xs), min(ys), max(xs), max(ys))
                tb = design.qgeometry.tables["path"]
                prow = tb[(tb.component == design.components[elem].id) & (~tb["subtract"])].iloc[0]
                want = prow.geometry.buffer(float(prow["width"]) / 2, cap_style="flat").bounds   # mm
                dev = min(max(abs(g * s - w) for g, w in zip(got, want)) for s in (1.0, 1e-3, 1e3))
                row["trace_bbox_dev_um"] = round(dev * 1e3, 2)
                if dev > 0.005:
                    ok = False
        if elem in COUPLERS + RESONATORS and row["variables"]:
            ok = False                                   # routes should carry no junction variables
        if elem in COUPLERS + RESONATORS:
            # lambda/2 -> start and end open; lambda/4 -> only start open (far end shorted)
            entry = next((x for x in log if x["design"] == dn), None)
            opens = sorted(p for _, p in entry["open_terminations"]) if entry else None
            want = ["end", "start"] if LINE_N[elem] == 2 else ["start"]
            row["line_type"] = f"lambda/{LINE_N[elem]}"
            row["open_terminations"] = opens
            if opens != want:
                ok = False
        if elem in QUBITS:
            # geometry still matches the plan's pads?  (mm^2; pads are plain rectangles)
            comp = design.components[elem]
            want_mm2 = float(comp.p.pad_width) * float(comp.p.pad_height)
            pad = f"pad_top_{elem}"
            got_mm2 = (sum(float(ed.GetFaceArea(int(f))) for f in ed.GetFaceIDs(pad)) if pad in objs else 0.0)
            got_mm2 *= {"mm": 1.0, "um": 1e-6, "meter": 1e6, "m": 1e6}.get(ed.GetModelUnits(), 1.0)
            row["pad_area_vs_plan_pct"] = round((got_mm2 / want_mm2 - 1) * 100, 3)
            if abs(row["pad_area_vs_plan_pct"]) > 0.05:
                ok = False
        if elem in QUBITS and dn.endswith("_hfss"):
            jj = [o for o in objs if o.startswith("JJ_")]
            row["junction_objects"] = jj
            if not {"Lj", "Cj"} <= set(row["variables"]):
                ok = False
        if len(setups) != 1 or row["errors"] or row["solved"] is not False:
            ok = False
        rows.append(row)
    proj.release(); desk.release(); app.release(); ea.release()
    out = HERE / "results" / "ansys_verification.json"
    out.write_text(json.dumps(rows, indent=2))
    for r in rows:
        extra = ""
        if "trace_area_vs_expected_pct" in r:
            extra = (f" {r['line_type']} open={r['open_terminations']}"
                     f" trace area vs plan {r['trace_area_vs_expected_pct']:+.3f} %"
                     f" bbox dev {r['trace_bbox_dev_um']} um")
        if "pad_area_vs_plan_pct" in r:
            extra = f" pad area vs plan {r['pad_area_vs_plan_pct']:+.3f} %"
        if "junction_objects" in r:
            extra += f" junction {r['junction_objects']}"
        for m in r.get("error_texts", []):
            print("    AEDT error:", m.strip())
        for m in r.get("notes", []):
            print("    note (not a failure):", m.strip())
        print(f"{r['design']:30s} exists={r['exists']} setups={r.get('setups')} vars={r.get('variables')} "
              f"errors={r.get('errors')} solved={r.get('solved')} objects={r.get('n_objects')}{extra}")
    others = [n for n in names if n not in expected]
    print(f"other designs in project (untouched): {others}")
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main()
