"""Independent length check for the bowtie couplers and readout resonators.

    couplers  C02 C13 C04 C41 C24 C43 : lambda/2  (open - open, claw to claw)
    readout   R0 .. R3                : lambda/4  (open at the qubit claw, shorted CLT stub)
    readout   R4                      : lambda/2  (open at the claw, unbonded launchpad r4_lp)

Uses ONLY qiskit-metal's CPW calculator
(``qiskit_metal.analyses.em.cpw_calculations.guided_wavelength``), not the planning
model in freq_models.py, and checks for every line:

  1. layout     : the planned design, rebuilt, really draws its length (RouteMeander met
                  total_length, and the as-rendered length -- including corners the
                  renderer cannot fillet -- equals the plan)
  2. frequency  : the f for which lambda_g(f)/n equals the drawn length + end corrections
                  (in the chip) agrees with the plan's f; also the f the isolated-route
                  HFSS design should give (route alone; open ends get the open-end fringe,
                  a lambda/4 is shorted at its far end)
  3. target     : lambda_g(f_target)/n - (end corrections) is the route the line would need
                  to sit on target.  A line that differs is reported as OFF TARGET with its
                  deviation: hand tuning can move a line on purpose, so that is not a failure.

The end corrections (claw stub + claw capacitance, CLT stub, ...) are read from
results/frequency_plan.json; everything else is recomputed here.

Run:
    C:/Users/DELL/chip-design/metal-flow/test-env/Scripts/python.exe check_line_lengths.py
    C:/Users/DELL/chip-design/metal-flow/test-env/Scripts/python.exe check_line_lengths.py --star
--star checks the ECR star layout (C02/C13 removed) against results/ecr_frequency_plan.json and
writes results/ecr_line_length_check.csv; its readout targets are the original ones.
Exit code 0 = every line consistent (PASS or OFF TARGET), 1 = at least one FAIL.  With --strict,
OFF TARGET also gives exit code 1.  Writes results/line_length_check.csv.
"""
from __future__ import annotations

import json
import logging
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)

import pandas as pd  # noqa: E402
from qiskit_metal.analyses.em.cpw_calculations import guided_wavelength  # noqa: E402

from bowtie_design import (COUPLERS, LINE_N, RESONATORS, build_bowtie_design,  # noqa: E402
                           couplers_for, load_ecr_plan, load_freq_plan, rendered_length_mm)

HERE = Path(__file__).resolve().parent
PLAN_JSON = HERE / "results" / "frequency_plan.json"
ECR_PLAN_JSON = HERE / "results" / "ecr_frequency_plan.json"

# Line type (n in L = lambda_g / n) comes from bowtie_design.LINE_N:
#   couplers lambda/2, R0..R3 lambda/4, R4 lambda/2.
# Open ends in the isolated-route HFSS design: lambda/2 -> both, lambda/4 -> start only.
OPEN_ENDS_ISOLATED = {name: (2 if n == 2 else 1) for name, n in LINE_N.items()}

# CPW / stack (same as the Ansys renderers see it: PEC sheets on silicon)
W_M, S_M = 10e-6, 6e-6           # centre trace, gap
FILM_T_M = 1e-12                 # zero-thickness PEC (no kinetic inductance)

TOL_LEN_UM = 2.0                 # plan arithmetic / layout tolerance
TOL_F_MHZ = 5.0                  # in-chip frequency vs target


def lambda_g_mm(f_ghz, eps_r, h_um):
    lg, _, _ = guided_wavelength(f_ghz * 1e9, W_M, S_M, h_um * 1e-6, FILM_T_M, eps_r)
    return lg * 1e3


def freq_for_length_ghz(l_mm, n, eps_r, h_um, f0=7.0):
    """Solve lambda_g(f)/n = l (fixed point; lambda_g has a weak f dependence)."""
    f = f0
    for _ in range(50):
        f_new = f * (lambda_g_mm(f, eps_r, h_um) / n) / l_mm
        if abs(f_new - f) < 1e-9:
            break
        f = f_new
    return f


def main(strict: bool = False, star: bool = False) -> int:
    data = json.loads((ECR_PLAN_JSON if star else PLAN_JSON).read_text())
    meta, plan = data["meta"], data["plan"]
    eps_r, h_um = float(meta["eps_r"]), float(meta["h_sub_um"])
    open_end_um = (W_M + 2 * S_M) * 1e6 / 4          # CPW open-end fringe with a gap endcap

    if star:
        design = build_bowtie_design(*load_ecr_plan(), topology="star")
        lines = couplers_for("star") + RESONATORS
    else:
        design = build_bowtie_design(*load_freq_plan())
        lines = COUPLERS + RESONATORS
    rows, ok, off_target = [], True, []
    for name in lines:
        e = plan[name]
        n = LINE_N[name]
        planned_n = e.get("line_n", 2)                 # what the plan was computed for
        f_t = float(e["target_ghz"])
        ends_um = sum(x["total_um"] for x in e["end_corrections"])
        l_quarter = lambda_g_mm(f_t, eps_r, h_um) / n          # electrical length needed
        need_mm = l_quarter - ends_um / 1e3                    # route length needed
        planned_mm = float(e.get("rendered_length_mm", e["total_length_mm"]))
        comp = design.components[name]
        requested = float(comp.p.total_length)
        qroute = float(comp.length)
        drawn = rendered_length_mm(design, name)
        f_chip = freq_for_length_ghz(drawn + ends_um / 1e3, n, eps_r, h_um, f_t)
        f_iso = freq_for_length_ghz(drawn + OPEN_ENDS_ISOLATED[name] * open_end_um / 1e3, n, eps_r, h_um, f_t)
        checks = {
            "type_matches_plan": planned_n == n,
            "meander_met_total_length": abs(qroute - requested) * 1e3 <= TOL_LEN_UM,
            "drawn_equals_plan": abs(drawn - planned_mm) * 1e3 <= TOL_LEN_UM,
            "f_matches_plan": abs(f_chip - float(e["f_pred_ghz"])) * 1e3 <= TOL_F_MHZ,
            "route_for_target_matches_plan":
                abs(need_mm - float(e.get("route_for_target_mm", need_mm))) * 1e3 <= TOL_LEN_UM,
        }
        passed = all(checks.values())
        ok &= passed
        dev_mhz = (f_chip - f_t) * 1e3
        on_target = abs(drawn - need_mm) * 1e3 <= TOL_LEN_UM and abs(dev_mhz) <= TOL_F_MHZ
        if passed and not on_target:
            off_target.append(name)
        if passed:
            verdict = "PASS" if on_target else f"OFF TARGET {dev_mhz:+.0f} MHz"
        else:
            verdict = "FAIL: " + ", ".join(k for k, v in checks.items() if not v)
        rows.append(dict(
            line=name, type=f"lambda/{n}", target_ghz=f_t,
            lambda_g_over_n_mm=round(l_quarter, 4), end_corr_um=round(ends_um, 1),
            route_needed_mm=round(need_mm, 4), route_planned_mm=round(planned_mm, 4),
            total_length_mm=round(requested, 4), qroute_mm=round(qroute, 4), drawn_mm=round(drawn, 4),
            err_um=round((drawn - need_mm) * 1e3, 1), f_in_chip_ghz=round(f_chip, 4),
            f_isolated_hfss_ghz=round(f_iso, 4),
            f_vs_target_mhz=round(dev_mhz, 1), result=verdict))
    df = pd.DataFrame(rows)
    out = HERE / "results" / ("ecr_line_length_check.csv" if star else "line_length_check.csv")
    df.to_csv(out, index=False)
    sqrt_eff = guided_wavelength(7e9, W_M, S_M, h_um * 1e-6, FILM_T_M, eps_r)[1]
    print(f"guided_wavelength: w=10 um, s=6 um, h={h_um:.0f} um, eps_r={eps_r}, t~0  ->  "
          f"sqrt(eps_eff)={sqrt_eff:.4f}  (lambda_g at 7 GHz = {lambda_g_mm(7, eps_r, h_um):.3f} mm)")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(df.to_string(index=False))
    head = "SOME LINES FAIL" if not ok else (f"CONSISTENT, {len(off_target)} OFF TARGET: {', '.join(off_target)}"
                                             if off_target else "ALL LINES PASS")
    print(f"\n{head}   (tolerances: {TOL_LEN_UM} um, {TOL_F_MHZ} MHz)  -> {out.relative_to(HERE)}")
    return 0 if ok and not (strict and off_target) else 1


if __name__ == "__main__":
    sys.exit(main(strict="--strict" in sys.argv[1:], star="--star" in sys.argv[1:]))
