# 3 · Ansys verification designs (project "Bowtie")

Script: [`populate_ansys.py`](../populate_ansys.py) · creation log:
[`results/ansys_population_log.json`](../results/ansys_population_log.json)

The open AEDT project **Bowtie** was populated with one design per element. Each design contains
**only that element**: one qubit, one coupler or one resonator, never the whole chip. Each design
has geometry, design variables and an analysis setup. **Nothing has been analysed and the
project has not been saved.** Save it from AEDT (*File → Save*) once you have looked at it.

## Designs created

| Element | Ansys design | Solver | Rendered | Open terminations |
|---|---|---|---|---|
| Q0 … Q4 | `fp_Qn_eigenmode_hfss` | HFSS eigenmode | the qubit only (pads, claws, pocket) | every connection pad |
| Q0 … Q4 | `fp_Qn_capacitance_q3d` | Q3D (C matrix for LOM) | the qubit only | every connection pad |
| C02, C13, C04, C41, C24, C43 (λ/2) | `fp_Cxx_eigenmode_hfss` | HFSS eigenmode | the coupler route only | `start` and `end` |
| R0 (λ/4) | `fp_R0_eigenmode_hfss` | HFSS eigenmode | the resonator route only | `start` only (`end` shorted) |
| R1, R2, R3 (λ/4) | **`fp_Rn_eigenmode_v2_hfss`** | HFSS eigenmode | the resonator route only | `start` only (`end` shorted) |
| R4 (λ/2) | **`fp_R4_eigenmode_v2_hfss`** | HFSS eigenmode | the resonator route only | `start` and `end` |

That makes 21 designs. The designs that were already in the project (`Q0_capacitive_q3d`,
`Q1_capacitive_q3d`, `Complete_eigenmode_hfss`) were not modified. The only change near them:
one spurious message my script had logged under `Complete_eigenmode_hfss` was removed from the
Message Manager.

R1–R4 carry `_v2` because their plain names were still reserved. AEDT keeps a deleted design's name
reserved until the project is saved, and the project has not been saved since you deleted them.
Rename the designs after saving if you prefer.

Rendered contents (from `results/ansys_population_log.json`):

* qubit HFSS: pads, claws, claw leads, endcaps, the junction sheet `JJ_rect_Lj_Qn_rect_jj` (lumped
  RLC, L = `Lj`, C = `Cj`) and its integration line `JJ_Lj_Qn_rect_jj_`, chip and ground. That is
  13 objects, or 17 for Q4.
* qubit Q3D: the same metal without the lumped boundary. 10 objects, or 14 for Q4.
* routes: the trace, the cut-out gap, chip and ground. 4 objects.

Geometry comes from the frequency-planned layout:
`build_bowtie_design(*load_freq_plan(), hfss_inductance='Lj', hfss_capacitance='Cj')`.
The chip in each design is the component's bounding box plus the qiskit-metal default 0.2 mm
buffer (`box_plus_buffer=True`), the same as the notebook's earlier runs.

### Open and shorted ends

In qiskit-metal any pin **not** listed in `open_terminations` is shorted to ground. The
terminations follow `bowtie_design.LINE_N`:

* **Couplers (λ/2):** both ends sit on floating claws in the chip, so both are listed as open.
* **R0–R3 (λ/4):** only `start` (the qubit claw end) is open. The `end` pin, where the shorted
  CLT stub attaches in the chip, is grounded. The notebook's own R0 eigenmode cell used this
  convention.
* **R4 (λ/2):** it ends on the unbonded launchpad, so both ends are open.

`verify_ansys.py` checks that each design's recorded open terminations match its line type.

**History.** The resonator designs were first created as λ/2 with both ends open. After the
switch to λ/4 readout, `fp_R0_v2`, `fp_R1`, `fp_R2` and `fp_R3` were redrawn in place with the
new, shorter routes and `start`-only terminations. Before that redraw, the partial results of
your aborted solve of the old λ/2 `fp_R0_eigenmode_v2_hfss` were exported to
[`results/aborted_R0_lambda2_run/summary.json`](../results/aborted_R0_lambda2_run/summary.json):
5 passes, mode 1 = 7.345 GHz against 7.278 GHz predicted for that geometry. That design now holds
the λ/4 R0. The "Simulation was aborted by user" message from that run is still in the Message
Manager; I left it there.

On 2026-11-05 all five resonator designs (`fp_R0_v2`, `fp_R1` … `fp_R4`) were redrawn again for
the meandering layout: feedlines at ±3.6 mm, R0–R3 on a 100 µm pitch with a 45 µm fillet, and R4
with a 70 µm fillet. None of them had been solved. Their lengths, and therefore their predicted
frequencies, did not change; only the folding did. Coupler and qubit designs were already
current.

Later on 2026-11-05, after your hand tuning (`CUSTOM_OPTIONS`), you deleted the resonator designs.
Before repopulating, the project was checked:

* All five previous resonator designs (`fp_R0_eigenmode_v2_hfss`, `fp_R1` … `fp_R4`) were gone.
* The other 16 `fp_*` designs (10 qubit, 6 coupler) were still there. Your options don't touch their
  geometry, and `verify_ansys.py` confirms they match the current layout, so they were kept.

`populate_ansys.py` then created the five resonator designs listed above and skipped those 16.

### What the isolated-route eigenfrequency means

A route rendered alone does not include the claw stub, the claw paddle, the CLT stub or the
launchpad. So its eigenfrequency is **higher** than the in-chip frequency.
[02_frequency_plan.md](02_frequency_plan.md) lists both numbers for every route:
`f_isolated_route` (what these HFSS designs should return) and `f_pred` (the in-chip value that
sits in the band).

**The CLT stub is not in these designs.** The hand tuning moved R0, R1 and R2 by changing their CLT
stubs (−77, −162 and +94 MHz in the chip), but their routes kept the same length, so their isolated
eigenfrequencies stay at 7.793, 8.103 and 8.723 GHz. These designs check εeff and route length, but
they cannot show those deviations. That would need a model including the CLT stub.

## Setups (created, not run)

| Setting | Qubit eigenmode | Qubit Q3D | Route eigenmode |
|---|---|---|---|
| Setup name | `Setup` | `Setup` | `Setup` |
| Frequency | `min_freq_ghz` = 3 | `freq_ghz` = planned f01 | `min_freq_ghz` = 4 |
| Modes | `n_modes` = 2 | — | `n_modes` = 2 (fundamental + next mode: 2f for λ/2, 3f for λ/4) |
| Convergence | `max_delta_f` = 0.1 %, `min_converged` = 2 | `percent_error` = 0.02 %, `min_converged_passes` = 2 | `max_delta_f` = 0.1 %, `min_converged` = 2 |
| Passes | 2 … 40 | 2 … 40 | 2 … 40 |
| Refinement | `pct_refinement` = 30 % | `percent_refinement` = 30 % | `pct_refinement` = 30 % |
| Basis / order | `basis_order` = −1 (mixed) | `solution_order` = Highest, auto-increase, Iterative | `basis_order` = −1 |
| Design variables | `Lj` = 11 nH, `Cj` = 2 fF (junction lumped RLC uses them) | — | — |

The Q3D settings copy the notebook's Q0/Q1 LOM runs, so the new matrices are directly
comparable. The eigenmode refinement is 30 %, not the notebook's 2 %. At 2 % the earlier R0 run
was still drifting after 40 passes. Change any of these in AEDT before solving if you prefer.

## Problems found while populating, and what was done

1. **Fillets on the wrong corners (AEDT 2025 R2 + pyEPR).** qiskit-metal decides which polyline
   corners can be filleted. pyEPR's `HfssModeler._fillet` then maps corner *i* to
   `GetVertexIDsFromObject()[i]`. AEDT 2025 R2 returns those IDs in **reverse** order, verified
   in a scratch project. Whenever the filletable set is not symmetric, the fillets land on the
   mirrored corners. Here that was every resonator, because of the 60 µm leads. The first R0
   render failed in Parasolid ("cant_blend_vertex"). In other cases the route is silently drawn
   with wrong fillets, which can affect any qiskit-metal → HFSS route render on this AEDT version.
   *Fix:* `populate_ansys.py` patches `_fillet` (only inside that script) to map corners by
   geometry, so forward and reversed order both work. Proof: every route's trace area in AEDT
   matches the as-rendered length × 10 µm to < 0.001 %.
2. **QRoute.length ≠ drawn length.** The renderer skips fillets next to short leads, so the
   resonators came out 85–170 µm longer than `total_length`. `frequency_plan.py` now sizes
   routes by the as-rendered length (see 02_frequency_plan.md), and the five resonator designs
   were redrawn in place.
3. **Duplicate setups.** On a fresh design pyEPR first creates a default `Setup`, so the
   configured one became `Setup1`. All affected designs were repaired the same session to a
   single `Setup` with the values above. The script now uses `reuse_setup=True`, which only
   replaces a setup inside the brand-new design.
4. **Broken partial R0 design.** The fillet failure left `fp_R0_eigenmode_hfss` with two empty
   trace objects. It was deleted (the script checked it held exactly those objects first) and
   recreated as `fp_R0_eigenmode_v2_hfss`.
5. **Spurious messages and variables.** Querying messages for a not-yet-existing design made AEDT
   log "Unable to locate Design: fp_…" errors, and qiskit-metal put default `Lj`/`Cj` variables
   on the junction-free route designs. Both were cleaned up, and the scripts no longer do either.

## Verification (read-only, `verify_ansys.py`)

| Check | Result |
|---|---|
| All 21 `fp_*` designs exist | yes |
| Exactly one setup (`Setup`) per design, values as in the table above | yes (read back from AEDT) |
| Qubit HFSS designs have `Lj` = 11 nH, `Cj` = 2 fF and the junction rect/line objects | yes |
| Route designs carry no design variables | yes |
| AEDT error messages on any `fp_*` design | none |
| Qubit pad sheet area vs plan's `pad_width` × `pad_height`, HFSS and Q3D | 0.000 % for all 10 |
| Route open terminations match line type (λ/2: start + end, λ/4: start) | yes, all 11 |
| Any `fp_*` design solved (`ListVariations(Setup : LastAdaptive)`) | none, nothing was analysed |
| Route trace area vs as-rendered length × 10 µm | 0.000 % for all 11 |
| Route trace bounding box in AEDT vs planned qiskit-metal geometry (catches a stale meander shape of the same length) | 0.0 µm for all 11 |
| Pre-existing designs | `Q0_capacitive_q3d`, `Q1_capacitive_q3d`, `Complete_eigenmode_hfss` unchanged |

Details: [`results/ansys_verification.json`](../results/ansys_verification.json).

## Running the analyses later

All designs can be solved from AEDT directly (*Analyze All*, or right-click a setup). The
snippets below re-attach qiskit-metal to an existing design so the results come back as
LOM/EPR objects. They use the same `design` object the script rendered from.

```python
from bowtie_design import build_bowtie_design, load_freq_plan
design = build_bowtie_design(*load_freq_plan(), hfss_inductance='Lj', hfss_capacitance='Cj')
```

**Qubit capacitance → LOM** (example Q2):

```python
from qiskit_metal.analyses.quantization import LOManalysis
lom = LOManalysis(design, 'q3d')
lom.sim.renderer.options['project_name'] = 'Bowtie'
lom.sim.start()
lom.sim.renderer.connect_ansys_design('fp_Q2_capacitance_q3d')
lom.sim.renderer.analyze_setup('Setup')          # solve
lom.sim._get_results_from_renderer()             # pull C matrix + per-pass matrices
lom.setup.junctions = Dict(Lj=11, Cj=2)
lom.setup.freq_readout = 7.4                     # R2 plan
lom.setup.freq_bus = [6.05, 6.20]                # bus_Q0 (C02), bus_Q4 (C24) - alphabetical
lom.run_lom(); lom.lumped_oscillator
lom.sim.close()
```

**Qubit eigenmode → EPR** (example Q2):

```python
from qiskit_metal.analyses.quantization import EPRanalysis
eig = EPRanalysis(design, 'hfss')
eig.sim.renderer.options['project_name'] = 'Bowtie'
eig.sim.start()
eig.sim.renderer.connect_ansys_design('fp_Q2_eigenmode_hfss')
eig.sim.renderer.analyze_setup('Setup')
eig.sim.compute_convergences()
eig.setup.junctions = Dict(jj=Dict(Lj_variable='Lj', Cj_variable='Cj',
                                   rect='JJ_rect_Lj_Q2_rect_jj', line='JJ_Lj_Q2_rect_jj_'))
eig.setup.sweep_variable = 'Lj'
eig.run_epr()
eig.sim.close()
```

(The junction names above, `JJ_rect_Lj_Q2_rect_jj` and `JJ_Lj_Q2_rect_jj_`, are the ones
actually present in the designs. Substitute the qubit name for the others.)

**Route eigenmode → length correction.** For both λ/2 and λ/4 lines, frequency scales as
1/length. Once HFSS returns the isolated eigenfrequency `f_hfss` of a route, the in-chip
frequency is
`f_pred * f_hfss / f_isolated_route`. To hit the target exactly, rescale the route:

```
f_pred_corrected = f_pred * f_hfss / f_isolated_route
L_new (rendered) = (L_rendered + dL_ends) * f_pred_corrected / f_target - dL_ends
total_length_new = L_new - (L_rendered - total_length)        # keep the skipped-fillet excess
```

Here `L_rendered` (`rendered_length_mm`), `total_length`, `dL_ends` (`dL_total_um`), `f_pred`
and `f_isolated_route` come from `results/frequency_plan.json`. A cleaner way to apply a
measured εeff is to change `fm.EPS_R_SI`, or pass `eps_eff`, and rerun `frequency_plan.py --solve`.
Then redraw the changed designs in place with `python populate_ansys.py --redraw R2 ...`.

## Re-running the population

`populate_ansys.py` is idempotent: it skips every `fp_*` design that already exists, including
`_vN` names. If AEDT still reserves a deleted name, it moves on to the next free one (`_v2`, `_v3`,
…), and saving the project first frees those names.

* `python populate_ansys.py --list` only lists, and touches nothing.
* `python populate_ansys.py --redraw R2 C13` rebuilds those existing `fp_*` designs **in place**
  after a plan change. The design is cleared and re-rendered, and its setup is replaced. The
  script asserts the name starts with `fp_`, so no other design can be cleared.
* After any change, `python check_line_lengths.py` re-checks the plan lengths offline against
  `guided_wavelength`. Then `python verify_ansys.py` re-checks the Ansys designs, read-only. That
  covers setups, variables, errors, solve state, open terminations against line type, and trace
  length against plan.
