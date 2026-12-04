"""Qiskit Metal and SQDMetal adapters for the optimization pipeline."""

from __future__ import annotations

from pathlib import Path
import shutil
from typing import Any

import numpy as np
import pandas as pd

from .palace import (
    E_CHARGE,
    H_PLANCK,
    PHI_0,
    default_mpi_procs,
    max_mpi_procs,
    update_qiskit_geometry,
)


TRANSMON_TYPES: tuple[str, ...] = ("pocket", "grounded", "circular")

_TRANSMON_TYPE_ALIASES: dict[str, str] = {
    "pocket": "pocket",
    "pocket6": "pocket",
    "floating": "pocket",
    "transmon_pocket": "pocket",
    "transmon_pocket_6": "pocket",
    "grounded": "grounded",
    "xmon": "grounded",
    "cross": "grounded",
    "transmon_cross": "grounded",
    "circular": "circular",
    "concentric": "circular",
    "transmon_concentric": "circular",
}

TRANSMON_SPECS: dict[str, dict[str, Any]] = {
    "pocket": {
        "description": "Floating two-pad rectangular pocket transmon (TransmonPocket / TransmonPocket6)",
        "grounding": "floating",
        "max_connections": 6,
        "param_names": ["Q1.pad_width", "Q1.pad_height", "Q1.pad_gap", "lj"],
        "bounds": np.array([
            [300.0, 600.0],
            [20.0, 80.0],
            [10.0, 40.0],
            [6.0e-9, 14.0e-9],
        ], dtype=float),
    },
    "grounded": {
        "description": "Grounded four-arm cross Xmon transmon (TransmonCross)",
        "grounding": "grounded",
        "max_connections": 3,
        "param_names": ["Q1.cross_width", "Q1.cross_length", "Q1.cross_gap", "lj"],
        "bounds": np.array([
            [15.0, 35.0],
            [100.0, 240.0],
            [12.0, 36.0],
            [6.0e-9, 14.0e-9],
        ], dtype=float),
    },
    "circular": {
        "description": "Circular concentric ring-and-disk transmon (TransmonConcentric)",
        "grounding": "floating",
        "max_connections": 1,
        "param_names": ["Q1.rad_o", "Q1.rad_i", "Q1.gap", "lj"],
        "bounds": np.array([
            [200.0, 320.0],
            [70.0, 130.0],
            [15.0, 45.0],
            [6.0e-9, 14.0e-9],
        ], dtype=float),
    },
}


def normalize_transmon_type(transmon_type: str | None) -> str:
    """Normalize transmon type identifiers and aliases to canonical types."""
    if transmon_type is None:
        return "pocket"
    key = str(transmon_type).strip().lower().replace("-", "_")
    if key == "auto":
        return "auto"
    if key not in _TRANSMON_TYPE_ALIASES:
        raise ValueError(
            f"Unsupported transmon_type '{transmon_type}'. "
            f"Expected one of {('auto',) + TRANSMON_TYPES}."
        )
    return _TRANSMON_TYPE_ALIASES[key]


def select_transmon_type(num_connections: int) -> str:
    """Automatically select the optimal transmon geometry type from connection count.

    Routing policy:
      - 0..1 connections -> 'circular' (TransmonConcentric): axially symmetric
        low-crosstalk geometry with integrated readout/flux coupling.
      - 2..3 connections -> 'grounded' (TransmonCross): grounded 4-arm Xmon with
        junction on the south arm and up to 3 orthogonal couplers (W, N, E).
      - >= 4 connections -> 'pocket' (TransmonPocket / TransmonPocket6): floating
        dual-pad pocket transmon supporting 4 to 6 high-connectivity couplers.
    """
    if not isinstance(num_connections, (int, np.integer)) or int(num_connections) < 0:
        raise ValueError(f"num_connections must be a non-negative integer, got {num_connections}")
    n_conn = int(num_connections)
    if n_conn <= 1:
        return "circular"
    if n_conn <= 3:
        return "grounded"
    return "pocket"


def resolve_transmon_type(
    transmon_type: str | None = "pocket",
    num_connections: int | None = None,
    include_readout_pad: bool = False,
) -> str:
    """Resolve explicit or automatic transmon type selection."""
    norm = normalize_transmon_type(transmon_type)
    if norm == "auto":
        effective_conns = (
            int(num_connections)
            if num_connections is not None
            else (1 if include_readout_pad else 0)
        )
        return select_transmon_type(effective_conns)
    return norm


def get_transmon_param_spec(
    transmon_type: str = "pocket",
    *,
    component_name: str = "Q1",
    extended_params: bool = False,
) -> tuple[list[str], np.ndarray]:
    """Return parameter keys and bounds for the requested transmon type."""
    resolved = normalize_transmon_type(transmon_type)
    if resolved == "auto":
        resolved = "pocket"
    if extended_params:
        if resolved == "pocket":
            names = [
                f"{component_name}.pad_width",
                f"{component_name}.pad_height",
                f"{component_name}.pad_gap",
                "lj",
                "chip.size_z",
                f"{component_name}.pocket_width",
                f"{component_name}.pocket_height",
                f"{component_name}.connection_pads.readout.pad_width",
                f"{component_name}.connection_pads.readout.pad_height",
                f"{component_name}.connection_pads.readout.pad_gap",
            ]
            bounds = np.array([
                [300.0, 600.0],
                [20.0, 80.0],
                [10.0, 40.0],
                [6.0e-9, 14.0e-9],
                [350.0, 750.0],
                [1000.0, 1600.0],
                [500.0, 900.0],
                [80.0, 200.0],
                [20.0, 60.0],
                [10.0, 30.0],
            ], dtype=float)
            return names, bounds
        if resolved == "grounded":
            names = [
                f"{component_name}.cross_width",
                f"{component_name}.cross_length",
                f"{component_name}.cross_gap",
                "lj",
                "chip.size_z",
                f"{component_name}.connection_pads.readout.claw_length",
                f"{component_name}.connection_pads.readout.claw_width",
                f"{component_name}.connection_pads.readout.claw_gap",
                f"{component_name}.connection_pads.readout.ground_spacing",
                f"{component_name}.connection_pads.readout.claw_cpw_length",
            ]
            bounds = np.array([
                [15.0, 35.0],
                [100.0, 240.0],
                [12.0, 36.0],
                [6.0e-9, 14.0e-9],
                [350.0, 750.0],
                [20.0, 60.0],
                [6.0, 18.0],
                [4.0, 12.0],
                [3.0, 12.0],
                [20.0, 80.0],
            ], dtype=float)
            return names, bounds
        if resolved == "circular":
            names = [
                f"{component_name}.rad_o",
                f"{component_name}.rad_i",
                f"{component_name}.gap",
                "lj",
                "chip.size_z",
                f"{component_name}.pocket_w",
                f"{component_name}.pocket_h",
                f"{component_name}.res_s",
                f"{component_name}.res_ext",
                f"{component_name}.jj_w",
            ]
            bounds = np.array([
                [200.0, 320.0],
                [70.0, 130.0],
                [15.0, 45.0],
                [6.0e-9, 14.0e-9],
                [350.0, 750.0],
                [1200.0, 1800.0],
                [800.0, 1400.0],
                [60.0, 150.0],
                [60.0, 180.0],
                [6.0, 16.0],
            ], dtype=float)
            return names, bounds

    spec = TRANSMON_SPECS[resolved]
    names = [
        name.replace("Q1.", f"{component_name}.", 1) if name.startswith("Q1.") else name
        for name in spec["param_names"]
    ]
    return names, np.array(spec["bounds"], dtype=float)


def _default_connection_pads_for_type(
    transmon_type: str,
    num_connections: int,
) -> dict[str, Any]:
    """Build valid default connection pad dictionaries for each transmon family."""
    if num_connections <= 0 or transmon_type == "circular":
        return {}

    if transmon_type == "grounded":
        locations = ["90", "0", "180"]
        names = ["readout", "bus_west", "bus_east"]
        pads: dict[str, Any] = {}
        for idx in range(min(num_connections, len(locations))):
            pads[names[idx]] = {
                "connector_type": "0",
                "claw_length": "30um",
                "ground_spacing": "5um",
                "claw_width": "10um",
                "claw_gap": "6um",
                "claw_cpw_length": "40um",
                "claw_cpw_width": "10um",
                "connector_location": locations[idx],
            }
        return pads

    # Floating pocket transmon (supports up to 6 pads via TransmonPocket6)
    slot_coords = [
        ("readout", 1, 1),
        ("bus_nw", -1, 1),
        ("bus_se", 1, -1),
        ("bus_sw", -1, -1),
        ("bus_n", 0, 1),
        ("bus_s", 0, -1),
    ]
    pads = {}
    for idx in range(min(num_connections, len(slot_coords))):
        pad_name, loc_w, loc_h = slot_coords[idx]
        pads[pad_name] = {
            "connector_type": "0",
            "pad_width": "125um",
            "pad_height": "30um",
            "pad_gap": "15um",
            "pad_cpw_shift": "0um",
            "pad_cpw_extent": "25um",
            "cpw_width": "10um",
            "cpw_gap": "6um",
            "cpw_extend": "100um",
            "loc_W": loc_w,
            "loc_H": loc_h,
        }
    return pads


def _instantiate_qubit_on_design(
    design,
    q_name: str,
    transmon_type: str,
    *,
    num_connections: int | None = None,
    include_readout_pad: bool = False,
    connection_pads: dict[str, Any] | None = None,
    q_options: dict[str, Any] | None = None,
):
    """Instantiate the appropriate Qiskit Metal qubit class on an existing design."""
    from qiskit_metal.qlibrary.qubits.transmon_concentric import TransmonConcentric
    from qiskit_metal.qlibrary.qubits.transmon_cross import TransmonCross
    from qiskit_metal.qlibrary.qubits.transmon_pocket import TransmonPocket
    from qiskit_metal.qlibrary.qubits.transmon_pocket_6 import TransmonPocket6

    effective_conns = (
        int(num_connections)
        if num_connections is not None
        else (1 if include_readout_pad else 0)
    )
    conn_pads = _default_connection_pads_for_type(transmon_type, effective_conns)
    if connection_pads:
        conn_pads.update(connection_pads)

    if transmon_type == "grounded":
        options: dict[str, Any] = {
            "cross_width": "20um",
            "cross_length": "170um",
            "cross_gap": "20um",
            "connection_pads": conn_pads,
        }
        if q_options:
            options.update(q_options)
        return TransmonCross(design, q_name, options=options)

    if transmon_type == "circular":
        options = {
            "rad_o": "250um",
            "rad_i": "100um",
            "gap": "30um",
            "pocket_w": "1500um",
            "pocket_h": "1000um",
        }
        if q_options:
            options.update(q_options)
        return TransmonConcentric(design, q_name, options=options)

    # Default: pocket / pocket6
    options = {
        "pad_width": "455um",
        "pad_height": "90um",
        "pad_gap": "30um",
        "pocket_width": "1.2mm",
        "pocket_height": "650um",
        "connection_pads": conn_pads,
    }
    if q_options:
        options.update(q_options)
    cls = TransmonPocket6 if len(conn_pads) > 4 or effective_conns > 4 else TransmonPocket
    return cls(design, q_name, options=options)


def create_transmon_design(
    *,
    chip_size_x: str = "2.8mm",
    chip_size_y: str = "2mm",
    q1_name: str = "Q1",
    q1_options: dict[str, Any] | None = None,
    include_readout_pad: bool = False,
    connection_pads: dict[str, Any] | None = None,
    transmon_type: str = "pocket",
    num_connections: int | None = None,
):
    """Create a Qiskit Metal transmon design for the selected or auto-routed type.

    Supports:
      - ``pocket``: Floating two-pad TransmonPocket / TransmonPocket6
      - ``grounded``: Grounded TransmonCross (Xmon)
      - ``circular``: Circular concentric TransmonConcentric
      - ``auto``: Automatically chooses type from ``num_connections``
    """
    try:
        from qiskit_metal import designs
    except ImportError as exc:
        raise ImportError(
            "Qiskit Metal is required. Install the local quantum-metal package."
        ) from exc

    resolved_type = resolve_transmon_type(
        transmon_type=transmon_type,
        num_connections=num_connections,
        include_readout_pad=include_readout_pad,
    )

    design = designs.DesignPlanar({}, overwrite_enabled=True)
    design.chips.main.size["size_x"] = chip_size_x
    design.chips.main.size["size_y"] = chip_size_y
    _instantiate_qubit_on_design(
        design,
        q1_name,
        resolved_type,
        num_connections=num_connections,
        include_readout_pad=include_readout_pad,
        connection_pads=connection_pads,
        q_options=q1_options,
    )
    design.rebuild()
    design._transmon_type = resolved_type
    return design


def create_multi_qubit_design(
    qubit_specs: list[dict[str, Any]],
    *,
    pitch_mm: float = 2.2,
    margin_mm: float = 2.0,
):
    """Build a multi-qubit Qiskit Metal planar chip for up to 9 heterogeneous qubits.

    Each entry in ``qubit_specs`` may specify:
      - ``name`` (default ``Q{idx}``)
      - ``num_connections`` (used for automatic transmon type selection)
      - ``transmon_type`` (``'auto'``, ``'pocket'``, ``'grounded'``, or ``'circular'``)
      - ``options`` (dict of Qiskit Metal options including ``pos_x``, ``pos_y``, etc.)
    """
    try:
        from qiskit_metal import designs
    except ImportError as exc:
        raise ImportError(
            "Qiskit Metal is required. Install the local quantum-metal package."
        ) from exc

    n_qubits = len(qubit_specs)
    if not 1 <= n_qubits <= 9:
        raise ValueError(f"Multi-qubit chip supports 1 to 9 qubits; got {n_qubits}")

    n_cols = int(np.ceil(np.sqrt(n_qubits)))
    n_rows = int(np.ceil(n_qubits / n_cols))
    chip_w = max(2.8, (n_cols - 1) * pitch_mm + 2.0 * margin_mm)
    chip_h = max(2.2, (n_rows - 1) * pitch_mm + 2.0 * margin_mm)

    design = designs.DesignPlanar({}, overwrite_enabled=True)
    design.chips.main.size["size_x"] = f"{chip_w:.2f}mm"
    design.chips.main.size["size_y"] = f"{chip_h:.2f}mm"

    for idx, spec in enumerate(qubit_specs):
        q_name = spec.get("name", f"Q{idx}")
        n_conn = spec.get("num_connections")
        t_type = resolve_transmon_type(
            spec.get("transmon_type", "auto"),
            num_connections=n_conn,
            include_readout_pad=True,
        )
        row = idx // n_cols
        col = idx % n_cols
        pos_x = (col - (n_cols - 1) / 2.0) * pitch_mm
        pos_y = ((n_rows - 1) / 2.0 - row) * pitch_mm

        q_opts = dict(spec.get("options") or {})
        q_opts.setdefault("pos_x", f"{pos_x:.3f}mm")
        q_opts.setdefault("pos_y", f"{pos_y:.3f}mm")

        _instantiate_qubit_on_design(
            design,
            q_name,
            t_type,
            num_connections=n_conn,
            include_readout_pad=True,
            q_options=q_opts,
        )

    design.rebuild()
    return design


def export_qiskit_metal_gmsh(design, output_path: str) -> str:
    """Export a populated Gmsh mesh using the local Qiskit Metal renderer."""
    try:
        from qiskit_metal.renderers.renderer_gmsh.gmsh_renderer import QGmshRenderer
    except ImportError as exc:
        raise ImportError(
            "Qiskit Metal Gmsh support is required. Install quantum-metal[mesh]."
        ) from exc

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    renderer = QGmshRenderer(design)
    try:
        try:
            renderer.render_design(mesh_geoms=False)
            renderer.add_mesh(dim=3)
            renderer.export_mesh(str(output))
        except AttributeError as exc:
            raise RuntimeError(
                "The local QGmshRenderer is incompatible with this DesignPlanar "
                "layer stack; use SqdmetalCapacitanceRunner for Palace meshes."
            ) from exc
    finally:
        renderer.close()
    return str(output)


class SqdmetalCapacitanceRunner:
    """Generate and run a Palace capacitance simulation through SQDMetal."""

    def __init__(
        self,
        output_root: str,
        palace_bin: str,
        n_procs: int | None = None,
        dielectric_material: str = "silicon",
        solver_order: int = 2,
        retain_visualization: bool = False,
        transmon_type: str = "pocket",
    ) -> None:
        if n_procs is None:
            n_procs = default_mpi_procs()
        if not isinstance(n_procs, int) or not 1 <= n_procs <= max_mpi_procs():
            raise ValueError(
                f"Palace MPI processes must be between 1 and {max_mpi_procs()} "
                "(90% of logical CPUs, rounded up)"
            )
        self.output_root = Path(output_root)
        self.palace_bin = palace_bin
        self.n_procs = n_procs
        self.dielectric_material = dielectric_material
        self.solver_order = solver_order
        self.retain_visualization = retain_visualization
        self.transmon_type = normalize_transmon_type(transmon_type)
        if self.transmon_type == "auto":
            self.transmon_type = "pocket"

    def run_capacitance_matrix(self, design, run_name: str) -> np.ndarray:
        """Run Palace 3D FEM capacitance extraction and return the raw Maxwell matrix."""
        try:
            from SQDMetal.PALACE.Capacitance_Simulation import (
                PALACE_Capacitance_Simulation,
            )
        except ImportError as exc:
            raise ImportError(
                "SQDMetal is required for the production Palace backend."
            ) from exc

        run_root = self.output_root / run_name
        run_root.parent.mkdir(parents=True, exist_ok=True)
        options = {
            "palace_dir": self.palace_bin,
            "num_cpus": self.n_procs,
            "solver_order": self.solver_order,
            "dielectric_material": self.dielectric_material,
            "palace_mode": "local",
            "solver_tol": 1.0e-8,
            "solver_maxits": 250,
        }
        simulation = PALACE_Capacitance_Simulation(
            name=run_root.name,
            sim_parent_directory=str(run_root.parent) + "/",
            mode="PC",
            meshing="GMSH",
            user_options=options,
            metal_design=design,
            create_files=True,
        )
        simulation.add_metallic(1)
        simulation.add_ground_plane()
        comp_names = list(design.components.keys()) if hasattr(design, "components") else []
        if comp_names:
            min_mesh = 12e-6 if self.transmon_type == "pocket" else 15e-6
            simulation.fine_mesh_components(
                comp_names,
                min_size=min_mesh,
                max_size=100e-6,
                taper_dist_min=10e-6,
                taper_dist_max=200e-6,
            )
        try:
            import gmsh
            if not gmsh.isInitialized():
                gmsh.initialize()
        except ImportError as exc:
            raise ImportError("gmsh is required for SQDMetal Palace meshing") from exc
        simulation.prepare_simulation()
        if gmsh.isInitialized():
            gmsh.finalize()
        simulation.run()
        if not self.retain_visualization:
            Path("temp.sh").unlink(missing_ok=True)

        result_file = Path(simulation._output_data_dir) / "terminal-C.csv"
        if not result_file.exists():
            raise FileNotFoundError(f"SQDMetal did not produce {result_file}")
        matrix = _read_terminal_capacitance(result_file)
        if not self.retain_visualization:
            shutil.rmtree(result_file.parent / "paraview", ignore_errors=True)
            for image_path in result_file.parent.glob("*.png"):
                image_path.unlink(missing_ok=True)
        return matrix

    def evaluate(self, design, params: np.ndarray, run_name: str) -> tuple[float, float]:
        """Run Palace and return measured ``(Ej_MHz, Ec_MHz)``."""
        matrix = self.run_capacitance_matrix(design, run_name)
        c_sigma = extract_transmon_c_sigma(matrix, transmon_type=self.transmon_type)
        if not np.isfinite(c_sigma) or c_sigma <= 0:
            raise ValueError(f"Invalid qubit self-capacitance in run '{run_name}': {c_sigma}")
        lj_val = float(params[3])
        if not np.isfinite(lj_val) or lj_val <= 0:
            raise ValueError("Josephson inductance must be positive and finite")
        ec_mhz = (E_CHARGE**2 / (2.0 * c_sigma * H_PLANCK)) * 1e-6
        ej_mhz = (PHI_0**2 / (4.0 * np.pi**2 * lj_val * H_PLANCK)) * 1e-6
        return float(ej_mhz), float(ec_mhz)


def extract_transmon_c_sigma(
    matrix: np.ndarray,
    transmon_type: str = "pocket",
) -> float:
    """Extract effective charging capacitance C_sigma from Maxwell capacitance matrix.

    Supports:
      - Floating transmons (``pocket``, ``circular``):
          - 3-terminal isolated: C_sigma = C_12 + (C_1g * C_2g) / (C_1g + C_2g)
          - (N+3)-terminal with N connection pads:
              C_1S = C_1g + sum_{j>=3} C_1j, C_2S = C_2g + sum_{j>=3} C_2j
              C_sigma = C_12 + (C_1S * C_2S) / (C_1S + C_2S)
      - Grounded transmons (``grounded`` / Xmon):
          - Terminal 0 is ground plane; Terminal 1 is the cross island;
            Terminals 2..N+1 (if any) are coupling claws/pads.
          - C_sigma = C_11 (total self-capacitance of the island to ground + couplers).
    """
    dim = matrix.shape[0]
    norm_type = normalize_transmon_type(transmon_type)

    if norm_type == "grounded":
        if dim >= 2 and matrix.shape[1] >= 2:
            # Terminal 0 is the ground plane; among metallic islands 1..dim-1,
            # the Xmon cross always has the largest self-capacitance C_ii, even when
            # extra coupling claws precede it in SQDMetal's polygon ordering.
            diag = np.abs(np.diag(matrix))
            island_idx = 1 + int(np.argmax(diag[1:]))
            c_self = float(diag[island_idx])
            if np.isfinite(c_self) and c_self > 0:
                return c_self
            return abs(float(matrix[0, 1]))
        return abs(float(matrix[0, 0]))

    if dim >= 3 and matrix.shape[1] >= 3:
        c12 = abs(float(matrix[1, 2]))
        # Sum of capacitances to ground (index 0) and any coupling pads (indices 3..dim-1)
        c1_s = abs(float(matrix[1, 0])) + sum(abs(float(matrix[1, j])) for j in range(3, dim))
        c2_s = abs(float(matrix[2, 0])) + sum(abs(float(matrix[2, j])) for j in range(3, dim))
        g_sum = c1_s + c2_s
        c_g_eff = (c1_s * c2_s) / g_sum if g_sum > 0 else 0.0
        c_sigma = c12 + c_g_eff
        if np.isfinite(c_sigma) and c_sigma > 0:
            return float(c_sigma)

    if dim == 2 and matrix.shape[1] == 2:
        c_mutual = abs(float(matrix[0, 1]))
        if c_mutual > 0:
            return c_mutual
        return abs(float(matrix[1, 1]))

    return abs(float(matrix[0, 0]))


def extract_transmon_hamiltonian_lom(
    matrix: np.ndarray,
    lj_val: float,
    n_connection_pads: int = 1,
    fr_ghz: float = 7.0,
    cj_f: float = 1e-15,
    transmon_type: str = "pocket",
) -> dict[str, Any]:
    """Extract Hamiltonian properties, coupling rates, dispersive shift, and Purcell T1."""
    try:
        from qiskit_metal.analyses.quantization.lumped_capacitive import (
            extract_transmon_coupled_Noscillator,
        )
    except ImportError as exc:
        raise ImportError("Qiskit Metal is required for LOM Hamiltonian extraction") from exc

    dim = matrix.shape[0]
    norm_type = normalize_transmon_type(transmon_type)
    if norm_type == "grounded":
        c_sigma = extract_transmon_c_sigma(matrix, transmon_type="grounded")
        ec_mhz = (E_CHARGE**2 / (2.0 * c_sigma * H_PLANCK)) * 1e-6
        ej_mhz = (PHI_0**2 / (4.0 * np.pi**2 * lj_val * H_PLANCK)) * 1e-6
        fq_ghz = (np.sqrt(8.0 * ej_mhz * ec_mhz) - ec_mhz) / 1000.0
        return {
            "fQ_GHz": float(fq_ghz),
            "EC_MHz": float(ec_mhz),
            "EJ_MHz": float(ej_mhz),
            "alpha_MHz": float(ec_mhz),
            "ratio": float(ej_mhz / max(1e-3, ec_mhz)),
            "C_sigma_fF": float(c_sigma * 1e15),
            "g_MHz": 0.0,
            "chi_MHz": 0.0,
            "dispersion_kHz": 0.0,
            "T1_us": 100.0,
        }

    if dim < n_connection_pads + 3:
        n_connection_pads = max(0, dim - 3)

    if n_connection_pads < 1:
        c_sigma = extract_transmon_c_sigma(matrix, transmon_type=norm_type)
        ec_mhz = (E_CHARGE**2 / (2.0 * c_sigma * H_PLANCK)) * 1e-6
        ej_mhz = (PHI_0**2 / (4.0 * np.pi**2 * lj_val * H_PLANCK)) * 1e-6
        fq_ghz = (np.sqrt(8.0 * ej_mhz * ec_mhz) - ec_mhz) / 1000.0
        return {
            "fQ_GHz": float(fq_ghz),
            "EC_MHz": float(ec_mhz),
            "EJ_MHz": float(ej_mhz),
            "alpha_MHz": float(ec_mhz),
            "ratio": float(ej_mhz / max(1e-3, ec_mhz)),
            "C_sigma_fF": float(c_sigma * 1e15),
            "g_MHz": 0.0,
            "chi_MHz": 0.0,
            "dispersion_kHz": 0.0,
            "T1_us": 100.0,
        }

    # Ic from linear Josephson inductance
    ic_val = float(PHI_0 / (2.0 * np.pi * lj_val))

    # Run Qiskit Metal's extract_transmon_coupled_Noscillator
    lom_res = extract_transmon_coupled_Noscillator(
        capMatrix=matrix,
        Ic=ic_val,
        CJ=cj_f,
        N=n_connection_pads,
        fb=[],
        fr=float(fr_ghz),
        print_info=False,
    )

    fq_ghz = float(lom_res.get("fQ", 5.0))
    ec_mhz = float(lom_res.get("EC", 300.0))
    ej_ghz = float(lom_res.get("EJ", 15.0))
    ej_mhz = ej_ghz * 1000.0
    alpha = abs(float(lom_res.get("alpha", ec_mhz)))
    disp = float(lom_res.get("dispersion", 0.1))

    gbus = lom_res.get("gbus", [10.0])
    g_mhz = float(gbus[0]) if hasattr(gbus, "__len__") else float(gbus)

    chibus = lom_res.get("chi_in_MHz", [1.0])
    chi_mhz = float(chibus[0]) if hasattr(chibus, "__len__") else float(chibus)

    from .inverse_design import compute_purcell_t1
    t1_us = compute_purcell_t1(fq_ghz, g_mhz, f_r_GHz=fr_ghz)
    c_sigma = extract_transmon_c_sigma(matrix, transmon_type=norm_type)

    return {
        "fQ_GHz": fq_ghz,
        "EC_MHz": ec_mhz,
        "EJ_MHz": ej_mhz,
        "alpha_MHz": alpha,
        "ratio": float(ej_mhz / max(1e-3, ec_mhz)),
        "C_sigma_fF": float(c_sigma * 1e15),
        "g_MHz": g_mhz,
        "chi_MHz": chi_mhz,
        "dispersion_kHz": disp,
        "T1_us": t1_us,
    }


def extract_patch_crosstalk_matrix(
    matrix: np.ndarray,
    *,
    num_qubits: int = 2,
) -> dict[str, Any]:
    """Summarize multi-qubit self-capacitances and inter-island mutual crosstalk from Palace terminal-C.

    Terminal 0 is the ground plane; terminals ``1..dim-1`` are metallic conductors on the die.
    """
    mat = np.asarray(matrix, dtype=float)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or mat.shape[0] < 3:
        raise ValueError(f"Expected >= 3x3 terminal capacitance matrix, got {mat.shape}")
    diag_fF = np.abs(np.diag(mat)[1:]) * 1e15
    off_abs_fF = np.abs(mat[1:, 1:]) * 1e15
    np.fill_diagonal(off_abs_fF, 0.0)
    # Identify dominant island conductors (top num_qubits islands or strongest mutual clusters)
    order = np.argsort(-diag_fF)
    primary_indices = order[:min(num_qubits, len(order))]
    max_cross_fF = float(np.max(off_abs_fF)) if off_abs_fF.size else 0.0
    # Pairwise parasitic coupling among non-ground islands excluding self-pads
    inter_qubit_fF = []
    for i_idx in range(len(primary_indices)):
        for j_idx in range(i_idx + 1, len(primary_indices)):
            u = int(primary_indices[i_idx])
            v = int(primary_indices[j_idx])
            inter_qubit_fF.append(float(off_abs_fF[u, v]))
    return {
        "matrix_dim": int(mat.shape[0]),
        "ground_cap_fF": float(abs(mat[0, 0]) * 1e15),
        "island_self_caps_fF": [float(diag_fF[idx]) for idx in primary_indices],
        "max_inter_conductor_fF": max_cross_fF,
        "primary_inter_qubit_crosstalk_fF": inter_qubit_fF,
    }


def _read_terminal_capacitance(path: Path) -> np.ndarray:
    """Read SQDMetal's terminal-C.csv, whose first column is the row index."""
    frame = pd.read_csv(path, index_col=0)
    values = frame.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if values.ndim != 2 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError(f"No finite capacitance matrix found in {path}")
    if values.shape[0] != values.shape[1]:
        raise ValueError(f"Capacitance matrix in {path} is not square: {values.shape}")
    return values
