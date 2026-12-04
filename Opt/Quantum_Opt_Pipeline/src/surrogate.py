from pathlib import Path
import copy
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


try:
    import physicsnemo
except ImportError as exc:
    physicsnemo = None
    _PHYSICSNEMO_IMPORT_ERROR = exc
else:
    _PHYSICSNEMO_IMPORT_ERROR = None


_PhysicsNeMoModule = physicsnemo.Module if physicsnemo is not None else nn.Module


class MeshGraphNet(_PhysicsNeMoModule):
    """
    MeshGraphNet-style surrogate for compact geometry graphs.

    The project's design data is parameter-vector based, so this converts each
    scalar parameter into a node in a tiny ring graph. That preserves the current
    CSV-based API while moving the surrogate to a mesh-graph formulation.
    """

    def __init__(
        self,
        in_features: int = 4,
        out_features: int = 2,
        hidden_dim: int = 64,
        n_layers: int = 3,
        dropout_rate: float = 0.1,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.dropout_rate = dropout_rate
        self.node_encoder = nn.Linear(2, hidden_dim)
        self.edge_encoder = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.node_update = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, out_features),
        )

    def _to_graph(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        if x.dim() != 2:
            raise ValueError(f"Expected graph tensor with shape (batch, features), got {tuple(x.shape)}")

        batch_size, n_features = x.shape
        if n_features == 0:
            raise ValueError("Graph node feature dimension cannot be zero")

        node_ids = torch.arange(n_features, dtype=x.dtype, device=x.device)
        node_ids = (node_ids / max(n_features - 1, 1)).view(1, n_features, 1)
        graph_x = torch.cat([x.unsqueeze(-1), node_ids.expand(batch_size, -1, -1)], dim=-1)
        edge_src = []
        edge_dst = []
        n_nodes = n_features
        if n_nodes == 10:
            # Domain-specific physical electromagnetic relationship graph across 10 quantum chip parameters:
            # 0: pad_width, 1: pad_height, 2: pad_gap, 3: lj/conn, 4: chip_thickness,
            # 5: pocket_width, 6: pocket_height, 7: resonator_width, 8: resonator_height, 9: resonator_gap
            physical_edges = [
                # 1. Transmon pad internal area & junction
                (0, 1), (0, 3), (1, 3),
                # 2. Transmon pad to ground pocket gap
                (0, 2), (1, 2),
                # 3. Substrate thickness to conducting pads & pocket
                (4, 0), (4, 1), (4, 5), (4, 6), (4, 7), (4, 8),
                # 4. Pocket enclosure cavity bounds
                (5, 6), (5, 0), (6, 1), (5, 2), (6, 2),
                # 5. Readout resonator coupler pad geometry & fringe
                (7, 8), (7, 9), (8, 9),
                # 6. Readout coupler to transmon inter-pad capacitive coupling (C_readout)
                (7, 0), (8, 1), (9, 2),
                # 7. Readout coupler to pocket cavity clearance
                (7, 5), (8, 6),
            ]
            for u, v in physical_edges:
                edge_src.extend([u, v])
                edge_dst.extend([v, u])
        elif n_nodes in (3, 4):
            # Dense geometric & coupler interaction graph (K_3 / K_4):
            # Every electrode geometry parameter exchanges messages with gap and coupler degree.
            for i in range(n_nodes):
                for j in range(i + 1, n_nodes):
                    edge_src.extend([i, j])
                    edge_dst.extend([j, i])
        elif n_nodes in (9, 11):
            # Extended multi-component electromagnetic graph with Lj stripped (9) + optional coupler degree (node 10)
            physical_edges = [
                (0, 1), (0, 2), (1, 2),
                (3, 0), (3, 1), (3, 4), (3, 5), (3, 6), (3, 7),
                (4, 5), (4, 0), (5, 1), (4, 2), (5, 2),
                (6, 7), (6, 8), (7, 8),
                (6, 0), (7, 1), (8, 2),
                (6, 4), (7, 5),
            ]
            if n_nodes == 11:
                # Connect node 9 (final geom/coupler) and node 10 (num_connections) to primary pads & couplers
                physical_edges.extend([(9, 6), (9, 7), (9, 8), (10, 0), (10, 1), (10, 2), (10, 6), (10, 7)])
            for u, v in physical_edges:
                if u < n_nodes and v < n_nodes:
                    edge_src.extend([u, v])
                    edge_dst.extend([v, u])
        else:
            # Bidirectional ring topology for generic feature counts
            for i in range(n_nodes):
                j = (i + 1) % n_nodes
                edge_src.extend([i, j])
                edge_dst.extend([j, i])
        edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long, device=x.device)
        return graph_x, edge_index

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        graph_x, edge_index = self._to_graph(x)
        node_states = self.node_encoder(graph_x)

        for _ in range(self.n_layers):
            message_buffer = torch.zeros_like(node_states)
            for edge_idx in range(edge_index.shape[1]):
                src = int(edge_index[0, edge_idx].item())
                dst = int(edge_index[1, edge_idx].item())
                aggregated = torch.cat([node_states[:, src, :], node_states[:, dst, :]], dim=-1)
                message = self.edge_encoder(aggregated)
                message_buffer[:, dst, :] = message_buffer[:, dst, :] + message

            node_update_input = torch.cat([node_states, message_buffer], dim=-1)
            node_states = self.node_update(node_update_input)
            node_states = F.silu(node_states)

        graph_embedding = node_states.mean(dim=1)
        return self.readout(graph_embedding)


QuantumSurrogateNet = MeshGraphNet


def random_seed() -> int:
    """Return a fresh process seed from NumPy's entropy source."""
    return int(np.random.SeedSequence().generate_state(1)[0])


_E_CHARGE = 1.602176634e-19
_H_PLANCK = 6.62607015e-34
_PHI_0 = 2.067833848e-15


def deduplicate_samples(
    x: np.ndarray,
    y: np.ndarray,
    rel_tol: float = 1e-4,
    connections: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Remove duplicate parameter rows within relative tolerance across normalized coordinates.
    Preserves the order of first occurrences. When ``connections`` is provided,
    coupler degree is included in uniqueness checks and returned as a third element.
    """
    if len(x) <= 1:
        return (x, y, connections) if connections is not None else (x, y)
    feat = np.column_stack([x, np.asarray(connections, dtype=np.float64)]) if connections is not None else x
    mins = np.min(feat, axis=0)
    maxs = np.max(feat, axis=0)
    ranges = np.where(maxs > mins, maxs - mins, 1.0)
    x_norm = (feat - mins) / ranges

    keep_indices = []
    for i in range(len(feat)):
        if not keep_indices:
            keep_indices.append(i)
            continue
        prev_norm = x_norm[keep_indices]
        dists = np.max(np.abs(prev_norm - x_norm[i]), axis=1)
        if np.all(dists > rel_tol):
            keep_indices.append(i)

    if connections is not None:
        return x[keep_indices], y[keep_indices], connections[keep_indices]
    return x[keep_indices], y[keep_indices]


def _default_connection_count_for_type(transmon_type: str) -> int:
    norm = str(transmon_type or "pocket").strip().lower()
    if norm == "grounded":
        return 2
    return 1


def find_sample_logs(
    search_roots: list[str | Path] | None = None,
    exclude_paths: list[str | Path] | None = None,
    n_features: int = 4,
) -> list[Path]:
    """
    Search directories for CSV files containing valid transmon measurements.
    """
    if search_roots is None:
        search_roots = [
            Path("."),
            Path("results"),
            Path("training_run"),
            Path("data"),
        ]

    exclude_resolved = set()
    if exclude_paths:
        for ep in exclude_paths:
            try:
                exclude_resolved.add(Path(ep).resolve())
            except Exception:
                pass

    expected_cols = [f"param_{i}" for i in range(n_features)] + ["Ej_MHz", "Ec_MHz"]
    found_logs: list[Path] = []
    seen_paths = set()

    for root_item in search_roots:
        root_path = Path(root_item)
        if not root_path.exists():
            continue
        candidates = []
        if root_path.is_file() and root_path.suffix.lower() == ".csv":
            candidates = [root_path]
        elif root_path.is_dir():
            candidates = list(root_path.glob("**/active_learning_log.csv")) + list(
                root_path.glob("**/*_samples.csv")
            )

        for cand in candidates:
            try:
                resolved = cand.resolve()
            except Exception:
                continue
            if resolved in exclude_resolved or resolved in seen_paths:
                continue
            seen_paths.add(resolved)
            try:
                header_line = pd.read_csv(cand, nrows=0)
                cols = [c for c in header_line.columns if c not in ("split", "num_connections")]
                if cols == expected_cols:
                    found_logs.append(cand)
            except Exception:
                continue

    return sorted(found_logs)


class PhysicsNeMoSurrogate:
    """
    Surrogate management class handling:
      1. Dynamic hardware acceleration (MPS, CUDA, or CPU)
      2. Persistent dataset logging to CSV
    3. PhysicsNeMo checkpointing and backpropagation training
      4. Monte Carlo Dropout for epistemic uncertainty estimation
    """
    TARGET_TRANSFORM = "log_ej_v1"
    INPUT_TRANSFORM = "log_lj_v1"
    MODEL_VERSION = "capacitance_c_sigma_v3"
    LEGACY_MODEL_VERSION = "typed_parameter_nodes_dropout_v2"

    def __init__(
        self,
        n_features: int,
        data_log_path: str | Path | list[str | Path] = "training_data/active_learning_log.csv",
        checkpoint_path: str | None = None,
        extra_data_logs: list[str | Path] | None = None,
        transmon_type: str = "pocket",
        prediction_mode: str | None = None,
        connection_conditioned: bool = True,
        default_num_connections: int | None = None,
        store_connections: bool = False,
    ):
        self.n_features = n_features
        self.transmon_type = str(transmon_type or "pocket").strip().lower()
        self._explicit_prediction_mode = prediction_mode is not None
        self.prediction_mode = str(prediction_mode or "capacitance").strip().lower()
        if self.prediction_mode not in ("capacitance", "direct"):
            raise ValueError(f"Unsupported prediction_mode '{prediction_mode}'; expected 'capacitance' or 'direct'")
        self.connection_conditioned = bool(connection_conditioned and self.prediction_mode == "capacitance")
        self.default_num_connections = (
            int(default_num_connections)
            if default_num_connections is not None
            else _default_connection_count_for_type(self.transmon_type)
        )
        self.store_connections = bool(store_connections)
        self._has_connection_column = False

        if isinstance(data_log_path, (list, tuple)):
            self.data_log_path = Path(data_log_path[0])
            self._initial_logs = [Path(p) for p in data_log_path]
        else:
            self.data_log_path = Path(data_log_path)
            self._initial_logs = [self.data_log_path]
        if extra_data_logs:
            self._initial_logs.extend([Path(p) for p in extra_data_logs])

        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else (
            self.data_log_path.parent / "checkpoints" / "nemo_surrogate.mdlus"
        )
        self.optimizer_state_path = self.checkpoint_path.with_suffix(".state.pt")
        self.evaluation_path = self.checkpoint_path.with_suffix(".evaluation.json")

        if physicsnemo is None:
            raise ImportError(
                "NVIDIA PhysicsNeMo is required for the surrogate. Install "
                "nvidia-physicsnemo before starting optimization."
            ) from _PHYSICSNEMO_IMPORT_ERROR

        # 1. Device Selection: Apple Silicon MPS -> NVIDIA CUDA -> CPU
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

        if self.prediction_mode == "capacitance":
            base_geom = max(1, n_features - 1) if n_features >= 4 else n_features
            self.geom_dim = base_geom + (1 if self.connection_conditioned else 0)
            self.out_dim = 1
        else:
            self.geom_dim = n_features
            self.out_dim = 2

        self.model = QuantumSurrogateNet(
            in_features=self.geom_dim, out_features=self.out_dim
        ).to(self.device)
        self.optimizer = optim.AdamW(self.model.parameters(), lr=1e-3, weight_decay=1e-4)
        self.criterion = nn.MSELoss()

        self.is_trained = False
        self.last_evaluation = None
        self.X_train = np.empty((0, n_features), dtype=np.float64)
        self.Y_train = np.empty((0, 2), dtype=np.float64)
        self.connections_train = np.empty((0,), dtype=np.float64)

        # Normalization bounds placeholders
        self.x_min = None
        self.x_max = None
        self.y_min = None
        self.y_max = None

        self._init_data_log()
        self._load_data_log()
        if len(self._initial_logs) > 1:
            self.load_additional_samples(self._initial_logs[1:], deduplicate=True)
        self._load_checkpoint()
        if self.evaluation_path.exists():
            try:
                self.last_evaluation = json.loads(
                    self.evaluation_path.read_text(encoding="utf-8")
                )
            except (OSError, json.JSONDecodeError) as exc:
                raise RuntimeError(
                    f"Unable to load surrogate evaluation {self.evaluation_path}: {exc}"
                ) from exc

    def _init_data_log(self) -> None:
        """Creates the training CSV file with appropriate column headers if missing."""
        self.data_log_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.data_log_path.exists():
            headers = [f"param_{i}" for i in range(self.n_features)] + ["Ej_MHz", "Ec_MHz"]
            if self.store_connections:
                headers.append("num_connections")
                self._has_connection_column = True
            df = pd.DataFrame(columns=headers)
            df.to_csv(self.data_log_path, index=False)

    def _load_data_log(self) -> None:
        """Restore valid Palace samples before the first prediction."""
        try:
            df = pd.read_csv(self.data_log_path)
            param_cols = [c for c in df.columns if c.startswith("param_")]
            n_data_features = len(param_cols)
            if "Ej_MHz" not in df.columns or "Ec_MHz" not in df.columns:
                raise ValueError(f"Missing Ej_MHz or Ec_MHz in {self.data_log_path}")

            values_x = df[param_cols].to_numpy(dtype=np.float64)
            values_y = df[["Ej_MHz", "Ec_MHz"]].to_numpy(dtype=np.float64)
            if "num_connections" in df.columns:
                self._has_connection_column = True
                values_c = df["num_connections"].to_numpy(dtype=np.float64)
            else:
                values_c = np.full(len(values_x), float(self.default_num_connections), dtype=np.float64)

            # Adapt 4-parameter legacy dataset to 10-parameter extended model by padding nominal fixed values
            if n_data_features == 4 and self.n_features == 10:
                nominals = np.array([750.0, 1200.0, 650.0, 125.0, 30.0, 15.0], dtype=np.float64)
                padded_x = np.tile(nominals, (len(values_x), 1))
                values_x = np.column_stack([values_x, padded_x])
            elif n_data_features != self.n_features:
                raise ValueError(f"expected {self.n_features} parameter columns, found {n_data_features} in {self.data_log_path}")

            valid_mask = (
                np.all(np.isfinite(values_x), axis=1)
                & np.all(np.isfinite(values_y), axis=1)
                & np.isfinite(values_c)
            )
            if np.any(valid_mask):
                self.X_train = values_x[valid_mask]
                self.Y_train = values_y[valid_mask]
                self.connections_train = values_c[valid_mask]
        except (OSError, ValueError, TypeError) as exc:
            raise RuntimeError(f"Unable to load surrogate data from {self.data_log_path}: {exc}") from exc

    def _load_checkpoint(self) -> None:
        """Resume a compatible model (v3 capacitance or v2 legacy); CSV remains sample source."""
        if not self.checkpoint_path.exists():
            return
        try:
            if not self.optimizer_state_path.exists():
                return
            checkpoint = torch.load(
                self.optimizer_state_path,
                map_location="cpu",
                weights_only=False,
            )
            ckpt_version = checkpoint.get("model_version")
            if (
                checkpoint.get("target_transform") != self.TARGET_TRANSFORM
                or checkpoint.get("input_transform") != self.INPUT_TRANSFORM
                or ckpt_version not in (self.MODEL_VERSION, self.LEGACY_MODEL_VERSION)
            ):
                return
            ckpt_type = str(checkpoint.get("transmon_type", "pocket")).strip().lower()
            if ckpt_type != self.transmon_type:
                return
            if checkpoint.get("n_features") != self.n_features:
                return

            if ckpt_version == self.LEGACY_MODEL_VERSION:
                if self._explicit_prediction_mode and self.prediction_mode != "direct":
                    return
                # Re-configure cleanly to load legacy 2-output direct v2 checkpoints
                self.prediction_mode = "direct"
                self.connection_conditioned = False
                self.geom_dim = self.n_features
                self.out_dim = 2
                self.model = QuantumSurrogateNet(
                    in_features=self.geom_dim, out_features=self.out_dim
                )
            else:
                self.prediction_mode = str(checkpoint.get("prediction_mode", "capacitance"))
                self.connection_conditioned = bool(checkpoint.get("connection_conditioned", True))
                if checkpoint.get("default_num_connections") is not None:
                    self.default_num_connections = int(checkpoint["default_num_connections"])

            self.model.load(self.checkpoint_path, map_location="cpu")
            self.model.to(self.device)
            self.optimizer = optim.AdamW(self.model.parameters(), lr=1e-3, weight_decay=1e-4)
            self.optimizer.load_state_dict(checkpoint["optimizer_state"])
            for state in self.optimizer.state.values():
                for k, v in state.items():
                    if isinstance(v, torch.Tensor):
                        state[k] = v.to(self.device)
            self.x_min = np.asarray(checkpoint["x_min"], dtype=np.float64)
            self.x_max = np.asarray(checkpoint["x_max"], dtype=np.float64)
            self.y_min = np.asarray(checkpoint["y_min"], dtype=np.float64)
            self.y_max = np.asarray(checkpoint["y_max"], dtype=np.float64)
            self.is_trained = bool(checkpoint.get("is_trained", False)) and (
                len(self.X_train) >= 5 or self.x_min is not None
            )
        except (OSError, KeyError, RuntimeError, ValueError, TypeError) as exc:
            raise RuntimeError(f"Unable to load surrogate checkpoint {self.checkpoint_path}: {exc}") from exc

    def _save_checkpoint(self) -> None:
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save(self.checkpoint_path)
        active_version = (
            self.MODEL_VERSION if self.prediction_mode == "capacitance" else self.LEGACY_MODEL_VERSION
        )
        torch.save({
            "n_features": self.n_features,
            "geom_dim": self.geom_dim,
            "out_dim": self.out_dim,
            "transmon_type": self.transmon_type,
            "prediction_mode": self.prediction_mode,
            "connection_conditioned": self.connection_conditioned,
            "default_num_connections": self.default_num_connections,
            "optimizer_state": self.optimizer.state_dict(),
            "x_min": self.x_min,
            "x_max": self.x_max,
            "y_min": self.y_min,
            "y_max": self.y_max,
            "is_trained": self.is_trained,
            "target_transform": self.TARGET_TRANSFORM,
            "input_transform": self.INPUT_TRANSFORM,
            "model_version": active_version,
        }, self.optimizer_state_path)
        if self.last_evaluation is not None:
            self.evaluation_path.write_text(
                json.dumps(self.last_evaluation, indent=2), encoding="utf-8"
            )

    def log_and_append_sample(
        self,
        x: np.ndarray,
        y: list[float] | np.ndarray,
        num_connections: int | None = None,
    ) -> None:
        """
        Saves a validated Palace simulation result to in-memory buffers
        and appends it to the disk log for persistence across sessions.
        """
        x_reshaped = np.array(x, dtype=np.float64).reshape(1, -1)
        y_reshaped = np.array(y, dtype=np.float64).reshape(1, -1)
        if x_reshaped.shape[1] != self.n_features or y_reshaped.shape[1] != 2:
            raise ValueError("surrogate samples must have n_features inputs and two targets")
        if not np.all(np.isfinite(x_reshaped)) or not np.all(np.isfinite(y_reshaped)):
            raise ValueError("surrogate samples must contain only finite values")

        conn_val = float(
            num_connections if num_connections is not None else self.default_num_connections
        )
        conn_arr = np.array([conn_val], dtype=np.float64)

        self.X_train = np.vstack([self.X_train, x_reshaped]) if self.X_train.size else x_reshaped
        self.Y_train = np.vstack([self.Y_train, y_reshaped]) if self.Y_train.size else y_reshaped
        self.connections_train = (
            np.concatenate([self.connections_train, conn_arr])
            if self.connections_train.size
            else conn_arr
        )

        if self._has_connection_column or self.store_connections:
            record = np.hstack([x_reshaped, y_reshaped, conn_arr.reshape(1, 1)])
        else:
            record = np.hstack([x_reshaped, y_reshaped])
        df = pd.DataFrame(record)
        df.to_csv(self.data_log_path, mode="a", header=False, index=False)

    def load_additional_samples(
        self,
        paths: list[str | Path] | str | Path,
        deduplicate: bool = True,
        rel_tol: float = 1e-4,
    ) -> int:
        """
        Loads additional samples from one or more CSV files or directories,
        merges them into self.X_train, self.Y_train, and self.connections_train,
        and optionally deduplicates. Returns the number of newly added samples.
        """
        if isinstance(paths, (str, Path)):
            paths = [paths]

        all_new_x = []
        all_new_y = []
        all_new_c = []
        expected_cols = [f"param_{i}" for i in range(self.n_features)] + ["Ej_MHz", "Ec_MHz"]

        for item in paths:
            csv_files = []
            p = Path(item)
            if not p.exists():
                continue
            if p.is_file():
                csv_files.append(p)
            elif p.is_dir():
                csv_files.extend(sorted(p.glob("**/active_learning_log.csv")))
                csv_files.extend(sorted(p.glob("**/*_samples.csv")))

            for csv_path in csv_files:
                try:
                    if self.data_log_path.exists() and csv_path.resolve() == self.data_log_path.resolve() and self.X_train.size:
                        continue
                except Exception:
                    pass
                try:
                    df = pd.read_csv(csv_path)
                    if "split" in df.columns:
                        df = df.drop(columns=["split"])
                    has_conn = "num_connections" in df.columns
                    conn_series = None
                    if has_conn:
                        conn_series = df["num_connections"].to_numpy(dtype=np.float64)
                        df_core = df.drop(columns=["num_connections"])
                    else:
                        df_core = df
                    if list(df_core.columns) != expected_cols:
                        continue
                    vals = df_core.to_numpy(dtype=np.float64)
                    if conn_series is None:
                        conn_series = np.full(len(vals), float(self.default_num_connections), dtype=np.float64)
                    mask = np.all(np.isfinite(vals), axis=1) & np.isfinite(conn_series)
                    if np.any(mask):
                        vals = vals[mask]
                        conn_series = conn_series[mask]
                        all_new_x.append(vals[:, :self.n_features])
                        all_new_y.append(vals[:, self.n_features:])
                        all_new_c.append(conn_series)
                except Exception:
                    continue

        if not all_new_x:
            return 0

        initial_count = len(self.X_train)
        combined_x = np.vstack([self.X_train] + all_new_x) if self.X_train.size else np.vstack(all_new_x)
        combined_y = np.vstack([self.Y_train] + all_new_y) if self.Y_train.size else np.vstack(all_new_y)
        base_c = (
            self.connections_train
            if self.connections_train.size == len(self.X_train)
            else np.full(len(self.X_train), float(self.default_num_connections), dtype=np.float64)
        )
        combined_c = np.concatenate([base_c] + all_new_c) if self.X_train.size else np.concatenate(all_new_c)

        if deduplicate:
            combined_x, combined_y, combined_c = deduplicate_samples(
                combined_x, combined_y, rel_tol=rel_tol, connections=combined_c
            )

        self.X_train = combined_x
        self.Y_train = combined_y
        self.connections_train = combined_c
        return len(self.X_train) - initial_count

    def save_training_data(
        self,
        output_path: str | Path | None = None,
        include_connections: bool | None = None,
    ) -> Path:
        """Export current X_train and Y_train (and optional num_connections) to a CSV."""
        target = Path(output_path) if output_path else self.data_log_path
        target.parent.mkdir(parents=True, exist_ok=True)
        write_conn = (
            bool(include_connections)
            if include_connections is not None
            else (self._has_connection_column or self.store_connections)
        )
        headers = [f"param_{i}" for i in range(self.n_features)] + ["Ej_MHz", "Ec_MHz"]
        if write_conn:
            headers.append("num_connections")
        if self.X_train.size and self.Y_train.size:
            if write_conn:
                c_col = (
                    self.connections_train
                    if len(self.connections_train) == len(self.X_train)
                    else np.full(len(self.X_train), float(self.default_num_connections), dtype=np.float64)
                ).reshape(-1, 1)
                data = np.hstack([self.X_train, self.Y_train, c_col])
            else:
                data = np.hstack([self.X_train, self.Y_train])
            df = pd.DataFrame(data, columns=headers)
        else:
            df = pd.DataFrame(columns=headers)
        df.to_csv(target, index=False)
        return target

    @staticmethod
    def _lj_to_ej_mhz(lj: np.ndarray) -> np.ndarray:
        """Compute exact Josephson energy Ej (MHz) analytically from linear inductance Lj (H)."""
        lj_arr = np.maximum(np.asarray(lj, dtype=np.float64), 1e-15)
        return (_PHI_0**2 / (4.0 * np.pi**2 * lj_arr * _H_PLANCK)) * 1e-6

    @staticmethod
    def _ec_mhz_to_c_sigma_ff(ec_mhz: np.ndarray) -> np.ndarray:
        """Convert charging energy Ec (MHz) to effective shunt capacitance C_sigma (fF)."""
        ec_arr = np.maximum(np.asarray(ec_mhz, dtype=np.float64), 1e-6)
        return (_E_CHARGE**2 / (2.0 * ec_arr * 1e6 * _H_PLANCK)) * 1e15

    @staticmethod
    def _c_sigma_ff_to_ec_mhz(c_ff: np.ndarray) -> np.ndarray:
        """Convert effective shunt capacitance C_sigma (fF) to charging energy Ec (MHz)."""
        c_arr = np.maximum(np.asarray(c_ff, dtype=np.float64), 1e-6)
        return (_E_CHARGE**2 / (2.0 * c_arr * 1e-15 * _H_PLANCK)) * 1e-6

    def _build_model_inputs(
        self,
        X: np.ndarray,
        num_connections: np.ndarray | int | None = None,
    ) -> np.ndarray:
        """Build normalized-space input features for GNN forward/train calls."""
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if self.prediction_mode == "direct":
            return self._transform_inputs(arr)

        if arr.shape[1] >= 4:
            geom = np.delete(arr, 3, axis=1)
        else:
            geom = arr.copy()
        if self.connection_conditioned:
            if num_connections is None:
                c_vec = np.full(len(geom), float(self.default_num_connections), dtype=np.float64)
            elif np.ndim(num_connections) == 0:
                c_vec = np.full(len(geom), float(num_connections), dtype=np.float64)
            else:
                c_vec = np.asarray(num_connections, dtype=np.float64).reshape(-1)
                if len(c_vec) != len(geom):
                    raise ValueError(
                        f"num_connections length ({len(c_vec)}) must match batch size ({len(geom)})"
                    )
            return np.column_stack([geom, c_vec])
        return geom

    def _build_model_targets(self, Y: np.ndarray) -> np.ndarray:
        """Build target tensor array (ln(C_sigma_fF) for capacitance mode, [ln(Ej), Ec] for direct)."""
        arr = np.asarray(Y, dtype=np.float64)
        if self.prediction_mode == "direct":
            return self._transform_targets(arr)
        c_ff = self._ec_mhz_to_c_sigma_ff(arr[:, 1])
        return np.log(c_ff).reshape(-1, 1)

    def _decode_raw_predictions(
        self,
        raw_norm: np.ndarray,
        X: np.ndarray,
    ) -> np.ndarray:
        """Convert normalized GNN output back into [Ej_MHz, Ec_MHz]."""
        unnorm = raw_norm * (self.y_max - self.y_min) + self.y_min
        if self.prediction_mode == "direct":
            return self._inverse_transform_targets(unnorm)
        c_ff = np.exp(np.clip(unnorm[:, 0], -5.0, 15.0))
        ec_pred = self._c_sigma_ff_to_ec_mhz(c_ff)
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        if X_arr.shape[1] >= 4:
            ej_pred = self._lj_to_ej_mhz(X_arr[:, 3])
        else:
            ej_pred = np.full(len(ec_pred), 18000.0, dtype=np.float64)
        return np.column_stack([ej_pred, ec_pred])

    def _train_arrays(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        epochs: int,
        validation_X: np.ndarray | None = None,
        validation_Y: np.ndarray | None = None,
        patience: int = 200,
        connections: np.ndarray | None = None,
        validation_connections: np.ndarray | None = None,
    ) -> int:
        x_transformed = self._build_model_inputs(X, num_connections=connections)
        x_norm = (x_transformed - self.x_min) / (self.x_max - self.x_min)
        y_transformed = self._build_model_targets(Y)
        y_norm = (y_transformed - self.y_min) / (self.y_max - self.y_min)
        x_tensor = torch.tensor(x_norm, dtype=torch.float32).to(self.device)
        y_tensor = torch.tensor(y_norm, dtype=torch.float32).to(self.device)
        validation_tensor = None
        validation_target = None
        if validation_X is not None and validation_Y is not None:
            validation_transformed = self._build_model_inputs(
                validation_X, num_connections=validation_connections
            )
            validation_tensor = torch.tensor(
                (validation_transformed - self.x_min) / (self.x_max - self.x_min),
                dtype=torch.float32,
            ).to(self.device)
            validation_target = torch.tensor(
                (self._build_model_targets(validation_Y) - self.y_min)
                / (self.y_max - self.y_min),
                dtype=torch.float32,
            ).to(self.device)

        self.model.train()
        best_state = None
        best_loss = float("inf")
        stale_epochs = 0
        epochs_run = 0
        for _ in range(epochs):
            self.optimizer.zero_grad()
            preds = self.model(x_tensor)
            loss = self.criterion(preds, y_tensor)
            loss.backward()
            self.optimizer.step()
            epochs_run += 1
            if validation_tensor is not None:
                self.model.eval()
                with torch.no_grad():
                    validation_loss = float(
                        self.criterion(
                            self.model(validation_tensor), validation_target
                        ).item()
                    )
                self.model.train()
                if validation_loss < best_loss - 1e-7:
                    best_loss = validation_loss
                    best_state = copy.deepcopy(self.model.state_dict())
                    stale_epochs = 0
                else:
                    stale_epochs += 1
                    if stale_epochs >= patience:
                        break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return epochs_run

    @staticmethod
    def _transform_inputs(X: np.ndarray) -> np.ndarray:
        transformed = np.asarray(X, dtype=np.float64).copy()
        if np.any(transformed[:, 3] <= 0):
            raise ValueError("lj inputs must be positive for log-space features")
        transformed[:, 3] = np.log(transformed[:, 3])
        return transformed

    @staticmethod
    def _transform_targets(Y: np.ndarray) -> np.ndarray:
        transformed = np.asarray(Y, dtype=np.float64).copy()
        if np.any(transformed[:, 0] <= 0):
            raise ValueError("Ej targets must be positive for log-space training")
        transformed[:, 0] = np.log(transformed[:, 0])
        return transformed

    @staticmethod
    def _inverse_transform_targets(Y: np.ndarray) -> np.ndarray:
        restored = np.asarray(Y, dtype=np.float64).copy()
        restored[:, 0] = np.exp(restored[:, 0])
        return restored

    def _score(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        target_thresholds: np.ndarray,
        accuracy_tolerance_percent: float,
        connections: np.ndarray | None = None,
    ) -> dict[str, float]:
        x_transformed = self._build_model_inputs(X, num_connections=connections)
        x_norm = (x_transformed - self.x_min) / (self.x_max - self.x_min)
        self.model.eval()
        with torch.no_grad():
            raw_norm = self.model(
                torch.tensor(x_norm, dtype=torch.float32).to(self.device)
            ).cpu().numpy()
        predictions = self._decode_raw_predictions(raw_norm, X)
        errors = predictions - Y
        absolute_errors = np.abs(errors)
        relative_errors = absolute_errors / np.maximum(np.abs(Y), 1e-8)
        metrics = {
            "mse": float(np.mean(errors ** 2)),
            "rmse": float(np.sqrt(np.mean(errors ** 2))),
            "mae": float(np.mean(absolute_errors)),
            "ej_mae_mhz": float(np.mean(absolute_errors[:, 0])),
            "ec_mae_mhz": float(np.mean(absolute_errors[:, 1])),
            "ej_accuracy_percent": float(
                np.mean(relative_errors[:, 0] <= accuracy_tolerance_percent / 100) * 100
            ),
            "ec_accuracy_percent": float(
                np.mean(relative_errors[:, 1] <= accuracy_tolerance_percent / 100) * 100
            ),
        }
        for index, name in enumerate(("ej", "ec")):
            actual_positive = Y[:, index] >= target_thresholds[index]
            predicted_positive = predictions[:, index] >= target_thresholds[index]
            true_positive = np.sum(actual_positive & predicted_positive)
            false_positive = np.sum(~actual_positive & predicted_positive)
            false_negative = np.sum(actual_positive & ~predicted_positive)
            precision = true_positive / max(true_positive + false_positive, 1)
            recall = true_positive / max(true_positive + false_negative, 1)
            metrics[f"{name}_precision"] = float(precision)
            metrics[f"{name}_recall"] = float(recall)
            metrics[f"{name}_f1"] = float(
                2 * precision * recall / max(precision + recall, 1e-12)
            )
        return metrics

    def fit(
        self,
        epochs: int = 150,
        validation_split: float = 0.2,
        evaluation_seed: int | None = None,
        accuracy_tolerance_percent: float = 5.0,
        target_thresholds: tuple[float, float] | None = None,
        early_stopping_patience: int = 200,
    ) -> dict:
        """
        Normalizes dataset inputs/targets and trains the neural network.
        Requires at least 5 simulation points to avoid overfitting trivial solutions.
        """
        if len(self.X_train) < 5:
            return {"status": "insufficient_data", "sample_count": len(self.X_train)}

        if not 0 <= validation_split < 1:
            raise ValueError("validation_split must be between 0 and 1")
        if epochs < 1:
            raise ValueError("epochs must be at least 1")
        if accuracy_tolerance_percent <= 0:
            raise ValueError("accuracy_tolerance_percent must be greater than 0")
        if early_stopping_patience < 1:
            raise ValueError("early_stopping_patience must be positive")

        sample_count = len(self.X_train)
        conn_all = (
            self.connections_train
            if len(self.connections_train) == sample_count
            else np.full(sample_count, float(self.default_num_connections), dtype=np.float64)
        )

        validation_count = int(sample_count * validation_split)
        if validation_split and validation_count == 0:
            validation_count = 1
        if sample_count - validation_count < 2:
            raise ValueError("validation_split leaves fewer than 2 training samples")

        indices = np.random.default_rng(evaluation_seed).permutation(sample_count)
        validation_indices = indices[:validation_count]
        training_indices = indices[validation_count:]

        fit_X = self.X_train[training_indices]
        fit_Y = self.Y_train[training_indices]
        fit_C = conn_all[training_indices]
        thresholds = np.asarray(
            target_thresholds if target_thresholds is not None else np.median(fit_Y, axis=0),
            dtype=np.float64,
        )
        if thresholds.shape != (2,) or not np.all(np.isfinite(thresholds)):
            raise ValueError("target_thresholds must contain two finite values")

        transformed_fit_X = self._build_model_inputs(fit_X, num_connections=fit_C)
        self.x_min = transformed_fit_X.min(axis=0)
        raw_x_range = transformed_fit_X.max(axis=0) - self.x_min
        self.x_max = self.x_min + np.where(raw_x_range > 1e-8, raw_x_range, 1.0)

        transformed_fit_Y = self._build_model_targets(fit_Y)
        self.y_min = transformed_fit_Y.min(axis=0)
        raw_y_range = transformed_fit_Y.max(axis=0) - self.y_min
        self.y_max = self.y_min + np.where(raw_y_range > 1e-8, raw_y_range, 1.0)

        epochs_run = self._train_arrays(
            fit_X,
            fit_Y,
            epochs,
            validation_X=self.X_train[validation_indices] if validation_count else None,
            validation_Y=self.Y_train[validation_indices] if validation_count else None,
            patience=early_stopping_patience,
            connections=fit_C,
            validation_connections=conn_all[validation_indices] if validation_count else None,
        )
        validation_metrics = self._score(
            self.X_train[validation_indices],
            self.Y_train[validation_indices],
            thresholds,
            accuracy_tolerance_percent,
            connections=conn_all[validation_indices],
        ) if validation_count else None

        # Final checkpoint trains on all measured samples using full-data bounds
        transformed_X = self._build_model_inputs(self.X_train, num_connections=conn_all)
        self.x_min = transformed_X.min(axis=0)
        full_x_range = transformed_X.max(axis=0) - self.x_min
        self.x_max = self.x_min + np.where(full_x_range > 1e-8, full_x_range, 1.0)

        transformed_Y = self._build_model_targets(self.Y_train)
        self.y_min = transformed_Y.min(axis=0)
        full_y_range = transformed_Y.max(axis=0) - self.y_min
        self.y_max = self.y_min + np.where(full_y_range > 1e-8, full_y_range, 1.0)

        self._train_arrays(self.X_train, self.Y_train, epochs, connections=conn_all)

        self.is_trained = True
        train_metrics = self._score(
            self.X_train,
            self.Y_train,
            thresholds,
            accuracy_tolerance_percent,
            connections=conn_all,
        )
        active_version = (
            self.MODEL_VERSION if self.prediction_mode == "capacitance" else self.LEGACY_MODEL_VERSION
        )
        self.last_evaluation = {
            "status": "trained",
            "transmon_type": self.transmon_type,
            "prediction_mode": self.prediction_mode,
            "connection_conditioned": self.connection_conditioned,
            "default_num_connections": self.default_num_connections,
            "sample_count": sample_count,
            "training_samples": int(len(training_indices)),
            "validation_samples": validation_count,
            "epochs": epochs,
            "epochs_run": epochs_run,
            "early_stopping_patience": early_stopping_patience,
            "validation_split": validation_split,
            "evaluation_seed": evaluation_seed,
            "accuracy_tolerance_percent": accuracy_tolerance_percent,
            "target_thresholds": thresholds.tolist(),
            "target_transform": self.TARGET_TRANSFORM,
            "input_transform": self.INPUT_TRANSFORM,
            "model_version": active_version,
            "train_metrics": train_metrics,
            "validation_metrics": validation_metrics,
        }
        self._save_checkpoint()
        return self.last_evaluation

    def evaluate_log(
        self,
        data_log_path: str,
        target_thresholds: tuple[float, float] | None = None,
        accuracy_tolerance_percent: float = 5.0,
        num_connections: int | np.ndarray | None = None,
    ) -> dict:
        """Evaluate a frozen checkpoint against an independent CSV dataset."""
        if not self.is_trained or self.x_min is None:
            raise RuntimeError("evaluate_log requires a trained surrogate checkpoint")
        frame = pd.read_csv(data_log_path)
        if "split" in frame.columns:
            frame = frame.drop(columns=["split"])
        conn_col = None
        if "num_connections" in frame.columns:
            conn_col = frame["num_connections"].to_numpy(dtype=np.float64)
            frame = frame.drop(columns=["num_connections"])

        expected_columns = [f"param_{i}" for i in range(self.n_features)] + ["Ej_MHz", "Ec_MHz"]
        if list(frame.columns) != expected_columns:
            raise ValueError(f"expected columns {expected_columns}, got {list(frame.columns)}")
        values = frame.to_numpy(dtype=np.float64)
        mask = np.all(np.isfinite(values), axis=1)
        if conn_col is not None:
            mask = mask & np.isfinite(conn_col)
            conn_col = conn_col[mask]
        values = values[mask]
        if len(values) == 0:
            raise ValueError(f"No finite samples found in {data_log_path}")

        eff_conn = num_connections if num_connections is not None else conn_col
        thresholds = np.asarray(
            target_thresholds
            if target_thresholds is not None
            else self.last_evaluation["target_thresholds"],
            dtype=np.float64,
        )
        metrics = self._score(
            values[:, :self.n_features],
            values[:, self.n_features:],
            thresholds,
            accuracy_tolerance_percent,
            connections=eff_conn,
        )
        return {"sample_count": len(values), "data_log": data_log_path, **metrics}

    def predict_capacitance(
        self,
        X: np.ndarray,
        n_mc_samples: int = 20,
        num_connections: int | np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict effective shunt capacitance C_sigma (fF) and std via MC-Dropout."""
        preds, std_vals = self.predict(
            X, n_mc_samples=n_mc_samples, num_connections=num_connections
        )
        c_ff = self._ec_mhz_to_c_sigma_ff(preds[:, 1])
        # Propagate relative std(Ec)/Ec -> std(C_sigma) ~= C_sigma * std(Ec)/Ec
        c_std = c_ff * (std_vals / np.maximum(preds[:, 1], 1e-6))
        return c_ff, c_std

    def predict(
        self,
        X: np.ndarray,
        n_mc_samples: int = 20,
        num_connections: int | np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Inference with analytical Ej (in capacitance mode) and Monte Carlo Dropout for Ec.

        Returns:
            mean_preds: np.ndarray of shape (N, 2) with predicted [Ej, Ec] in MHz
            uncertainty: np.ndarray of shape (N,) with predictive standard deviation (MHz)
        """
        # Cold start fallback: force high uncertainty to trigger full Palace runs
        if not self.is_trained or (self.x_min is None and len(self.X_train) < 5):
            X_arr = np.asarray(X, dtype=np.float64)
            if X_arr.ndim == 1:
                X_arr = X_arr.reshape(1, -1)
            n_cands = len(X_arr)
            if X_arr.shape[1] >= 4:
                ej_phys = self._lj_to_ej_mhz(X_arr[:, 3])
                p0, p1, p2 = X_arr[:, 0], X_arr[:, 1], X_arr[:, 2]
                if self.transmon_type == "grounded":
                    ec_phys = np.clip(390.0 - 2.1 * p0 - 1.15 * p1 + 3.2 * p2, 60.0, 450.0)
                elif self.transmon_type == "circular":
                    ec_phys = np.clip(430.0 - 0.55 * p0 - 1.45 * p1 + 3.8 * p2, 100.0, 500.0)
                else:
                    ec_phys = np.clip(848.06 - 0.943 * p0 - 2.812 * p1 + 5.823 * p2, 200.0, 900.0)
                preds = np.column_stack([ej_phys, ec_phys])
            else:
                preds = np.tile([20000.0, 320.0], (n_cands, 1))
            return preds, np.full(n_cands, 999.0)

        x_transformed = self._build_model_inputs(X, num_connections=num_connections)
        x_norm = (x_transformed - self.x_min) / (self.x_max - self.x_min)
        x_tensor = torch.tensor(x_norm, dtype=torch.float32).to(self.device)

        # Enable dropout during inference to sample posterior distributions
        self.model.train()
        mc_predictions = []

        with torch.no_grad():
            for _ in range(n_mc_samples):
                pred_norm = self.model(x_tensor).cpu().numpy()
                pred_real = self._decode_raw_predictions(pred_norm, X)
                mc_predictions.append(pred_real)

        mc_predictions = np.array(mc_predictions)  # Shape: (n_mc_samples, N, 2)
        mean_preds = np.mean(mc_predictions, axis=0)

        if self.prediction_mode == "capacitance":
            # Ej is analytical (0 variance), so epistemic uncertainty reflects Ec uncertainty
            uncertainty = np.std(mc_predictions[:, :, 1], axis=0)
        else:
            uncertainty = np.mean(np.std(mc_predictions, axis=0), axis=1)
        return mean_preds, uncertainty

    def active_learning_step(
        self,
        candidates: np.ndarray,
        evaluator_fn,
        design,
        param_names: list[str],
        *,
        num_connections: int | None = None,
        max_queries: int = 2,
        uncertainty_threshold: float = 12.0,
        retrain_epochs: int = 300,
    ) -> dict[str, int | float | list]:
        """Query high-uncertainty candidates with Palace, log them, and warm-retrain."""
        from .palace import update_qiskit_geometry

        cands = np.asarray(candidates, dtype=np.float64)
        if cands.ndim == 1:
            cands = cands.reshape(1, -1)
        preds, stds = self.predict(cands, num_connections=num_connections)
        order = np.argsort(-stds)
        selected = [idx for idx in order if stds[idx] >= uncertainty_threshold][:max_queries]
        if not selected and len(order) > 0 and max_queries > 0:
            selected = [int(order[0])]

        queried = []
        for idx in selected:
            vec = cands[idx]
            update_qiskit_geometry(design, vec, param_names)
            ej_fem, ec_fem = evaluator_fn(design, vec, f"al_{len(self.X_train):04d}")
            self.log_and_append_sample(vec, [ej_fem, ec_fem], num_connections=num_connections)
            queried.append({
                "index": int(idx),
                "predicted_Ec_MHz": float(preds[idx, 1]),
                "palace_Ec_MHz": float(ec_fem),
                "mc_std_MHz": float(stds[idx]),
            })

        if queried and len(self.X_train) >= 5:
            self.fit(epochs=retrain_epochs, validation_split=0.2, early_stopping_patience=100)

        return {
            "queries_executed": len(queried),
            "max_uncertainty_MHz": float(np.max(stds)) if len(stds) else 0.0,
            "queried": queried,
        }
