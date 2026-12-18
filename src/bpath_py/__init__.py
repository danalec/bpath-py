"""`bpath-py`: Zero-dependency, GIL-releasing CPython C99 bindings for `bpath` v0.2.

Supports both zero-copy NumPy / SciPy CSR buffers and pure-Python stdlib
`array.array` / `memoryview` buffers with zero mandatory runtime dependencies.

v0.2 capabilities:
- Runtime SIMD kernel auto-detection (`avx512`, `avx2`, `simd128`, `swar_pipe`, `swar`, `scalar`)
- Goal-directed point-to-point search (`BiCsrGraph`, `Landmarks`, A*, Bidirectional, ALT, Bi-ALT)
- Real-world road routing (FIFO `PiecewiseLinearProfile` time-dependent + `TurnTable` turn restrictions)
- Continental 8-byte/arc `float32` compact mode (`CompactGraph`, `CompactWorkspace`)
"""

from __future__ import annotations

import math
from array import array
from dataclasses import dataclass

from bpath_py._bpath_py import BiCsrGraph as _RawBiCsrGraph
from bpath_py._bpath_py import CompactGraph as _RawCompactGraph
from bpath_py._bpath_py import (
    CompactWorkspace,
    PiecewiseLinearProfile,
    TurnTable,
    Workspace,
)
from bpath_py._bpath_py import CsrGraph as _RawCsrGraph
from bpath_py._bpath_py import Landmarks as _RawLandmarks
from bpath_py._bpath_py import detected_kernel as _raw_detected_kernel
from bpath_py._bpath_py import kernel_is_supported as _raw_kernel_is_supported

try:
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None

__version__ = "0.2.0"
NO_NODE: int = 0xFFFF_FFFF

_EXEC_MAP = {
    "auto": 0,
    "heap4": 1,
    "dial2": 2,
    "radix16": 3,
    "radix2": 4,
}

_KERNEL_MAP = {
    "auto": 0,
    "scalar": 1,
    "swar": 2,
    "swar_pipe": 3,
    "simd128": 4,
    "avx2": 5,
    "avx512": 6,
}


def detected_kernel() -> str:
    """Return the runtime-detected SIMD kernel tier name for the current CPU."""
    return _raw_detected_kernel()


def kernel_is_supported(kernel: str) -> bool:
    """Return whether `kernel` is supported on the current CPU."""
    return bool(_raw_kernel_is_supported(_parse_kernel(kernel)))


@dataclass(frozen=True)
class SolveInfo:
    """Metadata returned by `solve`, `query_sparse`, and compact/time-dependent solvers."""

    settled_count: int
    boundary: float
    executor_used: str
    early_stopped: bool


@dataclass(frozen=True)
class SparseResult:
    """Contiguous monotone settled arrays from `query_sparse` / `driving_distance` / `voronoi`."""

    nodes: object
    predecessors: object
    roots: object
    distances: object
    info: SolveInfo


@dataclass(frozen=True)
class TurnRule:
    """Vertex-triple `(u -> v -> w)` intersection turn rule.

    Set `penalty = math.inf` (or use `TurnRule.forbidden`) to forbid the turn outright,
    or a finite `penalty >= 0.0` to model traffic-light / left-turn delay.
    """

    u: int
    v: int
    w: int
    penalty: float

    @classmethod
    def forbidden(cls, u: int, v: int, w: int) -> TurnRule:
        """Create a forbidden turn rule `(u -> v -> w)` (`penalty = inf`)."""
        return cls(int(u), int(v), int(w), math.inf)

    @classmethod
    def with_penalty(cls, u: int, v: int, w: int, penalty: float) -> TurnRule:
        """Create a penalized turn rule `(u -> v -> w)`."""
        return cls(int(u), int(v), int(w), float(penalty))


def _wrap_u32(ba: bytearray, use_numpy: bool):
    if use_numpy and _np is not None:
        return _np.frombuffer(ba, dtype=_np.uint32)
    a = array("I")
    a.frombytes(ba)
    return a


def _wrap_f64(ba: bytearray, use_numpy: bool):
    if use_numpy and _np is not None:
        return _np.frombuffer(ba, dtype=_np.float64)
    a = array("d")
    a.frombytes(ba)
    return a


def _wrap_f32(ba: bytearray, use_numpy: bool):
    if use_numpy and _np is not None:
        return _np.frombuffer(ba, dtype=_np.float32)
    a = array("f")
    a.frombytes(ba)
    return a


def _alloc_f64(n: int, use_numpy: bool):
    if use_numpy and _np is not None:
        return _np.empty(n, dtype=_np.float64)
    return array("d", [0.0]) * n


def _alloc_f32(n: int, use_numpy: bool):
    if use_numpy and _np is not None:
        return _np.empty(n, dtype=_np.float32)
    return array("f", [0.0]) * n


def _alloc_u32(n: int, use_numpy: bool):
    if use_numpy and _np is not None:
        return _np.empty(n, dtype=_np.uint32)
    return array("I", [0]) * n


def _parse_exec(executor: str) -> int:
    code = _EXEC_MAP.get(executor.lower())
    if code is None:
        raise ValueError(
            f"Unknown executor {executor!r}; expected one of {tuple(_EXEC_MAP)}"
        )
    return code


def _parse_kernel(kernel: str) -> int:
    code = _KERNEL_MAP.get(kernel.lower())
    if code is None:
        raise ValueError(
            f"Unknown kernel {kernel!r}; expected one of {tuple(_KERNEL_MAP)}"
        )
    return code


def _unpack_edge_tuples(u, weight_type: str = "d"):
    us = array("I")
    vs = array("I")
    ws = array(weight_type)
    for a, b, weight in u:
        ai = int(a)
        bi = int(b)
        if ai < 0 or bi < 0:
            raise ValueError("bpath_py: edge vertex index must be non-negative")
        us.append(ai)
        vs.append(bi)
        ws.append(float(weight))
    return us, vs, ws


class Landmarks:
    """Precomputed ALT (A*, Landmarks, Triangle inequality) tables."""

    def __init__(self, raw: _RawLandmarks):
        self._raw = raw

    @classmethod
    def build(
        cls,
        bi_graph: BiCsrGraph,
        k: int,
        *,
        workspace: Workspace | None = None,
    ) -> Landmarks:
        """Select up to `k` peripheral landmarks via farthest-point sampling (GIL released)."""
        if not isinstance(bi_graph, BiCsrGraph):
            raise TypeError("bpath_py: expected BiCsrGraph instance")
        return cls(_RawLandmarks.build(bi_graph._raw, int(k), workspace))

    @property
    def num_nodes(self) -> int:
        return self._raw.num_nodes()

    @property
    def num_landmarks(self) -> int:
        return self._raw.num_landmarks()

    @property
    def selected(self):
        return _wrap_u32(self._raw.selected_bytes(), use_numpy=True)

    def heuristic_forward(self, u: int, goal: int) -> float:
        """Consistent forward lower bound `h_f(u) <= dist(u, goal)`."""
        return self._raw.heuristic_forward(int(u), int(goal))

    def heuristic_backward(self, start: int, u: int) -> float:
        """Consistent backward lower bound `h_b(u) <= dist(start, u)`."""
        return self._raw.heuristic_backward(int(start), int(u))


class CsrGraph:
    """Immutable cache-contiguous C99 CSR graph powered by `bpath`."""

    def __init__(self, raw: _RawCsrGraph):
        self._raw = raw

    @classmethod
    def from_csr(cls, n: int, offsets, targets, weights) -> CsrGraph:
        """Build directly from CSR buffers (`np.ndarray`, `array.array`, `memoryview`, or lists)."""
        return cls(_RawCsrGraph.from_csr_buffers(int(n), offsets, targets, weights))

    @classmethod
    def from_edges(
        cls,
        n: int,
        u,
        v=None,
        w=None,
        *,
        directed: bool = True,
    ) -> CsrGraph:
        """Build in two linear C passes from `(u, v, w)` 1D buffers or `(u, v, w)` tuples."""
        if v is None and w is None:
            us, vs, ws = _unpack_edge_tuples(u, "d")
            return cls(_RawCsrGraph.from_edge_buffers(int(n), us, vs, ws, directed))
        if v is None or w is None:
            raise ValueError(
                "Provide either (u, v, w) buffers or an iterable of (u, v, w) tuples"
            )
        return cls(_RawCsrGraph.from_edge_buffers(int(n), u, v, w, directed))

    @classmethod
    def from_scipy_csr(cls, mat) -> CsrGraph:
        """Construct directly from a `scipy.sparse.csr_matrix` or `csr_array`."""
        csr = mat.tocsr()
        n = int(csr.shape[0])
        if csr.shape[0] != csr.shape[1]:
            raise ValueError(f"Expected square CSR matrix, got shape {csr.shape}")
        return cls.from_csr(n, csr.indptr, csr.indices, csr.data)

    @property
    def num_nodes(self) -> int:
        return self._raw.num_nodes()

    @property
    def num_arcs(self) -> int:
        return self._raw.num_arcs()

    def arc_range(self, u: int) -> tuple[int, int]:
        """Return `(start_arc_idx, end_arc_idx)` outgoing CSR arc slice for vertex `u`."""
        return self._raw.arc_range(int(u))

    def edge(self, arc_idx: int) -> tuple[int, float]:
        """Return `(target_vertex, weight)` for CSR arc index `arc_idx`."""
        return self._raw.edge(int(arc_idx))

    def neighbors(self, u: int) -> list[tuple[int, float]]:
        """Return outgoing `(target_vertex, weight)` pairs for vertex `u`."""
        lo, hi = self.arc_range(u)
        return [self._raw.edge(i) for i in range(lo, hi)]

    def to_bidirectional(self) -> BiCsrGraph:
        """Build a `BiCsrGraph` sharing this forward CSR graph plus its `O(n + m)` transpose."""
        return BiCsrGraph.from_csr(self)

    def to_compact(self) -> CompactGraph:
        """Convert this graph to an 8-byte/arc `float32` `CompactGraph`."""
        return CompactGraph.from_csr(self)

    def solve(
        self,
        seeds,
        *,
        seed_d=None,
        budget: float = math.inf,
        exclusive: bool = False,
        max_settled: int = 0,
        targets=None,
        stop_any: bool = False,
        stop_all: bool = False,
        executor: str = "auto",
        kernel: str = "auto",
        d_out=None,
        pr_out=None,
        root_out=None,
        return_pred: bool = False,
        return_root: bool = False,
        workspace: Workspace | None = None,
        as_numpy: bool = True,
    ):
        """Zero-copy dense bounded multi-source solver `BPath(G, S, d_0, B, K, T)` (GIL released)."""
        n = self.num_nodes
        if d_out is None:
            d_out = _alloc_f64(n, as_numpy)
        if return_pred and pr_out is None:
            pr_out = _alloc_u32(n, as_numpy)
        if return_root and root_out is None:
            root_out = _alloc_u32(n, as_numpy)

        settled, boundary, exec_str, early = self._raw.solve_into(
            seeds,
            seed_d,
            float(budget),
            bool(exclusive),
            int(max_settled),
            targets,
            bool(stop_any),
            bool(stop_all),
            _parse_exec(executor),
            d_out,
            pr_out,
            root_out,
            workspace,
            _parse_kernel(kernel),
        )
        info = SolveInfo(settled, boundary, exec_str, early)
        if pr_out is not None and root_out is not None:
            return d_out, pr_out, root_out, info
        if pr_out is not None:
            return d_out, pr_out, info
        if root_out is not None:
            return d_out, root_out, info
        return d_out, info

    def sssp(
        self,
        src: int,
        *,
        return_pred: bool = False,
        executor: str = "auto",
        kernel: str = "auto",
        d_out=None,
        pr_out=None,
        workspace: Workspace | None = None,
        as_numpy: bool = True,
    ):
        """Convenience unbounded single-source shortest path solver (`S = {src}`, `B = inf`)."""
        return self.solve(
            [int(src)],
            executor=executor,
            kernel=kernel,
            d_out=d_out,
            pr_out=pr_out,
            return_pred=return_pred,
            workspace=workspace,
            as_numpy=as_numpy,
        )

    def query_sparse(
        self,
        seeds,
        *,
        seed_d=None,
        budget: float = math.inf,
        exclusive: bool = False,
        max_settled: int = 0,
        targets=None,
        stop_any: bool = False,
        stop_all: bool = False,
        executor: str = "auto",
        kernel: str = "auto",
        workspace: Workspace | None = None,
        as_numpy: bool = True,
    ) -> SparseResult:
        """Truly sublinear `O(|V_B| + |E_B|)` generation-stamped sparse bounded query (GIL released)."""
        v_ba, pr_ba, rt_ba, d_ba, settled, boundary, exec_str, early = (
            self._raw.query_sparse_raw(
                seeds,
                seed_d,
                float(budget),
                bool(exclusive),
                int(max_settled),
                targets,
                bool(stop_any),
                bool(stop_all),
                _parse_exec(executor),
                workspace,
                _parse_kernel(kernel),
            )
        )
        return SparseResult(
            nodes=_wrap_u32(v_ba, as_numpy),
            predecessors=_wrap_u32(pr_ba, as_numpy),
            roots=_wrap_u32(rt_ba, as_numpy),
            distances=_wrap_f64(d_ba, as_numpy),
            info=SolveInfo(settled, boundary, exec_str, early),
        )

    def driving_distance(
        self,
        seeds,
        budget: float,
        *,
        exclusive: bool = False,
        executor: str = "auto",
        kernel: str = "auto",
        workspace: Workspace | None = None,
        as_numpy: bool = True,
    ) -> SparseResult:
        """Sublinear multi-source driving-distance isochrone (`d_S(v) <= budget`)."""
        return self.query_sparse(
            seeds,
            budget=budget,
            exclusive=exclusive,
            executor=executor,
            kernel=kernel,
            workspace=workspace,
            as_numpy=as_numpy,
        )

    def shortest_path(
        self,
        start: int,
        goal: int,
        *,
        workspace: Workspace | None = None,
        as_numpy: bool = True,
    ):
        """Sublinear point-to-point shortest path with generational `Dial2 u32` fast path (GIL released).

        Returns `(total_cost, path_u32)` or `None` if `goal` is unreachable.
        """
        res = self._raw.shortest_path_p2p(int(start), int(goal), workspace)
        if res is None:
            return None
        total, ba = res
        return total, _wrap_u32(ba, as_numpy)

    def shortest_path_astar(
        self,
        start: int,
        goal: int,
        heuristic,
        *,
        workspace: Workspace | None = None,
        as_numpy: bool = True,
    ):
        """Consistent monotone-queue A* point-to-point shortest path.

        `heuristic` may be either:
        - a 1D numeric buffer/array of length `num_nodes` (runs 100% in C99 with GIL released), or
        - a callable `heuristic(u) -> float` returning a consistent lower bound to `goal`.
        """
        res = self._raw.shortest_path_astar_raw(
            int(start), int(goal), heuristic, workspace
        )
        if res is None:
            return None
        total, ba = res
        return total, _wrap_u32(ba, as_numpy)

    def shortest_path_alt(
        self,
        landmarks: Landmarks,
        start: int,
        goal: int,
        *,
        workspace: Workspace | None = None,
        as_numpy: bool = True,
    ):
        """Goal-directed unidirectional ALT point-to-point shortest path (GIL released)."""
        if not isinstance(landmarks, Landmarks):
            raise TypeError("bpath_py: expected Landmarks instance")
        res = self._raw.shortest_path_alt_raw(
            landmarks._raw, int(start), int(goal), workspace
        )
        if res is None:
            return None
        total, ba = res
        return total, _wrap_u32(ba, as_numpy)

    def solve_time_dependent(
        self,
        seeds,
        departure_time: float,
        travel_time,
        *,
        d_out=None,
        pr_out=None,
        return_pred: bool = False,
        workspace: Workspace | None = None,
        as_numpy: bool = True,
    ):
        """Multi-source FIFO time-dependent earliest-arrival solver.

        `travel_time` may be:
        - a `PiecewiseLinearProfile` (applied uniformly to all arcs, GIL released),
        - a `dict[int, PiecewiseLinearProfile]` mapping CSR `arc_idx -> profile` (static edge weight elsewhere, GIL released),
        - a sequence of length `num_arcs` of `PiecewiseLinearProfile | None` (GIL released), or
        - a callable `travel_time(arc_idx, depart_t) -> float`.
        """
        n = self.num_nodes
        if d_out is None:
            d_out = _alloc_f64(n, as_numpy)
        if return_pred and pr_out is None:
            pr_out = _alloc_u32(n, as_numpy)

        settled, boundary, exec_str, early = self._raw.solve_time_dependent_into(
            seeds,
            float(departure_time),
            travel_time,
            d_out,
            pr_out,
            workspace,
        )
        info = SolveInfo(settled, boundary, exec_str, early)
        if pr_out is not None:
            return d_out, pr_out, info
        return d_out, info

    def shortest_path_time_dependent(
        self,
        start: int,
        goal: int,
        departure_time: float,
        travel_time,
        *,
        workspace: Workspace | None = None,
        as_numpy: bool = True,
    ):
        """Sublinear point-to-point FIFO time-dependent earliest-arrival path.

        Returns `(earliest_arrival_time, path_u32)` or `None` if unreachable.
        """
        res = self._raw.shortest_path_time_dependent_raw(
            int(start), int(goal), float(departure_time), travel_time, workspace
        )
        if res is None:
            return None
        arrival, ba = res
        return arrival, _wrap_u32(ba, as_numpy)

    def shortest_path_with_turns(
        self,
        turns: TurnTable,
        start: int,
        goal: int,
        *,
        workspace: Workspace | None = None,
        as_numpy: bool = True,
    ):
        """Edge-based (arc-state) point-to-point shortest path honoring `TurnTable` (GIL released).

        Supports P-turn loops revisiting vertices via different incoming approaches without line-graph blowup.
        """
        res = self._raw.shortest_path_with_turns_raw(
            turns, int(start), int(goal), workspace
        )
        if res is None:
            return None
        total, ba = res
        return total, _wrap_u32(ba, as_numpy)

    def voronoi(
        self,
        seeds,
        *,
        max_cost: float = math.inf,
        executor: str = "auto",
        kernel: str = "auto",
        workspace: Workspace | None = None,
        as_numpy: bool = True,
    ) -> SparseResult:
        """Single-pass exact multi-source Voronoi catchment partitioning."""
        return self.query_sparse(
            seeds,
            budget=max_cost,
            executor=executor,
            kernel=kernel,
            workspace=workspace,
            as_numpy=as_numpy,
        )


class BiCsrGraph:
    """Bidirectional CSR graph pairing forward and `O(n + m)` transposed reverse adjacency."""

    def __init__(self, fwd: CsrGraph, raw: _RawBiCsrGraph):
        self._fwd = fwd
        self._raw = raw

    @classmethod
    def from_csr(cls, graph_or_n, offsets=None, targets=None, weights=None) -> BiCsrGraph:
        """Construct from an existing `CsrGraph` (zero-copy forward borrow) or raw CSR buffers."""
        if isinstance(graph_or_n, CsrGraph):
            if offsets is not None or targets is not None or weights is not None:
                raise ValueError(
                    "Do not pass offsets/targets/weights when passing an existing CsrGraph"
                )
            return cls(graph_or_n, _RawBiCsrGraph.from_csr_graph(graph_or_n._raw))
        fwd = CsrGraph.from_csr(int(graph_or_n), offsets, targets, weights)
        return cls(fwd, _RawBiCsrGraph.from_csr_graph(fwd._raw))

    @classmethod
    def from_edges(
        cls,
        n: int,
        u,
        v=None,
        w=None,
        *,
        directed: bool = True,
    ) -> BiCsrGraph:
        """Build forward + transposed reverse CSR from edges."""
        fwd = CsrGraph.from_edges(n, u, v, w, directed=directed)
        return cls.from_csr(fwd)

    @classmethod
    def from_scipy_csr(cls, mat) -> BiCsrGraph:
        """Construct directly from a `scipy.sparse.csr_matrix` or `csr_array`."""
        return cls.from_csr(CsrGraph.from_scipy_csr(mat))

    @property
    def forward(self) -> CsrGraph:
        return self._fwd

    @property
    def num_nodes(self) -> int:
        return self._raw.num_nodes()

    @property
    def num_arcs(self) -> int:
        return self._raw.num_arcs()

    def build_landmarks(
        self,
        k: int,
        *,
        workspace: Workspace | None = None,
    ) -> Landmarks:
        """Select up to `k` peripheral ALT landmarks (GIL released)."""
        return Landmarks.build(self, k, workspace=workspace)

    def shortest_path_bidirectional(
        self,
        start: int,
        goal: int,
        *,
        workspace: Workspace | None = None,
        as_numpy: bool = True,
    ):
        """Sublinear generation-stamped bidirectional Dijkstra (GIL released)."""
        res = self._raw.shortest_path_bidirectional_raw(
            int(start), int(goal), workspace
        )
        if res is None:
            return None
        total, ba = res
        return total, _wrap_u32(ba, as_numpy)

    def shortest_path_alt(
        self,
        landmarks: Landmarks,
        start: int,
        goal: int,
        *,
        workspace: Workspace | None = None,
        as_numpy: bool = True,
    ):
        """Unidirectional ALT query on the forward graph (GIL released)."""
        return self._fwd.shortest_path_alt(
            landmarks, start, goal, workspace=workspace, as_numpy=as_numpy
        )

    def shortest_path_bidirectional_alt(
        self,
        landmarks: Landmarks,
        start: int,
        goal: int,
        *,
        workspace: Workspace | None = None,
        as_numpy: bool = True,
    ):
        """Symmetric Goldberg-Harrelson bidirectional ALT query (GIL released)."""
        if not isinstance(landmarks, Landmarks):
            raise TypeError("bpath_py: expected Landmarks instance")
        res = self._raw.shortest_path_bidirectional_alt_raw(
            landmarks._raw, int(start), int(goal), workspace
        )
        if res is None:
            return None
        total, ba = res
        return total, _wrap_u32(ba, as_numpy)


class CompactGraph:
    """Continental 8-byte-per-arc SWAR-packed `float32` CSR graph (`50%` less arc RAM)."""

    def __init__(self, raw: _RawCompactGraph):
        self._raw = raw

    @classmethod
    def from_csr(
        cls,
        graph_or_n,
        offsets=None,
        targets=None,
        weights=None,
    ) -> CompactGraph:
        """Convert an existing `CsrGraph` or build directly from CSR buffers."""
        if isinstance(graph_or_n, CsrGraph):
            if offsets is not None or targets is not None or weights is not None:
                raise ValueError(
                    "Do not pass offsets/targets/weights when passing an existing CsrGraph"
                )
            return cls(_RawCompactGraph.from_csr_graph(graph_or_n._raw))
        return cls(
            _RawCompactGraph.from_csr_buffers(int(graph_or_n), offsets, targets, weights)
        )

    @classmethod
    def from_edges(
        cls,
        n: int,
        u,
        v=None,
        w=None,
        *,
        directed: bool = True,
    ) -> CompactGraph:
        """Build an 8 B/arc `float32` compact graph from buffers or `(u, v, w)` tuples."""
        if v is None and w is None:
            us, vs, ws = _unpack_edge_tuples(u, "f")
            return cls(_RawCompactGraph.from_edge_buffers(int(n), us, vs, ws, directed))
        if v is None or w is None:
            raise ValueError(
                "Provide either (u, v, w) buffers or an iterable of (u, v, w) tuples"
            )
        return cls(_RawCompactGraph.from_edge_buffers(int(n), u, v, w, directed))

    @classmethod
    def from_scipy_csr(cls, mat) -> CompactGraph:
        """Construct directly from a `scipy.sparse.csr_matrix` or `csr_array`."""
        csr = mat.tocsr()
        n = int(csr.shape[0])
        if csr.shape[0] != csr.shape[1]:
            raise ValueError(f"Expected square CSR matrix, got shape {csr.shape}")
        return cls.from_csr(n, csr.indptr, csr.indices, csr.data)

    @property
    def num_nodes(self) -> int:
        return self._raw.num_nodes()

    @property
    def num_arcs(self) -> int:
        return self._raw.num_arcs()

    @property
    def max_weight(self) -> float:
        return self._raw.max_weight()

    @property
    def all_integer_weights(self) -> bool:
        return self._raw.all_integer_weights()

    @property
    def memory_bytes(self) -> int:
        return self._raw.memory_bytes()

    def solve(
        self,
        seeds,
        *,
        d_out=None,
        pr_out=None,
        return_pred: bool = False,
        workspace: CompactWorkspace | None = None,
        as_numpy: bool = True,
    ):
        """Zero-copy `float32` dense multi-source / SSSP solver (GIL released)."""
        n = self.num_nodes
        if d_out is None:
            d_out = _alloc_f32(n, as_numpy)
        if return_pred and pr_out is None:
            pr_out = _alloc_u32(n, as_numpy)
        settled, boundary, exec_str, early = self._raw.solve_into(
            seeds, d_out, pr_out, workspace
        )
        info = SolveInfo(settled, boundary, exec_str, early)
        if pr_out is not None:
            return d_out, pr_out, info
        return d_out, info

    def sssp(
        self,
        src: int,
        *,
        return_pred: bool = False,
        d_out=None,
        pr_out=None,
        workspace: CompactWorkspace | None = None,
        as_numpy: bool = True,
    ):
        """Convenience unbounded `float32` single-source shortest path solver."""
        return self.solve(
            [int(src)],
            d_out=d_out,
            pr_out=pr_out,
            return_pred=return_pred,
            workspace=workspace,
            as_numpy=as_numpy,
        )

    def driving_distance(
        self,
        seeds,
        budget: float,
        *,
        workspace: CompactWorkspace | None = None,
        as_numpy: bool = True,
    ) -> SparseResult:
        """Sublinear `float32` bounded driving-distance isochrone (`d_S(v) <= budget`, GIL released)."""
        v_ba, pr_ba, rt_ba, d_ba, settled, boundary, exec_str, early = (
            self._raw.driving_distance_raw(seeds, float(budget), workspace)
        )
        return SparseResult(
            nodes=_wrap_u32(v_ba, as_numpy),
            predecessors=_wrap_u32(pr_ba, as_numpy),
            roots=_wrap_u32(rt_ba, as_numpy),
            distances=_wrap_f32(d_ba, as_numpy),
            info=SolveInfo(settled, boundary, exec_str, early),
        )

    def voronoi(
        self,
        seeds,
        *,
        max_cost: float = math.inf,
        workspace: CompactWorkspace | None = None,
        as_numpy: bool = True,
    ) -> SparseResult:
        """Single-pass `float32` multi-source Voronoi catchment partition (GIL released)."""
        v_ba, pr_ba, rt_ba, d_ba, settled, boundary, exec_str, early = (
            self._raw.voronoi_raw(seeds, float(max_cost), workspace)
        )
        return SparseResult(
            nodes=_wrap_u32(v_ba, as_numpy),
            predecessors=_wrap_u32(pr_ba, as_numpy),
            roots=_wrap_u32(rt_ba, as_numpy),
            distances=_wrap_f32(d_ba, as_numpy),
            info=SolveInfo(settled, boundary, exec_str, early),
        )

    def shortest_path(
        self,
        start: int,
        goal: int,
        *,
        workspace: CompactWorkspace | None = None,
        as_numpy: bool = True,
    ):
        """Point-to-point shortest path on `CompactGraph` (GIL released)."""
        res = self._raw.shortest_path_p2p(int(start), int(goal), workspace)
        if res is None:
            return None
        total, ba = res
        return total, _wrap_u32(ba, as_numpy)


__all__ = [
    "NO_NODE",
    "BiCsrGraph",
    "CompactGraph",
    "CompactWorkspace",
    "CsrGraph",
    "Landmarks",
    "PiecewiseLinearProfile",
    "SolveInfo",
    "SparseResult",
    "TurnRule",
    "TurnTable",
    "Workspace",
    "__version__",
    "detected_kernel",
    "kernel_is_supported",
]
