"""Python bindings for the C99 `bpath` shortest-path engine."""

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
from bpath_py._bpath_py import bellman_ford_potentials as _raw_bellman_ford_potentials
from bpath_py._bpath_py import detected_kernel as _raw_detected_kernel
from bpath_py._bpath_py import kernel_is_supported as _raw_kernel_is_supported

try:
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None

__version__ = "0.3.0"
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
    return _raw_detected_kernel()


def kernel_is_supported(kernel: str) -> bool:
    return bool(_raw_kernel_is_supported(_parse_kernel(kernel)))


def bellman_ford_potentials(n: int, u, v, w, *, as_numpy: bool = True):
    """SPFA vertex potentials; raises `ValueError` on negative cycles."""
    ba = _raw_bellman_ford_potentials(int(n), u, v, w)
    return _wrap_f64(ba, use_numpy=as_numpy)


@dataclass(frozen=True)
class SolveInfo:
    settled_count: int
    boundary: float
    executor_used: str
    early_stopped: bool


@dataclass(frozen=True)
class SparseResult:
    nodes: object
    predecessors: object
    roots: object
    distances: object
    info: SolveInfo


@dataclass(frozen=True)
class TurnRule:
    u: int
    v: int
    w: int
    penalty: float

    @classmethod
    def forbidden(cls, u: int, v: int, w: int) -> TurnRule:
        return cls(int(u), int(v), int(w), math.inf)

    @classmethod
    def with_penalty(cls, u: int, v: int, w: int, penalty: float) -> TurnRule:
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
    """Precomputed ALT landmark distance tables."""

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
        return self._raw.heuristic_forward(int(u), int(goal))

    def heuristic_backward(self, start: int, u: int) -> float:
        return self._raw.heuristic_backward(int(start), int(u))


class CsrGraph:
    """Immutable CSR graph backed by `bpath`."""

    def __init__(self, raw: _RawCsrGraph):
        self._raw = raw

    @classmethod
    def from_csr(cls, n: int, offsets, targets, weights) -> CsrGraph:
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
        return self._raw.arc_range(int(u))

    def edge(self, arc_idx: int) -> tuple[int, float]:
        return self._raw.edge(int(arc_idx))

    def neighbors(self, u: int) -> list[tuple[int, float]]:
        lo, hi = self.arc_range(u)
        return [self._raw.edge(i) for i in range(lo, hi)]

    def to_bidirectional(self) -> BiCsrGraph:
        return BiCsrGraph.from_csr(self)

    def to_compact(self) -> CompactGraph:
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
        """Dense bounded multi-source solver; writes in-place when `d_out` is given."""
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

    def solve_batch(
        self,
        sources,
        *,
        budget: float = math.inf,
        exclusive: bool = False,
        executor: str = "auto",
        kernel: str = "auto",
        workers: int = 1,
        no_pred_sentinel: int = -1,
        d_out=None,
        pr_out=None,
        return_pred: bool = False,
    ):
        """Multi-threaded dense/bounded batch solver writing into `(K, n)` buffers."""
        if _np is None:
            raise RuntimeError("solve_batch requires numpy")
        srcs = _np.ascontiguousarray(sources, dtype=_np.uint32).ravel()
        k = int(srcs.size)
        n = self.num_nodes
        if d_out is None:
            d_out = _np.empty((k, n), dtype=_np.float64)
        if return_pred and pr_out is None:
            pr_out = _np.empty((k, n), dtype=_np.int32)
        self._raw.solve_batch_into(
            srcs,
            float(budget),
            bool(exclusive),
            _parse_exec(executor),
            _parse_kernel(kernel),
            int(workers),
            int(no_pred_sentinel),
            d_out,
            pr_out,
        )
        return (d_out, pr_out) if pr_out is not None else d_out

    def query_sparse_csr_buffers(
        self,
        sources,
        *,
        budget: float = math.inf,
        exclusive: bool = False,
        max_settled: int = 0,
        keep_k: int = 0,
        include_self: bool = True,
        executor: str = "auto",
        kernel: str = "auto",
        workers: int = 1,
    ):
        """Multi-threaded sparse/k-NN CSR builder returning `(indptr, indices, data)`."""
        if _np is None:
            raise RuntimeError("query_sparse_csr_buffers requires numpy")
        srcs = _np.ascontiguousarray(sources, dtype=_np.uint32).ravel()
        ind_ba, col_ba, val_ba = self._raw.sparse_batch_csr_raw(
            srcs,
            float(budget),
            bool(exclusive),
            int(max_settled),
            int(keep_k),
            bool(include_self),
            _parse_exec(executor),
            _parse_kernel(kernel),
            int(workers),
        )
        return (
            _np.frombuffer(ind_ba, dtype=_np.int64),
            _np.frombuffer(col_ba, dtype=_np.int32),
            _np.frombuffer(val_ba, dtype=_np.float64),
        )

    def brandes_betweenness(
        self,
        sources,
        *,
        budget: float = math.inf,
        endpoints: bool = False,
        workers: int = 1,
        as_numpy: bool = True,
    ):
        """Deterministic multi-threaded directed Brandes betweenness (divide by 2 if undirected)."""
        ba = self._raw.brandes_betweenness_raw(
            sources,
            float(budget),
            bool(endpoints),
            int(workers),
        )
        return _wrap_f64(ba, use_numpy=as_numpy)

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
        """A* point-to-point query; `heuristic` is a 1D buffer of length `num_nodes` or callable `h(u)`."""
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
        """FIFO time-dependent earliest-arrival solver.

        `travel_time` accepts a `PiecewiseLinearProfile`, a `{arc_idx: profile}` dict,
        a length-`num_arcs` sequence of profiles/`None`, or a callable `(arc_idx, depart_t) -> float`.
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
        return self.query_sparse(
            seeds,
            budget=max_cost,
            executor=executor,
            kernel=kernel,
            workspace=workspace,
            as_numpy=as_numpy,
        )


class BiCsrGraph:
    """Forward and transposed reverse CSR graph."""

    def __init__(self, fwd: CsrGraph, raw: _RawBiCsrGraph):
        self._fwd = fwd
        self._raw = raw

    @classmethod
    def from_csr(
        cls, graph_or_n, offsets=None, targets=None, weights=None
    ) -> BiCsrGraph:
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
        fwd = CsrGraph.from_edges(n, u, v, w, directed=directed)
        return cls.from_csr(fwd)

    @classmethod
    def from_scipy_csr(cls, mat) -> BiCsrGraph:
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
        return Landmarks.build(self, k, workspace=workspace)

    def shortest_path_bidirectional(
        self,
        start: int,
        goal: int,
        *,
        workspace: Workspace | None = None,
        as_numpy: bool = True,
    ):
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
    """8-byte-per-arc `float32` CSR graph."""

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
        if isinstance(graph_or_n, CsrGraph):
            if offsets is not None or targets is not None or weights is not None:
                raise ValueError(
                    "Do not pass offsets/targets/weights when passing an existing CsrGraph"
                )
            return cls(_RawCompactGraph.from_csr_graph(graph_or_n._raw))
        return cls(
            _RawCompactGraph.from_csr_buffers(
                int(graph_or_n), offsets, targets, weights
            )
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
        return self.solve(
            [int(src)],
            d_out=d_out,
            pr_out=pr_out,
            return_pred=return_pred,
            workspace=workspace,
            as_numpy=as_numpy,
        )

    def solve_batch(
        self,
        sources,
        *,
        workers: int = 1,
        no_pred_sentinel: int = -1,
        d_out=None,
        pr_out=None,
        return_pred: bool = False,
    ):
        """Multi-threaded `8 B/arc` `float32` batch solver into `(K, n)` buffers."""
        if _np is None:
            raise RuntimeError("solve_batch requires numpy")
        srcs = _np.ascontiguousarray(sources, dtype=_np.uint32).ravel()
        k = int(srcs.size)
        n = self.num_nodes
        if d_out is None:
            d_out = _np.empty((k, n), dtype=_np.float32)
        elif hasattr(d_out, "shape") and tuple(d_out.shape) != (k, n):
            raise ValueError(
                f"d_out must have shape {(k, n)}, got {tuple(d_out.shape)}"
            )
        if pr_out is not None:
            if hasattr(pr_out, "shape") and tuple(pr_out.shape) != (k, n):
                raise ValueError(
                    f"pr_out must have shape {(k, n)}, got {tuple(pr_out.shape)}"
                )
        elif return_pred:
            pr_out = _np.empty((k, n), dtype=_np.int32)
        self._raw.solve_batch_into(
            srcs,
            int(workers),
            int(no_pred_sentinel),
            d_out,
            pr_out,
        )
        return (d_out, pr_out) if pr_out is not None else d_out

    def driving_distance(
        self,
        seeds,
        budget: float,
        *,
        workspace: CompactWorkspace | None = None,
        as_numpy: bool = True,
    ) -> SparseResult:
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
    "bellman_ford_potentials",
    "detected_kernel",
    "kernel_is_supported",
]
