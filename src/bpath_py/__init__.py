"""`bpath-py`: Zero-dependency, GIL-releasing CPython C99 bindings for `bpath`.

Supports both zero-copy NumPy / SciPy CSR buffers and pure-Python stdlib
`array.array` / `memoryview` buffers with zero mandatory runtime dependencies.
"""

from __future__ import annotations

import math
from array import array
from dataclasses import dataclass

from bpath_py._bpath_py import CsrGraph as _RawCsrGraph
from bpath_py._bpath_py import Workspace

try:
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None

__version__ = "0.1.0"
NO_NODE: int = 0xFFFF_FFFF

_EXEC_MAP = {
    "auto": 0,
    "heap4": 1,
    "dial2": 2,
    "radix16": 3,
    "radix2": 4,
}


@dataclass(frozen=True)
class SolveInfo:
    """Metadata returned by `solve` and `query_sparse`."""

    settled_count: int
    boundary: float
    executor_used: str
    early_stopped: bool


@dataclass(frozen=True)
class SparseResult:
    """Contiguous monotone settled arrays from `query_sparse` / `driving_distance`."""

    nodes: object
    predecessors: object
    roots: object
    distances: object
    info: SolveInfo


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


def _alloc_f64(n: int, use_numpy: bool):
    if use_numpy and _np is not None:
        return _np.empty(n, dtype=_np.float64)
    return array("d", [0.0]) * n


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
            us = array("I")
            vs = array("I")
            ws = array("d")
            for a, b, weight in u:
                ai = int(a)
                bi = int(b)
                if ai < 0 or bi < 0:
                    raise ValueError("bpath_py: edge vertex index must be non-negative")
                us.append(ai)
                vs.append(bi)
                ws.append(float(weight))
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
        d_out=None,
        pr_out=None,
        root_out=None,
        return_pred: bool = False,
        return_root: bool = False,
        workspace: Workspace | None = None,
        as_numpy: bool = True,
    ):
        """Zero-copy dense bounded multi-source solver `BPath(G, S, d_0, B, K, T)` (GIL released).

        If `d_out` is provided, writes distances directly into it without allocating.
        Returns `(d_out, info)` (or includes `pr_out` / `root_out` if requested).
        """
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
        d_out=None,
        pr_out=None,
        workspace: Workspace | None = None,
        as_numpy: bool = True,
    ):
        """Convenience unbounded single-source shortest path solver (`S = {src}`, `B = inf`)."""
        return self.solve(
            [int(src)],
            executor=executor,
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
        workspace: Workspace | None = None,
        as_numpy: bool = True,
    ) -> SparseResult:
        """Sublinear multi-source driving-distance isochrone (`d_S(v) <= budget`)."""
        return self.query_sparse(
            seeds,
            budget=budget,
            exclusive=exclusive,
            executor=executor,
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
        """Exact point-to-point shortest path using `BPATH_STOP_ANY_TARGET`.

        Returns `(total_cost, path_u32)` or `None` if `goal` is unreachable.
        """
        res = self._raw.shortest_path_p2p(int(start), int(goal), workspace)
        if res is None:
            return None
        total, ba = res
        return total, _wrap_u32(ba, as_numpy)

    def voronoi(
        self,
        seeds,
        *,
        max_cost: float = math.inf,
        workspace: Workspace | None = None,
        as_numpy: bool = True,
    ) -> SparseResult:
        """Single-pass exact multi-source Voronoi catchment partitioning."""
        return self.query_sparse(
            seeds,
            budget=max_cost,
            workspace=workspace,
            as_numpy=as_numpy,
        )


__all__ = [
    "NO_NODE",
    "CsrGraph",
    "SolveInfo",
    "SparseResult",
    "Workspace",
    "__version__",
]
