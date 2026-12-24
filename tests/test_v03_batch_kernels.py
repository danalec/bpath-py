"""Tests for v0.3 batch, Bellman-Ford, and Brandes kernels."""

from __future__ import annotations

import heapq
import math
from array import array

import numpy as np
import pytest
import scipy.sparse as sp

import bpath_py


def _reference_brandes_directed(
    n: int,
    indptr: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
    sources,
    *,
    budget: float = math.inf,
    endpoints: bool = False,
) -> np.ndarray:
    bc = np.zeros(n, dtype=np.float64)
    for s in [int(x) for x in sources]:
        dist = [math.inf] * n
        sigma = [0.0] * n
        preds: list[list[int]] = [[] for _ in range(n)]
        dist[s] = 0.0
        sigma[s] = 1.0
        pq: list[tuple[float, int]] = [(0.0, s)]
        settled: list[int] = []
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u] or d > budget:
                continue
            settled.append(u)
            for p in range(int(indptr[u]), int(indptr[u + 1])):
                v = int(indices[p])
                if v == u:
                    continue
                nd = d + float(weights[p])
                if nd > budget:
                    continue
                dv = dist[v]
                tol = 1e-12 * max(1.0, dv if math.isfinite(dv) else 1.0)
                if nd < dv - tol:
                    dist[v] = nd
                    sigma[v] = sigma[u]
                    preds[v] = [u]
                    heapq.heappush(pq, (nd, v))
                elif abs(nd - dv) <= tol:
                    sigma[v] += sigma[u]
                    preds[v].append(u)

        delta = [0.0] * n
        if endpoints and len(settled) > 1:
            bc[s] += float(len(settled) - 1)
        for w_node in reversed(settled):
            if sigma[w_node] > 0.0:
                coeff = (1.0 + delta[w_node]) / sigma[w_node]
                for u in preds[w_node]:
                    delta[u] += sigma[u] * coeff
            if w_node != s:
                bc[w_node] += delta[w_node] + (1.0 if endpoints else 0.0)
    return bc


def test_compact_solve_batch_multithreaded_and_validation():
    rng = np.random.default_rng(101)
    n, m = 120, 480
    u = rng.integers(0, n, size=m, dtype=np.uint32)
    v = rng.integers(0, n, size=m, dtype=np.uint32)
    w = rng.uniform(0.5, 25.0, size=m).astype(np.float32)

    cg = bpath_py.CompactGraph.from_edges(n, u, v, w, directed=True)
    srcs = np.array([0, 17, 42, 99, 119], dtype=np.uint32)
    d_mt, p_mt = cg.solve_batch(
        srcs, workers=3, no_pred_sentinel=-9999, return_pred=True
    )
    assert d_mt.shape == (5, n) and d_mt.dtype == np.float32
    assert p_mt.shape == (5, n) and p_mt.dtype == np.int32

    for i, s in enumerate(srcs.tolist()):
        d_1, p_1, _ = cg.sssp(s, return_pred=True)
        np.testing.assert_array_equal(d_mt[i], d_1)
        p_ref = p_1.view(np.int32).copy()
        p_ref[p_ref == -1] = -9999
        np.testing.assert_array_equal(p_mt[i], p_ref)

    d_only = cg.solve_batch(srcs, workers=1, return_pred=False)
    np.testing.assert_array_equal(d_only, d_mt)

    d_pre = np.empty((5, n), dtype=np.float32)
    p_pre = np.empty((5, n), dtype=np.int32)
    out_d, out_p = cg.solve_batch(
        srcs, workers=0, d_out=d_pre, pr_out=p_pre, return_pred=True
    )
    assert out_d is d_pre and out_p is p_pre
    np.testing.assert_array_equal(d_pre, d_mt)

    d_empty, p_empty = cg.solve_batch([], return_pred=True)
    assert d_empty.shape == (0, n) and p_empty.shape == (0, n)

    with pytest.raises(ValueError, match="d_out must have shape"):
        cg.solve_batch(srcs, d_out=np.empty(5 * n, dtype=np.float32))
    with pytest.raises(ValueError, match="pr_out must have shape"):
        cg.solve_batch(srcs, pr_out=np.empty((4, n), dtype=np.int32))
    with pytest.raises(TypeError):
        cg.solve_batch(srcs, d_out=np.empty((5, n), dtype=np.float64))
    with pytest.raises(ValueError, match="out of bounds"):
        cg.solve_batch([n])


def test_c99_bellman_ford_potentials_and_edge_cases():
    rng = np.random.default_rng(303)
    n, m = 80, 320
    u = rng.integers(0, n, size=m, dtype=np.uint32)
    v = rng.integers(0, n, size=m, dtype=np.uint32)
    keep = u != v
    u, v = u[keep], v[keep]
    pot = rng.uniform(-30.0, 30.0, size=n)
    w = rng.uniform(0.5, 20.0, size=u.size) + pot[v] - pot[u]

    h = bpath_py.bellman_ford_potentials(n, u, v, w)
    assert h.shape == (n,) and np.all(np.isfinite(h))
    reduced = w + h[u] - h[v]
    assert float(np.min(reduced)) >= -1e-11

    h_disc = bpath_py.bellman_ford_potentials(
        5, [0, 1, 2, 3], [1, 1, 3, 4], [-2.5, 0.5, -1.0, -3.0], as_numpy=False
    )
    assert isinstance(h_disc, array) and h_disc.typecode == "d"
    for eu, ev, ew in zip([0, 1, 2, 3], [1, 1, 3, 4], [-2.5, 0.5, -1.0, -3.0]):
        assert ew + h_disc[eu] - h_disc[ev] >= -1e-12

    assert bpath_py.bellman_ford_potentials(0, [], [], []).size == 0
    np.testing.assert_array_equal(
        bpath_py.bellman_ford_potentials(4, [], [], []), np.zeros(4)
    )

    for nc_n, nc_u, nc_v, nc_w in [
        (4, [0, 1, 2], [1, 2, 0], [1.0, 1.0, -2.5]),
        (2, [0, 1], [1, 0], [0.5, -0.6]),
        (2, [0], [0], [-1e-14]),
        (2, [0, 1], [1, 0], [1e-13, -6e-13]),
    ]:
        with pytest.raises(ValueError, match="Negative cycle"):
            bpath_py.bellman_ford_potentials(nc_n, nc_u, nc_v, nc_w)


def test_c99_brandes_betweenness_oracle_and_bit_identical_threads():
    rows, cols = 6, 6
    n = rows * cols
    idx = np.arange(n, dtype=np.int32).reshape(rows, cols)
    u = np.concatenate(
        [
            idx[:, :-1].ravel(),
            idx[:, 1:].ravel(),
            idx[:-1, :].ravel(),
            idx[1:, :].ravel(),
        ]
    )
    v = np.concatenate(
        [
            idx[:, 1:].ravel(),
            idx[:, :-1].ravel(),
            idx[1:, :].ravel(),
            idx[:-1, :].ravel(),
        ]
    )
    w = np.ones(u.size, dtype=np.float64)
    mat = sp.csr_matrix((w, (u, v)), shape=(n, n), dtype=np.float64)
    mat.sum_duplicates()

    g = bpath_py.CsrGraph.from_scipy_csr(mat)
    srcs = np.arange(n, dtype=np.uint32)
    bc_1t = g.brandes_betweenness(srcs, workers=1)
    bc_4t = g.brandes_betweenness(srcs, workers=4)
    bc_ref = _reference_brandes_directed(n, mat.indptr, mat.indices, mat.data, srcs)
    np.testing.assert_array_equal(bc_1t, bc_4t)
    np.testing.assert_allclose(bc_1t, bc_ref, rtol=1e-12, atol=1e-12)

    bc_ep_1t = g.brandes_betweenness(srcs, budget=3.0, endpoints=True, workers=1)
    bc_ep_4t = g.brandes_betweenness(srcs, budget=3.0, endpoints=True, workers=4)
    bc_ep_ref = _reference_brandes_directed(
        n, mat.indptr, mat.indices, mat.data, srcs, budget=3.0, endpoints=True
    )
    np.testing.assert_array_equal(bc_ep_1t, bc_ep_4t)
    np.testing.assert_allclose(bc_ep_1t, bc_ep_ref, rtol=1e-12, atol=1e-12)

    np.testing.assert_array_equal(
        g.brandes_betweenness(srcs, budget=0.0), np.zeros(n)
    )
    np.testing.assert_array_equal(g.brandes_betweenness([]), np.zeros(n))

    g_loop = bpath_py.CsrGraph.from_edges(
        4,
        [(0, 1, 10.0), (1, 1, 1e-16), (1, 2, 10.0), (2, 3, 10.0)],
        directed=True,
    )
    bc_loop = g_loop.brandes_betweenness([0, 1, 2, 3])
    np.testing.assert_allclose(bc_loop, [0.0, 2.0, 2.0, 0.0], atol=1e-12)

    with pytest.raises(ValueError, match="budget"):
        g.brandes_betweenness(srcs, budget=-1.0)
    with pytest.raises(ValueError, match="budget"):
        g.brandes_betweenness(srcs, budget=math.nan)
    with pytest.raises(ValueError, match="out of bounds"):
        g.brandes_betweenness([n])
    with pytest.raises(ValueError, match="out of bounds|negative"):
        g.brandes_betweenness([-1])
    g_zero = bpath_py.CsrGraph.from_edges(2, [(0, 1, 0.0)], directed=True)
    with pytest.raises(ValueError, match="strictly positive"):
        g_zero.brandes_betweenness([0])
