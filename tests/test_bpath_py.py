from array import array
from concurrent.futures import ThreadPoolExecutor

import pytest

from bpath_py import CsrGraph, Workspace

np = pytest.importorskip("numpy")
scipy_sparse = pytest.importorskip("scipy.sparse")
from scipy.sparse.csgraph import dijkstra as scipy_dijkstra


def _random_graph(n=3000, m=12000, max_w=500.0, integer=True, seed=42):
    rng = np.random.default_rng(seed)
    u = rng.integers(0, n, size=m, dtype=np.uint32)
    v = rng.integers(0, n, size=m, dtype=np.uint32)
    if integer:
        w = rng.integers(0, int(max_w) + 1, size=m).astype(np.float64)
    else:
        w = rng.uniform(0.0, max_w, size=m).astype(np.float64)
    return u, v, w


def test_all_four_executors_and_scipy_exact_agreement():
    for label, integer, max_w in [("int", True, 500.0), ("float_wide", False, 1e6)]:
        n = 3000
        u, v, w = _random_graph(n=n, m=12000, max_w=max_w, integer=integer, seed=101)
        g = CsrGraph.from_edges(n, u, v, w, directed=True)
        assert g.num_nodes == n
        assert g.num_arcs == 12000

        # Use a clean simple graph without duplicate edges for exact SciPy comparison
        edges_dedup = {}
        for a, b, wt in zip(u.tolist(), v.tolist(), w.tolist()):
            if a != b and ((a, b) not in edges_dedup or wt < edges_dedup[(a, b)]):
                edges_dedup[(a, b)] = wt
        du = np.fromiter((k[0] for k in edges_dedup), dtype=np.uint32)
        dv = np.fromiter((k[1] for k in edges_dedup), dtype=np.uint32)
        dw = np.fromiter(edges_dedup.values(), dtype=np.float64)
        g_clean = CsrGraph.from_edges(n, du, dv, dw, directed=True)
        # Note: SciPy treats explicit 0.0 as absent unless stored explicitly; check float graph
        if not integer:
            smat = scipy_sparse.csr_matrix((dw, (du, dv)), shape=(n, n))
            g_from_sp = CsrGraph.from_scipy_csr(smat)
            ref_sp = scipy_dijkstra(smat, directed=True, indices=0)
            got_sp, _ = g_from_sp.sssp(0)
            np.testing.assert_allclose(got_sp, ref_sp, rtol=1e-12, atol=1e-12)

        seeds = [0, 77, 1500]
        ref_d, _ = g_clean.solve(seeds, executor="heap4")
        for ex in ("auto", "dial2", "radix16", "radix2"):
            d, pr, rt, info = g_clean.solve(
                seeds, executor=ex, return_pred=True, return_root=True
            )
            np.testing.assert_array_equal(d, ref_d, err_msg=f"{label} {ex} dense mismatch")
            assert info.settled_count == int(np.isfinite(ref_d).sum())
            assert pr.shape == (n,) and rt.shape == (n,)
            assert set(rt[np.isfinite(d)].tolist()).issubset(set(seeds))

            sp = g_clean.query_sparse(seeds, executor=ex)
            assert len(sp.nodes) == info.settled_count
            assert np.all(np.diff(sp.distances) >= 0.0)
            np.testing.assert_array_equal(sp.distances, ref_d[sp.nodes])


def test_signed_initial_potentials_and_exclusive_cutoff_and_voronoi():
    w, h = 35, 35
    n = w * h
    us, vs, ws = [], [], []
    for y in range(h):
        for x in range(w):
            u = y * w + x
            if x + 1 < w:
                us.append(u)
                vs.append(u + 1)
                ws.append(1.0)
            if y + 1 < h:
                us.append(u)
                vs.append(u + w)
                ws.append(1.0)
    g = CsrGraph.from_edges(
        n,
        np.array(us, dtype=np.uint32),
        np.array(vs, dtype=np.uint32),
        np.array(ws, dtype=np.float64),
        directed=False,
    )

    # Signed initial potentials
    seeds = np.array([0, 500, n - 1], dtype=np.uint32)
    seed_d = np.array([-50.5, -0.0, 12.25], dtype=np.float64)
    d_ref, _ = g.solve(seeds, seed_d=seed_d, executor="heap4")
    for ex in ("auto", "radix16", "radix2"):
        d_got, _ = g.solve(seeds, seed_d=seed_d, executor=ex)
        np.testing.assert_array_equal(d_got, d_ref)

    # Inclusive vs exclusive cutoff around center (17, 17)
    center = 17 * w + 17
    inc = g.driving_distance([center], 7.0)
    exc = g.driving_distance([center], 7.0, exclusive=True)
    assert len(inc.nodes) == 2 * 7 * 7 + 2 * 7 + 1  # 113
    assert len(exc.nodes) == 2 * 6 * 6 + 2 * 6 + 1  # 85

    # Cardinality cap K = 20
    cap = g.query_sparse([center], max_settled=20)
    assert cap.info.early_stopped and len(cap.nodes) == 20

    # P2P shortest path (0,0) -> (34,34) = 68.0
    cost, path = g.shortest_path(0, n - 1)
    assert cost == 68.0
    assert int(path[0]) == 0 and int(path[-1]) == n - 1 and len(path) == 69

    # Voronoi 4 corners
    corners = [0, w - 1, (h - 1) * w, n - 1]
    vor = g.voronoi(corners)
    assert len(vor.nodes) == n
    for node, root, dist in zip(vor.nodes.tolist(), vor.roots.tolist(), vor.distances.tolist()):
        x, y = node % w, node // w
        rx, ry = root % w, root // w
        d_min = min(abs(x - (c % w)) + abs(y - (c // w)) for c in corners)
        assert dist == float(d_min)
        assert abs(x - rx) + abs(y - ry) == d_min


def test_pure_stdlib_zero_numpy_mode_and_multithreaded_gil_release():
    # Pure Python tuple iterable + stdlib array output (as_numpy=False)
    g = CsrGraph.from_edges(5, [(0, 1, 2.0), (1, 2, 3.0), (0, 3, 1.5), (3, 2, 1.0), (2, 4, 4.0)])
    d, info = g.sssp(0, as_numpy=False)
    assert isinstance(d, array)
    assert d[4] == 6.5 and info.settled_count == 5

    # Multithreaded GIL-free parallel stress on 10K-node graph across 8 threads
    n = 10_000
    u, v, w = _random_graph(n=n, m=40_000, max_w=100.0, integer=True, seed=555)
    g_big = CsrGraph.from_edges(n, u, v, w, directed=True)
    sources = list(range(64))
    ref = [g_big.sssp(s)[0] for s in sources]

    def worker(s):
        ws = Workspace()
        d_out = np.empty(n, dtype=np.float64)
        g_big.sssp(s, d_out=d_out, workspace=ws)
        return d_out

    with ThreadPoolExecutor(max_workers=8) as pool:
        par = list(pool.map(worker, sources))

    for r, p in zip(ref, par):
        np.testing.assert_array_equal(r, p)


def test_validation_errors():
    with pytest.raises(ValueError):
        CsrGraph.from_edges(4, [(0, 1, -1.0)])
    with pytest.raises(ValueError):
        CsrGraph.from_edges(4, [(0, 1, float("nan"))])
    with pytest.raises(ValueError):
        CsrGraph.from_edges(4, [(-1, 1, 1.0)])
    with pytest.raises(ValueError):
        CsrGraph.from_edges(-1, [])

    g = CsrGraph.from_edges(4, [(0, 1, 1.0), (1, 2, 2.0)])
    with pytest.raises(ValueError):
        g.sssp(99)
    with pytest.raises(ValueError):
        g.solve([0, 0])
    with pytest.raises(ValueError):
        g.solve([0], budget=float("nan"))
    with pytest.raises(ValueError):
        g.solve([0], targets=[2], stop_any=True, stop_all=True)
    with pytest.raises(ValueError):
        g.query_sparse([0], targets=[2], stop_any=True, stop_all=True)
    with pytest.raises(ValueError):
        g.solve([0], max_settled=-1)
    with pytest.raises(ValueError):
        g.shortest_path(-1, 2)
    with pytest.raises(ValueError):
        g.shortest_path(0, -1)

    # Negative-infinity budget must settle 0 vertices, not act as +inf
    d_neg_inf, info_neg_inf = g.solve([0], budget=float("-inf"))
    assert info_neg_inf.settled_count == 0
    assert np.all(np.isinf(d_neg_inf[1:]))
    sp_neg_inf = g.query_sparse([0], budget=float("-inf"))
    assert len(sp_neg_inf.nodes) == 0 and sp_neg_inf.info.settled_count == 0

    # Output buffer dtype validation
    with pytest.raises(TypeError):
        g.sssp(0, d_out=np.empty(8, dtype=np.float32))
    with pytest.raises(TypeError):
        g.sssp(0, return_pred=True, pr_out=np.empty(4, dtype=np.int64))

    # Non-native endianness buffers rejected instead of misread
    non_native_u4 = ">u4" if np.little_endian else "<u4"
    non_native_f8 = ">f8" if np.little_endian else "<f8"
    with pytest.raises(TypeError):
        CsrGraph.from_edges(
            3,
            np.array([0], dtype=non_native_u4),
            np.array([1], dtype=np.uint32),
            np.array([1.0], dtype=np.float64),
        )
    with pytest.raises(TypeError):
        CsrGraph.from_edges(
            3,
            np.array([0], dtype=np.uint32),
            np.array([1], dtype=np.uint32),
            np.array([1.0], dtype=non_native_f8),
        )

    # Unsigned integer weights & empty graphs work cleanly
    g_u32w = CsrGraph.from_edges(
        3,
        np.array([0, 1], dtype=np.uint32),
        np.array([1, 2], dtype=np.uint32),
        np.array([2, 5], dtype=np.uint32),
    )
    d_u32w, _ = g_u32w.sssp(0)
    assert d_u32w[2] == 7.0

    g_empty = CsrGraph.from_csr(
        0,
        np.array([0], dtype=np.uint32),
        np.array([], dtype=np.uint32),
        np.array([], dtype=np.float64),
    )
    assert g_empty.num_nodes == 0 and g_empty.num_arcs == 0
    assert g.shortest_path(1, 1)[0] == 0.0
    assert g.shortest_path(1, 1)[1].tolist() == [1]
