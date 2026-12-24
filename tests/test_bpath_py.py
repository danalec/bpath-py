import itertools
import math
from array import array
from concurrent.futures import ThreadPoolExecutor

import pytest

from bpath_py import (
    NO_NODE,
    BiCsrGraph,
    CompactGraph,
    CompactWorkspace,
    CsrGraph,
    Landmarks,
    PiecewiseLinearProfile,
    TurnRule,
    TurnTable,
    Workspace,
    detected_kernel,
    kernel_is_supported,
)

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


def _build_grid(w=35, h=35, weight=1.0):
    n = w * h
    us, vs, ws = [], [], []
    for y in range(h):
        for x in range(w):
            u = y * w + x
            if x + 1 < w:
                us.append(u)
                vs.append(u + 1)
                ws.append(weight)
            if y + 1 < h:
                us.append(u)
                vs.append(u + w)
                ws.append(weight)
    return CsrGraph.from_edges(
        n,
        np.array(us, dtype=np.uint32),
        np.array(vs, dtype=np.uint32),
        np.array(ws, dtype=np.float64),
        directed=False,
    )


def _path_cost(g: CsrGraph, path) -> float:
    total = 0.0
    for a, b in itertools.pairwise(path):
        best = math.inf
        for v, w in g.neighbors(int(a)):
            if v == int(b) and w < best:
                best = w
        assert math.isfinite(best), f"Missing edge {a} -> {b}"
        total += best
    return total


def test_all_four_executors_and_scipy_exact_agreement():
    for label, integer, max_w in [("int", True, 500.0), ("float_wide", False, 1e6)]:
        n = 3000
        u, v, w = _random_graph(n=n, m=12000, max_w=max_w, integer=integer, seed=101)
        g = CsrGraph.from_edges(n, u, v, w, directed=True)
        assert g.num_nodes == n
        assert g.num_arcs == 12000

        edges_dedup = {}
        for a, b, wt in zip(u.tolist(), v.tolist(), w.tolist()):
            if a != b and ((a, b) not in edges_dedup or wt < edges_dedup[(a, b)]):
                edges_dedup[(a, b)] = wt
        du = np.fromiter((k[0] for k in edges_dedup), dtype=np.uint32)
        dv = np.fromiter((k[1] for k in edges_dedup), dtype=np.uint32)
        dw = np.fromiter(edges_dedup.values(), dtype=np.float64)
        g_clean = CsrGraph.from_edges(n, du, dv, dw, directed=True)
        # SciPy treats explicit 0.0 as absent, so compare on strictly positive float weights.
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
            np.testing.assert_array_equal(
                d, ref_d, err_msg=f"{label} {ex} dense mismatch"
            )
            assert info.settled_count == int(np.isfinite(ref_d).sum())
            assert pr.shape == (n,) and rt.shape == (n,)
            assert set(rt[np.isfinite(d)].tolist()).issubset(set(seeds))

            ws = Workspace()
            sp = g_clean.query_sparse(seeds, executor=ex, workspace=ws)
            assert len(sp.nodes) == info.settled_count
            assert np.all(np.diff(sp.distances) >= 0.0)
            np.testing.assert_array_equal(sp.distances, ref_d[sp.nodes])
            if len(sp.nodes) > 0:
                v0 = int(sp.nodes[0])
                nd = ws.sparse_node(v0)
                assert nd is not None and nd[0] == float(sp.distances[0])


def test_runtime_simd_kernel_detection_and_parity():
    tier = detected_kernel()
    assert tier in ("scalar", "swar", "swar_pipe", "simd128", "avx2", "avx512")
    assert kernel_is_supported("auto")
    assert kernel_is_supported("scalar")
    assert kernel_is_supported(tier)

    supported = [
        k
        for k in ("auto", "scalar", "swar", "swar_pipe", "simd128", "avx2", "avx512")
        if kernel_is_supported(k)
    ]
    for integer, max_w in [(True, 100.0), (False, 1000.0)]:
        n = 1500
        u, v, w = _random_graph(n=n, m=6000, max_w=max_w, integer=integer, seed=77)
        g = CsrGraph.from_edges(n, u, v, w, directed=True)
        ref_d, _ = g.sssp(0, executor="heap4", kernel="scalar")
        for k in supported:
            d, _ = g.sssp(0, kernel=k)
            np.testing.assert_array_equal(
                d, ref_d, err_msg=f"kernel={k} integer={integer} dense mismatch"
            )
            sp = g.query_sparse([0], budget=250.0, kernel=k)
            np.testing.assert_array_equal(sp.distances, ref_d[sp.nodes])

    with pytest.raises(ValueError):
        kernel_is_supported("avx999")


def test_signed_initial_potentials_and_exclusive_cutoff_and_voronoi():
    w, h = 35, 35
    n = w * h
    g = _build_grid(w, h, 1.0)

    seeds = np.array([0, 500, n - 1], dtype=np.uint32)
    seed_d = np.array([-50.5, -0.0, 12.25], dtype=np.float64)
    d_ref, _ = g.solve(seeds, seed_d=seed_d, executor="heap4")
    for ex in ("auto", "radix16", "radix2"):
        d_got, _ = g.solve(seeds, seed_d=seed_d, executor=ex)
        np.testing.assert_array_equal(d_got, d_ref)

    center = 17 * w + 17
    inc = g.driving_distance([center], 7.0)
    exc = g.driving_distance([center], 7.0, exclusive=True)
    assert len(inc.nodes) == 2 * 7 * 7 + 2 * 7 + 1
    assert len(exc.nodes) == 2 * 6 * 6 + 2 * 6 + 1

    cap = g.query_sparse([center], max_settled=20)
    assert cap.info.early_stopped and len(cap.nodes) == 20

    cost, path = g.shortest_path(0, n - 1)
    assert cost == 68.0
    assert int(path[0]) == 0 and int(path[-1]) == n - 1 and len(path) == 69

    corners = [0, w - 1, (h - 1) * w, n - 1]
    vor = g.voronoi(corners)
    assert len(vor.nodes) == n
    for node, root, dist in zip(
        vor.nodes.tolist(), vor.roots.tolist(), vor.distances.tolist()
    ):
        x, y = node % w, node // w
        rx, ry = root % w, root // w
        d_min = min(abs(x - (c % w)) + abs(y - (c // w)) for c in corners)
        assert dist == float(d_min)
        assert abs(x - rx) + abs(y - ry) == d_min


def test_goal_directed_astar_bidirectional_alt_and_bialt():
    w, h = 40, 30
    n = w * h
    g = _build_grid(w, h, 1.0)
    bi = g.to_bidirectional()
    assert bi.num_nodes == n and bi.num_arcs == g.num_arcs

    lm_8 = bi.build_landmarks(8)
    assert lm_8.num_nodes == n and lm_8.num_landmarks == 8
    assert len(lm_8.selected) == 8

    # k > 32 exercises the heap landmark buffer fallback.
    lm_35 = Landmarks.build(bi, 35)
    assert lm_35.num_landmarks == 35

    start, goal = 0, n - 1
    gx, gy = goal % w, goal // w
    xs = np.arange(n, dtype=np.int64) % w
    ys = np.arange(n, dtype=np.int64) // w
    h_arr = (np.abs(xs - gx) + np.abs(ys - gy)).astype(np.float64)

    ref_cost, _ = g.shortest_path(start, goal)
    assert ref_cost == float((w - 1) + (h - 1))

    for label, res in [
        ("astar_arr", g.shortest_path_astar(start, goal, h_arr)),
        (
            "astar_fn",
            g.shortest_path_astar(
                start, goal, lambda u: float(abs(u % w - gx) + abs(u // w - gy))
            ),
        ),
        ("bidir", bi.shortest_path_bidirectional(start, goal)),
        ("alt_8", g.shortest_path_alt(lm_8, start, goal)),
        ("bi_alt_8", bi.shortest_path_bidirectional_alt(lm_8, start, goal)),
        ("alt_35", bi.shortest_path_alt(lm_35, start, goal)),
        ("bi_alt_35", bi.shortest_path_bidirectional_alt(lm_35, start, goal)),
    ]:
        assert res is not None, label
        cost, path = res
        assert cost == ref_cost, f"{label}: {cost} != {ref_cost}"
        assert int(path[0]) == start and int(path[-1]) == goal
        assert math.isclose(_path_cost(g, path), cost, abs_tol=1e-9)

    d_goal, _ = g.sssp(goal)
    for u in range(0, n, 37):
        hf = lm_8.heuristic_forward(u, goal)
        hb = lm_8.heuristic_backward(start, u)
        assert 0.0 <= hf <= d_goal[u] + 1e-9
        assert 0.0 <= hb

    rng = np.random.default_rng(2026)
    nd = 120
    u1 = rng.integers(0, 60, size=240, dtype=np.uint32)
    v1 = rng.integers(0, 60, size=240, dtype=np.uint32)
    u2 = rng.integers(60, 120, size=240, dtype=np.uint32)
    v2 = rng.integers(60, 120, size=240, dtype=np.uint32)
    uu = np.concatenate([u1, u2])
    vv = np.concatenate([v1, v2])
    ww = rng.uniform(0.1, 50.0, size=len(uu)).astype(np.float64)
    bi_d = BiCsrGraph.from_edges(nd, uu, vv, ww, directed=True)
    lm_d = bi_d.build_landmarks(36)

    for s, t in [(0, 15), (15, 42), (60, 99), (0, 75), (80, 5), (10, 10)]:
        d_all, _ = bi_d.forward.sssp(s)
        expected = d_all[t]
        for res in (
            bi_d.forward.shortest_path(s, t),
            bi_d.shortest_path_bidirectional(s, t),
            bi_d.shortest_path_alt(lm_d, s, t),
            bi_d.shortest_path_bidirectional_alt(lm_d, s, t),
        ):
            if math.isinf(expected):
                assert res is None
            else:
                assert res is not None
                cost, path = res
                assert math.isclose(cost, expected, rel_tol=1e-11, abs_tol=1e-11)
                assert int(path[0]) == s and int(path[-1]) == t
                assert math.isclose(_path_cost(bi_d.forward, path), cost, abs_tol=1e-9)

    def bad_h(_u):
        raise RuntimeError("boom heuristic")

    with pytest.raises(RuntimeError, match="boom heuristic"):
        g.shortest_path_astar(0, n - 1, bad_h)


def test_fifo_time_dependent_routing():
    rush = PiecewiseLinearProfile([(0.0, 2.0), (8.0, 6.0), (20.0, 2.0)], period=24.0)
    assert rush.period == 24.0
    assert rush.breakpoints == [(0.0, 2.0), (8.0, 6.0), (20.0, 2.0)]
    assert math.isclose(rush.eval(8.0), 6.0, abs_tol=1e-12)
    assert math.isclose(rush(32.0), 6.0, abs_tol=1e-12)

    clamped = PiecewiseLinearProfile([(5.0, 3.0), (10.0, 8.0)])
    assert clamped.period is None
    assert clamped.eval(0.0) == 3.0
    assert clamped.eval(20.0) == 8.0

    with pytest.raises(ValueError):
        PiecewiseLinearProfile([(0.0, 10.0), (2.0, 5.0)])
    with pytest.raises(ValueError):
        PiecewiseLinearProfile([(0.0, 1.0), (10.0, 10.0)], period=12.0)
    with pytest.raises(ValueError):
        PiecewiseLinearProfile([])

    g = CsrGraph.from_edges(
        5,
        [(0, 1, 2.0), (1, 4, 2.0), (1, 2, 1.0), (2, 3, 1.0), (3, 1, 1.0)],
        directed=True,
    )
    lo0, hi0 = g.arc_range(0)
    assert hi0 - lo0 == 1
    arc_0_1 = lo0
    assert g.edge(arc_0_1) == (1, 2.0)

    seq = [rush if i == arc_0_1 else None for i in range(g.num_arcs)]
    fn = lambda ei, t: rush.eval(t) if ei == arc_0_1 else g.edge(ei)[1]

    for tt in ({arc_0_1: rush}, seq, fn):
        arr, path = g.shortest_path_time_dependent(0, 4, 8.0, tt)
        assert math.isclose(arr, 16.0, abs_tol=1e-12)
        assert path.tolist() == [0, 1, 4]

        d_arr, pr, info = g.solve_time_dependent([0], 8.0, tt, return_pred=True)
        assert math.isclose(d_arr[4], 16.0, abs_tol=1e-12)
        assert int(pr[4]) == 1 and int(pr[1]) == 0
        assert info.settled_count == 5

    arr_u, path_u = g.shortest_path_time_dependent(0, 4, 8.0, rush)
    assert path_u.tolist() == [0, 1, 4]
    expected_u = 8.0 + rush.eval(8.0) + rush.eval(8.0 + rush.eval(8.0))
    assert math.isclose(arr_u, expected_u, abs_tol=1e-12)

    def bad_tt(_ei, _t):
        raise RuntimeError("boom tt")

    with pytest.raises(RuntimeError, match="boom tt"):
        g.shortest_path_time_dependent(0, 4, 0.0, bad_tt)
    with pytest.raises(ValueError):
        g.shortest_path_time_dependent(0, 4, 0.0, lambda _ei, _t: -1.0)


def test_turn_restrictions_ploop_and_line_graph_oracle():
    g = CsrGraph.from_edges(
        5,
        [(0, 1, 2.0), (1, 4, 2.0), (1, 2, 1.0), (2, 3, 1.0), (3, 1, 1.0)],
        directed=True,
    )
    turns = TurnTable([TurnRule.forbidden(0, 1, 4)], u_turn_penalty=math.inf)
    assert len(turns) == 1
    assert math.isinf(turns.u_turn_penalty)
    assert math.isinf(turns.penalty(0, 1, 4))
    assert math.isinf(turns.penalty(0, 1, 0))
    assert turns.penalty(3, 1, 4) == 0.0

    cost, path = g.shortest_path_with_turns(turns, 0, 4)
    assert math.isclose(cost, 7.0, abs_tol=1e-12)
    assert path.tolist() == [0, 1, 2, 3, 1, 4]

    rng = np.random.default_rng(999)
    n = 30
    edges = []
    for u in range(n):
        for _ in range(4):
            v = int(rng.integers(0, n))
            if v != u:
                edges.append((u, v, float(rng.integers(1, 20))))
    gr = CsrGraph.from_edges(n, edges, directed=True)
    m = gr.num_arcs
    arcs = []
    for u in range(n):
        lo, hi = gr.arc_range(u)
        for ei in range(lo, hi):
            v, wt = gr.edge(ei)
            arcs.append((u, v, wt))

    rules = []
    for _ in range(40):
        u = int(rng.integers(0, n))
        v = int(rng.integers(0, n))
        w = int(rng.integers(0, n))
        pen = math.inf if rng.random() < 0.5 else float(rng.integers(1, 15))
        rules.append(TurnRule(u, v, w, pen))
    tt = TurnTable(rules, u_turn_penalty=5.0)

    for start, goal in [(0, 15), (3, 27), (12, 5), (7, 7)]:
        got = gr.shortest_path_with_turns(tt, start, goal)
        if start == goal:
            assert got is not None and got[0] == 0.0 and got[1].tolist() == [start]
            continue

        lg_edges = []
        s_node, t_node = m, m + 1
        lo_s, hi_s = gr.arc_range(start)
        for ei in range(lo_s, hi_s):
            lg_edges.append((s_node, ei, arcs[ei][2]))
        for ei, (u, v, _w_in) in enumerate(arcs):
            if v == goal:
                lg_edges.append((ei, t_node, 0.0))
            lo_v, hi_v = gr.arc_range(v)
            for ej in range(lo_v, hi_v):
                w_node = arcs[ej][1]
                pen = tt.penalty(u, v, w_node)
                if math.isfinite(pen):
                    lg_edges.append((ei, ej, pen + arcs[ej][2]))
        lg = CsrGraph.from_edges(m + 2, lg_edges, directed=True)
        d_lg, _ = lg.sssp(s_node)
        ref = d_lg[t_node]
        if math.isinf(ref):
            assert got is None
        else:
            assert got is not None
            assert math.isclose(got[0], ref, rel_tol=1e-11, abs_tol=1e-11)


def test_compact_graph_mode_and_multithreaded():
    g_int = _build_grid(30, 30, 1.0)
    cg_int = g_int.to_compact()
    assert cg_int.num_nodes == g_int.num_nodes
    assert cg_int.num_arcs == g_int.num_arcs
    assert cg_int.all_integer_weights is True
    assert cg_int.max_weight == 1.0
    assert cg_int.memory_bytes == (g_int.num_nodes + 1) * 4 + g_int.num_arcs * 8

    d_ref, _ = g_int.sssp(0)
    d_c, pr_c, info_c = cg_int.sssp(0, return_pred=True)
    assert d_c.dtype == np.float32 and pr_c.dtype == np.uint32
    np.testing.assert_allclose(d_c, d_ref, rtol=1e-6, atol=1e-6)
    assert info_c.settled_count == g_int.num_nodes

    cws = CompactWorkspace()
    iso_c = cg_int.driving_distance([0], 8.0, workspace=cws)
    iso_ref = g_int.driving_distance([0], 8.0)
    assert iso_c.distances.dtype == np.float32
    assert set(iso_c.nodes.tolist()) == set(iso_ref.nodes.tolist())
    assert cws.sparse_node(0) is not None
    assert cws.sparse_node(g_int.num_nodes - 1) is None

    vor_c = cg_int.voronoi([0, g_int.num_nodes - 1])
    assert len(vor_c.nodes) == g_int.num_nodes

    p2p_c = cg_int.shortest_path(0, g_int.num_nodes - 1)
    assert p2p_c is not None and p2p_c[0] == 58.0 and len(p2p_c[1]) == 59

    n = 2000
    u, v, w = _random_graph(n=n, m=8000, max_w=250.0, integer=False, seed=321)
    smat = scipy_sparse.csr_matrix((w, (u, v)), shape=(n, n))
    g_f = CsrGraph.from_scipy_csr(smat)
    cg_f = CompactGraph.from_scipy_csr(smat)
    assert cg_f.all_integer_weights is False

    sources = list(range(16))
    refs = [g_f.sssp(s)[0] for s in sources]

    def worker(s):
        ws_loc = CompactWorkspace()
        buf = np.empty(n, dtype=np.float32)
        cg_f.sssp(s, d_out=buf, workspace=ws_loc)
        return buf

    with ThreadPoolExecutor(max_workers=4) as pool:
        got_list = list(pool.map(worker, sources))
    for r, p in zip(refs, got_list):
        np.testing.assert_allclose(p, r, rtol=1e-5, atol=1e-4)

    with pytest.raises(TypeError):
        cg_int.sssp(0, d_out=np.empty(cg_int.num_nodes, dtype=np.float64))


def test_shared_workspace_interleaving_stress():
    g = _build_grid(20, 20, 1.0)
    bi = g.to_bidirectional()
    lm = bi.build_landmarks(8)
    turns = TurnTable([TurnRule.forbidden(0, 1, 2)], u_turn_penalty=math.inf)
    prof = PiecewiseLinearProfile([(0.0, 1.0), (10.0, 2.0)], period=24.0)
    ws = Workspace()

    for step in range(25):
        s = (step * 17) % g.num_nodes
        t = (step * 53 + 7) % g.num_nodes
        d_ref, _ = g.sssp(s, workspace=ws)
        iso = g.driving_distance([s], 5.0, workspace=ws)
        assert len(iso.nodes) >= 1
        p1 = g.shortest_path(s, t, workspace=ws)
        p2 = bi.shortest_path_bidirectional(s, t, workspace=ws)
        p3 = g.shortest_path_alt(lm, s, t, workspace=ws)
        p4 = bi.shortest_path_bidirectional_alt(lm, s, t, workspace=ws)
        p5 = g.shortest_path_astar(s, t, lambda _u: 0.0, workspace=ws)
        assert p1[0] == d_ref[t]
        assert p2[0] == d_ref[t]
        assert p3[0] == d_ref[t]
        assert p4[0] == d_ref[t]
        assert p5[0] == d_ref[t]
        td = g.shortest_path_time_dependent(s, t, 0.0, prof, workspace=ws)
        assert td is not None and td[0] >= 0.0
        tr = g.shortest_path_with_turns(turns, s, t, workspace=ws)
        assert tr is not None
        if step % 10 == 0:
            ws.reset()


def test_pure_stdlib_zero_numpy_mode_and_multithreaded_gil_release():
    g = CsrGraph.from_edges(
        5, [(0, 1, 2.0), (1, 2, 3.0), (0, 3, 1.5), (3, 2, 1.0), (2, 4, 4.0)]
    )
    d, info = g.sssp(0, as_numpy=False)
    assert isinstance(d, array)
    assert d[4] == 6.5 and info.settled_count == 5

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

    d_neg_inf, info_neg_inf = g.solve([0], budget=float("-inf"))
    assert info_neg_inf.settled_count == 0
    assert np.all(np.isinf(d_neg_inf[1:]))
    sp_neg_inf = g.query_sparse([0], budget=float("-inf"))
    assert len(sp_neg_inf.nodes) == 0 and sp_neg_inf.info.settled_count == 0

    with pytest.raises(TypeError):
        g.sssp(0, d_out=np.empty(8, dtype=np.float32))
    with pytest.raises(TypeError):
        g.sssp(0, return_pred=True, pr_out=np.empty(4, dtype=np.int64))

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
    assert NO_NODE == 0xFFFF_FFFF


def test_native_c99_solve_batch_and_sparse_csr_buffers():
    w, h = 25, 25
    n = w * h
    g = _build_grid(w, h, 1.0)
    sources = np.array([0, 17, 125, 312, 624], dtype=np.uint32)

    ref_d = np.vstack([g.sssp(int(s))[0] for s in sources])
    for workers in (1, 4):
        got_d, got_p = g.solve_batch(
            sources,
            workers=workers,
            no_pred_sentinel=-9999,
            return_pred=True,
        )
        np.testing.assert_array_equal(got_d, ref_d)
        assert got_p.shape == (len(sources), n) and got_p.dtype == np.int32
        for row_i, s in enumerate(sources.tolist()):
            assert got_p[row_i, s] == -9999

        # Bounded batch with custom sentinel
        got_bd, got_bp = g.solve_batch(
            sources,
            budget=6.0,
            workers=workers,
            no_pred_sentinel=-9999,
            return_pred=True,
        )
        expected_bd = np.where(ref_d <= 6.0, ref_d, np.inf)
        np.testing.assert_array_equal(got_bd, expected_bd)
        assert np.all(got_bp[~np.isfinite(got_bd)] == -9999)

        # Native C99 parallel sparse/k-NN CSR buffers
        indptr, cols, vals = g.query_sparse_csr_buffers(
            sources,
            max_settled=11,
            keep_k=10,
            include_self=False,
            workers=workers,
        )
        assert indptr.shape == (len(sources) + 1,) and indptr.dtype == np.int64
        assert int(indptr[-1]) == len(sources) * 10
        mat = scipy_sparse.csr_array((vals, cols, indptr), shape=(len(sources), n))
        for row_i, s in enumerate(sources.tolist()):
            lo, hi = int(indptr[row_i]), int(indptr[row_i + 1])
            rcols = cols[lo:hi]
            rvals = vals[lo:hi]
            assert np.all(np.diff(rcols) > 0)
            assert s not in rcols.tolist()
            np.testing.assert_array_equal(rvals, ref_d[row_i, rcols])
            kth = np.partition(ref_d[row_i], 10)[10]
            assert np.all(rvals <= kth)
            assert mat[row_i, int(rcols[0])] == rvals[0]

    # Empty sources edge case
    ind0, col0, val0 = g.query_sparse_csr_buffers([], keep_k=5)
    assert ind0.tolist() == [0] and col0.size == 0 and val0.size == 0
    d0 = g.solve_batch([])
    assert d0.shape == (0, n)

