"""Pure-stdlib tests (no NumPy/SciPy)."""

import math
from array import array
from concurrent.futures import ThreadPoolExecutor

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
    bellman_ford_potentials,
    detected_kernel,
    kernel_is_supported,
)


def test_zero_deps_stdlib_api():
    assert kernel_is_supported(detected_kernel())

    g = CsrGraph.from_edges(
        6,
        [
            (0, 1, 2.5),
            (1, 2, 3.0),
            (0, 3, 1.2),
            (3, 2, 2.1),
            (2, 4, 4.25),
        ],
        directed=False,
    )
    assert g.num_nodes == 6
    assert g.num_arcs == 10

    d, pr, info = g.sssp(0, return_pred=True, as_numpy=False)
    assert isinstance(d, array) and isinstance(pr, array)
    assert math.isclose(d[4], 7.55, abs_tol=1e-12)
    assert math.isinf(d[5]) and pr[5] == NO_NODE
    assert info.settled_count == 5

    cost, path = g.shortest_path(0, 4, as_numpy=False)
    assert math.isclose(cost, 7.55, abs_tol=1e-12)
    assert list(path) == [0, 3, 2, 4]
    assert g.shortest_path(0, 5, as_numpy=False) is None

    iso = g.driving_distance([0], 3.5, as_numpy=False)
    assert set(iso.nodes) == {0, 3, 1, 2}

    vor = g.voronoi([0, 4], as_numpy=False)
    assert len(vor.nodes) == 5

    bi = BiCsrGraph.from_csr(g)
    lm = Landmarks.build(bi, 3)
    assert lm.num_landmarks == 3
    for res in (
        g.shortest_path_astar(0, 4, [0.0] * 6, as_numpy=False),
        g.shortest_path_astar(0, 4, lambda _u: 0.0, as_numpy=False),
        bi.shortest_path_bidirectional(0, 4, as_numpy=False),
        bi.shortest_path_alt(lm, 0, 4, as_numpy=False),
        bi.shortest_path_bidirectional_alt(lm, 0, 4, as_numpy=False),
    ):
        assert res is not None
        assert math.isclose(res[0], 7.55, abs_tol=1e-12)
        assert isinstance(res[1], array) and list(res[1]) == [0, 3, 2, 4]
    assert bi.shortest_path_bidirectional_alt(lm, 0, 5, as_numpy=False) is None

    g_dir = CsrGraph.from_edges(
        5,
        [(0, 1, 2.0), (1, 4, 2.0), (1, 2, 1.0), (2, 3, 1.0), (3, 1, 1.0)],
        directed=True,
    )
    turns = TurnTable([TurnRule.forbidden(0, 1, 4)], u_turn_penalty=math.inf)
    t_cost, t_path = g_dir.shortest_path_with_turns(turns, 0, 4, as_numpy=False)
    assert math.isclose(t_cost, 7.0, abs_tol=1e-12)
    assert list(t_path) == [0, 1, 2, 3, 1, 4]

    rush = PiecewiseLinearProfile([(0.0, 2.0), (8.0, 6.0), (20.0, 2.0)], period=24.0)
    arc_0_1 = g_dir.arc_range(0)[0]
    arr, td_path = g_dir.shortest_path_time_dependent(
        0, 4, 8.0, {arc_0_1: rush}, as_numpy=False
    )
    assert math.isclose(arr, 16.0, abs_tol=1e-12)
    assert list(td_path) == [0, 1, 4]

    cg = CompactGraph.from_csr(g)
    cws = CompactWorkspace()
    cd, cinfo = cg.sssp(0, workspace=cws, as_numpy=False)
    assert isinstance(cd, array) and cd.typecode == "f"
    assert math.isclose(cd[4], 7.55, abs_tol=1e-5)
    assert cinfo.settled_count == 5
    ccost, cpath = cg.shortest_path(0, 4, workspace=cws, as_numpy=False)
    assert math.isclose(ccost, 7.55, abs_tol=1e-5)
    assert list(cpath) == [0, 3, 2, 4]
    ciso = cg.driving_distance([0], 3.5, workspace=cws, as_numpy=False)
    assert isinstance(ciso.distances, array) and ciso.distances.typecode == "f"
    assert set(ciso.nodes) == {0, 3, 1, 2}

    def run_src(s):
        ws = Workspace()
        dist, _ = g.sssp(s, workspace=ws, as_numpy=False)
        return list(dist)

    with ThreadPoolExecutor(max_workers=4) as pool:
        res = list(pool.map(run_src, [0, 1, 2, 3, 4]))
    assert math.isclose(res[0][4], 7.55, abs_tol=1e-12)
    assert math.isclose(res[4][0], 7.55, abs_tol=1e-12)

    bc = g.brandes_betweenness([0, 1, 2, 3, 4], workers=2, as_numpy=False)
    assert isinstance(bc, array) and bc.typecode == "d" and len(bc) == 6
    assert math.isclose(bc[2], 6.0, abs_tol=1e-12) and math.isclose(bc[5], 0.0)

    h = bellman_ford_potentials(3, [0, 1], [1, 2], [2.0, -1.0], as_numpy=False)
    assert isinstance(h, array) and h.typecode == "d" and len(h) == 3
    assert (2.0 + h[0] - h[1]) >= -1e-12 and (-1.0 + h[1] - h[2]) >= -1e-12
