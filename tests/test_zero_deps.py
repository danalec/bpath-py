"""Pure-stdlib tests proving bpath-py works with ZERO third-party runtime dependencies."""

from array import array
from concurrent.futures import ThreadPoolExecutor
import math
import pytest

from bpath_py import CsrGraph, NO_NODE, Workspace


def test_zero_deps_stdlib_api():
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

    # Thread-safe parallel execution with zero NumPy
    def run_src(s):
        ws = Workspace()
        dist, _ = g.sssp(s, workspace=ws, as_numpy=False)
        return list(dist)

    with ThreadPoolExecutor(max_workers=4) as pool:
        res = list(pool.map(run_src, [0, 1, 2, 3, 4]))
    assert math.isclose(res[0][4], 7.55, abs_tol=1e-12)
    assert math.isclose(res[4][0], 7.55, abs_tol=1e-12)
