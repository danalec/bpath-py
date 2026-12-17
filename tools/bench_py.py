#!/usr/bin/env python3
"""
Head-to-head benchmark comparing `bpath-py` (zero-copy NumPy/buffer protocol,
GIL-releasing C99 Dial2 + IEEE-754 Radix Heap + sublinear sparse queries)
against `scipy.sparse.csgraph.dijkstra` (Cython + Fibonacci heap).
"""

import json
import os
import platform
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import scipy
from scipy import sparse
from scipy.sparse.csgraph import dijkstra as scipy_dijkstra

import bpath_py
from bpath_py import CsrGraph, Workspace

REPO = Path(__file__).resolve().parent.parent
OUT_JSON = REPO / "results" / "bpath_py_bench.json"


def build_grid(w: int, h: int, float_wide: bool):
    n = w * h
    rng = np.random.default_rng(2026 if float_wide else 1337)
    xs = np.arange(w - 1, dtype=np.uint32)
    ys = np.arange(h, dtype=np.uint32)
    hx, hy = np.meshgrid(xs, ys)
    u_h = (hy * w + hx).ravel()
    v_h = u_h + 1

    xs2 = np.arange(w, dtype=np.uint32)
    ys2 = np.arange(h - 1, dtype=np.uint32)
    vx, vy = np.meshgrid(xs2, ys2)
    u_v = (vy * w + vx).ravel()
    v_v = u_v + w

    u = np.concatenate([u_h, u_v])
    v = np.concatenate([v_h, v_v])
    m = len(u)
    if float_wide:
        w_arr = (10.0 ** rng.uniform(-2.0, 4.0, size=m)).astype(np.float64)
    else:
        w_arr = rng.integers(1, 101, size=m).astype(np.float64)

    u_dir = np.concatenate([u, v])
    v_dir = np.concatenate([v, u])
    w_dir = np.concatenate([w_arr, w_arr])
    smat = sparse.csr_matrix((w_dir, (u_dir, v_dir)), shape=(n, n))
    bg = CsrGraph.from_scipy_csr(smat)
    return bg, smat


def median_ms(fn, warmup: int, reps: int):
    for _ in range(warmup):
        res = fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        res = fn()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return round(statistics.median(ts), 3), res


def run_suite(label: str, w: int, h: int, float_wide: bool, cutoff: float, reps: int):
    bg, smat = build_grid(w, h, float_wide)
    n = bg.num_nodes
    src = (h // 2) * w + (w // 2)
    tgt = (h - 30) * w + (w - 30)
    print(f"\n=== {label} (n={n:,}, arcs={bg.num_arcs:,}) ===")

    ws = Workspace()
    d_buf = np.empty(n, dtype=np.float64)

    # Verify exactness vs SciPy csgraph.dijkstra
    ref = scipy_dijkstra(smat, directed=True, indices=src)
    _, info = bg.sssp(src, d_out=d_buf, workspace=ws)
    np.testing.assert_allclose(d_buf, ref, rtol=1e-11, atol=1e-11)

    # 1. Full SSSP (1 source, zero-copy into d_buf vs SciPy csgraph)
    sp_ms, _ = median_ms(lambda: scipy_dijkstra(smat, directed=True, indices=src), 1, reps)
    bp_ms, _ = median_ms(lambda: bg.sssp(src, d_out=d_buf, workspace=ws), 2, reps)
    speed_sssp = round(sp_ms / bp_ms, 2)
    print(f"  Full SSSP ({info.executor_used:7s}):           scipy={sp_ms:7.2f} ms | bpath-py={bp_ms:6.2f} ms ({speed_sssp:5.2f}x)")

    # 2. Sublinear bounded isochrone (query_sparse vs SciPy csgraph limit=)
    sp_lim_ms, sp_lim = median_ms(lambda: scipy_dijkstra(smat, directed=True, indices=src, limit=cutoff), 1, reps)
    bp_iso_ms, bp_iso = median_ms(lambda: bg.driving_distance([src], cutoff, workspace=ws), 2, reps * 3)
    assert len(bp_iso.nodes) == int(np.isfinite(sp_lim).sum())
    speed_iso = round(sp_lim_ms / max(bp_iso_ms, 1e-6), 2)
    print(f"  Bounded isochrone ({len(bp_iso.nodes):5,} nodes): scipy={sp_lim_ms:7.2f} ms | bpath-py={bp_iso_ms:6.3f} ms ({speed_iso:6.1f}x)")

    # 3. Point-to-point shortest path (BPATH_STOP_ANY_TARGET)
    bp_p2p_ms, (p2p_cost, p2p_path) = median_ms(lambda: bg.shortest_path(src, tgt, workspace=ws), 2, reps)
    assert abs(p2p_cost - ref[tgt]) < 1e-9
    speed_p2p = round(sp_ms / bp_p2p_ms, 2)
    print(f"  P2P shortest_path ({len(p2p_path):4d} nodes): scipy={sp_ms:7.2f} ms | bpath-py={bp_p2p_ms:6.2f} ms ({speed_p2p:5.2f}x)")

    # 4. 32-source batch SSSP: SciPy (single-thread Cython) vs bpath-py 1T vs bpath-py 8T (GIL-free ThreadPoolExecutor!)
    sources = np.linspace(0, n - 1, 32, dtype=np.int64)
    sp_32_ms, sp_32 = median_ms(lambda: scipy_dijkstra(smat, directed=True, indices=sources), 1, max(2, reps - 2))

    def run_1t():
        out = np.empty((len(sources), n), dtype=np.float64)
        for i, s in enumerate(sources):
            bg.sssp(int(s), d_out=out[i], workspace=ws)
        return out

    bp_32_1t_ms, bp_32_1t = median_ms(run_1t, 1, max(2, reps - 2))
    np.testing.assert_allclose(bp_32_1t, sp_32, rtol=1e-11, atol=1e-11)

    n_threads = min(8, os.cpu_count() or 4)
    wss = [Workspace() for _ in range(n_threads)]
    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        def run_mt():
            out = np.empty((len(sources), n), dtype=np.float64)
            def chunk(tid):
                my_ws = wss[tid]
                for i in range(tid, len(sources), n_threads):
                    bg.sssp(int(sources[i]), d_out=out[i], workspace=my_ws)
            list(pool.map(chunk, range(n_threads)))
            return out

        bp_32_mt_ms, bp_32_mt = median_ms(run_mt, 1, reps)
        np.testing.assert_allclose(bp_32_mt, sp_32, rtol=1e-11, atol=1e-11)

    sp_1t = round(sp_32_ms / bp_32_1t_ms, 2)
    sp_mt = round(sp_32_ms / bp_32_mt_ms, 2)
    print(f"  32-source batch SSSP:         scipy={sp_32_ms:7.1f} ms | bpath 1T={bp_32_1t_ms:6.1f} ms ({sp_1t:5.2f}x) | bpath {n_threads}T={bp_32_mt_ms:6.1f} ms ({sp_mt:5.2f}x)")

    return {
        "label": label,
        "nodes": n,
        "arcs": bg.num_arcs,
        "executor": info.executor_used,
        "threads": n_threads,
        "sssp": {"scipy_ms": sp_ms, "bpath_ms": bp_ms, "speedup": speed_sssp},
        "isochrone": {"nodes": len(bp_iso.nodes), "scipy_ms": sp_lim_ms, "bpath_ms": bp_iso_ms, "speedup": speed_iso},
        "p2p": {"path_len": len(p2p_path), "scipy_ms": sp_ms, "bpath_ms": bp_p2p_ms, "speedup": speed_p2p},
        "batch32": {
            "scipy_ms": sp_32_ms,
            "bpath_1t_ms": bp_32_1t_ms,
            "bpath_mt_ms": bp_32_mt_ms,
            "speedup_1t": sp_1t,
            "speedup_mt": sp_mt,
        },
    }


def main():
    (REPO / "results").mkdir(parents=True, exist_ok=True)
    r1 = run_suite("Road Grid 500K (int [1..100])", 1000, 500, False, cutoff=900.0, reps=5)
    r2 = run_suite("Road Grid 500K (float 10^6 span)", 1000, 500, True, cutoff=15.0, reps=5)

    cpu = platform.processor() or "x86_64"
    try:
        for ln in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if ln.startswith("model name"):
                cpu = ln.split(":", 1)[1].strip()
                break
    except OSError:
        pass

    payload = {
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "bpath_py": bpath_py.__version__,
            "cpu": cpu,
            "os": f"{platform.system()} {platform.release()}",
        },
        "suites": [r1, r2],
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n[done] Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
