#!/usr/bin/env python3
"""
Head-to-head benchmark comparing `bpath-py` v0.2 (runtime SIMD dispatch,
zero-copy NumPy/buffer protocol, GIL-releasing C99 Dial2 + Radix16,
goal-directed Bidirectional / ALT / Bi-ALT, 8 B/arc CompactGraph, and
FIFO time-dependent / turn-restricted routing) against
`scipy.sparse.csgraph.dijkstra` (Cython + Fibonacci heap).
"""

import json
import math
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
from bpath_py import (
    BiCsrGraph,
    CompactGraph,
    CompactWorkspace,
    CsrGraph,
    PiecewiseLinearProfile,
    TurnRule,
    TurnTable,
    Workspace,
    detected_kernel,
)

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
    sp_ms, _ = median_ms(
        lambda: scipy_dijkstra(smat, directed=True, indices=src), 1, reps
    )
    bp_ms, _ = median_ms(lambda: bg.sssp(src, d_out=d_buf, workspace=ws), 2, reps)
    speed_sssp = round(sp_ms / bp_ms, 2)
    print(
        f"  Full SSSP ({info.executor_used:7s}):           scipy={sp_ms:7.2f} ms | bpath-py={bp_ms:6.2f} ms ({speed_sssp:5.2f}x)"
    )

    # 2. Sublinear bounded isochrone (query_sparse vs SciPy csgraph limit=)
    sp_lim_ms, sp_lim = median_ms(
        lambda: scipy_dijkstra(smat, directed=True, indices=src, limit=cutoff), 1, reps
    )
    bp_iso_ms, bp_iso = median_ms(
        lambda: bg.driving_distance([src], cutoff, workspace=ws), 2, reps * 3
    )
    assert len(bp_iso.nodes) == int(np.isfinite(sp_lim).sum())
    speed_iso = round(sp_lim_ms / max(bp_iso_ms, 1e-6), 2)
    print(
        f"  Bounded isochrone ({len(bp_iso.nodes):5,} nodes): scipy={sp_lim_ms:7.2f} ms | bpath-py={bp_iso_ms:6.3f} ms ({speed_iso:6.1f}x)"
    )

    # 3. Point-to-point shortest path (generational Dial2 u32 / Radix16)
    bp_p2p_ms, (p2p_cost, p2p_path) = median_ms(
        lambda: bg.shortest_path(src, tgt, workspace=ws), 2, reps
    )
    assert abs(p2p_cost - ref[tgt]) < 1e-9
    speed_p2p = round(sp_ms / bp_p2p_ms, 2)
    print(
        f"  P2P shortest_path ({len(p2p_path):4d} nodes): scipy={sp_ms:7.2f} ms | bpath-py={bp_p2p_ms:6.2f} ms ({speed_p2p:5.2f}x)"
    )

    # 4. 32-source batch SSSP: SciPy vs bpath-py 1T vs bpath-py 8T (GIL-free)
    sources = np.linspace(0, n - 1, 32, dtype=np.int64)
    sp_32_ms, sp_32 = median_ms(
        lambda: scipy_dijkstra(smat, directed=True, indices=sources),
        1,
        max(2, reps - 2),
    )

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
    print(
        f"  32-source batch SSSP:         scipy={sp_32_ms:7.1f} ms | bpath 1T={bp_32_1t_ms:6.1f} ms ({sp_1t:5.2f}x) | bpath {n_threads}T={bp_32_mt_ms:6.1f} ms ({sp_mt:5.2f}x)"
    )

    return {
        "label": label,
        "nodes": n,
        "arcs": bg.num_arcs,
        "executor": info.executor_used,
        "threads": n_threads,
        "sssp": {"scipy_ms": sp_ms, "bpath_ms": bp_ms, "speedup": speed_sssp},
        "isochrone": {
            "nodes": len(bp_iso.nodes),
            "scipy_ms": sp_lim_ms,
            "bpath_ms": bp_iso_ms,
            "speedup": speed_iso,
        },
        "p2p": {
            "path_len": len(p2p_path),
            "scipy_ms": sp_ms,
            "bpath_ms": bp_p2p_ms,
            "speedup": speed_p2p,
        },
        "batch32": {
            "scipy_ms": sp_32_ms,
            "bpath_1t_ms": bp_32_1t_ms,
            "bpath_mt_ms": bp_32_mt_ms,
            "speedup_1t": sp_1t,
            "speedup_mt": sp_mt,
        },
    }


def run_v02_breakthroughs(w: int = 1000, h: int = 500, reps: int = 5):
    print("\n=== v0.2 Capabilities (500K Road Grid: ALT / Bi-ALT / CompactGraph / Routing) ===")
    bg_int, smat_int = build_grid(w, h, float_wide=False)
    bg_flt, _ = build_grid(w, h, float_wide=True)
    n = bg_int.num_nodes
    ws = Workspace()

    # 1. Goal-directed Bidirectional / ALT(16) / Bi-ALT(16)
    bi = BiCsrGraph.from_csr(bg_int)
    t_lm0 = time.perf_counter()
    lm = bi.build_landmarks(16, workspace=ws)
    lm_build_ms = round((time.perf_counter() - t_lm0) * 1000.0, 2)

    # Full-diagonal P2P: 0 -> n - 1
    sp_diag_ms, sp_diag = median_ms(
        lambda: scipy_dijkstra(smat_int, directed=True, indices=0), 1, reps
    )
    ref_diag = float(sp_diag[n - 1])
    uni_diag_ms, (d_uni, _) = median_ms(
        lambda: bg_int.shortest_path(0, n - 1, workspace=ws), 2, reps
    )
    alt_diag_ms, (d_alt, _) = median_ms(
        lambda: bg_int.shortest_path_alt(lm, 0, n - 1, workspace=ws), 2, reps * 3
    )
    bialt_diag_ms, (d_bialt, _) = median_ms(
        lambda: bi.shortest_path_bidirectional_alt(lm, 0, n - 1, workspace=ws),
        2,
        reps * 3,
    )
    assert abs(d_uni - ref_diag) < 1e-9
    assert abs(d_alt - ref_diag) < 1e-9
    assert abs(d_bialt - ref_diag) < 1e-9
    print(
        f"  Full-Diagonal P2P (0 -> n-1):  scipy={sp_diag_ms:6.2f} ms | uni={uni_diag_ms:5.2f} ms | ALT(16)={alt_diag_ms:5.3f} ms ({sp_diag_ms / max(alt_diag_ms, 1e-6):6.1f}x) | Bi-ALT(16)={bialt_diag_ms:5.3f} ms"
    )

    # Interior corridor 300-hop P2P
    s_in = (h // 2) * w + 200
    t_in = (h // 2) * w + 500
    uni_in_ms, (d_in_u, _) = median_ms(
        lambda: bg_int.shortest_path(s_in, t_in, workspace=ws), 2, reps
    )
    bidir_in_ms, (d_in_b, _) = median_ms(
        lambda: bi.shortest_path_bidirectional(s_in, t_in, workspace=ws), 2, reps
    )
    alt_in_ms, (d_in_a, _) = median_ms(
        lambda: bg_int.shortest_path_alt(lm, s_in, t_in, workspace=ws), 2, reps * 3
    )
    assert abs(d_in_u - d_in_b) < 1e-9 and abs(d_in_u - d_in_a) < 1e-9
    print(
        f"  Interior 300-hop P2P:          uni={uni_in_ms:6.2f} ms | bidir={bidir_in_ms:5.2f} ms | ALT(16)={alt_in_ms:5.3f} ms"
    )

    # 2. Continental 8 B/arc CompactGraph (float32)
    cg_int = CompactGraph.from_csr(bg_int)
    cg_flt = CompactGraph.from_csr(bg_flt)
    cws = CompactWorkspace()
    d_c_buf = np.empty(n, dtype=np.float32)
    d_f_buf = np.empty(n, dtype=np.float64)
    src = (h // 2) * w + (w // 2)

    full_flt_ms, _ = median_ms(
        lambda: bg_flt.sssp(src, d_out=d_f_buf, workspace=ws), 2, reps
    )
    cmp_flt_ms, _ = median_ms(
        lambda: cg_flt.sssp(src, d_out=d_c_buf, workspace=cws), 2, reps
    )
    cmp_int_ms, _ = median_ms(
        lambda: cg_int.sssp(src, d_out=d_c_buf, workspace=cws), 2, reps
    )
    cmp_iso_ms, cmp_iso = median_ms(
        lambda: cg_int.driving_distance([src], 900.0, workspace=cws), 2, reps * 3
    )
    csr_ram_mib = round(((n + 1) * 4 + bg_int.num_arcs * 16) / (1024.0 * 1024.0), 2)
    cmp_ram_mib = round(cg_int.memory_bytes / (1024.0 * 1024.0), 2)
    print(
        f"  CompactGraph (8 B/arc f32):    RAM={cmp_ram_mib:.2f} MiB vs CSR {csr_ram_mib:.2f} MiB | int SSSP={cmp_int_ms:5.2f} ms | float SSSP={cmp_flt_ms:5.2f} ms (vs {full_flt_ms:5.2f} ms) | iso({len(cmp_iso.nodes)})={cmp_iso_ms:5.3f} ms"
    )

    # 3. Real-world urban 50-hop FIFO Time-Dependent & Turn-Restricted P2P
    s_u = (h // 2) * w + (w // 2)
    t_u = (h // 2 + 25) * w + (w // 2 + 25)
    rush = PiecewiseLinearProfile(
        [
            (0.0, 20.0),
            (28800.0, 60.0),
            (43200.0, 30.0),
            (64800.0, 75.0),
            (79200.0, 20.0),
        ],
        period=86400.0,
    )
    # Assign periodic rush-hour profile to ~2% of arcs (major arterials), static elsewhere
    prof_map = {ei: rush for ei in range(0, bg_int.num_arcs, 50)}
    td_ms, (td_arr, _) = median_ms(
        lambda: bg_int.shortest_path_time_dependent(
            s_u, t_u, 28800.0, prof_map, workspace=ws
        ),
        2,
        reps * 3,
    )

    # Turn restrictions (1000 forbidden turns + global forbidden U-turns)
    rules = [
        TurnRule.forbidden(u, u + 1, u + 2)
        for u in range(s_u, s_u + 1000)
        if u + 2 < n
    ]
    turns = TurnTable(rules, u_turn_penalty=math.inf)
    turn_ms, (turn_cost, _) = median_ms(
        lambda: bg_int.shortest_path_with_turns(turns, s_u, t_u, workspace=ws),
        2,
        reps * 3,
    )
    print(
        f"  Urban 50-hop Routing:          FIFO Time-Dependent={td_ms:5.3f} ms (arr={td_arr:.1f}) | Turn-Restricted={turn_ms:5.3f} ms (cost={turn_cost:.1f})"
    )

    return {
        "landmarks_build_16_ms": lm_build_ms,
        "diagonal_p2p": {
            "scipy_ms": sp_diag_ms,
            "uni_ms": uni_diag_ms,
            "alt16_ms": alt_diag_ms,
            "bialt16_ms": bialt_diag_ms,
            "speedup_alt_vs_scipy": round(sp_diag_ms / max(alt_diag_ms, 1e-6), 1),
            "speedup_alt_vs_uni": round(uni_diag_ms / max(alt_diag_ms, 1e-6), 1),
        },
        "interior_300hop_p2p": {
            "uni_ms": uni_in_ms,
            "bidir_ms": bidir_in_ms,
            "alt16_ms": alt_in_ms,
        },
        "compact": {
            "csr_ram_mib": csr_ram_mib,
            "compact_ram_mib": cmp_ram_mib,
            "int_sssp_ms": cmp_int_ms,
            "float_sssp_ms": cmp_flt_ms,
            "full_float_sssp_ms": full_flt_ms,
            "isochrone_nodes": len(cmp_iso.nodes),
            "isochrone_ms": cmp_iso_ms,
        },
        "routing_50hop": {
            "fifo_time_dependent_ms": td_ms,
            "turn_restricted_ms": turn_ms,
        },
    }


def main():
    (REPO / "results").mkdir(parents=True, exist_ok=True)
    print(f"bpath-py v{bpath_py.__version__} | detected_kernel={detected_kernel()}")
    r1 = run_suite("Road Grid 500K (int [1..100])", 1000, 500, False, cutoff=900.0, reps=5)
    r2 = run_suite(
        "Road Grid 500K (float 10^6 span)", 1000, 500, True, cutoff=15.0, reps=5
    )
    v02 = run_v02_breakthroughs(1000, 500, reps=5)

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
            "detected_kernel": detected_kernel(),
            "cpu": cpu,
            "os": f"{platform.system()} {platform.release()}",
        },
        "suites": [r1, r2],
        "v02_breakthroughs": v02,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n[done] Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
