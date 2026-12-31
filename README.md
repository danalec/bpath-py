# `bpath-py`

**Zero-dependency, GIL-releasing Python bindings for the exact C99 [`bpath`](https://github.com/danalec/bpath) shortest-path engine (runtime SIMD dispatch `AVX-512` → `AVX2` → `SSE2`/`NEON` → `SWAR`, Dial2 + IEEE-754 Radix Heap, sublinear `O(|V_B| + |E_B|)` sparse queries, goal-directed `A*` / Bidirectional / `ALT` / `Bi-ALT`, FIFO time-dependent & turn-restricted road routing, continental `8 B/arc` `float32` `CompactGraph` + multi-threaded `solve_batch`, SPFA Bellman-Ford vertex potentials, and deterministic tiled Brandes betweenness) with zero-copy NumPy / SciPy CSR support.**

[![CI](https://github.com/danalec/bpath-py/actions/workflows/ci.yml/badge.svg)](https://github.com/danalec/bpath-py/actions/workflows/ci.yml)
[![CodeQL](https://github.com/danalec/bpath-py/actions/workflows/codeql.yml/badge.svg)](https://github.com/danalec/bpath-py/actions/workflows/codeql.yml)
[![License: AGPL-3.0 + Commercial](https://img.shields.io/badge/License-AGPL--3.0%20%2B%20Commercial-blue.svg)](LICENSE)
[![GitHub Stars](https://img.shields.io/github/stars/danalec/bpath-py?style=flat&color=yellow)](https://github.com/danalec/bpath-py/stargazers)

> **Choosing between `bpath-py`, [`bpath-scipy`](https://github.com/danalec/bpath-scipy), and [`bpath-nx`](https://github.com/danalec/bpath-nx)?**
> - Use **`bpath-py`** when you want direct low-level bindings over raw integer vertex IDs, zero-copy output buffers, goal-directed `ALT`/`Bi-ALT`, `8 B/arc` `CompactGraph`, road routing (time-dependent / turn restrictions), or multi-threaded `ThreadPoolExecutor` / native batch routing (beating **`scipy.sparse.csgraph.dijkstra`** by `2.4×–4.5×` single-thread, `27.5×–29.5×` across 8 threads, `34×–213×` on bounded isochrones, and **`528×`** on full-diagonal `ALT(16)` P2P).
> - Use **[`bpath-scipy`](https://github.com/danalec/bpath-scipy)** when you want drop-in acceleration for existing **`scipy.sparse.csgraph.{dijkstra, shortest_path, johnson}`** and **`scikit-learn` Isomap** workflows.
> - Use **[`bpath-nx`](https://github.com/danalec/bpath-nx)** when you want drop-in acceleration inside existing **NetworkX 3.x** code via `backend="bpath"`.

---

## Verified Benchmarks vs. `scipy.sparse.csgraph.dijkstra` (Cython + Fibonacci Heap)

Measured bare-metal on an AMD Ryzen 7 255 (CachyOS Linux 7.3.8, `detected_kernel="avx512"`, CPython 3.14.10, NumPy 2.5.5, SciPy 1.18.1, Clang) via `python -B tools/bench_py.py` (full dataset: [`results/bpath_py_bench.json`](results/bpath_py_bench.json)). Every distance verified exact against `scipy.sparse.csgraph.dijkstra` (`rtol=1e-11`).

### 500,000-Node Road Grids (`1,997,000` directed CSR arcs)

| Workload | `scipy.sparse.csgraph.dijkstra` | `bpath-py` (1 thread) | `bpath-py` (8 threads, GIL-free) |
| --- | ---: | ---: | ---: |
| **Int `[1..100]`** Full 500K SSSP (`dial2`) | `114.20 ms` | **`25.38 ms`** (**`4.50×`**) | — |
| **Int `[1..100]`** Bounded Isochrone (`1,726` nodes) | `1.36 ms` (`limit=900`) | **`0.040 ms`** (**`34.0×`**) | — |
| **Int `[1..100]`** 32-Source Batch SSSP | `3,366.8 ms` | **`815.2 ms`** (**`4.13×`**) | **`114.3 ms`** (**`29.47×`**) |
| **Float $10^6\times$ span** Full 500K SSSP (`radix16`) | `165.78 ms` | **`68.34 ms`** (**`2.43×`**) | — |
| **Float $10^6\times$ span** Bounded Isochrone (`9` nodes) | `0.85 ms` (`limit=15`) | **`0.004 ms`** (**`213.0×`**) | — |
| **Float $10^6\times$ span** 32-Source Batch SSSP | `6,698.5 ms` | **`2,061.9 ms`** (**`3.25×`**) | **`243.5 ms`** (**`27.51×`**) |

### v0.2 Goal-Directed Search (`ALT` / Bidirectional), `CompactGraph` & Road Routing (`500K` Road Grid)

| Capability (`1000 × 500` Road Grid, `1,997,000` arcs) | `bpath-py v0.2` | Baseline / Comparison | Gain |
| --- | ---: | --- | --- |
| **Full-Diagonal P2P (`0 → 499,999`) — `ALT(16)` / `Bi-ALT(16)`** | **`0.180 ms`** / `0.200 ms` | SciPy: `95.04 ms` · uni `shortest_path`: `27.63 ms` | **`528.0×` vs. SciPy (`153.5×` vs. uni)** |
| **Interior 300-hop P2P — `ALT(16)` / `Bidirectional`** | **`0.479 ms`** / **`4.67 ms`** | uni `shortest_path`: `13.49 ms` | **`28.2×` (`ALT`) / `2.89×` (`bidir`)** |
| **`CompactGraph` (`8 B/arc f32`) — Float SSSP** | **`51.73 ms`** (`17.14 MiB`) | 64-bit `CsrGraph`: `71.84 ms` (`32.38 MiB`) | **`1.39×` faster & `-47.1%` CSR RAM** |
| **`CompactGraph` (`8 B/arc f32`) — Bounded Isochrone (`1,726` nodes)** | **`0.023 ms`** | 64-bit `driving_distance`: `0.040 ms` | **`1.74×` faster at `-47.1%` RAM** |
| **Urban 50-hop Turn-Restricted P2P (`1,000` rules + no U-turns)** | **`0.570 ms`** | Zero-line-graph arc-state `TurnTable` | Sub-millisecond GIL-free routing |
| **Urban 50-hop FIFO Periodic Time-Dependent P2P** | **`2.019 ms`** | 24-hour `PiecewiseLinearProfile` (`40K` profiled arcs) | Exact earliest-arrival routing |

> **Why `bpath-py` scales linearly in Python threads:** Every `CsrGraph`, `BiCsrGraph`, `Landmarks`, `TurnTable`, `PiecewiseLinearProfile`, and `CompactGraph` is immutable after construction. Passing a per-thread `Workspace()` (or `CompactWorkspace()`) releases the CPython GIL (`Py_BEGIN_ALLOW_THREADS`) across the entire C99 solve, enabling true multi-core execution via standard `concurrent.futures.ThreadPoolExecutor`.

---

## Quick Start

### Install from Source

```bash
git clone --recurse-submodules https://github.com/danalec/bpath-py.git
cd bpath-py
pip install .
```

### 1. Zero-Copy NumPy / SciPy CSR, Runtime SIMD & Multi-Core GIL-Free Batch Queries

```python
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy import sparse
import bpath_py

print("SIMD tier:", bpath_py.detected_kernel())  # e.g. "avx512", "avx2", "simd128", "swar_pipe"

# Build directly from a SciPy CSR matrix (or from_edges / from_csr)
mat = sparse.csr_matrix(([2.5, 3.0, 1.2, 2.1], ([0, 1, 0, 3], [1, 2, 3, 2])), shape=(4, 4))
g = bpath_py.CsrGraph.from_scipy_csr(mat)

# Zero-copy dense SSSP into caller-allocated NumPy array (optional kernel= override)
d_out = np.empty(g.num_nodes, dtype=np.float64)
_, info = g.sssp(0, d_out=d_out, kernel="auto")

# Sublinear O(|V_B| + |E_B|) bounded multi-source isochrone
iso = g.driving_distance(seeds=[0, 3], budget=2.5)
print(iso.nodes, iso.distances, iso.roots)

# Point-to-point shortest path (generational Dial2 u32 fast path)
cost, path = g.shortest_path(0, 2)

# Single-pass multi-source Voronoi catchment
vor = g.voronoi(seeds=[0, 2])

# True multi-core parallel batch queries (GIL released!)
def run_source(src):
    ws = bpath_py.Workspace()
    buf = np.empty(g.num_nodes, dtype=np.float64)
    g.sssp(src, d_out=buf, workspace=ws)
    return buf

with ThreadPoolExecutor(max_workers=4) as pool:
    all_dists = list(pool.map(run_source, [0, 1, 2, 3]))
```

### 2. Goal-Directed `ALT` / `Bi-ALT`, FIFO Time-Dependent, Turn Restrictions & 8-Byte `CompactGraph`

```python
import math
import bpath_py
from bpath_py import (
    BiCsrGraph,
    CompactGraph,
    CompactWorkspace,
    Landmarks,
    PiecewiseLinearProfile,
    TurnRule,
    TurnTable,
)

bi = BiCsrGraph.from_edges(
    5,
    [(0, 1, 2.0), (1, 4, 2.0), (1, 2, 1.0), (2, 3, 1.0), (3, 1, 1.0)],
    directed=True,
)

# 1. Precompute ALT landmarks & run goal-directed point-to-point queries
lm = Landmarks.build(bi, k=4)
d_alt, _ = bi.shortest_path_alt(lm, 0, 4)
d_bialt, _ = bi.shortest_path_bidirectional_alt(lm, 0, 4)
d_bidir, _ = bi.shortest_path_bidirectional(0, 4)
assert d_alt == d_bialt == d_bidir == 4.0

# 2. Edge-based turn restrictions (forbid 0 -> 1 -> 4; forces P-loop 0->1->2->3->1->4)
turns = TurnTable([TurnRule.forbidden(0, 1, 4)], u_turn_penalty=math.inf)
d_turn, p_turn = bi.forward.shortest_path_with_turns(turns, 0, 4)
assert d_turn == 7.0 and p_turn.tolist() == [0, 1, 2, 3, 1, 4]

# 3. Validated FIFO periodic time-dependent routing (GIL-free C99 profile map or Python callable)
rush = PiecewiseLinearProfile([(0.0, 2.0), (8.0, 6.0), (20.0, 2.0)], period=24.0)
arc_0_1 = bi.forward.arc_range(0)[0]
arrival, _ = bi.forward.shortest_path_time_dependent(0, 4, 8.0, {arc_0_1: rush})
assert arrival == 16.0

# 4. 8-byte/arc SWAR-packed float32 CompactGraph (47% less CSR RAM)
cg = CompactGraph.from_csr(bi.forward)
cws = CompactWorkspace()
dc, _ = cg.shortest_path(0, 4, workspace=cws)
assert dc == 4.0

# 5. v0.3 multi-threaded C99 batch, SPFA potentials & deterministic Brandes
d_batch, p_batch = cg.solve_batch([0, 1], workers=2, return_pred=True)
h = bpath_py.bellman_ford_potentials(3, [0, 1], [1, 2], [2.0, -1.0])
bc = bi.forward.brandes_betweenness([0, 1, 2, 3, 4], workers=2)  # directed convention
```

### 3. Zero-Dependency Mode (Pure Python Stdlib, No NumPy Required)

```python
from bpath_py import CsrGraph

g = CsrGraph.from_edges(4, [(0, 1, 2.5), (1, 2, 3.0), (0, 3, 1.2), (3, 2, 2.1)], directed=False)
dists, info = g.sssp(0, as_numpy=False)  # returns stdlib array('d')
```

---

## Documentation

- [Documentation Index](docs/README.md) — module selection matrix and overview
- [API Reference](docs/api-reference.md) — complete reference for `CsrGraph`, `BiCsrGraph`, `Landmarks`, `CompactGraph`, `TurnTable`, `PiecewiseLinearProfile`, `Workspace`, `CompactWorkspace`, `bellman_ford_potentials`, and `brandes_betweenness`
- [Deployment & Integration Guide](docs/deployment.md) — source/wheel builds, optional extras (`[numpy]`, `[scipy]`), concurrency, memory sizing, recipes, and troubleshooting

---

## Testing & Benchmarks

```bash
pip install -e . pytest numpy scipy
pytest -v
python -B tools/bench_py.py
```

---

## License

Dual-licensed under **GNU AGPL-3.0-only** ([`LICENSE`](LICENSE)) for open-source use, or a **commercial license** ([`LICENSE-COMMERCIAL.md`](LICENSE-COMMERCIAL.md)) for closed-source / proprietary / SaaS deployments (contact `danalec@gmail.com`). Built on top of [`danalec/bpath`](https://github.com/danalec/bpath) (AGPL-3.0 + Commercial).

## Star History

<a href="https://star-history.com/#danalec/bpath-py&Date">
<picture>
<source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=danalec/bpath-py&type=Date&theme=dark">
<source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=danalec/bpath-py&type=Date">
<img alt="Star History Chart" src="https://api.star-history.com/svg?repos=danalec/bpath-py&type=Date">
</picture>
</a>
