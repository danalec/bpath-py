# `bpath-py`

**Zero-dependency, GIL-releasing Python bindings for the exact C99 [`bpath`](https://github.com/danalec/bpath) shortest-path engine (2-level bitmap Dial ring + IEEE-754 Base-16/Base-2 monotone Radix Heap + sublinear `O(|V_B| + |E_B|)` sparse queries) with zero-copy NumPy / SciPy CSR buffer protocol support.**

[![CI](https://github.com/danalec/bpath-py/actions/workflows/ci.yml/badge.svg)](https://github.com/danalec/bpath-py/actions/workflows/ci.yml)
[![CodeQL](https://github.com/danalec/bpath-py/actions/workflows/codeql.yml/badge.svg)](https://github.com/danalec/bpath-py/actions/workflows/codeql.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

> **Choosing between `bpath-py` and [`bpath-nx`](https://github.com/danalec/bpath-nx)?**
> - Use **`bpath-py`** when you work with **NumPy / SciPy CSR matrices**, raw integer vertex IDs, zero-copy output buffers, or multi-threaded `ThreadPoolExecutor` batch routing (beating **`scipy.sparse.csgraph.dijkstra`** by `2.6×` single-thread, `14.5×–15.9×` across 8 threads, and `25×–200×` on bounded isochrones).
> - Use **[`bpath-nx`](https://github.com/danalec/bpath-nx)** when you want drop-in acceleration inside existing **NetworkX 3.x** code via `backend="bpath"`.

---

## Verified Benchmarks vs. `scipy.sparse.csgraph.dijkstra` (Cython + Fibonacci Heap)

Measured on an AMD Ryzen 9 7950X3D (Linux 6.18, CPython 3.14.6, NumPy 2.5.5, SciPy 1.18.1) via `python -B tools/bench_py.py` (full dataset: [`results/bpath_py_bench.json`](results/bpath_py_bench.json)). Every distance verified exact against `scipy.sparse.csgraph.dijkstra` (`rtol=1e-11`).

### 500,000-Node Road Grids (`1,997,000` directed CSR arcs)

| Workload | `scipy.sparse.csgraph.dijkstra` | `bpath-py` (1 thread) | `bpath-py` (8 threads, GIL-free) |
| --- | ---: | ---: | ---: |
| **Int `[1..100]`** Full 500K SSSP | `82.97 ms` | **`32.37 ms`** (**`2.56×`**) | — |
| **Int `[1..100]`** Bounded Isochrone (`1,726` nodes) | `0.86 ms` (`limit=900`) | **`0.034 ms`** (**`25.2×`**) | — |
| **Int `[1..100]`** 32-Source Batch SSSP | `2,604.2 ms` | **`1,075.7 ms`** (**`2.42×`**) | **`179.1 ms`** (**`14.54×`**) |
| **Float $10^6\times$ span** Full 500K SSSP | `127.21 ms` | **`47.71 ms`** (**`2.67×`**) | — |
| **Float $10^6\times$ span** Bounded Isochrone (`9` nodes) | `0.60 ms` (`limit=15`) | **`0.003 ms`** (**`200.0×`**) | — |
| **Float $10^6\times$ span** 32-Source Batch SSSP | `3,967.4 ms` | **`1,490.6 ms`** (**`2.66×`**) | **`249.0 ms`** (**`15.93×`**) |

> **Why `bpath-py` scales linearly in Python threads:** Every `CsrGraph` is immutable after construction, and passing a per-thread `bpath_py.Workspace()` releases the CPython GIL (`Py_BEGIN_ALLOW_THREADS`) across the entire C99 solve, enabling true multi-core execution via standard `concurrent.futures.ThreadPoolExecutor`.

---

## Quick Start

### Install from Source

```bash
git clone --recurse-submodules https://github.com/danalec/bpath-py.git
cd bpath-py
pip install .
```

### 1. Zero-Copy NumPy / SciPy CSR + Multi-Core GIL-Free Batch Queries

```python
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy import sparse
import bpath_py

# Build directly from a SciPy CSR matrix (or from_edges / from_csr)
mat = sparse.csr_matrix(([2.5, 3.0, 1.2, 2.1], ([0, 1, 0, 3], [1, 2, 3, 2])), shape=(4, 4))
g = bpath_py.CsrGraph.from_scipy_csr(mat)

# Zero-copy dense SSSP into caller-allocated NumPy array
d_out = np.empty(g.num_nodes, dtype=np.float64)
_, info = g.sssp(0, d_out=d_out)

# Sublinear O(|V_B| + |E_B|) bounded multi-source isochrone
iso = g.driving_distance(seeds=[0, 3], budget=2.5)
print(iso.nodes, iso.distances, iso.roots)

# Point-to-point shortest path (BPATH_STOP_ANY_TARGET)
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

### 2. Zero-Dependency Mode (Pure Python Stdlib, No NumPy Required)

```python
from bpath_py import CsrGraph

g = CsrGraph.from_edges(4, [(0, 1, 2.5), (1, 2, 3.0), (0, 3, 1.2), (3, 2, 2.1)], directed=False)
dists, info = g.sssp(0, as_numpy=False)  # returns stdlib array('d')
```

---

## Testing & Benchmarks

```bash
pip install -e . pytest numpy scipy
pytest -v
python -B tools/bench_py.py
```

---

## License

Licensed exclusively under the **Apache License, Version 2.0** ([`LICENSE`](LICENSE)). Built on top of [`danalec/bpath`](https://github.com/danalec/bpath) (Apache-2.0).
