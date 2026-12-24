# Deployment & Integration Guide

This guide covers building, packaging, sizing, testing, and deploying `bpath-py` in production Python environments.

## 1. Prerequisites

| Component | Requirement |
| --- | --- |
| Python | `>= 3.10` (with development headers when building from source) |
| Build backend | `setuptools>=77.0.3` (declared in `pyproject.toml`) |
| C compiler | C99 toolchain with pthreads + `libm` (`gcc`/`clang` on Linux & macOS; MSVC on Windows) |
| Git submodule | `deps/bpath` must be initialized (`git clone --recurse-submodules` or `git submodule update --init --recursive`) |
| Runtime dependencies | **None** (`dependencies = []`) |
| Optional extras | `numpy>=1.24` (`[numpy]`), `numpy>=1.24` + `scipy>=1.11` (`[scipy]`) |

## 2. Installation Patterns

### Zero-dependency service (no NumPy/SciPy)
```bash
git clone --recurse-submodules https://github.com/danalec/bpath-py.git
cd bpath-py
pip install .
```
Call methods with `as_numpy=False` (returns stdlib `array('d')`, `array('f')`, `array('I')`). `CsrGraph.brandes_betweenness` and `bellman_ford_potentials` also work without NumPy.

### With NumPy / SciPy
```bash
pip install ".[numpy]"   # NumPy zero-copy views & native solve_batch
pip install ".[scipy]"   # Adds SciPy CSR integration & sparse benchmarks
```

### Editable / offline build (CI or air-gapped hosts)
```bash
python -m pip install --upgrade pip setuptools wheel
python -m pip install --no-build-isolation -e .
```
When building from a clean clone without wheels, ensure `deps/bpath/include` and `deps/bpath/src` are present (the build compiles `src/bpath_py/_bpath_py.c` together with the 7 C99 files in `deps/bpath/src/` listed in [setup.py](../setup.py)).

## 3. Building Distributable Wheels

### Local single-platform wheel
```bash
python -m pip wheel --no-deps --wheel-dir dist .
```

### Multi-platform release wheels (`cibuildwheel`)
The repository ships [`.github/workflows/wheels.yml`](../.github/workflows/wheels.yml), triggered on `v*` tags and `workflow_dispatch`:
- `ubuntu-latest`: `manylinux_2_28` (`x86_64` and `aarch64` via `docker/setup-qemu-action@v4`)
- `macos-latest`: `x86_64` and `arm64`
- `windows-latest`: `x64` (repaired via `delvewheel`)
- Targets: `cp310-*`, `cp311-*`, `cp312-*`, `cp313-*` (`musllinux`, `win32`, `manylinux_i686` skipped).

To trigger a dry-run on GitHub after mirroring `main`:
```bash
gh workflow run wheels.yml --ref main
```

> **Note on Linux compatibility:** `cibuildwheel` v4 defaults to `manylinux_2_28` (glibc `>= 2.28`). Older Linux distributions (e.g. CentOS 7) require building from source or overriding `CIBW_MANYLINUX_X86_64_IMAGE` / `CIBW_MANYLINUX_AARCH64_IMAGE`.

## 4. Production Concurrency & Memory Sizing

### Two ways to parallelize
1. **Native C99 thread pools (preferred for batches):**
   - `CsrGraph.solve_batch(..., workers=N)` — pooled workspaces, writes directly into `(K, n)` `float64`/`int32`.
   - `CsrGraph.query_sparse_csr_buffers(..., workers=N)` — builds `(indptr, indices, data)` CSR matrix in parallel.
   - `CompactGraph.solve_batch(..., workers=N)` — pooled `CompactWorkspace`, writes `(K, n)` `float32`/`int32`.
   - `CsrGraph.brandes_betweenness(..., workers=N)` — deterministic fixed-tile reduction (`<= 64 MiB` tile window).
2. **`ThreadPoolExecutor` with explicit per-thread workspaces:**
   - Required when mixing arbitrary queries (`driving_distance`, `voronoi`, `ALT`, `Bi-ALT`, turn-restricted, FIFO time-dependent).
   - **Never** leave `workspace=None` across concurrent threads sharing one graph instance.

```python
import threading
import bpath_py

_local = threading.local()

def get_ws():
    ws = getattr(_local, "ws", None)
    if ws is None:
        ws = bpath_py.Workspace()
        _local.ws = ws
    return ws
```

### Memory estimates (`n` nodes, `m` directed arcs)

| Structure | Approximate persistent RAM |
| --- | --- |
| `CsrGraph` | `(n + 1) * 4 + m * 16` bytes (~`16 B/arc` + `4 B/node`) |
| `BiCsrGraph` | `~2× CsrGraph` (forward + reverse CSR) |
| `CompactGraph` | `(n + 1) * 4 + m * 8` bytes (~`8 B/arc` + `4 B/node`) |
| `Landmarks(k)` | `2 * k * n * 8` bytes (forward + backward `float64` tables) |
| `CsrGraph.brandes_betweenness` tile window | `min(ceil(K / 8) * n * 8, 64 MiB)` (minimum `n * 8` bytes if `n > 8M`) |
| Dense `solve_batch` output | `K * n * 8` (`CsrGraph`) or `K * n * 4` (`CompactGraph`) bytes (+ `K * n * 4` if `return_pred=True`) |

> **Worker clamping:** `solve_batch` and `query_sparse_csr_buffers` clamp `workers` to `[1, min(K, 128)]`; `brandes_betweenness` clamps per window to `[1, min(win_cnt, 64)]`. Passing `workers <= 0` runs single-threaded.

## 5. Integration Recipes

### A. SciPy CSR → k-NN sparse matrix

> **Tip:** If you want drop-in acceleration for `scipy.sparse.csgraph.{dijkstra, shortest_path, johnson}` or `scikit-learn` Isomap without rewriting call sites, use **[`bpath-scipy`](https://github.com/danalec/bpath-scipy)**.

```python
import scipy.sparse as sp
import bpath_py

g = bpath_py.CsrGraph.from_scipy_csr(adj_csr)
sources = [0, 10, 20, 30]
indptr, indices, data = g.query_sparse_csr_buffers(
    sources, keep_k=16, include_self=False, workers=4
)
knn = sp.csr_array((data, indices, indptr), shape=(len(sources), g.num_nodes))
```

### B. Compact batch solver with preallocated buffers (zero reallocation)
```python
import numpy as np
import bpath_py

cg = bpath_py.CompactGraph.from_edges(n, u, v, w, directed=True)
d_buf = np.empty((len(sources), n), dtype=np.float32)
p_buf = np.empty((len(sources), n), dtype=np.int32)
cg.solve_batch(sources, workers=8, d_out=d_buf, pr_out=p_buf, return_pred=True)
```

### C. Negative weights via Johnson reweighting
```python
import numpy as np
import bpath_py

h = bpath_py.bellman_ford_potentials(n, u, v, w)  # raises ValueError on negative cycle
w_reweighted = np.asarray(w, dtype=np.float64) + h[u] - h[v]
w_reweighted = np.maximum(w_reweighted, 0.0)
g = bpath_py.CsrGraph.from_edges(n, u, v, w_reweighted, directed=True)
d_hat, _ = g.sssp(src)
d_exact = d_hat - h[src] + h
```

### D. Turn-restricted + periodic rush-hour road routing
```python
import math
from bpath_py import CsrGraph, PiecewiseLinearProfile, TurnRule, TurnTable

g = CsrGraph.from_edges(n, u, v, w, directed=True)
turns = TurnTable([TurnRule.forbidden(0, 1, 4)], u_turn_penalty=math.inf)
cost, path = g.shortest_path_with_turns(turns, 0, 4)

rush = PiecewiseLinearProfile([(0.0, 2.0), (8.0, 6.0), (20.0, 2.0)], period=24.0)
arc_0_1 = g.arc_range(0)[0]
arrival, td_path = g.shortest_path_time_dependent(0, 4, 8.0, {arc_0_1: rush})
```

### E. Deterministic Brandes betweenness
```python
import bpath_py

g = bpath_py.CsrGraph.from_edges(n, u, v, w, directed=False)
bc_dir = g.brandes_betweenness(range(n), workers=8)
bc_undir = bc_dir / 2.0  # undirected convention
```

## 6. Post-Install Smoke Check & Verification

Run after deploying into a container, venv, or CI runner:

```bash
python -c "import bpath_py; print(bpath_py.__version__, bpath_py.detected_kernel())"
pytest -v tests/test_zero_deps.py   # pure-stdlib check
pytest -v                           # full suite (requires pytest, numpy, scipy)
```

## 7. Common Pitfalls & Troubleshooting

| Symptom | Cause / Fix |
| --- | --- |
| Build fails with missing `bpath.h` | Submodule not fetched. Run `git submodule update --init --recursive`. |
| `ValueError: ... negative` or invalid weight | `bpath` rejects negative, `NaN`, or infinite weights. Use `bellman_ford_potentials` for negative edges without negative cycles. |
| `ValueError: Brandes requires strictly positive finite edge weights` | Graph contains zero-weight arcs. Filter or clamp zero weights before calling `brandes_betweenness`. |
| `RuntimeError: ... requires numpy` | `solve_batch` / `query_sparse_csr_buffers` require `bpath-py[numpy]`. |
| Unexpected data races under `ThreadPoolExecutor` | Shared default workspace. Allocate one `Workspace()` / `CompactWorkspace()` per thread (`threading.local`). |
| Undirected `brandes_betweenness` is `2×` NetworkX | `brandes_betweenness` uses directed convention (ordered pairs). Divide by `2.0` for undirected graphs. |
