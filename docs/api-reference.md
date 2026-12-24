# API Reference (`bpath-py` 0.3.0)

All symbols below are re-exported from the top-level `bpath_py` package (`__all__`).

- **Module Layout:** The public Python wrapper lives in `src/bpath_py/__init__.py` and delegates directly to the compiled C99 extension `bpath_py._bpath_py` (`src/bpath_py/_bpath_py.c` + `deps/bpath`).
- **Immutability:** `CsrGraph`, `BiCsrGraph`, `CompactGraph`, `Landmarks`, `TurnTable`, and `PiecewiseLinearProfile` are immutable after construction and safe to share read-only across threads.
- **Python Version:** `>= 3.10`.
- **Runtime Dependencies:** None (`dependencies = []`). Optional extras: `numpy>=1.24` (`bpath-py[numpy]`), `scipy>=1.11` (`bpath-py[scipy]`).

---

## Module Constants & Functions

### `__version__: str`
Package version string (`"0.3.0"`).

### `NO_NODE: int`
Sentinel value `0xFFFF_FFFF` (`4294967295`) returned in `uint32` predecessor/root arrays for unreachable vertices or seed roots. (In `solve_batch`, `int32` predecessor arrays use `no_pred_sentinel`, defaulting to `-1`.)

### `detected_kernel() -> str`
Returns the highest SIMD tier detected at runtime on the current CPU (cached via CPUID + OSXSAVE + XGETBV): one of `"scalar"`, `"swar"`, `"swar_pipe"`, `"simd128"`, `"avx2"`, `"avx512"`.

### `kernel_is_supported(kernel: str) -> bool`
Checks whether a named SIMD kernel is supported on the current host. Accepts `"auto"` (always `True`) or any kernel name in the table below. Raises `ValueError` for unknown names.

### Executors & Kernels

Valid `executor` values (case-insensitive):

| Value | Behavior |
| --- | --- |
| `"auto"` | Adaptive dispatch selected from graph weights and query parameters (default). |
| `"heap4"` | 4-ary binary heap fallback. |
| `"dial2"` | Occupancy-bitmap Dial ring for integer-weight workloads. |
| `"radix16"` | Base-16 IEEE-754 monotone radix heap. |
| `"radix2"` | Base-2 IEEE-754 monotone radix heap. |

Valid `kernel` values (case-insensitive): `"auto"`, `"scalar"`, `"swar"`, `"swar_pipe"`, `"simd128"`, `"avx2"`, `"avx512"`.

### `bellman_ford_potentials`
```python
bellman_ford_potentials(n: int, u, v, w, *, as_numpy: bool = True)
```
Runs C99 SPFA Bellman-Ford (GIL released) on `n` vertices and directed edges `(u[i], v[i], w[i])` to compute finite vertex potentials `h` of length `n` satisfying `w[i] + h[u[i]] - h[v[i]] >= 0` (up to floating-point tolerance) for Johnson reweighting.

- **Inputs:** `0 <= n <= INT32_MAX`; `u`, `v` integer buffers/sequences of equal length with entries in `[0, n)`; `w` finite `float64` buffer/sequence (negative weights allowed).
- **Returns:** `numpy.ndarray` (`float64`, shape `(n,)`) when `as_numpy=True` and NumPy is installed, else `array('d')`.
- **Errors:** Raises `ValueError` on length mismatch, out-of-range vertex, non-finite weight, or negative cycle (including negative self-loops); `OverflowError` if `n > INT32_MAX`.
- **Zero-deps:** Supported (works with Python lists/tuples/`array` and `as_numpy=False`).

---

## Dataclasses

### `SolveInfo`
Frozen dataclass returned alongside dense and sparse solve results:

| Field | Type | Description |
| --- | --- | --- |
| `settled_count` | `int` | Number of vertices settled during the search. |
| `boundary` | `float` | Final monotone distance boundary `B'`. |
| `executor_used` | `str` | Executor actually dispatched (e.g. `"dial2"`, `"radix16"`). |
| `early_stopped` | `bool` | `True` when stopped early by `max_settled`, `stop_any`, or `stop_all`. |

### `SparseResult`
Frozen dataclass returned by `query_sparse`, `driving_distance`, and `voronoi`:

| Field | Type | Description |
| --- | --- | --- |
| `nodes` | `ndarray[uint32]` / `array('I')` | Settled vertex IDs in settling order. |
| `predecessors` | `ndarray[uint32]` / `array('I')` | Predecessor vertex ID (`NO_NODE` for seeds). |
| `roots` | `ndarray[uint32]` / `array('I')` | Originating seed vertex ID. |
| `distances` | `ndarray[float64]` / `array('d')` (`float32` / `array('f')` on `CompactGraph`) | Exact distance to each settled vertex. |
| `info` | `SolveInfo` | Solver metadata. |

### `TurnRule`
Frozen dataclass describing a turn restriction or penalty for sequence `u -> v -> w`:
- `TurnRule(u: int, v: int, w: int, penalty: float)`
- `TurnRule.forbidden(u: int, v: int, w: int) -> TurnRule` (`penalty = math.inf`)
- `TurnRule.with_penalty(u: int, v: int, w: int, penalty: float) -> TurnRule`

---

## Workspaces (Concurrency Primitives)

### `Workspace`
Reusable per-thread scratch memory for `CsrGraph`, `BiCsrGraph`, and `Landmarks`:
- `Workspace()` — allocate a fresh workspace.
- `reset() -> None` — clear internal state.
- `sparse_node(vertex: int) -> tuple[float, int, int] | None` — inspect `(distance, predecessor, root)` for a vertex from the last sparse query, or `None` if unsettled.

### `CompactWorkspace`
Reusable per-thread scratch memory for `CompactGraph`:
- `CompactWorkspace()`
- `sparse_node(vertex: int) -> tuple[float, int, int] | None`

> **Concurrency rule:** Passing `workspace=None` reuses the graph object's internal default workspace, which is **not** safe for concurrent calls on the same graph. For multi-threaded `ThreadPoolExecutor` queries on a shared graph, create one `Workspace()` / `CompactWorkspace()` per worker thread and pass it explicitly.

---

## `CsrGraph`

Immutable `float64` CSR graph backed by `bpath`. Edge weights must be finite and non-negative (`>= 0.0`, except `brandes_betweenness` which requires strictly positive `> 0.0`).

### Constructors
- `CsrGraph.from_csr(n: int, offsets, targets, weights) -> CsrGraph` — build from CSR buffers/sequences (`offsets` length `n + 1`, non-decreasing, `offsets[n] == len(targets)`).
- `CsrGraph.from_edges(n: int, u, v=None, w=None, *, directed: bool = True) -> CsrGraph` — accepts either separate `(u, v, w)` buffers/sequences or a single iterable of `(u, v, w)` tuples when `v is None and w is None`. When `directed=False`, each edge is inserted in both directions.
- `CsrGraph.from_scipy_csr(mat) -> CsrGraph` — converts `mat.tocsr()` (must be square) into a `CsrGraph`.

### Inspection & Conversions
- `num_nodes: int`
- `num_arcs: int`
- `arc_range(u: int) -> tuple[int, int]` — `(start_arc, end_arc)` slice for outgoing arcs of `u`.
- `edge(arc_idx: int) -> tuple[int, float]` — `(target, weight)` for global arc index `arc_idx`.
- `neighbors(u: int) -> list[tuple[int, float]]`
- `to_bidirectional() -> BiCsrGraph`
- `to_compact() -> CompactGraph`

### Dense & Sparse Single-Query Solvers

#### `solve`
```python
g.solve(
    seeds,
    *,
    seed_d=None,
    budget: float = math.inf,
    exclusive: bool = False,
    max_settled: int = 0,
    targets=None,
    stop_any: bool = False,
    stop_all: bool = False,
    executor: str = "auto",
    kernel: str = "auto",
    d_out=None,
    pr_out=None,
    root_out=None,
    return_pred: bool = False,
    return_root: bool = False,
    workspace: Workspace | None = None,
    as_numpy: bool = True,
)
```
Dense bounded multi-source solver (`O(n)` output). Pass `seed_d` for finite signed initial potentials. Pass caller-allocated writable C-contiguous buffers via `d_out` (`float64`), `pr_out` (`uint32`/`int32`), or `root_out` (`uint32`/`int32`) for zero-copy writes. Return tuple:
- default: `(d_out, info)`
- `return_pred=True` (or `pr_out` given): `(d_out, pr_out, info)`
- `return_root=True` (or `root_out` given): `(d_out, root_out, info)`
- both: `(d_out, pr_out, root_out, info)`

#### `sssp`
```python
g.sssp(
    src: int,
    *,
    return_pred: bool = False,
    executor: str = "auto",
    kernel: str = "auto",
    d_out=None,
    pr_out=None,
    workspace: Workspace | None = None,
    as_numpy: bool = True,
)
```
Shorthand for `g.solve([src], ...)`.

#### `query_sparse`
```python
g.query_sparse(
    seeds,
    *,
    seed_d=None,
    budget: float = math.inf,
    exclusive: bool = False,
    max_settled: int = 0,
    targets=None,
    stop_any: bool = False,
    stop_all: bool = False,
    executor: str = "auto",
    kernel: str = "auto",
    workspace: Workspace | None = None,
    as_numpy: bool = True,
) -> SparseResult
```
Sublinear `O(|V_B| + |E_B|)` generation-stamped sparse query without `O(n)` buffer clears.

#### `driving_distance`
```python
g.driving_distance(
    seeds,
    budget: float,
    *,
    exclusive: bool = False,
    executor: str = "auto",
    kernel: str = "auto",
    workspace: Workspace | None = None,
    as_numpy: bool = True,
) -> SparseResult
```
Bounded multi-source isochrone shorthand for `query_sparse`.

#### `voronoi`
```python
g.voronoi(
    seeds,
    *,
    max_cost: float = math.inf,
    executor: str = "auto",
    kernel: str = "auto",
    workspace: Workspace | None = None,
    as_numpy: bool = True,
) -> SparseResult
```
Single-pass multi-source Voronoi catchment shorthand for `query_sparse`.

### Native Multi-Threaded Batch & Analytics

#### `solve_batch`
```python
g.solve_batch(
    sources,
    *,
    budget: float = math.inf,
    exclusive: bool = False,
    executor: str = "auto",
    kernel: str = "auto",
    workers: int = 1,
    no_pred_sentinel: int = -1,
    d_out=None,
    pr_out=None,
    return_pred: bool = False,
)
```
Requires NumPy (`RuntimeError` if missing). Runs a native C99 thread pool (clamped to `[1, min(len(sources), 128)]`) writing `(K, n)` results into `d_out` (`float64`) and optional `pr_out` (`int32`, unreachable/root filled with `no_pred_sentinel`). Returns `d_out` or `(d_out, pr_out)`.

#### `query_sparse_csr_buffers`
```python
g.query_sparse_csr_buffers(
    sources,
    *,
    budget: float = math.inf,
    exclusive: bool = False,
    max_settled: int = 0,
    keep_k: int = 0,
    include_self: bool = True,
    executor: str = "auto",
    kernel: str = "auto",
    workers: int = 1,
) -> tuple[ndarray[int64], ndarray[int32], ndarray[float64]]
```
Requires NumPy. Parallel C99 sparse/k-NN builder returning zero-copy `(indptr, indices, data)` directly usable with `scipy.sparse.csr_array((data, indices, indptr), shape=(len(sources), g.num_nodes))`.

#### `brandes_betweenness`
```python
g.brandes_betweenness(
    sources,
    *,
    budget: float = math.inf,
    endpoints: bool = False,
    workers: int = 1,
    as_numpy: bool = True,
)
```
Deterministic multi-threaded C99 Brandes betweenness accumulator reading `CsrGraph`'s internal CSR storage directly.
- **Convention:** Directed — each ordered pair `(s, t)` counts once. For graphs built with `directed=False`, divide the result by `2.0` to match undirected NetworkX betweenness.
- **Determinism & RAM:** Sources are grouped into fixed 8-source tiles processed in windows capped at `<= 64 MiB` (up to `64` tiles per window) and reduced in strict ascending tile order, producing bit-identical IEEE-754 floats regardless of `workers`.
- **Constraints:** Requires strictly positive finite edge weights (`> 0.0`), non-negative non-`NaN` `budget`, and `n, m <= INT32_MAX`. Self-loops are ignored and predecessor collection enforces strict settling-order DAGs.
- **Zero-deps:** Supported (`as_numpy=False` returns `array('d')`).

### Point-to-Point & Road Routing

All P2P methods return `(cost, path)` (where `path` is `ndarray[uint32]` or `array('I')`) or `None` if `goal` is unreachable:
- `shortest_path(start: int, goal: int, *, workspace: Workspace | None = None, as_numpy: bool = True)`
- `shortest_path_astar(start: int, goal: int, heuristic, *, workspace: Workspace | None = None, as_numpy: bool = True)` — `heuristic` is either a 1D numeric buffer of length `num_nodes` or a Python callable `h(u) -> float`.
- `shortest_path_alt(landmarks: Landmarks, start: int, goal: int, *, workspace: Workspace | None = None, as_numpy: bool = True)`
- `shortest_path_with_turns(turns: TurnTable, start: int, goal: int, *, workspace: Workspace | None = None, as_numpy: bool = True)`
- `shortest_path_time_dependent(start: int, goal: int, departure_time: float, travel_time, *, workspace: Workspace | None = None, as_numpy: bool = True)`

Dense earliest-arrival solver:
- `solve_time_dependent(seeds, departure_time: float, travel_time, *, d_out=None, pr_out=None, return_pred: bool = False, workspace: Workspace | None = None, as_numpy: bool = True)` — returns `(d_out, info)` or `(d_out, pr_out, info)`.

For both time-dependent methods, `travel_time` accepts:
1. A single `PiecewiseLinearProfile` (applied to all arcs).
2. A `{arc_idx: PiecewiseLinearProfile}` dict (unlisted arcs keep static weight).
3. A length-`num_arcs` sequence of `PiecewiseLinearProfile | None`.
4. A Python callable `(arc_idx, depart_t) -> float` (acquires GIL per evaluation).

---

## `BiCsrGraph` & `Landmarks`

### `BiCsrGraph`
Stores both forward and transposed reverse CSR views for bidirectional and `ALT` queries.
- Constructors: `from_csr(graph_or_n, offsets=None, targets=None, weights=None)`, `from_edges(n, u, v=None, w=None, *, directed=True)`, `from_scipy_csr(mat)`.
- Properties: `forward: CsrGraph`, `num_nodes: int`, `num_arcs: int`.
- Methods:
  - `build_landmarks(k: int, *, workspace: Workspace | None = None) -> Landmarks`
  - `shortest_path_bidirectional(start: int, goal: int, *, workspace=None, as_numpy=True)`
  - `shortest_path_alt(landmarks: Landmarks, start: int, goal: int, *, workspace=None, as_numpy=True)`
  - `shortest_path_bidirectional_alt(landmarks: Landmarks, start: int, goal: int, *, workspace=None, as_numpy=True)`

### `Landmarks`
Precomputed ALT landmark distance tables.
- Constructor: `Landmarks.build(bi_graph: BiCsrGraph, k: int, *, workspace: Workspace | None = None) -> Landmarks`.
- Properties: `num_nodes: int`, `num_landmarks: int`, `selected` (`ndarray[uint32]` or `array('I')` of chosen landmark vertex IDs).
- Methods: `heuristic_forward(u: int, goal: int) -> float`, `heuristic_backward(start: int, u: int) -> float`.

---

## Road Routing Tables

### `TurnTable`
Immutable hash table of edge-based turn restrictions and penalties (zero line-graph blowup).
- `TurnTable(rules=None, u_turn_penalty: float = 0.0)` — `rules` is a sequence of `TurnRule` or `(u, v, w, penalty)` 4-tuples (`math.inf` forbids the turn).
- Supports `len(turns)`.
- Property: `u_turn_penalty: float`.
- Method: `penalty(u: int, v: int, w: int) -> float`.

### `PiecewiseLinearProfile`
Validated FIFO piecewise-linear travel-time profile (runs GIL-free in C99).
- `PiecewiseLinearProfile(points, period: float | None = None)` — `points` is a sequence of `(t, w)` pairs; when `period` is a finite positive number, the profile repeats periodically.
- Properties: `breakpoints: list[tuple[float, float]]`, `period: float | None`.
- Methods: `eval(depart_t: float) -> float` and `__call__(depart_t: float) -> float`.

---

## `CompactGraph`

Continental `8 B/arc` `float32` CSR graph (~47% less CSR RAM than `CsrGraph`) using `Radix16F32` + `Dial2 u32`.

### Constructors
- `CompactGraph.from_csr(graph_or_n, offsets=None, targets=None, weights=None) -> CompactGraph`
- `CompactGraph.from_edges(n: int, u, v=None, w=None, *, directed: bool = True) -> CompactGraph`
- `CompactGraph.from_scipy_csr(mat) -> CompactGraph`

### Properties
- `num_nodes: int`
- `num_arcs: int`
- `max_weight: float`
- `all_integer_weights: bool`
- `memory_bytes: int`

### Methods
- `solve(seeds, *, d_out=None, pr_out=None, return_pred=False, workspace: CompactWorkspace | None = None, as_numpy=True)` — `d_out` is `float32`, `pr_out` is `uint32`/`int32`.
- `sssp(src, *, return_pred=False, d_out=None, pr_out=None, workspace=None, as_numpy=True)`
- `solve_batch(sources, *, workers=1, no_pred_sentinel=-1, d_out=None, pr_out=None, return_pred=False)` — requires NumPy; validates exact `(K, n)` shape when caller supplies `d_out` (`float32`) or `pr_out` (`int32`); native C99 thread pool clamped to `[1, min(K, 128)]`.
- `driving_distance(seeds, budget: float, *, workspace=None, as_numpy=True) -> SparseResult` (`distances` is `float32` / `array('f')`).
- `voronoi(seeds, *, max_cost: float = math.inf, workspace=None, as_numpy=True) -> SparseResult`
- `shortest_path(start: int, goal: int, *, workspace=None, as_numpy=True)` -> `(cost, path) | None`.

---

## Buffer & Exception Contract

| Condition | Exception |
| --- | --- |
| Negative, `NaN`, or infinite edge weight (or `<= 0` in Brandes) | `ValueError` |
| Negative cycle in `bellman_ford_potentials` | `ValueError` |
| Vertex index `< 0` or `>= num_nodes` | `ValueError` |
| Non-square SciPy CSR matrix or malformed CSR buffers | `ValueError` |
| Unknown `executor` or `kernel` string | `ValueError` |
| Negative or `NaN` `budget` in Brandes | `ValueError` |
| Wrong `d_out` / `pr_out` shape in `CompactGraph.solve_batch` | `ValueError` |
| Wrong buffer dtype/format or non-`BiCsrGraph`/`Landmarks` instance | `TypeError` |
| `n` or `m` exceeding `INT32_MAX` (Brandes / `bellman_ford_potentials`) | `OverflowError` |
| Calling NumPy-only batch helpers (`solve_batch`, `query_sparse_csr_buffers`) without NumPy | `RuntimeError` |

Accepted input integer buffers (C-contiguous native): `int32`, `uint32`, `int64`, `uint64`, or any Python integer sequence (negative values are rejected in C99). Accepted writable output buffers: native `float64` (`CsrGraph`), `float32` (`CompactGraph`), `uint32`/`int32`, or raw byte buffers of sufficient size.
