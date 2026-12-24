# `bpath-py` Documentation

Documentation for integrating and deploying `bpath-py` (`0.3.0`), the zero-dependency, GIL-releasing CPython C99 bindings for [`bpath`](https://github.com/danalec/bpath).

## Guides

| Document | Contents |
| --- | --- |
| [API Reference](api-reference.md) | Every public constant, helper, dataclass, graph class, workspace, routing table, method signature, dtype contract, and exception. |
| [Deployment & Integration Guide](deployment.md) | Prerequisites, source and wheel builds, optional extras, thread-safety, memory sizing, production recipes, and smoke checks. |

## Quick Selection Matrix

| Use case | Recommended API | Memory / Runtime notes |
| --- | --- | --- |
| Standard `float64` SSSP / multi-source / isochrones | [`CsrGraph`](api-reference.md#csrgraph) | Exact IEEE-754 `float64`; supports all 4 executors and runtime SIMD dispatch. |
| Large graphs where RAM is tight or `float32` suffices | [`CompactGraph`](api-reference.md#compactgraph) | `8 B/arc` `float32` CSR (~47% less CSR RAM vs `CsrGraph`). |
| Repeated point-to-point (P2P) queries on a static graph | [`BiCsrGraph`](api-reference.md#bicsrgraph) + [`Landmarks`](api-reference.md#landmarks) | Stores forward + reverse CSR; enables Bidirectional Dijkstra, `ALT`, and `Bi-ALT`. |
| Road routing with turn bans / U-turn penalties | `CsrGraph.shortest_path_with_turns` + [`TurnTable`](api-reference.md#turntable) | Zero line-graph blowup (arc-state search). |
| Rush-hour / periodic earliest-arrival routing | `CsrGraph.solve_time_dependent` + [`PiecewiseLinearProfile`](api-reference.md#piecewiselinearprofile) | Validated FIFO piecewise-linear profiles run GIL-free in C99. |
| Multi-core batch SSSP / k-NN sparse matrix | `CsrGraph.solve_batch`, `CsrGraph.query_sparse_csr_buffers`, `CompactGraph.solve_batch` | Native C99 thread pool (`workers=N`); requires NumPy. |
| Negative edge weights (Johnson reweighting) | [`bellman_ford_potentials`](api-reference.md#bellman_ford_potentials) | C99 SPFA; raises `ValueError` on negative cycles; works with or without NumPy. |
| Betweenness centrality (directed, positive weights) | `CsrGraph.brandes_betweenness` | Deterministic fixed-tile reduction (bit-identical across thread counts), capped `<= 64 MiB` tile buffer. |
| Minimal runtime image with no NumPy/SciPy | Any non-batch method with `as_numpy=False` | Returns stdlib `array('d')` / `array('f')` / `array('I')`. |

## Companion Packages

- **[`bpath-scipy`](https://github.com/danalec/bpath-scipy):** Drop-in accelerated backend for `scipy.sparse.csgraph.{dijkstra, shortest_path, johnson}` and `scikit-learn` Isomap.
- **[`bpath-nx`](https://github.com/danalec/bpath-nx):** Drop-in NetworkX 3.x backend (`backend="bpath"`).
