# Security Policy

## Supported Versions

| Version | Supported |
| ------- | --------- |
| `0.3.x` | Yes       |
| `0.2.x` | Yes       |
| `0.1.x` | Yes       |

## Reporting a Vulnerability

Please report security vulnerabilities privately via [GitHub Private Vulnerability Reporting](https://github.com/danalec/bpath-py/security/advisories/new).

## Memory Safety & Concurrency Notes

- All PEP-3118 buffer sizes, vertex indices, and edge weights are validated before C99 solver execution; negative, `NaN`, or infinite edge weights are rejected cleanly with Python `ValueError`.
- `CsrGraph` instances are immutable after construction. For concurrent `ThreadPoolExecutor` queries on a shared `CsrGraph`, callers must pass a distinct `bpath_py.Workspace()` instance per thread.
