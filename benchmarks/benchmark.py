#!/usr/bin/env python3
"""Benchmark QuadTree operations against NumPy brute-force and optional SciPy cKDTree."""

from __future__ import annotations

import argparse
import functools
import importlib
import json
import platform
import statistics
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

import quadtree
from quadtree import QuadTree


def _load_ckdtree() -> Any | None:
    try:
        spatial = importlib.import_module("scipy.spatial")
    except ModuleNotFoundError:
        return None
    return getattr(spatial, "cKDTree", None)


def _time_fn(fn: Callable[[], object], repeats: int) -> float:
    """Run one warmup call and return the median wall-clock duration in seconds."""
    fn()
    samples: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    return statistics.median(samples)


def _bruteforce_query(
    points: NDArray[np.float64],
    query_point: NDArray[np.float64],
    radius: float,
) -> NDArray[np.float64]:
    mask = ((points > (query_point - radius)) & (points <= (query_point + radius))).all(axis=1)
    return points[mask]


def _bruteforce_query_self(
    points: NDArray[np.float64],
    radius: float,
) -> list[NDArray[np.float64]]:
    results: list[NDArray[np.float64]] = []
    for i in range(points.shape[0]):
        p = points[i]
        mask = ((points > (p - radius)) & (points <= (p + radius))).all(axis=1)
        mask[i] = False
        results.append(points[mask])
    return results


@dataclass
class InsertResult:
    n_points: int
    insert_loop_ms: float
    insert_points_ms: float
    insert_points_with_ids_ms: float
    ckdtree_build_ms: float | None


@dataclass
class QueryResult:
    n_points: int
    radius: float
    n_queries: int
    quadtree_ms: float
    quadtree_with_ids_ms: float
    numpy_bruteforce_ms: float
    ckdtree_ms: float | None


@dataclass
class QuerySelfResult:
    n_points: int
    radius: float
    quadtree_ms: float
    numpy_bruteforce_ms: float | None
    ckdtree_ms: float | None


def run_benchmarks(
    sizes: list[int],
    radii: list[float],
    n_queries: int,
    repeats: int,
    seed: int,
    max_self_n: int,
    max_bruteforce_self_n: int,
    use_scipy: bool,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    ckdtree_cls = _load_ckdtree() if use_scipy else None

    insert_results: list[InsertResult] = []
    query_results: list[QueryResult] = []
    query_self_results: list[QuerySelfResult] = []

    for n in sizes:
        pts = rng.uniform(0.0, 1.0, size=(n, 2))
        ids = np.arange(n, dtype=np.uint64)
        queries = rng.uniform(0.0, 1.0, size=(n_queries, 2))

        def _bench_insert_loop(pts: NDArray[np.float64] = pts) -> None:
            qt = QuadTree((0.5, 0.5), 0.5001)
            for i in range(pts.shape[0]):
                qt.insert(pts[i])

        def _bench_insert_points(pts: NDArray[np.float64] = pts) -> None:
            qt = QuadTree((0.5, 0.5), 0.5001)
            qt.insert_points(pts)

        def _bench_insert_with_ids(
            pts: NDArray[np.float64] = pts,
            ids: NDArray[np.uint64] = ids,
        ) -> None:
            qt = QuadTree((0.5, 0.5), 0.5001)
            qt.insert_points_with_ids(pts, ids)

        t_loop = _time_fn(_bench_insert_loop, repeats) * 1e3
        t_batch = _time_fn(_bench_insert_points, repeats) * 1e3
        t_ids = _time_fn(_bench_insert_with_ids, repeats) * 1e3
        t_ckd_build: float | None = None
        if ckdtree_cls is not None:
            t_ckd_build = _time_fn(functools.partial(ckdtree_cls, pts), repeats) * 1e3

        insert_results.append(
            InsertResult(
                n_points=n,
                insert_loop_ms=t_loop,
                insert_points_ms=t_batch,
                insert_points_with_ids_ms=t_ids,
                ckdtree_build_ms=t_ckd_build,
            )
        )

        # Build reusable trees for query benchmarks
        qt = QuadTree((0.5, 0.5), 0.5001)
        qt.insert_points_with_ids(pts, ids)
        kdt = ckdtree_cls(pts) if ckdtree_cls is not None else None

        for radius in radii:
            def _bench_qt_query(
                qt: QuadTree = qt,
                queries: NDArray[np.float64] = queries,
                radius: float = radius,
            ) -> None:
                for i in range(queries.shape[0]):
                    qt.query(queries[i], radius)

            def _bench_qt_query_ids(
                qt: QuadTree = qt,
                queries: NDArray[np.float64] = queries,
                radius: float = radius,
            ) -> None:
                for i in range(queries.shape[0]):
                    qt.query(queries[i], radius, return_ids=True)

            def _bench_bf_query(
                pts: NDArray[np.float64] = pts,
                queries: NDArray[np.float64] = queries,
                radius: float = radius,
            ) -> None:
                for i in range(queries.shape[0]):
                    _bruteforce_query(pts, queries[i], radius)

            t_qt_q = _time_fn(_bench_qt_query, repeats) * 1e3
            t_qt_qid = _time_fn(_bench_qt_query_ids, repeats) * 1e3
            t_bf_q = _time_fn(_bench_bf_query, repeats) * 1e3
            t_ckd_q: float | None = None
            if kdt is not None:
                def _bench_ckd_query(
                    kdt: Any = kdt,
                    queries: NDArray[np.float64] = queries,
                    radius: float = radius,
                ) -> None:
                    for i in range(queries.shape[0]):
                        kdt.query_ball_point(queries[i], radius, p=np.inf)

                t_ckd_q = _time_fn(_bench_ckd_query, repeats) * 1e3

            query_results.append(
                QueryResult(
                    n_points=n,
                    radius=radius,
                    n_queries=n_queries,
                    quadtree_ms=t_qt_q,
                    quadtree_with_ids_ms=t_qt_qid,
                    numpy_bruteforce_ms=t_bf_q,
                    ckdtree_ms=t_ckd_q,
                )
            )

            if n <= max_self_n:
                t_qt_self = _time_fn(functools.partial(qt.query_self, radius), repeats)
                t_bf_self: float | None = None
                if n <= max_bruteforce_self_n:
                    t_bf_self = (
                        _time_fn(functools.partial(_bruteforce_query_self, pts, radius), repeats)
                        * 1e3
                    )
                t_ckd_self: float | None = None
                if kdt is not None:
                    t_ckd_self = (
                        _time_fn(
                            functools.partial(kdt.query_ball_point, pts, radius, p=np.inf),
                            repeats,
                        )
                        * 1e3
                    )
                query_self_results.append(
                    QuerySelfResult(
                        n_points=n,
                        radius=radius,
                        quadtree_ms=t_qt_self * 1e3,
                        numpy_bruteforce_ms=t_bf_self,
                        ckdtree_ms=t_ckd_self,
                    )
                )

    return {
        "metadata": {
            "quadtree_version": quadtree.__version__,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "scipy_available": ckdtree_cls is not None,
            "repeats": repeats,
            "n_queries": n_queries,
            "seed": seed,
        },
        "insert": [asdict(r) for r in insert_results],
        "query": [asdict(r) for r in query_results],
        "query_self": [asdict(r) for r in query_self_results],
    }


def _fmt_ms(val: float | None) -> str:
    return f"{val:8.2f}" if val is not None else "     n/a"


def _fmt_ratio(baseline: float | None, target: float) -> str:
    if baseline is None or target <= 0:
        return "    n/a"
    return f"{baseline / target:6.2f}x"


def print_tables(report: dict[str, Any]) -> None:
    meta = report["metadata"]
    print(
        f"quadtree {meta['quadtree_version']} | Python {meta['python']} | "
        f"NumPy {meta['numpy']} | {meta['platform']}"
    )
    print(
        f"Median of {meta['repeats']} runs (1 warmup), seed={meta['seed']}, "
        f"scipy={'yes' if meta['scipy_available'] else 'no'}\n"
    )

    print("=== Insertion (ms) ===")
    print(
        f"{'N':>8} | {'insert loop':>11} | {'insert_pts':>10} | "
        f"{'insert_ids':>10} | {'cKDTree':>8} | {'pts/sec (batch)':>15}"
    )
    print("-" * 78)
    for row in report["insert"]:
        throughput = row["n_points"] / (row["insert_points_ms"] / 1e3)
        print(
            f"{row['n_points']:8d} | {row['insert_loop_ms']:11.2f} | "
            f"{row['insert_points_ms']:10.2f} | {row['insert_points_with_ids_ms']:10.2f} | "
            f"{_fmt_ms(row['ckdtree_build_ms'])} | {throughput:15,.0f}"
        )

    print(f"\n=== Range Queries ({meta['n_queries']} queries, ms) ===")
    print(
        f"{'N':>8} | {'radius':>6} | {'QuadTree':>8} | {'QT+ids':>8} | "
        f"{'NumPy BF':>8} | {'cKDTree':>8} | {'vs BF':>7} | {'vs cKD':>7}"
    )
    print("-" * 84)
    for row in report["query"]:
        print(
            f"{row['n_points']:8d} | {row['radius']:6.3f} | "
            f"{row['quadtree_ms']:8.2f} | {row['quadtree_with_ids_ms']:8.2f} | "
            f"{row['numpy_bruteforce_ms']:8.2f} | {_fmt_ms(row['ckdtree_ms'])} | "
            f"{_fmt_ratio(row['numpy_bruteforce_ms'], row['quadtree_ms'])} | "
            f"{_fmt_ratio(row['ckdtree_ms'], row['quadtree_ms'])}"
        )

    if report["query_self"]:
        print("\n=== Self-Query (query_self, ms) ===")
        print(
            f"{'N':>8} | {'radius':>6} | {'QuadTree':>8} | "
            f"{'NumPy BF':>8} | {'cKDTree':>8} | {'vs BF':>7} | {'vs cKD':>7}"
        )
        print("-" * 73)
        for row in report["query_self"]:
            print(
                f"{row['n_points']:8d} | {row['radius']:6.3f} | "
                f"{row['quadtree_ms']:8.2f} | {_fmt_ms(row['numpy_bruteforce_ms'])} | "
                f"{_fmt_ms(row['ckdtree_ms'])} | "
                f"{_fmt_ratio(row['numpy_bruteforce_ms'], row['quadtree_ms'])} | "
                f"{_fmt_ratio(row['ckdtree_ms'], row['quadtree_ms'])}"
            )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark quadtree insertion, range queries, and self-queries."
    )
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=[1000, 10000, 50000],
        help="Point counts to benchmark (default: 1000 10000 50000).",
    )
    parser.add_argument(
        "--radii",
        type=float,
        nargs="+",
        default=[0.01, 0.05, 0.1],
        help="Query half-widths to benchmark (default: 0.01 0.05 0.1).",
    )
    parser.add_argument(
        "--n-queries",
        type=int,
        default=200,
        help="Number of range queries per (N, radius) pair (default: 200).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Timed repetitions per benchmark (median reported, default: 3).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for point generation (default: 42).",
    )
    parser.add_argument(
        "--max-self-n",
        type=int,
        default=10000,
        help="Maximum N for query_self benchmarks (default: 10000).",
    )
    parser.add_argument(
        "--max-bruteforce-self-n",
        type=int,
        default=5000,
        help="Maximum N for NumPy brute-force query_self baseline (default: 5000).",
    )
    parser.add_argument(
        "--no-scipy",
        action="store_true",
        help="Skip scipy.spatial.cKDTree baseline even if SciPy is installed.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Output benchmark results as JSON.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = run_benchmarks(
        sizes=args.sizes,
        radii=args.radii,
        n_queries=args.n_queries,
        repeats=args.repeats,
        seed=args.seed,
        max_self_n=args.max_self_n,
        max_bruteforce_self_n=args.max_bruteforce_self_n,
        use_scipy=not args.no_scipy,
    )
    if args.as_json:
        json.dump(report, sys.stdout, indent=2)
        print()
    else:
        print_tables(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
