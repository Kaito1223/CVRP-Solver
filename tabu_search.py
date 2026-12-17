from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from data_loader import CVRPInstance, load_all_instances, load_instance
from clarke_wright import (
    CVRPSolution,
    clarke_wright,
    solution_cost,
    validate_solution,
)
from neighborhoods import Neighbor, iter_neighbors


Edge = tuple[int, int]


@dataclass
class TabuSearchResult:
    """Summary of one Tabu Search run."""

    best_solution: CVRPSolution
    initial_cost: float
    final_current_cost: float
    iterations: int
    runtime_seconds: float
    stop_reason: str
    tabu_relaxations: int
    history: list[tuple[int, float, float]]


def _copy_solution(solution: CVRPSolution) -> CVRPSolution:
    """Make an independent copy of a CVRPSolution."""
    return CVRPSolution(
        routes=[route[:] for route in solution.routes],
        cost=solution.cost,
        loads=solution.loads[:],
    )


def _candidate_tabu_expiries(
    neighbor: Neighbor,
    tabu_until: dict[Edge, int],
    iteration: int,
) -> list[int]:
    """Return expiry iterations for tabu edges the candidate would re-add."""
    return [
        tabu_until[edge]
        for edge in neighbor.added_edges
        if edge in tabu_until and tabu_until[edge] >= iteration
    ]


def tabu_search(
    instance: CVRPInstance,
    initial_solution: CVRPSolution,
    *,
    tabu_tenure: int = 10,
    max_iterations: int = 10_000,
    max_stagnation: int = 2_000,
    time_limit: Optional[float] = 60.0,
) -> TabuSearchResult:
    
    if tabu_tenure < 1:
        raise ValueError("tabu_tenure must be >= 1")
    if max_iterations < 1:
        raise ValueError("max_iterations must be >= 1")
    if max_stagnation < 1:
        raise ValueError("max_stagnation must be >= 1")
    if time_limit is not None and time_limit <= 0:
        raise ValueError("time_limit must be > 0 or None")

    validate_solution(instance, initial_solution.routes)

    current = _copy_solution(initial_solution)
    current.cost = solution_cost(instance, current.routes)
    current.loads = [
        sum(float(instance.demands[c]) for c in route)
        for route in current.routes
    ]

    best = _copy_solution(current)
    initial_cost = float(current.cost)

    # edge -> last iteration for which adding this edge is forbidden
    tabu_until: dict[Edge, int] = {}

    start_time = time.perf_counter()
    last_improvement = 0
    iterations_done = 0
    tabu_relaxations = 0
    stop_reason = "maximum iterations reached"

    history: list[tuple[int, float, float]] = [
        (0, float(current.cost), float(best.cost))
    ]

    for iteration in range(1, max_iterations + 1):
        if time_limit is not None and time.perf_counter() - start_time >= time_limit:
            stop_reason = "time limit reached"
            break

        tabu_until = {
            edge: expiry
            for edge, expiry in tabu_until.items()
            if expiry >= iteration
        }

        best_admissible: Neighbor | None = None
        best_admissible_key = None

        least_tabu: Neighbor | None = None
        least_tabu_key = None

        time_expired_during_scan = False

        for neighbor in iter_neighbors(instance, current):
            if time_limit is not None and time.perf_counter() - start_time >= time_limit:
                time_expired_during_scan = True
                break

            blocking_expiries = _candidate_tabu_expiries(
                neighbor, tabu_until, iteration
            )
            is_tabu = bool(blocking_expiries)

            aspiration = neighbor.cost < best.cost

            if is_tabu and not aspiration:
                fallback_key = (
                    max(blocking_expiries),
                    neighbor.cost,
                    neighbor.move,
                )
                if least_tabu_key is None or fallback_key < least_tabu_key:
                    least_tabu_key = fallback_key
                    least_tabu = neighbor
                continue

            candidate_key = (neighbor.cost, neighbor.move)
            if best_admissible_key is None or candidate_key < best_admissible_key:
                best_admissible_key = candidate_key
                best_admissible = neighbor

        if time_expired_during_scan:
            stop_reason = "time limit reached during neighborhood scan"
            break

        if best_admissible is not None:
            selected = best_admissible
        elif least_tabu is not None:
            selected = least_tabu
            tabu_relaxations += 1
        else:
            stop_reason = "no 2-opt neighbors available"
            break

        current = _copy_solution(selected.solution)
        iterations_done = iteration

        expiry = iteration + tabu_tenure
        for edge in selected.removed_edges:
            tabu_until[edge] = expiry

        if current.cost < best.cost:
            best = _copy_solution(current)
            last_improvement = iteration

        history.append(
            (iteration, float(current.cost), float(best.cost))
        )

        if iteration - last_improvement >= max_stagnation:
            stop_reason = "maximum stagnation reached"
            break

    runtime_seconds = time.perf_counter() - start_time

    return TabuSearchResult(
        best_solution=best,
        initial_cost=initial_cost,
        final_current_cost=float(current.cost),
        iterations=iterations_done,
        runtime_seconds=runtime_seconds,
        stop_reason=stop_reason,
        tabu_relaxations=tabu_relaxations,
        history=history,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tabu Search for CVRP using an intra-route 2-opt neighborhood"
    )
    default_data_dir = Path(__file__).resolve().parent / "data"
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--instance", help="Path to one .vrp instance")
    group.add_argument(
        "--data-dir",
        default=str(default_data_dir),
        help="Root folder containing E, F, M and P",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all instances (default: run only the first instance)",
    )
    parser.add_argument("--tabu-tenure", type=int, default=10)
    parser.add_argument("--max-iterations", type=int, default=10_000)
    parser.add_argument("--max-stagnation", type=int, default=2_000)
    parser.add_argument("--time-limit", type=float, default=60.0)
    parser.add_argument("--show-routes", action="store_true")
    args = parser.parse_args()

    if args.instance:
        instances = [load_instance(args.instance)]
    else:
        loaded = load_all_instances(args.data_dir)
        instances = loaded if args.all else loaded[:1]

    print(
        f"{'Instance':<17} {'CW cost':>10} {'TS cost':>10} "
        f"{'Ref.':>10} {'Gap %':>9} {'Iters':>8} "
        f"{'CW(s)':>8} {'TS(s)':>8} {'Total(s)':>9}"
    )
    print("-" * 98)

    failures = 0
    for instance in instances:
        try:
            cw_start = time.perf_counter()
            initial = clarke_wright(instance)
            cw_runtime = time.perf_counter() - cw_start

            result = tabu_search(
                instance,
                initial,
                tabu_tenure=args.tabu_tenure,
                max_iterations=args.max_iterations,
                max_stagnation=args.max_stagnation,
                time_limit=args.time_limit,
            )
        except (RuntimeError, ValueError) as exc:
            failures += 1
            print(f"{instance.name:<17} FAILED: {exc}")
            continue

        reference = instance.reference_cost
        gap = (
            (result.best_solution.cost - reference) / reference * 100
            if reference is not None and reference > 0
            else None
        )
        ref_text = f"{reference:.0f}" if reference is not None else "-"
        gap_text = f"{gap:.2f}" if gap is not None else "-"

        print(
            f"{instance.name:<17} "
            f"{result.initial_cost:>10.0f} "
            f"{result.best_solution.cost:>10.0f} "
            f"{ref_text:>10} "
            f"{gap_text:>9} "
            f"{result.iterations:>8} "
            f"{cw_runtime:>8.2f} "
            f"{result.runtime_seconds:>8.2f} "
            f"{cw_runtime + result.runtime_seconds:>9.2f}"
        )
        print(
            f"  stop={result.stop_reason}; "
            f"final current cost={result.final_current_cost:.0f}; "
            f"least-tabu relaxations={result.tabu_relaxations}"
        )

        if args.show_routes:
            for route_idx, (route, load) in enumerate(
                zip(result.best_solution.routes, result.best_solution.loads),
                start=1,
            ):
                path = [instance.depot + 1] + [x + 1 for x in route] + [instance.depot + 1]
                print(
                    f"  Route {route_idx} (load {load:g}/{instance.capacity:g}): "
                    + " -> ".join(map(str, path))
                )

    print(f"\nProcessed {len(instances)} instance(s); failures: {failures}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
