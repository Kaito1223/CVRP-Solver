from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterator, Sequence

from data_loader import CVRPInstance
from clarke_wright import CVRPSolution, route_cost, solution_cost, validate_solution


Edge = tuple[int, int]


@dataclass
class Neighbor:
    solution: CVRPSolution
    move: tuple
    added_edges: tuple[Edge, ...]
    removed_edges: tuple[Edge, ...]

    @property
    def cost(self) -> int:
        return self.solution.cost

    @property
    def routes(self) -> list[list[int]]:
        return self.solution.routes


def _edge_counter(depot: int, routes: Sequence[Sequence[int]]) -> Counter[Edge]:
    """Count directed route arcs, including depot -> first -> ... -> depot."""
    edges: Counter[Edge] = Counter()

    for route in routes:
        if not route:
            continue
        path = [depot, *route, depot]
        for a, b in zip(path, path[1:]):
            edges[(int(a), int(b))] += 1

    return edges


def _edge_changes(
    depot: int,
    old_routes: Sequence[Sequence[int]],
    new_routes: Sequence[Sequence[int]],
) -> tuple[tuple[Edge, ...], tuple[Edge, ...]]:
    """Return (added arcs, removed arcs), preserving repeated arcs."""
    old_edges = _edge_counter(depot, old_routes)
    new_edges = _edge_counter(depot, new_routes)

    added = tuple(sorted((new_edges - old_edges).elements()))
    removed = tuple(sorted((old_edges - new_edges).elements()))
    return added, removed


def _make_neighbor(
    instance: CVRPInstance,
    current_cost: int,
    candidate_routes: list[list[int]],
    old_affected: Sequence[Sequence[int]],
    new_affected: Sequence[Sequence[int]],
    move: tuple,
) -> Neighbor:
    """Build a candidate using only the costs of the changed routes."""
    old_affected_cost = sum(
        route_cost(instance, route) for route in old_affected
    )
    new_affected_cost = sum(
        route_cost(instance, route) for route in new_affected
    )

    candidate_cost = int(current_cost - old_affected_cost + new_affected_cost)
    candidate_loads = [
        int(sum(instance.demands[customer] for customer in route))
        for route in candidate_routes
    ]

    validate_solution(instance, candidate_routes)

    added_edges, removed_edges = _edge_changes(
        instance.depot, old_affected, new_affected
    )

    candidate_solution = CVRPSolution(
        routes=[route[:] for route in candidate_routes],
        cost=candidate_cost,
        loads=candidate_loads,
    )

    return Neighbor(
        solution=candidate_solution,
        move=move,
        added_edges=added_edges,
        removed_edges=removed_edges,
    )


def iter_neighbors(
    instance: CVRPInstance,
    solution: CVRPSolution,
) -> Iterator[Neighbor]:

    validate_solution(instance, solution.routes)
    base_routes = [route[:] for route in solution.routes]
    base_cost = solution_cost(instance, base_routes)

    for route_idx, route in enumerate(base_routes):
        n = len(route)
        if n < 3:
            continue

        for i in range(n - 1):
            for j in range(i + 1, n):
                if i == 0 and j == n - 1:
                    continue

                new_route = (
                    route[:i]
                    + list(reversed(route[i : j + 1]))
                    + route[j + 1 :]
                )
                if new_route == route:
                    continue

                candidate_routes = [r[:] for r in base_routes]
                candidate_routes[route_idx] = new_route

                yield _make_neighbor(
                    instance=instance,
                    current_cost=base_cost,
                    candidate_routes=candidate_routes,
                    old_affected=[route],
                    new_affected=[new_route],
                    move=(route_idx, i, j),
                )


def generate_neighbors(
    instance: CVRPInstance,
    solution: CVRPSolution,
) -> list[Neighbor]:
    
    return list(iter_neighbors(instance, solution))


def main() -> None:
    """Small command-line smoke test using the first available instance."""
    import argparse
    from pathlib import Path

    from data_loader import load_all_instances, load_instance
    from clarke_wright import clarke_wright

    parser = argparse.ArgumentParser(description="Test CVRP neighborhood operators")
    default_data_dir = Path(__file__).resolve().parent / "data"
    parser.add_argument("--data-dir", default=str(default_data_dir))
    parser.add_argument("--instance", default=None)
    parser.add_argument("--limit", type=int, default=20,
                        help="Number of neighbors to display")
    args = parser.parse_args()

    instance = (
        load_instance(args.instance)
        if args.instance
        else load_all_instances(args.data_dir)[0]
    )

    initial = clarke_wright(instance)
    print(f"Instance: {instance.name}")
    print(f"Initial cost: {initial.cost}")
    print(f"Initial routes: {initial.num_routes}")

    counts = 0
    for idx, neighbor in enumerate(iter_neighbors(instance, initial)):
        counts += 1 
        if idx < args.limit:
            print(
                f"Neighbor {idx + 1} "
                f"cost={neighbor.cost}, routes={neighbor.solution.num_routes}, "
                f"move_info={neighbor.move}"
            )

    print("\nGenerated neighbor counts:")
    print(f"  total: {counts}")


if __name__ == "__main__":
    main()
