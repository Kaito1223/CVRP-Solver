from __future__ import annotations

import argparse
from pathlib import Path
from dataclasses import dataclass
from typing import Final, Sequence

from data_loader import CVRPInstance, load_all_instances, load_instance


DEFAULT_LAMBDAS: Final = tuple(i / 5 for i in range(15))


@dataclass
class CVRPSolution:
    routes: list[list[int]]
    cost: float
    loads: list[float]

    @property
    def num_routes(self) -> int:
        return len(self.routes)


def route_cost(instance: CVRPInstance, route: Sequence[int]):
    """Total cost of depot -> customers in route -> depot."""
    if not route:
        return 0
    distances = instance.distance_matrix
    depot = instance.depot
    total = distances[depot, route[0]]
    for a, b in zip(route, route[1:]):
        total += distances[a, b]
    return total + distances[route[-1], depot]


def solution_cost(instance: CVRPInstance, routes: Sequence[Sequence[int]]):
    return sum(route_cost(instance, route) for route in routes)


def validate_solution(
    instance: CVRPInstance,
    routes: Sequence[Sequence[int]],
    *,
    check_fleet: bool = True,
) -> None:
    if check_fleet and len(routes) > instance.num_vehicles:
        raise ValueError(
            f"Too many routes: {len(routes)} > {instance.num_vehicles} vehicles"
        )

    expected = set(instance.customers)
    seen: set[int] = set()
    for route_idx, route in enumerate(routes, start=1):
        if not route:
            raise ValueError(f"Route {route_idx} is empty")
        load = 0.0
        for customer in route:
            if customer not in expected:
                raise ValueError(f"Route {route_idx}: invalid node {customer} (or depot)")
            if customer in seen:
                raise ValueError(f"Customer {customer} visited more than once")
            seen.add(customer)
            load += instance.demands[customer]
        if load > instance.capacity:
            raise ValueError(
                f"Route {route_idx} exceeds capacity: {load:g} > {instance.capacity:g}"
            )

    if seen != expected:
        missing = sorted(expected - seen)
        raise ValueError(f"Missing customers: {missing}")


def _parallel_savings(
    instance: CVRPInstance,
    pairs: list[tuple[float, int, int]],
) -> list[list[int]]:
    d = instance.distance_matrix
    q = instance.demands
    customers = instance.customers

    routes: dict[int, list[int]] = {i: [i] for i in customers}
    loads: dict[int, int] = {i: q[i] for i in customers}
    route_of = {i: i for i in customers}

    for saving, i, j in pairs:
        if len(routes) == 1:
            break

        if saving <= 0 and len(routes) <= instance.num_vehicles:
            continue

        ri, rj = route_of[i], route_of[j]
        if ri == rj:
            continue
        if loads[ri] + loads[rj] > instance.capacity:
            continue

        left, right = routes[ri], routes[rj]
        if (i != left[0] and i != left[-1]) or (j != right[0] and j != right[-1]):
            continue

        if left[0] == i:
            left.reverse()
        if right[-1] == j:
            right.reverse()
        left.extend(right)
        loads[ri] += loads[rj]
        for customer in right:
            route_of[customer] = ri
        del routes[rj]
        del loads[rj]

    return list(routes.values())


def _eliminate_excess_routes(
    instance: CVRPInstance,
    routes: list[list[int]],
) -> list[list[int]]:
    q = instance.demands
    d = instance.distance_matrix
    depot = instance.depot
    capacity = instance.capacity
    result = [r[:] for r in routes]

    def load(route):
        return sum(q[x] for x in route)

    def insertion(route, customer):
        choices = []
        for pos in range(len(route) + 1):
            a = depot if pos == 0 else route[pos - 1]
            b = depot if pos == len(route) else route[pos]
            delta = d[a, customer] + d[customer, b] - d[a, b]
            choices.append((delta, pos))
        return min(choices)

    def try_remove(current, source_idx, use_rebalancing, packing_first):
        remaining = [r[:] for idx, r in enumerate(current) if idx != source_idx]
        loads = [load(r) for r in remaining]
        pending = sorted(current[source_idx], key=lambda x: (-q[x], x))
        while pending:
            customer = pending.pop(0)
            demand = q[customer]

            # A. Direct insertion = relocate customer from deleted source route.
            options = []
            for j, route in enumerate(remaining):
                if loads[j] + demand > capacity:
                    continue
                delta, pos = insertion(route, customer)
                free_after = capacity - loads[j] - demand
                priority = (free_after, delta) if packing_first else (delta, free_after)
                options.append((priority, j, pos))

            if options:
                _, j, pos = min(options)
                remaining[j].insert(pos, customer)
                loads[j] += demand
                continue

            if not use_rebalancing:
                return None

            # B. Try a one-step relocate or swap among the surviving routes,
            # then insert the pending customer into the freed-up route.
            best_action = None
            for target_idx, target in enumerate(remaining):
                original_target_cost = route_cost(instance, target)
                for victim_pos, victim in enumerate(target):
                    victim_demand = q[victim]
                    reduced_target = target[:victim_pos] + target[victim_pos + 1:]
                    for other_idx, other in enumerate(remaining):
                        if target_idx == other_idx:
                            continue
                        original_other_cost = route_cost(instance, other)

                        # B1: Relocate an existing customer to another route.
                        if (loads[other_idx] + victim_demand <= capacity
                                and loads[target_idx] - victim_demand + demand <= capacity):
                            other_pos = insertion(other, victim)[1]
                            new_other = other[:]
                            new_other.insert(other_pos, victim)
                            pos = insertion(reduced_target, customer)[1]
                            new_target = reduced_target[:]
                            new_target.insert(pos, customer)
                            change = (
                                route_cost(instance, new_target)
                                + route_cost(instance, new_other)
                                - original_target_cost - original_other_cost
                            )
                            spare = capacity - (loads[target_idx] - victim_demand + demand)
                            priority = (spare, change) if packing_first else (change, spare)
                            key = (priority, 0, target_idx, other_idx, victim_pos)
                            if best_action is None or key < best_action[0]:
                                best_action = (key, target_idx, other_idx,
                                               new_target, new_other)

                        # B2: Swap customers in two surviving routes.
                        for other_pos, other_customer in enumerate(other):
                            other_demand = q[other_customer]
                            new_target_load = loads[target_idx] - victim_demand + other_demand + demand
                            new_other_load = loads[other_idx] - other_demand + victim_demand
                            if (new_target_load > capacity
                                    or new_other_load > capacity):
                                continue
                            new_target = target[:]
                            new_other = other[:]
                            new_target[victim_pos] = other_customer
                            new_other[other_pos] = victim
                            pos = insertion(new_target, customer)[1]
                            new_target.insert(pos, customer)
                            change = (
                                route_cost(instance, new_target)
                                + route_cost(instance, new_other)
                                - original_target_cost - original_other_cost
                            )
                            spare = capacity - new_target_load
                            priority = (spare, change) if packing_first else (change, spare)
                            key = (priority, 1, target_idx, other_idx,
                                   victim_pos, other_pos)
                            if best_action is None or key < best_action[0]:
                                best_action = (key, target_idx, other_idx,
                                               new_target, new_other)

            if best_action is not None:
                _, target_idx, other_idx, new_target, new_other = best_action
                remaining[target_idx] = new_target
                remaining[other_idx] = new_other
                loads[target_idx] = load(new_target)
                loads[other_idx] = load(new_other)
                continue

            # C. Ejection swap: put this customer in a route in exchange for
            # a smaller customer.
            ejections = []
            for j, route in enumerate(remaining):
                for pos, victim in enumerate(route):
                    victim_demand = q[victim]
                    if not (victim_demand < demand):
                        continue
                    new_load = loads[j] - victim_demand + demand
                    if new_load > capacity:
                        continue
                    trial = route[:]
                    trial[pos] = customer
                    delta = route_cost(instance, trial) - route_cost(instance, route)
                    free_after = capacity - new_load
                    key = (free_after, delta, j, pos) if packing_first else (delta, free_after, j, pos)
                    ejections.append((key, j, pos, victim))

            if not ejections:
                return None
            _, j, pos, victim = min(ejections)
            remaining[j][pos] = customer
            loads[j] += demand - q[victim]
            pending.append(victim)
            pending.sort(key=lambda x: (-q[x], x))

        return remaining

    while len(result) > instance.num_vehicles:
        source_indices = sorted(
            range(len(result)),
            key=lambda idx: (load(result[idx]), len(result[idx]), idx),
        )
        candidates = []

        for advanced in (False, True):
            for source_idx in source_indices:
                for packing_first in (True, False):
                    trial = try_remove(result, source_idx, advanced, packing_first)
                    if trial is not None:
                        candidates.append((solution_cost(instance, trial), trial))
            if candidates:
                break

        if not candidates:
            break

        result = min(candidates, key=lambda item: item[0])[1]

    return result


def clarke_wright_trial(instance: CVRPInstance, lam: float) -> tuple[CVRPSolution | None, bool]:
    """Run one lambda and report whether fleet repair was attempted."""
    depot = instance.depot
    d = instance.distance_matrix
    customers = instance.customers
    savings_pairs = []
    for index, i in enumerate(customers):
        for j in customers[index + 1:]:
            actual_saving = d[depot, i] + d[depot, j] - d[i, j]
            priority = d[depot, i] + d[depot, j] - lam * d[i, j]
            savings_pairs.append((priority, actual_saving, i, j))
    savings_pairs.sort(key=lambda item: item[0], reverse=True)
    ordered = [(saving, i, j) for _, saving, i, j in savings_pairs]

    routes = _parallel_savings(instance, ordered)
    repair = len(routes) > instance.num_vehicles
    if repair:
        routes = _eliminate_excess_routes(instance, routes)
    if len(routes) > instance.num_vehicles:
        return None, repair

    validate_solution(instance, routes)
    return CVRPSolution(
        routes=[route[:] for route in routes],
        cost=solution_cost(instance, routes),
        loads=[sum(instance.demands[x] for x in route) for route in routes],
    ), repair


def clarke_wright(
    instance: CVRPInstance,
    lambda_values: Sequence[float] = DEFAULT_LAMBDAS,
) -> CVRPSolution:
    if not instance.customers:
        return CVRPSolution(routes=[], cost=0.0, loads=[])

    if not lambda_values:
        raise ValueError("lambda_values cannot be empty")

    best = None
    for lam in lambda_values:
        result, _ = clarke_wright_trial(instance, lam)
        if result is not None and (best is None or result.cost < best.cost):
            best = result

    if best is None:
        raise RuntimeError(
            f"No feasible Clarke-Wright solution found "
            f"for {instance.name}"
        )

    return best


def main() -> None:
    parser = argparse.ArgumentParser(description="Clarke-Wright CVRP initialization")

    default_data_dir = Path(__file__).resolve().parent / "data"

    group = parser.add_mutually_exclusive_group()
    group.add_argument("--instance", help="Path to a single .vrp file")
    group.add_argument(
        "--data-dir",
        default=str(default_data_dir),
        help="Root folder containing E, F, M, P"
    )

    parser.add_argument("--show-routes", action="store_true")
    args = parser.parse_args()

    instances = (
        [load_instance(args.instance)]
        if args.instance
        else load_all_instances(args.data_dir)
    )

    print(f"{'Instance':<17} {'Vehicles':>8} {'CW routes':>9} {'CW cost':>11} {'Ref.':>9} {'Gap %':>9}")
    print("-" * 72)
    failures = 0
    for inst in instances:
        try:
            sol = clarke_wright(
                inst,
            )
        except RuntimeError as exc:
            failures += 1
            print(f"{inst.name:<17} FAILED: {exc}")
            continue

        reference = inst.reference_cost
        gap = (sol.cost - reference) / reference * 100 if reference else None
        cost_str = f"{sol.cost:.0f}" if sol.cost.is_integer() else f"{sol.cost:.2f}"
        ref_str = f"{reference:g}" if reference is not None else "-"
        gap_str = f"{gap:.2f}" if gap is not None else "-"
        print(f"{inst.name:<17} {inst.num_vehicles:>8} {sol.num_routes:>9} "
              f"{cost_str:>11} {ref_str:>9} {gap_str:>9}")
        if args.show_routes:
            for j, (route, load) in enumerate(zip(sol.routes, sol.loads), start=1):
                path = [inst.depot + 1] + [x + 1 for x in route] + [inst.depot + 1]
                print(f"  Route {j} (load {load:g}/{inst.capacity:g}): "
                      + " -> ".join(map(str, path)))
    print(f"\nProcessed {len(instances)} instance(s); failures: {failures}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
