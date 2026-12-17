from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SETS = ("E", "F", "M", "P")


@dataclass(slots=True)
class CVRPInstance:
    name: str
    set_name: str
    num_vehicles: int
    capacity: float
    depot: int
    demands: np.ndarray
    distance_matrix: np.ndarray
    coordinates: np.ndarray | None
    reference_cost: float | None
    file_path: Path
    reference_file: Path | None = None

    @property
    def num_nodes(self) -> int:
        return len(self.demands)

    @property
    def num_customers(self) -> int:
        return self.num_nodes - 1

    @property
    def customers(self) -> list[int]:
        return [i for i in range(self.num_nodes) if i != self.depot]


def _read_vrp(path: Path) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Separate TSPLIB headers from their data sections."""
    headers: dict[str, str] = {}
    sections: dict[str, list[str]] = {}
    current_section: str | None = None

    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.upper() == "EOF":
            break
        # Section markers may include an optional trailing colon.
        section_name = line.rstrip(":").strip().upper()
        if section_name.endswith("_SECTION"):
            current_section = section_name
            sections.setdefault(current_section, [])
            continue
        if current_section is not None:
            sections[current_section].append(line)
        elif ":" in line:
            key, value = line.split(":", 1)
            headers[key.strip().upper()] = value.strip()
        else:
            raise ValueError(f"Unrecognized header at {path}:{line_number}: {line}")

    return headers, sections


def _indexed_values(
    lines: list[str], dimension: int, width: int, section_name: str
) -> np.ndarray:
    """Read rows 'node_id value1 ...' into zero-based node order."""
    result = np.empty((dimension, width), dtype=float)
    seen: set[int] = set()
    for line in lines:
        tokens = line.split()
        if len(tokens) != width + 1:
            raise ValueError(f"Bad {section_name} row: {line}")
        node = int(tokens[0]) - 1
        if node < 0 or node >= dimension or node in seen:
            raise ValueError(f"Invalid/duplicate node ID in {section_name}: {line}")
        result[node] = [float(x) for x in tokens[1:]]
        seen.add(node)
    if len(seen) != dimension:
        raise ValueError(f"{section_name}: expected {dimension} rows, got {len(seen)}")
    return result


def _explicit_matrix(
    lines: list[str], dimension: int, matrix_format: str
) -> np.ndarray:
    """Decode common TSPLIB explicit symmetric matrix formats."""
    values = [float(token) for line in lines for token in line.split()]
    matrix = np.zeros((dimension, dimension), dtype=float)

    if matrix_format == "FULL_MATRIX":
        if len(values) != dimension * dimension:
            raise ValueError(f"FULL_MATRIX expects {dimension * dimension} values, got {len(values)}")
        return np.asarray(values).reshape(dimension, dimension)

    positions: list[tuple[int, int]] = []
    for i in range(dimension):
        for j in range(dimension):
            if matrix_format == "LOWER_ROW" and i > j:
                positions.append((i, j))
            elif matrix_format == "UPPER_ROW" and i < j:
                positions.append((i, j))
            elif matrix_format == "LOWER_DIAG_ROW" and i >= j:
                positions.append((i, j))
            elif matrix_format == "UPPER_DIAG_ROW" and i <= j:
                positions.append((i, j))

    if matrix_format not in {
        "LOWER_ROW", "UPPER_ROW", "LOWER_DIAG_ROW", "UPPER_DIAG_ROW"
    }:
        raise ValueError(f"Unsupported EDGE_WEIGHT_FORMAT: {matrix_format}")
    if len(values) != len(positions):
        raise ValueError(f"{matrix_format} expects {len(positions)} values, got {len(values)}")

    for (i, j), distance in zip(positions, values):
        matrix[i, j] = distance
        matrix[j, i] = distance
    return matrix


def _find_solution_file(vrp_path: Path) -> Path | None:
    """Locate a matching .sol either beside the .vrp or in E-solutions etc.

    Example:
        data/E/E-n51-k5.vrp -> data/E-solutions/E-n51-k5.sol

    Names are matched case-insensitively for compatibility with Windows.
    """
    set_name = vrp_path.stem.split("-", 1)[0].upper()
    data_dir = vrp_path.parent.parent
    candidate_dirs = [vrp_path.parent]

    if data_dir.is_dir():
        for folder in data_dir.iterdir():
            if not folder.is_dir():
                continue
            if folder.name.casefold() == f"{set_name}-solutions".casefold():
                candidate_dirs.append(folder)
            elif folder.name.casefold() == "solutions":
                # Also support data/solutions/E/*.sol if the dataset is rearranged.
                for subfolder in folder.iterdir():
                    if subfolder.is_dir() and subfolder.name.casefold() == set_name.casefold():
                        candidate_dirs.append(subfolder)

    for folder in candidate_dirs:
        for candidate in folder.iterdir():
            if (candidate.is_file()
                and candidate.suffix.casefold() == ".sol"
                and candidate.stem.casefold() == vrp_path.stem.casefold()):
                return candidate
    return None


def _reference_cost(path: Path, comment: str) -> tuple[float | None, Path | None]:
    """Return (reference_cost, solution_file). Reference is *evaluation-only*."""
    solution_file = _find_solution_file(path)
    contents = solution_file.read_text(encoding="utf-8-sig")
    match = re.search(
        r"^\s*(?:cost|objective(?:\s+value)?|total\s+(?:cost|distance))"
        r"\s*[:=]?\s*(\d+(?:\.\d+)?)\s*$",
        contents,
        flags=re.I | re.M,
    )
    if match:
        return float(match.group(1)), solution_file


def load_instance(path: str | Path) -> CVRPInstance:
    """Load one .vrp benchmark and return normalized data."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Cannot find file: {path}")
    if path.suffix.lower() != ".vrp":
        raise ValueError(f"Expected a .vrp file: {path}")

    headers, sections = _read_vrp(path)
    name = path.stem
    set_name = name.split("-", 1)[0].upper()
    if set_name not in SETS:
        raise ValueError(f"Expected an E, F, M, or P instance, got: {name}")

    n = int(headers["DIMENSION"])
    capacity = float(headers["CAPACITY"])
    k_match = re.search(r"-k(\d+)$", name, flags=re.I)
    if k_match:
        num_vehicles = int(k_match.group(1))
    elif "VEHICLES" in headers:
        num_vehicles = int(headers["VEHICLES"])
    else:
        raise ValueError(f"Cannot determine number of vehicles for {name}")

    if "DEMAND_SECTION" not in sections or "DEPOT_SECTION" not in sections:
        raise ValueError(f"Missing DEMAND_SECTION or DEPOT_SECTION in {name}")
    demands = _indexed_values(sections["DEMAND_SECTION"], n, 1, "DEMAND_SECTION")[:, 0]
    depot_ids = [int(x) for line in sections["DEPOT_SECTION"] for x in line.split() if int(x) != -1]
    if len(depot_ids) != 1:
        raise ValueError(f"Expected exactly one depot in {name}, got {depot_ids}")
    depot = depot_ids[0] - 1

    coords = None
    if "NODE_COORD_SECTION" in sections:
        coords = _indexed_values(sections["NODE_COORD_SECTION"], n, 2, "NODE_COORD_SECTION")

    distance_type = headers.get("EDGE_WEIGHT_TYPE", "").upper()
    if distance_type == "EUC_2D":
        if coords is None:
            raise ValueError(f"EUC_2D instance {name} has no node coordinates")
        dx = coords[:, None, 0] - coords[None, :, 0]
        dy = coords[:, None, 1] - coords[None, :, 1]
        distances = np.floor(np.hypot(dx, dy) + 0.5)
    elif distance_type == "EXPLICIT":
        if "EDGE_WEIGHT_SECTION" not in sections:
            raise ValueError(f"EXPLICIT instance {name} is missing EDGE_WEIGHT_SECTION")
        distances = _explicit_matrix(
            sections["EDGE_WEIGHT_SECTION"], n, headers.get("EDGE_WEIGHT_FORMAT", "")
        )
    else:
        raise ValueError(f"Unsupported EDGE_WEIGHT_TYPE in {name}: {distance_type!r}")

    if not (0 <= depot < n):
        raise ValueError(f"Depot index outside 0..{n-1} in {name}")
    if capacity <= 0 or num_vehicles <= 0:
        raise ValueError(f"Invalid vehicle capacity or count in {name}")
    if not np.all(np.isfinite(demands)) or np.any(demands < 0) or demands[depot] != 0:
        raise ValueError(f"Invalid customer demands in {name}")
    if np.any(demands > capacity):
        raise ValueError(f"Customer demand exceeds vehicle capacity in {name}")
    if demands.sum() > num_vehicles * capacity + 1e-8:
        raise ValueError(f"Total demand exceeds fleet capacity in {name}")
    if distances.shape != (n, n) or not np.all(np.isfinite(distances)):
        raise ValueError(f"Invalid distance matrix in {name}")
    if np.any(distances < 0) or not np.allclose(distances, distances.T):
        raise ValueError(f"Negative or asymmetric distances in {name}")
    if not np.allclose(np.diag(distances), 0):
        raise ValueError(f"Distance matrix diagonal must be zero in {name}")

    reference_cost, reference_file = _reference_cost(path, headers.get("COMMENT", ""))

    return CVRPInstance(
        name=name,
        set_name=set_name,
        num_vehicles=num_vehicles,
        capacity=capacity,
        depot=depot,
        demands=demands,
        distance_matrix=distances,
        coordinates=coords,
        reference_cost=reference_cost,
        file_path=path,
        reference_file=reference_file,
    )


def load_all_instances(data_dir: str | Path = "data") -> list[CVRPInstance]:
    """Load all .vrp files in E/F/M/P folders."""
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise NotADirectoryError(f"Data folder not found: {data_dir}")

    instances: list[CVRPInstance] = []
    for set_name in SETS:
        folder = data_dir / set_name
        if not folder.is_dir():
            print(f"WARNING: missing folder {folder}")
            continue
        for path in sorted(folder.iterdir()):
            if path.is_file() and path.suffix.lower() == ".vrp":
                instances.append(load_instance(path))

    if not instances:
        raise FileNotFoundError(f"No .vrp files found in E/F/M/P under {data_dir}")
    return instances


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect CVRPLIB E/F/M/P datasets")
    parser.add_argument("--data-dir", default="data", help="Folder containing E/F/M/P")
    parser.add_argument("--instance", help="Read one .vrp instance")
    args = parser.parse_args()

    instances = [load_instance(args.instance)] if args.instance else load_all_instances(args.data_dir)
    print(f"{'Name':<16} {'Set':<4} {'Customers':>10} {'Vehicles':>9} {'Capacity':>10} {'Reference':>11}")
    print("-" * 78)
    for ins in instances:
        ref = "--" if ins.reference_cost is None else f"{ins.reference_cost:g}"
        print(f"{ins.name:<16} {ins.set_name:<4} {ins.num_customers:>10} "
              f"{ins.num_vehicles:>9} {ins.capacity:>10g} {ref:>11}")
    n_refs = sum(ins.reference_cost is not None for ins in instances)
    print(f"\nLoaded {len(instances)} instance(s); found {n_refs}/{len(instances)} reference costs.")
    print("Set counts:", {s: sum(i.set_name == s for i in instances) for s in SETS})
    first = instances[0]
    print(f"Example {first.name}: matrix shape={first.distance_matrix.shape}, "
          f"depot={first.depot}, first demands={first.demands[:5].tolist()}")


if __name__ == "__main__":
    main()
