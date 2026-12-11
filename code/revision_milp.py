"""Solve fixed-tree matched accuracy with SciPy/HiGHS and portable JSON fixtures."""

import argparse
import json
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
import scipy
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp
from scipy.sparse import coo_matrix


class ConstraintRows:
    """Collect sparse constraint rows for HiGHS."""

    def __init__(self):
        self.row_index = []
        self.column_index = []
        self.values = []
        self.lower = []
        self.upper = []

    def add(self, columns, values, lower=-np.inf, upper=np.inf):
        self.row_index.extend([len(self.lower)] * len(columns))
        self.column_index.extend(columns)
        self.values.extend(values)
        self.lower.append(lower)
        self.upper.append(upper)

    def as_linear_constraint(self, variables):
        matrix = coo_matrix((self.values, (self.row_index, self.column_index)),
                            shape=(len(self.lower), variables)).tocsc()
        return LinearConstraint(matrix, np.array(self.lower), np.array(self.upper))


def rooted_forest(n, edges, retained_cuts):
    """Orient each available tree component away from its lowest-numbered node."""
    adjacency = [[] for _ in range(n)]
    for index, (left, right) in enumerate(edges):
        if index not in retained_cuts:
            adjacency[left].append(right)
            adjacency[right].append(left)
    parent = np.full(n, -2, dtype=np.int64)
    component = np.full(n, -1, dtype=np.int64)
    for root in range(n):
        if parent[root] != -2:
            continue
        parent[root] = -1
        component[root] = root
        order = [root]
        for node in order:
            for neighbor in adjacency[node]:
                if neighbor != parent[node]:
                    if parent[neighbor] != -2:
                        raise ValueError("Cycle in a supposedly acyclic graph")
                    parent[neighbor] = node
                    component[neighbor] = root
                    order.append(neighbor)
    return parent, component


def contract_forced_edges(counts, sizes, edges, cut_set, minimum):
    """Merge each available edge whose deletion leaves one side below the floor."""
    parent, component = rooted_forest(len(sizes), edges, cut_set)
    children = [[] for _ in sizes]
    for v, p in enumerate(parent):
        if p >= 0:
            children[p].append(v)
    order = np.flatnonzero(parent == -1).tolist()
    for v in order:
        order.extend(children[v])
    mass = sizes.copy()
    for v in reversed(order):
        if parent[v] >= 0:
            mass[parent[v]] += mass[v]
    representatives = np.arange(len(sizes))
    for v in order:
        p = parent[v]
        if p >= 0 and min(mass[v], mass[component[v]] - mass[v]) < minimum:
            representatives[v] = representatives[p]
    _, groups = np.unique(representatives, return_inverse=True)
    new_sizes = np.zeros(groups.max() + 1, dtype=np.int64)
    new_counts = np.zeros((len(new_sizes), counts.shape[1]), dtype=np.int64)
    np.add.at(new_sizes, groups, sizes)
    np.add.at(new_counts, groups, counts)
    new_edges = [(groups[a], groups[b]) for index, (a, b) in enumerate(edges)
                 if index not in cut_set and groups[a] != groups[b]]
    return new_counts, new_sizes, new_edges, groups


def solve(counts, sizes, edges, minimum, cut_set, next_cut=None, limit=20.0,
          fraction=None, contract=True):
    """Calculate matched hits or return a time-limited integer-optimum interval.

    For each reference class, x assigns its connected block and y marks where
    that block begins in the rooted forest. Exactly one beginning is allowed.
    The assignment x is binary and the inequalities determine y from x.
    """
    counts = np.asarray(counts, dtype=np.int64)
    sizes = np.asarray(sizes, dtype=np.int64)
    forced_node = None if next_cut is None else edges[next_cut][0]
    if contract:
        counts, sizes, edges, groups = contract_forced_edges(counts, sizes, edges, cut_set, minimum)
        cut_set = set()
        if forced_node is not None:
            forced_node = groups[forced_node]
    n, k = counts.shape
    parent, component = rooted_forest(n, edges, cut_set)
    forced_component = None if forced_node is None else int(component[forced_node])
    total = n * k
    x = np.arange(total).reshape(n, k)
    y = x + total
    rows = ConstraintRows()
    for v in range(n):
        rows.add(x[v], [1] * k, lower=1, upper=1)
        for c in range(k):
            if parent[v] < 0:
                rows.add([y[v, c], x[v, c]], [1, -1], lower=0, upper=0)
            else:
                rows.add([y[v, c], x[v, c], x[parent[v], c]], [1, -1, 1], lower=0)
                rows.add([y[v, c], x[v, c]], [1, -1], upper=0)
                rows.add([y[v, c], x[parent[v], c]], [1, 1], upper=1)
    for c in range(k):
        rows.add(y[:, c], [1] * n, lower=1, upper=1)
        rows.add(x[:, c], sizes, lower=minimum)
    if next_cut is not None:
        beginnings = y[component == forced_component].ravel()
        rows.add(beginnings, np.ones(len(beginnings)), lower=2)
    if fraction is None:
        objective = np.r_[-counts.ravel(), np.zeros(total)]
        bounds = Bounds(0, 1)
    else:
        numerator, denominator = fraction
        reference_sizes = counts.sum(axis=0)
        rare = np.flatnonzero(reference_sizes == reference_sizes.min())
        if len(rare) != 1:
            raise ValueError("Fractional MILP validation requires a unique smallest class")
        rare = int(rare[0])
        potentials_p = np.arange(2 * total, 2 * total + k)
        potentials_q = potentials_p + k
        rows.add([potentials_p[0]], [1], lower=0, upper=0)
        for assigned_class in range(k):
            for reference_class in range(k):
                columns = [potentials_p[assigned_class], potentials_q[reference_class],
                           *x[:, assigned_class]]
                values = [1, 1, *-counts[:, reference_class]]
                diagonal = assigned_class == reference_class
                rows.add(columns, values, lower=0, upper=0 if diagonal else np.inf)
        objective = np.zeros(2 * total + 2 * k)
        objective[x[:, rare]] = -2 * denominator * counts[:, rare] + numerator * counts.sum(axis=1)
        bounds = Bounds(np.r_[np.zeros(2 * total), np.full(2 * k, -np.inf)],
                        np.r_[np.ones(2 * total), np.full(2 * k, np.inf)])
    start = perf_counter()
    # HiGHS accepts the threads option through SciPy's options passthrough.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected.*")
        result = milp(objective, integrality=np.r_[np.ones(total), np.zeros(len(objective) - total)],
                      bounds=bounds, constraints=rows.as_linear_constraint(len(objective)),
                      options={"mip_rel_gap": 0.0, "time_limit": limit, "threads": 1})
    second = perf_counter() - start
    hits = None
    if result.x is not None:
        assigned = np.rint(result.x[:total]).astype(int).reshape(n, k)
        assert np.max(np.abs(result.x[:total] - assigned.ravel())) < 1e-5
        assert np.all(assigned.sum(axis=1) == 1)
        assert np.all(sizes @ assigned >= minimum)
        labeling = assigned.argmax(axis=1)
        connected_edges = sum(labeling[a] == labeling[b] for i, (a, b) in enumerate(edges)
                              if i not in cut_set)
        assert connected_edges == n - k
        if next_cut is not None:
            assert len(np.unique(labeling[component == forced_component])) >= 2
        hits = int(np.sum(counts * assigned))
    gap = getattr(result, "mip_gap", None)
    bound = getattr(result, "mip_dual_bound", None)
    answer = {"status": result.status, "message": result.message, "hits": hits,
              "dual_upper_hits": None if bound is None or not np.isfinite(bound) else float(-bound),
              "mip_gap": None if gap is None or not np.isfinite(gap) else float(gap),
              "seconds": second, "solver_nodes": n}
    if fraction is not None:
        constant = int(numerator * reference_sizes[rare])
        upper = answer.pop("dual_upper_hits")
        answer["dual_upper_gain"] = None if upper is None else upper - constant
        if hits is not None:
            overlap = assigned.T @ counts
            rows, columns = linear_sum_assignment(overlap, maximize=True)
            if int(overlap[rows, columns].sum()) != hits:
                raise RuntimeError("Candidate labeling is not a maximum-overlap match")
            answer["f1_numerator"] = 2 * int(counts[:, rare] @ assigned[:, rare])
            answer["f1_denominator"] = int(reference_sizes[rare] + counts.sum(axis=1) @ assigned[:, rare])
    return answer


def run(input_path, output_path, limit, contract):
    payload = json.loads(input_path.read_text())
    results = []
    for case in payload["cases"]:
        counts, sizes, edges = case["counts"], case["sizes"], case["edges"]
        for check in case["checks"]:
            step = check["cuts_retained"]
            next_cut = case["cuts"][step] if check["forced_parent"] else None
            answer = solve(counts, sizes, edges, check["minimum_size"],
                           set(case["cuts"][:step]), next_cut, limit=limit, contract=contract)
            expected = check["expected_hits"]
            if answer["status"] == 0:
                agrees = answer["hits"] == expected
            elif answer["status"] == 2:
                agrees = expected is None
            else:
                agrees = None
            if expected is not None and answer["hits"] is not None and answer["hits"] > expected:
                agrees = False
            upper = answer["dual_upper_hits"]
            if expected is not None and upper is not None and upper < expected - 1e-7:
                agrees = False
            row = {"case": case["name"], "nodes": len(counts), "K": len(counts[0]),
                   **check, **answer, "agrees": agrees}
            results.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    manifest = {"numpy": np.__version__, "scipy": scipy.__version__, "time_limit": limit,
                "contract_forced_edges": contract,
                "states": len(results), "verified": sum(r["agrees"] is True for r in results),
                "unconfirmed": sum(r["agrees"] is None for r in results),
                "mismatches": sum(r["agrees"] is False for r in results), "results": results}
    with output_path.open("x") as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False)
    if manifest["mismatches"]:
        raise RuntimeError("HiGHS disagreed with expected scores")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--time-limit", type=float, default=20.0,
                        help="HiGHS time limit for each separate optimum, in seconds")
    parser.add_argument("--no-contraction", action="store_true",
                        help="Keep vertices separate even if the floor forces them into the same block")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output file")
    run(args.input, args.output, args.time_limit, not args.no_contraction)


if __name__ == "__main__":
    main()
