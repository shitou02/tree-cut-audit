"""Regenerate WCNN25 cuts from an MST and its 25-neighbour lists, without labels."""

import argparse
import json
from pathlib import Path

import numpy as np


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    with path.open("x") as output:
        json.dump(value, output, indent=2)
        output.write("\n")


def prepare(fixture):
    with np.load(fixture, allow_pickle=False) as raw:
        parent = np.asarray(raw["parent"], dtype=np.int64)
        neighbors = np.asarray(raw["neighbors"], dtype=np.int64)
        matrix_id = str(raw["matrix_id"].item())
    n = len(parent)
    if parent[0] != 0 or np.any((parent < 0) | (parent >= n)):
        raise ValueError(f"Invalid root or parent index in {fixture}")
    if neighbors.shape != (n, 25) or np.any((neighbors < 0) | (neighbors >= n)):
        raise ValueError(f"Invalid 25-neighbour lists in {fixture}")
    if np.any(neighbors == np.arange(n)[:, None]) or np.any(np.diff(np.sort(neighbors), axis=1) == 0):
        raise ValueError(f"Self or repeated neighbour in {fixture}")
    children = [[] for _ in parent]
    for node in range(1, n):
        children[parent[node]].append(node)
    order = [0]
    depth = np.zeros(n, dtype=np.int64)
    for node in order:
        for child in children[node]:
            depth[child] = depth[node] + 1
            order.append(child)
    if len(order) != n:
        raise ValueError(f"Invalid rooted tree in {fixture}")
    origin = np.repeat(np.arange(n), neighbors.shape[1])
    nearest = neighbors.ravel()
    # Binary lifting computes the lowest common ancestor of each neighbour pair.
    jumps = [parent]
    while (1 << len(jumps)) <= depth.max():
        jumps.append(jumps[-1][jumps[-1]])
    deeper = depth[origin] >= depth[nearest]
    u = np.where(deeper, origin, nearest)
    v = np.where(deeper, nearest, origin)
    difference = depth[u] - depth[v]
    for bit, jump in enumerate(jumps):
        u = np.where(difference & (1 << bit), jump[u], u)
    for jump in reversed(jumps):
        unequal = jump[u] != jump[v]
        u, v = np.where(unequal, jump[u], u), np.where(unequal, jump[v], v)
    ancestor = np.where(u == v, u, parent[u])
    return parent, order, origin, nearest, ancestor, matrix_id


def refit(prepared, k, minimum):
    parent, order, origin, nearest, ancestor, _ = prepared
    n = len(parent)
    if not 1 <= k <= n or minimum < 1:
        raise ValueError("Target cluster count and minimum cluster size must be in range")
    if n < k * minimum:
        return dict(status="size_impossible", cuts=[], trace=[])
    component = np.zeros(n, dtype=np.int64)
    cut = np.zeros(n, dtype=bool)
    cut[0] = True
    reverse_children = order[:0:-1]
    trace = []
    for group in range(1, k):
        inside = component[origin] == component[nearest]
        # Add contributions at each endpoint and cancel at their common ancestor.
        # Child-to-parent accumulation counts connections traversing a candidate edge.
        cost = (np.bincount(origin[inside], minlength=n)
                + np.bincount(nearest[inside], minlength=n)
                - 2 * np.bincount(ancestor[inside], minlength=n))
        sizes = np.ones(n, dtype=np.int64)
        for node in reverse_children:
            if not cut[node]:
                sizes[parent[node]] += sizes[node]
                cost[parent[node]] += cost[node]
        other = np.bincount(component)[component] - sizes
        legal = np.flatnonzero(~cut & (sizes >= minimum) & (other >= minimum))
        if not len(legal):
            break
        node = legal[np.argmin(cost[legal])]
        trace.append(dict(edge=[int(parent[node]), int(node)], lost_neighbor_links=int(cost[node]),
                          side_counts=[int(sizes[node]), int(other[node])]))
        cut[node] = True
        component[node] = group
        for child in order[1:]:
            if not cut[child]:
                component[child] = component[parent[child]]
    cuts = [step["edge"][1] - 1 for step in trace]
    if len(cuts) != k - 1:
        return dict(status="greedy_stalled", cuts=cuts, trace=trace)
    return dict(status="complete", cuts=cuts, trace=trace, partition=component.tolist())


def batch(fixture_dir, manifest, verify):
    cases = read_json(manifest)
    count = 0
    unique_refits = 0
    for case in cases:
        dataset = case["dataset"]
        prepared = prepare(fixture_dir / f"wcnn-{dataset}.npz")
        parent = prepared[0]
        if list(zip(parent[1:].tolist(), range(1, len(parent)))) != [tuple(edge) for edge in case["edges"]]:
            raise ValueError(f"Archived and fixture MST disagree for {dataset}")
        if prepared[-1] != case["matrix_id"]:
            raise ValueError(f"Archived and fixture matrix fingerprints disagree for {dataset}")
        cache = {}
        for plan in case["plans"]:
            minimum = 26 if plan["comparison"] == "floor_fixed" else plan["b"]
            configuration = (plan["k"], minimum)
            if configuration not in cache:
                cache[configuration] = refit(prepared, *configuration)
            result = cache[configuration]
            if verify and (plan["status"], plan["cuts"]) != (result["status"], result["cuts"]):
                raise ValueError(f"Recreated cuts or completion status disagree for {dataset}: {configuration}")
            plan.update(status=result["status"], cuts=result["cuts"])
            count += 1
        unique_refits += len(cache)
    print(f"{len(cases)} trees, {unique_refits} fits, {count} planned traces"
          + (" all matching the archive" if verify else ""))
    return cases


def export_fixtures(workspace, manifest, fixture_dir):
    """Recreate the fixtures in the source workspace from dataset identifiers."""
    import sys
    from arclustering.data import matrix_id
    from arclustering.store import DatasetStore
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits

    sys.path.insert(0, str(workspace / "method/baselines"))
    from matched_mst import prepare_wcnn

    data = DatasetStore(workspace / "datasets")
    fixture_dir.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        for case in read_json(manifest):
            dataset = case["dataset"]
            points = data.load(dataset).inputs.views[0].values
            if case["group"] == "real":
                points = StandardScaler().fit_transform(points)
            if matrix_id(points) != case["matrix_id"]:
                raise ValueError(f"Matrix fingerprint changed for {dataset}")
            parent, _, _, neighbors, _ = prepare_wcnn(points)
            if parent[0] != 0 or len(parent) > np.iinfo(np.uint16).max:
                raise ValueError(f"Invalid or oversized rooted tree for {dataset}")
            target = fixture_dir / f"wcnn-{dataset}.npz"
            with target.open("xb") as output:
                np.savez_compressed(output, parent=parent.astype(np.uint16),
                                    neighbors=neighbors.reshape(len(parent), 25).astype(np.uint16),
                                    matrix_id=np.asarray(case["matrix_id"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    single = commands.add_parser("one", help="Generate a trace using only one unlabeled fixture")
    single.add_argument("fixture", type=Path)
    single.add_argument("clusters", type=int)
    single.add_argument("minimum", type=int)
    single.add_argument("output", type=Path)
    multiple = commands.add_parser("batch", help="Refit all configured traces from replay inputs")
    multiple.add_argument("fixture_dir", type=Path)
    multiple.add_argument("manifest", type=Path)
    multiple.add_argument("output", type=Path)
    multiple.add_argument("--verify", action="store_true", help="Cross-check every recorded cut and status")
    extract = commands.add_parser("extract", help="Export prepared fixtures from the original workspace")
    extract.add_argument("workspace", type=Path)
    extract.add_argument("manifest", type=Path)
    extract.add_argument("fixture_dir", type=Path)
    args = parser.parse_args()
    if args.command == "one":
        write_json(args.output, refit(prepare(args.fixture), args.clusters, args.minimum))
    elif args.command == "batch":
        write_json(args.output, batch(args.fixture_dir, args.manifest, args.verify))
    else:
        export_fixtures(args.workspace, args.manifest, args.fixture_dir)


if __name__ == "__main__":
    main()
