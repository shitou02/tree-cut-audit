"""Re-evaluate every nonterminal F1 prefix with a connected-block upper bound."""
import argparse
from pathlib import Path
import json
from time import perf_counter

import numpy as np
from tree_diagnostics import components, connected_upper, prefix_bounds


def trajectory_upper(counts, sizes, edges, cuts, floor):
    class_sizes = counts.sum(axis=0)
    rare = np.flatnonzero(class_sizes == min(class_sizes))
    scored = counts.sum(axis=1)
    stages = []
    for t, next_cut in enumerate(cuts[:-1]):
        q = len(cuts) - t
        start = perf_counter()
        labels = components(len(counts), edges, cuts[:t])
        parent = labels[edges[next_cut, 0]]
        upper = np.ones((len(rare), t+1))
        restricted = upper.copy()
        for j in range(t+1):
            nodes = np.flatnonzero(labels == j)
            local_size = len(nodes)
            local_edges = edges[labels[edges[:, 0]] == j]
            local_edges = local_edges[labels[local_edges[:, 1]] == j]
            index = np.empty(len(counts), dtype=int)
            index[nodes] = np.arange(local_size)
            local_edges = index[local_edges]
            for i, c in enumerate(rare):
                target = counts[nodes, c]
                if not target.sum():
                    upper[i,j] = restricted[i,j] = 0
                    continue
                upper[i,j] = connected_upper(target, scored[nodes], local_edges, q,
                                             int(class_sizes[c]))
                restricted[i,j] = upper[i,j] if parent == j else connected_upper(
                    target, scored[nodes], local_edges, q-1, int(class_sizes[c]))
        ordinary = prefix_bounds(counts,sizes,labels,floor,class_upper=upper)["joint"]
        forced = prefix_bounds(counts,sizes,labels,floor,int(parent),class_upper=restricted)["joint"]
        stages.append({"remaining": q, "cuts_retained": t, "prefix_upper": ordinary,
                       "parent_upper": forced, "seconds": perf_counter()-start})
    return stages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectories", type=Path)
    parser.add_argument("legacy", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    archive = json.loads(args.legacy.read_text())["archive"]
    outputs = []
    with np.load(args.trajectories, allow_pickle=False) as arrays:
        for i, row in enumerate(archive):
            arguments = [arrays[f"t{i}_{key}"] for key in ("counts","sizes","edges","cuts")]
            bounds = trajectory_upper(*arguments, floor=row["minimum_size"])
            print(i, row["dataset"], sum(x["seconds"] for x in bounds), flush=True)
            outputs.append({**{k: row[k] for k in ("dataset","method","cohort")}, "bounds": bounds})
    with args.output.open("x") as stream:
        json.dump(outputs, stream, indent=2)


if __name__ == "__main__":
    main()
