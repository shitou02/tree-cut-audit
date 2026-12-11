"""Recompute exact last-cut attribution on the benchmark and frozen simulations."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code"))
from transfer_rules import (
    GENIE_THRESHOLD, RULES, TOLERANCE, common_ancestor, cut_wcnn, edge_order,
    evaluate, genie_merge_order, same_partition, simulation_rows,
    summarize_simulation, summaries, verify,
)


def benchmark_records():
    manifest = json.loads((ROOT / "data/transfer-manifest.json").read_text())
    rows = []
    with np.load(ROOT / "data/transfer-inputs.npz", allow_pickle=False) as archive:
        for i, dataset in enumerate(manifest):
            keys = ("counts", "totals", "edges", "weights", "neighbors", "order", "reach_edges", "reach_weights")
            counts, totals, edges, weights, neighbors, order, reach_edges, reach_weights = (
                archive[f"t{i}_{key}"] for key in keys)
            k, n = dataset["K"], dataset["n"]
            assert counts.shape == (n, k) and int(counts.sum()) == dataset["scored_points"]
            single_cuts = edge_order(edges, weights)[::-1][:k-1].tolist()
            genie_cuts = genie_merge_order(edges, weights, GENIE_THRESHOLD)[::-1][:k-1]
            reach_cuts = edge_order(reach_edges, reach_weights)[::-1][:k-1].tolist()

            methods = [
                dict(method=rule, **evaluate(counts, totals, tree, edge_weights, cuts, 1)[0])
                for rule, tree, edge_weights, cuts in [
                    (RULES[0], edges, weights, single_cuts),
                    (RULES[1], edges, weights, genie_cuts),
                    (RULES[2], reach_edges, reach_weights, reach_cuts),
                ]
            ]
            parent = np.r_[0, edges[:,0]]
            depth = np.zeros(n, dtype=int)
            for node in order[1:]:
                depth[node] = depth[parent[node]] + 1
            source = np.repeat(np.arange(n), neighbors.shape[1])
            target = neighbors.ravel()
            ancestor = common_ancestor(source, target, parent, depth)
            for rule, floor in zip(RULES[3:], (1, 26), strict=True):
                labels, trace = cut_wcnn((parent, order, source, target, ancestor), k, floor)
                prior = dataset["wcnn"][rule]
                if labels is None:
                    assert prior["status"] != "fitted"
                    methods.append({"method":rule, "status":prior["status"]})
                    continue
                assert prior["status"] == "fitted"
                cuts = [step["edge"][1] - 1 for step in trace]
                result, replayed = evaluate(counts, totals, edges, weights, cuts, floor)
                assert same_partition(labels, replayed)
                methods.append(dict(method=rule, archive_f1=prior["f1"], **result))
            kind = "standardized" if dataset["preprocessing"] == "standardize" else "raw coordinates"
            fields = {key: dataset[key] for key in ("dataset", "K", "n", "matrix_id", "scored_points")}
            rows.extend(row | fields | {"dataset_type":kind} for row in methods)
    return rows


def compare(current, expected, path="root"):
    """Require structural agreement and allow negligible floating-point differences."""
    if isinstance(expected, dict):
        assert isinstance(current, dict) and current.keys() == expected.keys(), path
        for key, value in expected.items():
            compare(current[key], value, f"{path}.{key}")
    elif isinstance(expected, list):
        assert isinstance(current, list) and len(current) == len(expected), path
        for i, (v, w) in enumerate(zip(current, expected, strict=True)):
            compare(v, w, f"{path}[{i}]")
    elif isinstance(expected, float):
        assert np.isclose(current, expected, atol=TOLERANCE, rtol=0), (path, current, expected)
    else:
        assert current == expected, (path, current, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--simulation", action="store_true", help="Regenerate all frozen four-class simulations")
    args = parser.parse_args()
    if args.output.suffix != ".json":
        parser.error("Use a .json output name")
    if args.output.exists() or args.output.with_suffix(".csv").exists():
        parser.error("Choose a new output path")
    checks = verify()
    if args.simulation:
        rows = simulation_rows()
        aggregate = summarize_simulation(rows)
        reference_path = ROOT / "results/transfer-simulation.json"
    else:
        rows = benchmark_records()
        aggregate = summaries(rows)
        reference_path = ROOT / "results/transfer.json"
    reference = json.loads(reference_path.read_text())
    result = {"protocol":reference["protocol"], "aggregate":aggregate,
              "records":rows, "small_tree_checks":checks}
    for key, values in result.items():
        compare(values, reference[key], key)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
    with args.output.with_suffix(".csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=aggregate[0])
        writer.writeheader()
        writer.writerows(aggregate)
    count = len(rows) if args.simulation else sum(r["n"] for r in aggregate if r["stratum"]=="all")
    print(f"Reproduced {count} trajectories and {checks} independent small-tree checks.")


if __name__ == "__main__":
    main()
