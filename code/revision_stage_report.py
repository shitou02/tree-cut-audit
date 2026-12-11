"""Combine connected upper bounds with exact suffixes and verify saved witnesses."""
import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np

from revision_stages import TOL, Objective, make_forest, status, summarize


def audited(rows, relaxed, arrays):
    verified = 0
    workflows = []
    for i, (case, support) in enumerate(zip(rows, relaxed, strict=True)):
        for field in ("dataset", "method", "cohort"):
            assert support[field] == case[field]
        counts, sizes, edges, cuts = (arrays[f"t{i}_{k}"] for k in ("counts", "sizes", "edges", "cuts"))
        atom_rows = np.column_stack((counts, sizes))
        objective = Objective(atom_rows)
        floor = case["minimum_size"]
        labels = {"dataset": case["dataset"], "method": case["method"]}
        exact_stages = case["stages_after"].copy()
        for item in case["suffixes"]:
            if item["result"] != "exact":
                continue
            t = item["cuts_retained"]
            forest = make_forest(atom_rows, edges, cuts[:t], floor)
            parent = forest.component[cuts[t]]
            for kind in ("", "_parent"):
                suffix = item["parent_witness" if kind else "witness"]
                restored = make_forest(atom_rows, edges, (*cuts[:t], *suffix), floor)
                if kind:
                    assert any(forest.component[e] == parent for e in suffix)
                observed = objective.score(restored.totals[:, :-1])
                assert abs(observed - item[f"best{kind}"]) <= TOL
                verified += 1
            if item["remaining"] == 2:
                workflows.append(labels | {"remaining": 2, "step": t+1,
                                           "any_parent": item["best"], "same_parent": item["best_parent"],
                                           "after_observed_cut": exact_stages[2*t+2][0],
                                           "actual_f1": exact_stages[-1][0], "witness": item["witness"]})

        lows, uppers = np.asarray(exact_stages).T
        for bounds in support["bounds"]:
            t = bounds["cuts_retained"]
            uppers[2*t] = min(uppers[2*t], bounds["prefix_upper"])
            uppers[2*t+1] = min(uppers[2*t+1], bounds["parent_upper"])
        uppers = np.minimum.accumulate(uppers)
        assert np.all(lows - uppers <= TOL), (case["dataset"], lows - uppers)
        for j, event in enumerate(case["losses"]):
            lower = max(0., float(lows[j]-uppers[j+1]), event["after"][0])
            upper = min(max(0., float(uppers[j]-lows[j+1])), event["after"][1])
            assert upper >= lower - TOL
            event["after_exact"] = event["after"]
            event["after_exact_status"] = event["after_status"]
            event["after"] = [lower, max(upper, lower)]
            event["after_status"] = status(lower, upper)
            event["start_stage_width_after"] = float(max(0., uppers[j]-lows[j]))
            event["end_stage_width_after"] = float(max(0., uppers[j+1]-lows[j+1]))
        case["stages_after_exact"] = case["stages_after"]
        case["stages_after"] = list(zip(lows.tolist(), uppers.tolist(), strict=True))
        case["connected_seconds"] = sum(d["seconds"] for d in support["bounds"])
    return verified, workflows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectories", type=Path)
    parser.add_argument("exact", type=Path)
    parser.add_argument("connected", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    data = json.loads(args.exact.read_text())
    exact = data["summary"]
    with np.load(args.trajectories, allow_pickle=False) as arrays:
        verified, workflows = audited(data["archive"], json.loads(args.connected.read_text()), arrays)
    data["summary"] = summarize(data["archive"])
    data["before_connectivity"] = exact
    data["verified_exact_witnesses"] = verified
    data["two_cut_cases"] = workflows
    with args.out.open("x") as stream:
        json.dump(data,stream,indent=2)
    for q in ("1","2","3","4+","nonfinal"):
        row = data["summary"]["by_remaining"][q]
        print(q,row["losses"],row["before"],row["after"])
    limited = [r["connected_seconds"] for r in data["archive"] if r["connected_seconds"]]
    print(f"Connected computation over all {len(limited)} eligible trajectories took median {median(limited):.3f}s; "
          f"max {max(limited):.3f}s.")


if __name__ == "__main__":
    main()
