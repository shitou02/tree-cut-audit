"""Replay staged minority F1 attribution with budgeted exact suffix search."""
import argparse
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations, permutations
import json
from math import comb
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment


TOL = 1e-12
PAIR_LIMIT = 8_000_000
DEEP_LIMIT = 350_000
MAX_SUFFIX = 4


@dataclass
class Forest:
    totals: np.ndarray
    branch: np.ndarray
    child: np.ndarray
    start: np.ndarray
    end: np.ndarray
    component: np.ndarray
    admissible: np.ndarray


def make_forest(node_rows, edges, fixed, floor):
    """Represent every available split by its rooted subtree count vector."""
    neighbors = [[] for _ in node_rows]
    fixed = set(fixed)
    for index, (a, b) in enumerate(edges):
        if index not in fixed:
            neighbors[a].append((b, index))
            neighbors[b].append((a, index))

    branch = np.zeros((len(edges), node_rows.shape[1]), dtype=np.int64)
    child = np.full(len(edges), -1, dtype=np.int64)
    component = np.full(len(node_rows), -1, dtype=np.int64)
    enter = np.empty(len(node_rows), dtype=np.int64)
    leave = np.empty(len(node_rows), dtype=np.int64)
    totals = []
    visited = 0
    subtotal = node_rows.copy()
    for root in range(len(node_rows)):
        if component[root] != -1:
            continue
        n_components = len(totals)
        visit = [(root, -1, -1, True)]
        while visit:
            node, parent, edge, arriving = visit.pop()
            if arriving:
                assert component[node] == -1, "Cycle in input forest"
                component[node] = n_components
                enter[node] = visited
                visited += 1
                visit.append((node, parent, edge, False))
                for target, target_edge in neighbors[node]:
                    if target != parent:
                        visit.append((target, node, target_edge, True))
            else:
                leave[node] = visited
                if parent >= 0:
                    child[edge] = node
                    branch[edge] = subtotal[node]
                    subtotal[parent] += subtotal[node]
        totals.append(subtotal[root])
    totals = np.asarray(totals)
    assert np.all(totals[:, -1] >= floor), "Given prefix has an illegal component"
    forest_component = component[child]
    admissible = np.flatnonzero(
        (child >= 0) & (branch[:, -1] >= floor)
        & (totals[forest_component, -1] - branch[:, -1] >= floor)
    )
    return Forest(totals, branch, child, enter[child], leave[child], forest_component, admissible)


class Objective:
    def __init__(self, node_rows):
        self.sizes = node_rows[:, :-1].sum(axis=0)
        self.small = self.sizes == min(self.sizes)
        self.nsmall = int(self.small.sum())

    def minority(self, table):
        matches = table[..., self.small]
        totals = table.sum(axis=-1, keepdims=True)
        return 2.0 * matches / (totals + self.sizes[self.small])

    def score(self, table):
        minority_f1 = self.minority(table)
        priorities = table.astype(float) * (self.nsmall + 1)
        priorities[:, self.small] += minority_f1
        a, b = linear_sum_assignment(priorities, maximize=True)
        assigned = np.zeros_like(priorities)
        assigned[:, self.small] = minority_f1
        return float(assigned[a, b].sum() / self.nsmall)


@dataclass
class SuffixSearch:
    rows: np.ndarray
    edges: np.ndarray
    floor: int
    objective: Objective
    initial_parent_candidates: set
    best: float = -1.0
    best_parent: float = -1.0
    witness: tuple | None = None
    parent_witness: tuple | None = None
    legal_partitions: int = 0
    assignments: int = 0

    def score_batch(self, separate, intact, first, seconds, fixed_suffix):
        """Each table describes a legal final partition. Its label bounds prune assignments."""
        self.legal_partitions += len(seconds)
        f1 = self.objective.minority(separate[..., :-1])
        upper = f1.max(axis=1)
        if len(intact):
            upper = np.maximum(upper, self.objective.minority(intact[:, :-1]).max(axis=0))
        upper = upper.mean(axis=1)
        has_parent = (first in self.initial_parent_candidates
                      or any(edge in self.initial_parent_candidates for edge in fixed_suffix))
        parent_mask = (np.ones(len(seconds), dtype=bool) if has_parent else
                       np.isin(seconds, list(self.initial_parent_candidates)))
        relevant = (upper > self.best) | (parent_mask & (upper > self.best_parent))
        # Trying larger upper bounds first often improves the incumbent without more assignments.
        eligible = np.flatnonzero(relevant)
        for i in eligible[np.argsort(-upper[eligible], kind="stable")]:
            if upper[i] <= self.best and (not parent_mask[i] or upper[i] <= self.best_parent):
                continue
            table = np.concatenate((intact[:, :-1], separate[i, :, :-1]))
            score = self.objective.score(table)
            self.assignments += 1
            candidate = (*fixed_suffix, int(first), int(seconds[i]))
            if score > self.best:
                self.best, self.witness = score, candidate
            if parent_mask[i] and score > self.best_parent:
                self.best_parent, self.parent_witness = score, candidate

    def finish_pairs(self, forest, eligible, fixed_suffix):
        for i, first in enumerate(eligible[:-1]):
            seconds = eligible[i + 1:]
            first_component = forest.component[first]
            same = forest.component[seconds] == first_component
            one_total = forest.totals[first_component]
            left = forest.branch[first]
            # Within one current component the two child subtrees are nested or disjoint.
            other = seconds[same]
            if len(other):
                other_rows = forest.branch[other]
                first_contains = ((forest.start[first] <= forest.start[other])
                                  & (forest.start[other] < forest.end[first]))
                other_contains = ((forest.start[other] <= forest.start[first])
                                  & (forest.start[first] < forest.end[other]))
                whole_first = np.broadcast_to(left, other_rows.shape)
                row1 = np.where(first_contains[:, None], other_rows, whole_first)
                row2 = np.where(
                    first_contains[:, None], whole_first - other_rows,
                    np.where(other_contains[:, None], other_rows - whole_first, other_rows),
                )
                row3 = one_total - row1 - row2
                new_rows = np.stack((row1, row2, row3), axis=1)
                legal = (new_rows[..., -1] >= self.floor).all(axis=1)
                if np.any(legal):
                    intact = np.delete(forest.totals, first_component, axis=0)
                    self.score_batch(new_rows[legal], intact, first, other[legal], fixed_suffix)

            other = seconds[~same]
            for component in np.unique(forest.component[other]):
                group = other[forest.component[other] == component]
                row1 = np.broadcast_to(left, (len(group), len(left)))
                row2 = np.broadcast_to(one_total - left, row1.shape)
                row3 = forest.branch[group]
                row4 = forest.totals[component] - row3
                intact = np.delete(forest.totals, (first_component, component), axis=0)
                self.score_batch(np.stack((row1, row2, row3, row4), axis=1), intact,
                                 first, group, fixed_suffix)

    def enumerate(self, forest, fixed, need, fixed_suffix=()):
        eligible = forest.admissible
        if fixed_suffix:
            eligible = eligible[eligible > fixed_suffix[-1]]
        if len(eligible) < need:
            return
        if need == 2:
            self.finish_pairs(forest, eligible, fixed_suffix)
            return
        for first in eligible[:len(eligible) - need + 1]:
            child_forest = make_forest(self.rows, self.edges, (*fixed, int(first)), self.floor)
            self.enumerate(child_forest, fixed=(*fixed, int(first)), need=need - 1,
                           fixed_suffix=(*fixed_suffix, int(first)))


def status(low, high):
    if high <= TOL:
        return "zero"
    if low > TOL:
        return "positive_exact" if high - low <= TOL else "positive_interval"
    return "unresolved"


def narrow(archives, arrays):
    rows_out = []
    for i, trajectory in enumerate(archives):
        node_counts, sizes, edges, cuts = (arrays[f"t{i}_{key}"] for key in
                                           ("counts", "sizes", "edges", "cuts"))
        row_values = np.column_stack((node_counts, sizes))
        floor = trajectory["minimum_size"]
        objective = Objective(row_values)
        stage = trajectory["stages"]
        old_low = np.asarray([row["lower"] for row in stage])
        old_high = np.asarray([row["upper"] for row in stage])
        low, high = old_low.copy(), old_high.copy()
        exact = [None] * len(stage)
        for j in range(len(stage) - 3, len(stage)):
            assert abs(high[j] - low[j]) <= TOL
            exact[j] = float(low[j])
        same = set()
        suffixes = []
        for t, next_cut in enumerate(cuts):
            q = len(cuts) - t
            prefix = tuple(map(int, cuts[:t]))
            forest = make_forest(row_values, edges, prefix, floor)
            eligible = forest.admissible
            assert next_cut in eligible
            allowed = eligible[forest.component[eligible] == forest.component[next_cut]]
            if len(allowed) == len(eligible):
                same.add(2*t)
            if len(allowed) == 1:
                same.add(2*t+1)
            if not 2 <= q <= MAX_SUFFIX:
                continue
            candidates = comb(len(eligible), q)
            limit = PAIR_LIMIT if q == 2 else DEEP_LIMIT
            trial = {"remaining": q, "cuts_retained": t,
                     "individually_legal_edges": int(len(eligible)), "candidate_ceiling": candidates}
            if candidates > limit:
                trial["result"] = "candidate ceiling exceeds budget"
            else:
                start = perf_counter()
                search = SuffixSearch(row_values, edges, floor, objective, set(allowed.tolist()))
                search.enumerate(forest, prefix, q)
                assert search.witness is not None and search.parent_witness is not None
                for j, value in [(2*t, search.best), (2*t+1, search.best_parent)]:
                    assert low[j] - TOL <= value <= high[j] + TOL, (trajectory["dataset"], t, value, low[j], high[j])
                    low[j] = high[j] = value
                    exact[j] = value
                trial.update(result="exact", legal_partitions=search.legal_partitions,
                             assignments=search.assignments, seconds=perf_counter() - start,
                             best=search.best, best_parent=search.best_parent,
                             witness=search.witness, parent_witness=search.parent_witness)
            suffixes.append(trial)
        # An exact optimum gives witnesses for all enclosing domains and upper bounds for subsets.
        low = np.maximum.accumulate(low[::-1])[::-1]
        high = np.minimum.accumulate(high)
        assert np.all(low <= high + TOL)
        events = []
        for j, original in enumerate(trajectory["losses"]):
            old_lo, old_hi = original["lower"], original["upper"]
            lo = max(0., float(low[j] - high[j+1]), old_lo)
            hi = min(max(0., float(high[j] - low[j+1])), old_hi)
            if j in same:
                lo = hi = 0.
            elif abs(lo - hi) <= TOL:
                hi = lo
            assert 0 <= lo <= hi + TOL
            failure = None
            if exact[j] is not None and exact[j+1] is not None and lo > TOL and old_lo <= TOL:
                origin_fixed = exact[j] > old_high[j+1] + TOL
                destination_fixed = old_low[j] > exact[j+1] + TOL
                failure = {(True, True): "either refinement sufficient",
                           (True, False): "earlier witness",
                           (False, True): "later upper bound",
                           (False, False): "both endpoints"}[origin_fixed, destination_fixed]
            events.append({"remaining": len(cuts) - j//2, "step": j//2+1,
                           "type": original["type"], "before": [old_lo, old_hi], "after": [lo, hi],
                           "before_status": status(old_lo, old_hi), "after_status": status(lo, hi),
                           "end_stage_width_before": float(old_high[j+1]-old_low[j+1]),
                           "end_stage_width_after": float(high[j+1]-low[j+1]),
                           "start_stage_width_before": float(old_high[j]-old_low[j]),
                           "start_stage_width_after": float(high[j]-low[j]), "missed_reason": failure})
        print(i, trajectory["dataset"], trajectory["method"],
              [(x["remaining"], x["result"], x.get("legal_partitions", x["candidate_ceiling"])) for x in suffixes],
              flush=True)
        rows_out.append({**{k: trajectory[k] for k in ("dataset", "method", "cohort", "minimum_size", "nodes", "K")},
                         "stages_before": list(zip(old_low.tolist(), old_high.tolist(), strict=True)),
                         "stages_after": list(zip(low.tolist(), high.tolist(), strict=True)),
                         "losses": events, "suffixes": suffixes})
    return rows_out


STATUSES = ("zero", "positive_exact", "positive_interval", "unresolved")


def summarize(rows):
    by_group = defaultdict(list)
    exact = defaultdict(list)
    for row in rows:
        for item in row["suffixes"]:
            exact[item["remaining"]].append(item)
        for event in row["losses"]:
            q = event["remaining"]
            for group in [str(q), "all", "nonfinal" if q > 1 else "final",
                          "4+" if q >= 4 else "1–3"]:
                by_group[group].append(event)

    def describe(cases, key):
        return (dict((name, sum(e[f"{key}_status"] == name for e in cases)) for name in STATUSES)
                | {"mean_width": mean(e[key][1] - e[key][0] for e in cases),
                   "mean_end_stage_width": mean(e[f"end_stage_width_{key}"] for e in cases),
                   "mean_start_stage_width": mean(e[f"start_stage_width_{key}"] for e in cases)})

    return ({"by_remaining": {name: {"losses": len(cases), "before": describe(cases, "before"),
                                     "after": describe(cases, "after")} for name, cases in by_group.items()},
             "exact_suffix": {q: {"attempted": len(cases),
                                 "exact": sum(row["result"] == "exact" for row in cases),
                                 "legal_partitions": sum(row.get("legal_partitions", 0) for row in cases),
                                 "seconds_median": median(x["seconds"] for x in cases if "seconds" in x)
                                 if any("seconds" in x for x in cases) else None} for q, cases in exact.items()},
             "new_positive_attributed": {reason: sum(e["missed_reason"] == reason for e in by_group["all"])
                                         for reason in ["either refinement sufficient", "earlier witness",
                                                        "later upper bound", "both endpoints"]}})


def validate():
    """Check search counts and optima against explicit connected components and assignments."""
    rng = np.random.default_rng(17377)
    checks = 0
    for trial in range(64):
        n = 10
        k = 3 + trial % 4
        count = rng.integers(0, 5, (n, k))
        if trial % 2:
            count = np.eye(k, dtype=int)[rng.permutation(np.arange(n) % k)]
        sizes = np.maximum(count.sum(axis=1) + rng.integers(0, 3, n), 1)
        edges = np.array([(u, rng.integers(u)) for u in range(1, n)])
        rows = np.column_stack((count, sizes))
        floor = 1 + trial % 3
        q = 2 + trial//4 % 3
        if q >= k:
            continue
        fixed = tuple(range(k - 1 - q))
        if len(fixed) and floor > 1:
            floor = 1
        forest = make_forest(rows, edges, fixed, floor)
        if not len(forest.admissible):
            continue
        parent = forest.component[forest.admissible[-1]]
        parent_edges = set(forest.admissible[forest.component[forest.admissible] == parent].tolist())
        search = SuffixSearch(rows, edges, floor, Objective(rows), parent_edges)
        search.enumerate(forest, fixed, q)
        legal = []
        parents = []
        rare = count.sum(axis=0) == count.sum(axis=0).min()
        for suffix in combinations([i for i in range(n - 1) if i not in fixed], q):
            labels = list(range(n))
            for i, (a, b) in enumerate(edges):
                if i not in fixed and i not in suffix:
                    keep, replace = labels[a], labels[b]
                    labels = [keep if value == replace else value for value in labels]
            table = np.asarray([rows[np.asarray(labels) == x].sum(axis=0) for x in sorted(set(labels))])
            if table[:, -1].min() < floor:
                continue
            class_sizes = table[:, :-1].sum(axis=0)
            predicted = table[:, :-1].sum(axis=1)
            winning = max((sum(table[block, c] for c, block in enumerate(permutation)),
                           mean(2 * table[permutation[c], c] / (predicted[permutation[c]] + class_sizes[c])
                                for c in np.flatnonzero(rare))) for permutation in permutations(range(k)))[1]
            legal.append(winning)
            if parent_edges.intersection(suffix):
                parents.append(winning)
        assert search.legal_partitions == len(legal)
        assert abs(search.best - max(legal, default=-1)) <= TOL
        assert abs(search.best_parent - max(parents, default=-1)) <= TOL
        checks += 1
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectories", type=Path)
    parser.add_argument("legacy", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    validated = validate()
    with np.load(args.trajectories, allow_pickle=False) as arrays:
        rows = narrow(json.loads(args.legacy.read_text(encoding="utf-8"))["archive"], arrays)
    summary = summarize(rows)
    with args.output.open("x") as handle:
        json.dump({"summary": summary, "archive": rows, "validation": validated,
                   "limits": {"two_cuts": PAIR_LIMIT, "deeper": DEEP_LIMIT, "max_remaining": MAX_SUFFIX}}, handle, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
