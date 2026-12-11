"""Exact last-cut sensitivity for archived WCNN trajectories and refits."""

import argparse
from collections import defaultdict
from itertools import permutations
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


ROOT = Path(__file__).resolve().parents[1]
PRIMARY = "labels0"
FLOORS = (1, 13, 26, 39)
DEFAULT_FLOOR = 26


def components(n, edges, cuts):
    keep = np.ones(len(edges), dtype=bool)
    keep[list(cuts)] = False
    left, right = edges[keep].T
    graph = csr_matrix((np.ones(len(left)), (left, right)), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def to_count_table(labels, counts):
    table = np.zeros((int(labels.max()) + 1, counts.shape[1]), dtype=np.int64)
    np.add.at(table, labels, counts)
    return table


def matched_quality(table):
    """Maximize overlap first and minority F1 among tied rectangular matchings."""
    sizes = table.sum(axis=0)
    rare = sizes == sizes.min()
    f1 = np.zeros_like(table, dtype=float)
    f1[:, rare] = 2 * table[:, rare] / (table.sum(axis=1)[:, None] + sizes[rare])
    rows, cols = linear_sum_assignment((1 + int(rare.sum())) * table + f1, maximize=True)
    return float(table[rows, cols].sum() / sizes.sum()), float(f1[rows, cols].sum() / rare.sum())


def terminal_candidates(edges, counts, prefix, minimum):
    """Calculate the legal candidate tables with one traversal of each parent."""
    n = len(counts)
    labels = components(n, edges, prefix)
    table = to_count_table(labels, counts)
    sizes = np.bincount(labels)
    if sizes.min() < minimum:
        return labels, {}
    skipped = set(prefix)
    adjacency = [[] for _ in range(n)]
    for edge, (left, right) in enumerate(edges):
        if edge not in skipped:
            adjacency[left].append((right, edge))
            adjacency[right].append((left, edge))
    subtree_mass = np.ones(n, dtype=np.int64)
    subtree_counts = counts.copy()
    written = set()
    candidates = {}
    for u, label in enumerate(labels):
        if label in written:
            continue
        written.add(label)
        traversal = [(u, -1, -1)]
        for v, parent, _ in traversal:
            traversal.extend((w, v, edge) for w, edge in adjacency[v] if w != parent)
        for v, parent, edge in reversed(traversal[1:]):
            if min(subtree_mass[v], sizes[label] - subtree_mass[v]) >= minimum:
                split_table = np.vstack((table, subtree_counts[v]))
                split_table[label] -= subtree_counts[v]
                candidates[edge] = matched_quality(split_table)
            subtree_counts[parent] += subtree_counts[v]
            subtree_mass[parent] += subtree_mass[v]
    return labels, candidates


def brute_candidates(edges, counts, prefix, minimum):
    """Deliberately rebuild each partition to cross-check subtree enumeration."""
    result = {}
    for edge in sorted(set(range(len(edges))) - set(prefix)):
        labels = components(len(counts), edges, [*prefix, edge])
        if np.bincount(labels).min() >= minimum:
            result[edge] = matched_quality(to_count_table(labels, counts))
    return result


def audit(case, plan, check_candidate_tables=False):
    record = dict(plan)
    cuts = record["cuts"]
    if plan["status"] != "complete":
        return record
    raw = np.asarray(case["references"][plan["reference"]])
    counted = raw >= 0
    classes = int(raw.max()) + 1
    counts = np.zeros((len(raw), classes), dtype=np.int64)
    counts[np.flatnonzero(counted), raw[counted]] = 1
    edges = np.asarray(case["edges"])
    prefix = cuts[:-1]
    last_edge = cuts[-1]
    labels, candidates = terminal_candidates(edges, counts, prefix, plan["b"])
    if check_candidate_tables or plan["comparison"] == "alternative_reference":
        assert candidates == brute_candidates(edges, counts, prefix, plan["b"])
    parent = labels[edges[last_edge][0]]
    local = {i: score for i, score in candidates.items() if labels[edges[i][0]] == parent}
    record.update(reference_classes=classes, counted=int(counted.sum()),
                  reference_min_size=int(counts.sum(axis=0).min()),
                  legal_last_cuts=len(candidates), same_parent_last_cuts=len(local))
    if last_edge not in candidates:
        return record | {"status": "fixed_endpoint_illegal"}
    for column, index in (("accuracy", 0), ("f1", 1)):
        observed = candidates[last_edge][index]
        same_parent, parent_score = max(local.items(), key=lambda item: (item[1][index], -item[0]))
        anywhere, global_score = max(candidates.items(), key=lambda item: (item[1][index], -item[0]))
        record[column] = dict(
            observed=observed,
            in_parent=parent_score[index], in_parent_edge=same_parent,
            unrestricted_parent=global_score[index], unrestricted_parent_edge=anywhere,
            parent_loss=global_score[index]-parent_score[index],
            edge_loss=parent_score[index]-observed)
    return record


def read_record(fp):
    return json.loads(fp.read_text())


def export_inputs(path):
    # This extraction relies on the existing workspace. The audit can also use its
    # output directly with no clustering framework or native-data installation.
    from arclustering.data import matrix_id
    from arclustering.store import DatasetStore
    from sklearn.preprocessing import StandardScaler
    import sys
    sys.path.insert(0, str(ROOT / "method/baselines"))
    from matched_mst import cut_wcnn, prepare_wcnn
    from prefix_minority_bound import reference_table

    catalog = {d["key"]: d for d in read_record(ROOT / "datasets/index.json")["datasets"]}
    archive = read_record(ROOT / "results/clustering/reviewer-mechanism/floor.json")["cases"]
    store = DatasetStore(ROOT / "datasets")
    cases = []
    for row in archive:
        key = row["dataset"]
        entry = catalog[key]
        alternatives = entry["entry"]["references"]
        group = entry["group"]
        if len(alternatives) == 1 and (group != "real" or not (3 <= row["k"] <= 8 and row["n"] <= 1500)):
            continue
        data = store.load(key)
        points = data.inputs.views[0].values
        if row["preprocessing"] == "standardize":
            points = StandardScaler().fit_transform(points)
        assert matrix_id(points) == row["matrix_id"]
        prepared = prepare_wcnn(points)
        assert np.array_equal(prepared[0][1:], row["mst_parent"][1:])
        n = len(points)
        references = {}
        for name in alternatives:
            counts, _, _, _, _ = reference_table(data, name, np.arange(n))
            references[name] = np.where(counts.sum(axis=1), counts.argmax(axis=1), -1).tolist()
        k = max(references[PRIMARY]) + 1
        assert k == row["k"]
        case = dict(dataset=key, group=group, n=n, matrix_id=row["matrix_id"],
                    edges=np.column_stack((prepared[0][1:], np.arange(1, n))).tolist(),
                    references=references, plans=[])
        refits = {}
        def replay(target, floor):
            if (target, floor) not in refits:
                labels, traces = cut_wcnn(prepared, target, floor)
                status = ("size_impossible" if n < target * floor else
                          "greedy_stalled" if labels is None else "complete")
                cuts = [int(step["edge"][1])-1 for step in traces]
                if labels is not None:
                    final = components(n, np.asarray(case["edges"]), cuts)
                    assert len(set(zip(final, labels))) == target
                refits[target, floor] = status, cuts
            return refits[target, floor]
        def record(comparison, ref, target, floor, status=None, cuts=None):
            if status is None:
                status, cuts = replay(target, floor)
            case["plans"].append(dict(comparison=comparison, reference=ref, k=target,
                                      b=floor, status=status, cuts=cuts))
        orig_status, orig_cuts = replay(k, DEFAULT_FLOOR)
        original = row["methods"]["MST/D-WCNN25"]
        assert (orig_status == "complete") == (original["status"] == "fitted")
        if orig_status == "complete":
            assert orig_cuts == [step["edge"][1]-1 for step in original["cuts"]]
        if group == "real":
            for target in (k-1,k,k+1):
                record("target_k_refit", PRIMARY, target, DEFAULT_FLOOR)
            for floor in FLOORS:
                record("floor_refit", PRIMARY, k, floor)
                if orig_status == "complete":
                    record("floor_fixed", PRIMARY, k, floor, orig_status, orig_cuts)
        else:
            for ref in alternatives:
                record("alternative_reference", ref, k, DEFAULT_FLOOR, orig_status, orig_cuts)
                if ref != PRIMARY:
                    record("alternative_matched_k", ref, max(references[ref])+1, DEFAULT_FLOOR)
        cases.append(case)
    path.write_text(json.dumps(cases, ensure_ascii=False, separators=(",", ":"))+"\n")


def summarize(cases):
    statuses = defaultdict(int)
    for case in cases:
        for row in case["records"]:
            statuses[(row["comparison"], row["status"])] += 1
    return {f"{comparison}/{status}": number for (comparison,status), number in statuses.items()}



def assign_by_permutation(table):
    """Use explicit dummy assignments and all padded permutations for a check."""
    rows, cols = table.shape
    size = max(rows, cols)
    padded = np.zeros((size, size), dtype=int)
    padded[:rows, :cols] = table
    sizes = table.sum(axis=0)
    totals = table.sum(axis=1)
    rare = np.flatnonzero(sizes == sizes.min())
    best = (-1, -1.0)
    for ordering in permutations(range(size)):
        overlap = int(padded[ordering, np.arange(size)].sum())
        f1_sum = sum(2 * table[ordering[c], c] / (totals[ordering[c]] + sizes[c])
                     for c in rare if ordering[c] < rows)
        best = max(best, (overlap, f1_sum))
    return best[0] / sizes.sum(), best[1] / len(rare)


def check_rectangular_matching():
    rng = np.random.default_rng(581129)
    checked = 0
    for rows in range(2, 6):
        for cols in range(2, 6):
            for _ in range(20):
                table = rng.integers(0, 4, size=(rows, cols))
                table[0, :] += (table.sum(axis=0) == 0)
                assert np.allclose(matched_quality(table), assign_by_permutation(table),
                                   atol=1e-12, rtol=0.0)
                checked += 1
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="Replay inputs with node-level class indices and cut sequences")
    parser.add_argument("results", type=Path, help="Destination for exact sensitivity results")
    parser.add_argument("--extract", action="store_true", help="Build the replay inputs in the original workspace")
    parser.add_argument("--verify", action="store_true", help="Cross-check every candidate and rectangular matching")
    args = parser.parse_args()
    if args.extract:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):
            export_inputs(args.manifest)
    cases = []
    for info in read_record(args.manifest):
        measures = [audit(info, plan, check_candidate_tables=args.verify) for plan in info["plans"]]
        cases.append({key: info[key] for key in ("dataset", "group", "n")} | {"records": measures})
    result = dict(cases=cases, status_counts=summarize(cases))
    if args.verify:
        result["cross_checked_rectangular_tables"] = check_rectangular_matching()
        result["cross_checked_terminal_candidate_sets"] = sum(
            plan["status"] in {"complete", "fixed_endpoint_illegal"}
            for case in cases for plan in case["records"])
    with args.results.open("x") as output:
        json.dump(result, output, indent=2)


if __name__ == "__main__":
    main()
