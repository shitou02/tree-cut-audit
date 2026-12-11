"""Portable implementations used by the benchmark and frozen transfer panel."""
from collections.abc import Mapping
import hashlib
import json
from statistics import mean

import numpy as np
from scipy import sparse
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import cdist

from tree_diagnostics import components, contingency, score_fixed

WCNN_NEIGHBORS = 25


GENIE_THRESHOLD = 0.3
CORE_NEIGHBOR = 5
TOLERANCE = 1e-12
RULES = ("Euclidean single linkage", "Genie (0.3), reversed",
         "Mutual reachability single linkage (5)", "MST/D-WCNN25 min1", "MST/D-WCNN25")
SIMULATION_SEEDS = tuple(range(811700, 811724))
SIMULATION_SIZES = (240, 96, 55, 28)
SIMULATION_SCALES = (1.15, .95, 1., .70)
SIMULATION_GEOMETRIES = (("overlapping", 1.8), ("separated", 3.0))


def json_value(value):
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("JSON object keys must be strings")
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    return value


def json_bytes(value) -> bytes:
    return json.dumps(json_value(value), sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def identity(value) -> str:
    return hashlib.sha256(json_bytes(value)).hexdigest()


def array_id(value) -> str:
    """Numeric identity independent of text/MAT/NPZ container and endianness."""
    array = np.asarray(value)
    dtype = "<i8" if array.dtype.kind in "biu" else "<f8"
    result = hashlib.sha256()
    result.update(identity({"shape": list(array.shape), "dtype": dtype}).encode())
    flat = array.ravel(order="C")
    for start in range(0, flat.size, 1024 * 1024):
        normalized = np.array(flat[start:start + 1024 * 1024], dtype=dtype, copy=True)
        normalized[normalized == 0] = 0  # Treat -0.0 and 0.0 identically.
        result.update(memoryview(normalized).cast("B"))
    return result.hexdigest()


def matrix_id(value) -> str:
    if sparse.issparse(value):
        return identity({"format": "csr", "shape": list(value.shape),
                         "data": array_id(value.data), "indices": array_id(value.indices),
                         "indptr": array_id(value.indptr)})
    return identity({"format": "dense", "values": array_id(value)})


def same_partition(a, b):
    return len(np.unique(np.column_stack((a, b)), axis=0)) == len(np.unique(a)) == len(np.unique(b))


def last_step_exact(counts, sizes, edges, fixed, minimum, parent=None):
    candidates = []
    for cut, (a, b) in enumerate(edges):
        if cut in fixed or (parent is not None and (not parent[a] or not parent[b])):
            continue
        labels = components(len(counts), edges, (*fixed, cut))
        if np.bincount(labels, weights=sizes).min() < minimum:
            continue
        candidates.append(score_fixed(contingency(counts, labels)))
    return max(candidates, default=None)


def rooted_mst(distances):
    """Prim's algorithm on the complete graph, including zero-length edges."""
    n = len(distances)
    parent = np.zeros(n, dtype=int)
    closest = distances[0].copy()
    taken = np.zeros(n, dtype=bool)
    taken[0] = True
    closest[0] = np.inf
    order = [0]
    for _ in range(n - 1):
        node = int(np.argmin(closest))
        order.append(node)
        taken[node] = True
        closest[node] = np.inf
        row = distances[node]
        improved = ~taken & (row < closest)
        closest[improved] = row[improved]
        parent[improved] = node
    return parent, np.asarray(order)


def common_ancestor(u, v, parent, depth):
    """Return the original MST's lowest common ancestor of each pair."""
    u, v = np.where(depth[u] >= depth[v], u, v), np.where(depth[u] >= depth[v], v, u)
    jumps = [parent]
    while 1 << len(jumps) <= depth.max():
        jumps.append(jumps[-1][jumps[-1]])
    diff = depth[u] - depth[v]
    for bit, ancestors in enumerate(jumps):
        u = np.where(diff & (1 << bit), ancestors[u], u)
    for ancestors in reversed(jumps):
        different = ancestors[u] != ancestors[v]
        u = np.where(different, ancestors[u], u)
        v = np.where(different, ancestors[v], v)
    return np.where(u == v, u, parent[u])


class _WCNNDistanceRows:
    """Generate each distance row as Prim visits it, retaining its neighbours."""

    def __init__(self, x, m):
        self.x = x
        self.neighbors = np.empty((len(x), m), dtype=int)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, node):
        row = cdist(self.x[node:node + 1], self.x, metric="sqeuclidean")[0]
        row[node] = np.inf
        self.neighbors[node] = np.argsort(row, kind="stable")[:self.neighbors.shape[1]]
        row[node] = 0.0
        return row


def prepare_wcnn(x, m=WCNN_NEIGHBORS):
    n = len(x)
    if not 1 <= m < n:
        raise ValueError("WCNN requires at least m + 1 observations")
    distances = _WCNNDistanceRows(x, m)
    parent, order = rooted_mst(distances)
    v = distances.neighbors.ravel()
    u = np.repeat(np.arange(n), m)
    depth = np.zeros(n, dtype=int)
    for node in order[1:]:
        depth[node] = depth[parent[node]] + 1
    ancestor = common_ancestor(u, v, parent, depth)
    return parent, order, u, v, ancestor


def cut_wcnn(prepared, k, min_size):
    parent, order, u, v, ancestor = prepared
    n = len(parent)
    if not 1 <= k <= n or not 1 <= min_size:
        raise ValueError("WCNN requires valid positive cluster counts and sizes")
    if n < k * min_size:
        return None, []
    cut = np.zeros(n, dtype=bool)
    cut[0] = True
    labels = np.zeros(n, dtype=int)
    trace = []
    for groups in range(1, k):
        inside = labels[u] == labels[v]
        counts = (np.bincount(u[inside], minlength=n) + np.bincount(v[inside], minlength=n)
                  - 2 * np.bincount(ancestor[inside], minlength=n))
        size = np.ones(n, dtype=int)
        for node in order[:0:-1]:
            if not cut[node]:
                size[parent[node]] += size[node]
                counts[parent[node]] += counts[node]
        component_size = np.bincount(labels)[labels]
        allowed = ~cut & (size >= min_size) & (component_size - size >= min_size)
        candidates = np.flatnonzero(allowed)
        if not len(candidates):
            return None, trace
        node = candidates[np.argmin(counts[candidates])]
        trace.append({"edge": [int(parent[node]), int(node)], "lost_neighbor_links": int(counts[node]),
                      "side_counts": [int(size[node]), int(component_size[node] - size[node])]})
        cut[node] = True
        labels[node] = groups
        for vtx in order[1:]:
            if not cut[vtx]:
                labels[vtx] = labels[parent[vtx]]
    return labels, trace


def edge_distances(points, edges):
    delta = points[edges[:, 0]] - points[edges[:, 1]]
    return np.sqrt(np.einsum("ij,ij->i", delta, delta))


def edge_order(edges, weights):
    return np.lexsort((edges.max(axis=1), edges.min(axis=1), weights))


def genie_merge_order(edges, weights, threshold):
    """Run agglomerative Genie on a supplied exact Euclidean MST."""
    n = len(edges) + 1
    order = edge_order(edges, weights)
    endpoints = edges[order].copy()
    sizes = np.ones(n, dtype=np.int64)
    unmerged = np.ones(n - 1, dtype=bool)
    merged = []
    for _ in range(n - 1):
        active = np.sort(sizes[sizes > 0])
        numerator = np.arange(1 - len(active), len(active), 2) @ active
        if numerator > threshold * n * (len(active) - 1):
            eligible = unmerged & np.any(sizes[endpoints] == active[0], axis=1)
        else:
            eligible = unmerged
        index = int(np.flatnonzero(eligible)[0])
        left, right = endpoints[index]
        if not sizes[left] or not sizes[right] or left == right:
            raise ValueError("Genie must join two currently distinct components")
        sizes[left] += sizes[right]
        sizes[right] = 0
        endpoints[endpoints == right] = left
        unmerged[index] = False
        merged.append(int(order[index]))
    return merged


class ReachabilityRows:
    """Provide exact mutual reachability distances to the Prim routine."""

    def __init__(self, points, order):
        self.points = points
        self.cores = np.empty(len(points))
        for i in range(len(points)):
            row = cdist(points[i:i + 1], points)[0]
            row[i] = np.inf
            self.cores[i] = np.partition(row, order - 1)[order - 1]

    def __len__(self):
        return len(self.points)

    def __getitem__(self, index):
        raw = cdist(self.points[index:index + 1], self.points)[0]
        return np.maximum(np.maximum(raw, self.cores[index]), self.cores)


def remaining_cut_scores(counts, totals, edges, cuts, minimum):
    """Evaluate every legal last cut from one forest traversal and subtree sums."""
    fixed, actual_edge = set(cuts[:-1]), cuts[-1]
    adjacency = [[] for _ in totals]
    for index, (a, b) in enumerate(edges):
        if index not in fixed:
            adjacency[a].append((b, index))
            adjacency[b].append((a, index))
    component = np.full(len(totals), -1)
    subtotal = totals.copy()
    subcounts = counts.copy()
    roots = []
    candidates = []
    for root in range(len(totals)):
        if component[root] >= 0:
            continue
        cid = len(roots)
        roots.append(root)
        component[root] = cid
        traversal = [(root, -1, -1)]
        for node, parent, _ in traversal:
            for neighbor, index in adjacency[node]:
                if neighbor != parent:
                    traversal.append((neighbor, node, index))
                    component[neighbor] = cid
        for node, parent, index in reversed(traversal[1:]):
            subtotal[parent] += subtotal[node]
            subcounts[parent] += subcounts[node]
            candidates.append((node, index, cid))
    if len(roots) != counts.shape[1] - 1 or np.any(subtotal[roots] < minimum):
        raise ValueError("The prefix did not retain K-1 legal parent components")
    current = subcounts[roots]
    actual_parent = int(component[edges[actual_edge, 0]])
    scores = {}
    for node, index, cid in candidates:
        if min(subtotal[node], subtotal[roots[cid]] - subtotal[node]) < minimum:
            continue
        table = np.vstack((current, subcounts[node]))
        table[cid] -= subcounts[node]
        scores[index] = (score_fixed(table), cid == actual_parent)
    if actual_edge not in scores:
        raise ValueError("The executed last cut must respect the native hard constraint")
    final_labels = components(len(counts), edges, cuts)
    if not np.isclose(scores[actual_edge][0], score_fixed(contingency(counts, final_labels)),
                      rtol=0, atol=TOLERANCE):
        raise ValueError("The subtree enumeration differs from the executed final partition")
    return scores, final_labels


def evaluate(counts, totals, edges, weights, cuts, minimum):
    scores, labels = remaining_cut_scores(counts, totals, edges, cuts, minimum)
    chosen_parent = {i: f for i, (f, same) in scores.items() if same}
    actual = scores[cuts[-1]][0]
    parent_best = max(chosen_parent.values())
    global_best = max(f for f, _ in scores.values())
    order = edge_order(edges, weights)[::-1]
    global_longest = next(int(i) for i in order if i in scores)
    parent_longest = next(int(i) for i in order if i in chosen_parent)
    if min(global_best - parent_best, parent_best - actual) < -TOLERANCE:
        raise ValueError("Nested legal alternatives must have monotone optima")
    return {"observed": actual, "chosen_parent_best": parent_best, "any_parent_best": global_best,
            "parent_opportunity": global_best - parent_best, "edge_opportunity": parent_best - actual,
            "allowed_last_cuts": len(scores), "same_parent_last_cuts": len(chosen_parent),
            "cuts": list(cuts), "minimum_size": minimum,
            "longest_global": scores[global_longest][0], "longest_within_parent": scores[parent_longest][0],
            "longest_global_changed_parent": not scores[global_longest][1]}, labels


def verify():
    rng = np.random.default_rng(5012027)
    checked_trees = 0
    for n in range(6, 16):
        points = rng.normal(size=(n, 3))
        distance = cdist(points, points)
        parents, _ = rooted_mst(distance)
        edges = np.column_stack((parents[1:], np.arange(1, n)))
        weights = edge_distances(points, edges)
        ranks = edge_order(edges, weights)
        assert genie_merge_order(edges, weights, 1.0) == ranks.tolist()
        reachability = ReachabilityRows(points, CORE_NEIGHBOR)
        dense_core = np.sort(distance, axis=1)[:, CORE_NEIGHBOR]
        assert np.allclose(dense_core, reachability.cores, rtol=0, atol=TOLERANCE)
        dense = np.maximum(np.maximum(distance, dense_core[:, None]), dense_core)
        assert np.array_equal(rooted_mst(dense)[0], rooted_mst(reachability)[0])
        for k in range(2, min(6, n)):
            truth = rng.permutation(np.arange(n) % k)
            counts = np.eye(k, dtype=int)[truth]
            counts[rng.integers(0, n)] = 0
            if np.any(counts.sum(axis=0) == 0):
                continue
            totals = np.ones(n, dtype=int)
            cuts = ranks[-(k - 1):][::-1].tolist()
            assert same_partition(components(n, edges, cuts),
                                  cut_tree(linkage(points, method="single"), n_clusters=k).ravel())
            observed = components(n, edges, cuts)
            prefix_components = components(n, edges, cuts[:-1])
            parent = prefix_components == prefix_components[edges[cuts[-1], 0]]
            for size in (1, 2):
                if min(np.bincount(observed)) < size:
                    continue
                answer, _ = evaluate(counts, totals, edges, weights, cuts, size)
                for name, branch in (("any_parent_best", None), ("chosen_parent_best", parent)):
                    expected = last_step_exact(counts, totals, edges, cuts[:-1], size, branch)
                    assert np.isclose(answer[name], expected, rtol=0, atol=TOLERANCE)
                checked_trees += 1
    return checked_trees


def summaries(rows):
    eligible = [row for row in rows if "observed" in row and row["K"] >= 3]
    output = []
    for rule in RULES:
        subset = [row for row in eligible if row["method"] == rule]
        for kind in ("all", "raw coordinates", "standardized"):
            group = [row for row in subset if kind == "all" or row["dataset_type"] == kind]
            if not group:
                continue
            parent, edge = ([row[key] for row in group] for key in ("parent_opportunity", "edge_opportunity"))
            output.append({"method": rule, "stratum": kind, "n": len(group),
                           "parent_positive": sum(p > TOLERANCE for p in parent),
                           "edge_positive": sum(e > TOLERANCE for e in edge),
                           "parent_only": sum(p > TOLERANCE and e <= TOLERANCE for p, e in zip(parent, edge, strict=True)),
                           "edge_only": sum(e > TOLERANCE and p <= TOLERANCE for p, e in zip(parent, edge, strict=True)),
                           "parent_greater": sum(p > e + TOLERANCE for p, e in zip(parent, edge, strict=True)),
                           "edge_greater": sum(e > p + TOLERANCE for p, e in zip(parent, edge, strict=True)),
                           "mean_parent": mean(parent), "mean_edge": mean(edge),
                           "actual_mean": mean(row["observed"] for row in group),
                           "longest_global_change": mean(row["longest_global"] - row["observed"] for row in group),
                           "longest_within_parent_change": mean(row["longest_within_parent"] - row["observed"] for row in group)})
    return output


def simulation_rows():
    truth = np.repeat(np.arange(4), SIMULATION_SIZES)
    counts = np.eye(4, dtype=np.int64)[truth]
    totals = np.ones(len(truth), dtype=np.int64)
    centers = np.array([[-1., -1.], [1., -1.], [-1., 1.], [1., 1.]])
    scales = np.repeat(SIMULATION_SCALES, SIMULATION_SIZES)[:, None]
    output = []
    for seed in SIMULATION_SEEDS:
        residuals = np.random.default_rng(seed).standard_normal((len(truth), 2))
        for geometry, half_side in SIMULATION_GEOMETRIES:
            points = half_side * centers[truth] + scales * residuals
            prepared = prepare_wcnn(points)
            parents = prepared[0]
            edges = np.column_stack((parents[1:], np.arange(1, len(points))))
            weights = edge_distances(points, edges)
            for minimum in (1, 26):
                row = {"seed": seed, "geometry": geometry, "minimum_size": minimum,
                       "matrix_id": matrix_id(points)}
                labels, trace = cut_wcnn(prepared, 4, minimum)
                if labels is not None:
                    cuts = [step["edge"][1] - 1 for step in trace]
                    record, replayed = evaluate(counts, totals, edges, weights, cuts, minimum)
                    if not same_partition(labels, replayed):
                        raise ValueError("The replayed simulation failed to reproduce the WCNN25 partition")
                    row.update(record, status="fitted")
                else:
                    row.update(status="no_legal_cut")
                output.append(row)
    return output


def summarize_simulation(rows):
    rng = np.random.default_rng(811799)
    output = []
    for regime, _ in SIMULATION_GEOMETRIES:
        for minimum in (1, 26):
            group = [r for r in rows if r["geometry"] == regime and r["minimum_size"] == minimum]
            feasible = [r for r in group if r["status"] == "fitted"]
            for choice in ("longest_global", "longest_within_parent"):
                n = len(feasible)
                delta = np.array([r[choice] - r["observed"] for r in feasible])
                if n:
                    blocks = rng.integers(n, size=(10000, n))
                    interval = np.quantile(delta[blocks].mean(axis=1), [.025, .975]).tolist()
                else:
                    interval = None
                output.append({"geometry": regime, "minimum_size": minimum, "rule": choice,
                               "n_requested": len(group), "n_feasible": n,
                               "observed_mean": mean(r["observed"] for r in feasible) if n else None,
                               "change_mean": float(delta.mean()) if n else None, "ci_95": interval,
                               "increased": int(np.count_nonzero(delta > TOLERANCE)),
                               "decreased": int(np.count_nonzero(delta < -TOLERANCE)),
                               "unchanged": int(np.count_nonzero(np.abs(delta) <= TOLERANCE))})
    return output
