"""Exact legal ACC and bounded minority-F1 diagnostics on supplied tree trajectories."""

from functools import cache

import numpy as np

from scipy.optimize import linear_sum_assignment

from scipy.sparse import csr_matrix

from scipy.sparse.csgraph import connected_components

TOL = 1e-12
GRID = 1 << 24


# assess_core_choices

def mask_pairs(k):
    left, right = [], []
    full = (1 << k) - 1
    for first in range(full + 1):
        allowed = full ^ first
        subset = allowed
        while True:
            left.append(first)
            right.append(subset)
            if subset == 0:
                break
            subset = (subset - 1) & allowed
    return np.asarray(left), np.asarray(right)


# tree_reference_projection

def rooted_order(n, edges):
    adjacency = [[] for _ in range(n)]
    for a, b in edges:
        adjacency[a].append(b)
        adjacency[b].append(a)
    children = [[] for _ in range(n)]
    seen = {0}
    queue = [0]
    for a in queue:
        for b in adjacency[a]:
            if b not in seen:
                children[a].append(b)
                seen.add(b)
                queue.append(b)
    if len(queue) != n or len(edges) != n - 1:
        raise ValueError("Connected reference projection requires a single tree")
    return queue, children

def _reference_scores(counts, edges, *, with_trace):
    n, k = counts.shape
    order, children = rooted_order(n, edges)
    first, second = mask_pairs(k - 1)
    indices = np.arange(len(first))
    union = first | second
    count_masks = 1 << k
    all_masks = np.arange(1 << (k - 1))
    states = []
    for color in range(k):
        bit = 1 << color
        lower = bit - 1
        other = (all_masks & lower) | ((all_masks >> color) << (color + 1))
        states.append((other[first] | bit, other[second], other[union] | bit))

    scores = [None] * n
    back = [[] for _ in range(n)]
    for node in reversed(order):
        current = np.full((k, count_masks), -np.inf)
        current[np.arange(k), 1 << np.arange(k)] = counts[node]
        for child in children[node]:
            branch = scores[child]
            best_root = np.argmax(branch, axis=0)
            best_value = branch[best_root, np.arange(count_masks)]
            values = np.full_like(current, -np.inf)
            trace = np.full((k, count_masks, 3), -1, dtype=np.int32) if with_trace else None
            for color, (left, right, target) in enumerate(states):
                shared = right | (1 << color)
                join = branch[color, shared]
                separate = best_value[right]
                detach = separate > join
                candidate = current[color, left] + np.maximum(join, separate)
                np.maximum.at(values[color], target, candidate)
                if trace is not None:
                    tied = np.isfinite(candidate) & (candidate == values[color, target])
                    chosen = np.full(count_masks, len(first), dtype=np.int64)
                    np.minimum.at(chosen, target[tied], indices[tied])
                    good = chosen < len(first)
                    picks = chosen[good]
                    detached = detach[picks]
                    trace[color, good, 0] = left[picks]
                    trace[color, good, 1] = np.where(detached, right[picks], shared[picks])
                    trace[color, good, 2] = np.where(detached, best_root[right[picks]], color)
            current = values
            if trace is not None:
                back[node].append(trace)
            scores[child] = None
        scores[node] = current

    return scores[0], children, back

def reference_subset_hits(counts, edges):
    """Best connected assignment for each nonempty subset of reference classes."""
    scores, _, _ = _reference_scores(counts, edges, with_trace=False)
    return np.max(scores, axis=0)


# diagnostic_transfer

def components(n, edges, cuts):
    keep = np.ones(len(edges), dtype=bool)
    keep[list(cuts)] = False
    a, b = edges[keep].T
    graph = csr_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    return connected_components(graph, directed=False)[1]

def contingency(counts, labels):
    grouped = np.zeros((int(labels.max()) + 1, counts.shape[1]), dtype=np.int64)
    np.add.at(grouped, labels, counts)
    return grouped

def replay(n, edges, ordered_cuts):
    labels = np.zeros(n, dtype=int)
    steps = []
    for index, cut in enumerate(ordered_cuts):
        u, v = edges[cut]
        if labels[u] != labels[v]:
            raise ValueError("The proposed cut is outside the active parent")
        parent = labels == labels[u]
        labels = components(n, edges, ordered_cuts[:index + 1])
        if labels[u] == labels[v]:
            raise ValueError("The cut does not split a tree component")
        step = {"edge_index": int(cut), "parent_basins": np.flatnonzero(parent).tolist(),
                "left_basins": np.flatnonzero(labels == labels[u]).tolist(),
                "right_basins": np.flatnonzero(labels == labels[v]).tolist()}
        steps.append(step)
    return steps, labels


# legal_prefix_acc

def keep_undominated(values):
    """For equal used color sets, bigger open components with higher scores dominate."""
    retained = []
    best = {}
    for (mask, mass), score in sorted(values.items(), key=lambda item: -item[0][1]):
        if mask not in best or score > best[mask]:
            best[mask] = score
            retained.append((mask, mass, score))
    return retained

def legal_subsets(counts, sizes, edges, minimum):
    """Best score of each used color set after all components meet the floor."""
    if minimum == 1:
        values = reference_subset_hits(counts, edges)
        return {i: int(v) for i, v in enumerate(values) if np.isfinite(v)}

    n, k = counts.shape
    order, children = rooted_order(n, edges)
    tables = [None] * n
    for node in reversed(order):
        size = min(minimum, int(sizes[node]))
        current = [[(1 << c, size, int(counts[node, c]))] for c in range(k)]
        for child in children[node]:
            joined, detached = tables[child]
            updated = []
            for color, roots in enumerate(current):
                root_bit = 1 << color
                values = {}
                for mask, mass, score in roots:
                    for child_mask, child_mass, child_score in joined[color]:
                        if mask & child_mask != root_bit:
                            continue
                        key = (mask | child_mask, min(minimum, mass + child_mass))
                        value = score + child_score
                        values[key] = max(values.get(key, -1), value)
                    for child_mask, child_score in detached.items():
                        if mask & child_mask:
                            continue
                        key = (mask | child_mask, mass)
                        value = score + child_score
                        values[key] = max(values.get(key, -1), value)
                updated.append(keep_undominated(values))
            current = updated
            tables[child] = None
        closed = {}
        for color_states in current:
            for mask, mass, score in color_states:
                if mass == minimum:
                    closed[mask] = max(closed.get(mask, -1), score)
        tables[node] = (current, closed)
    return tables[0][1]

def forest_value(subsets, k, forced_parent=None):
    """Assign disjoint nonempty color sets to the current components."""
    running = {0: 0}
    for p, values in enumerate(subsets):
        updated = {}
        for used, score in running.items():
            for mask, value in values.items():
                if used & mask or (p == forced_parent and mask.bit_count() == 1):
                    continue
                key = used | mask
                updated[key] = max(updated.get(key, -1), score + value)
        running = updated
    return running.get((1 << k) - 1)

def legal_prefix(counts, sizes, edges, steps, minimum):
    n, k = counts.shape

    @cache
    def block_scores(block):
        nodes = sorted(block)
        local_index = {node: i for i, node in enumerate(nodes)}
        local_edges = [(local_index[a], local_index[b]) for a, b in edges if a in block and b in block]
        return legal_subsets(counts[nodes], sizes[nodes], local_edges, minimum)

    active = [frozenset(range(n))]
    subset_scores = [block_scores(active[0])]
    prefix = [forest_value(subset_scores, k)]
    parent_values = []
    for step in steps:
        parent = frozenset(step["parent_basins"])
        position = active.index(parent)
        children = [frozenset(step[f"{side}_basins"]) for side in ("left", "right")]
        parent_values.append(forest_value(subset_scores, k, position))
        active[position:position+1] = children
        subset_scores[position:position+1] = [block_scores(child) for child in children]
        prefix.append(forest_value(subset_scores, k))
    return prefix, parent_values


# prefix_minority_bound

def atomic_f1(counts, scored, reference_size):
    """Maximize the relaxed F1 over fractional selections of indivisible atoms."""
    positive = counts > 0
    counts, scored = counts[positive], scored[positive]
    if not len(counts):
        return 0.0
    order = np.argsort(-(counts / scored), kind="stable")
    return float(np.max(2 * np.cumsum(counts[order]) / (reference_size + np.cumsum(scored[order]))))

def prefix_bounds(counts, sample_sizes, labels, minimum_size, split_parent=None, *, class_upper=None):
    """Return independently allocated and jointly allocated upper bounds."""
    block_counts = contingency(counts, labels)
    n_classes = counts.shape[1]
    class_sizes = block_counts.sum(axis=0)
    rare = np.flatnonzero(class_sizes == class_sizes.min())
    n_blocks = len(block_counts)
    required = np.ones(n_blocks, dtype=int)
    if split_parent is not None:
        required[split_parent] += 1
    score = np.zeros((n_classes, n_blocks), dtype=float)
    simple = np.zeros((len(rare), n_blocks), dtype=float)
    capacities = np.empty(n_blocks, dtype=int)
    for block, row in enumerate(block_counts):
        nodes = labels == block
        total = int(sample_sizes[nodes].sum())
        noise = total - int(row.sum())
        capacities[block] = min(int(nodes.sum()), total // minimum_size, n_classes - required.sum() + required[block])
        # A component with only one available slot must stay intact in every completion.
        minimum_scored = max(minimum_size - noise, 0)
        simple[:, block] = 2 * row[rare] / (class_sizes[rare] + np.maximum(row[rare], minimum_scored))
        if capacities[block] == 1:
            score[rare, block] = 2 * row[rare] / (class_sizes[rare] + row.sum())
        else:
            atom_counts = counts[nodes]
            scored = atom_counts.sum(axis=1)
            for index, c in enumerate(rare):
                score[c, block] = min(simple[index, block], atomic_f1(atom_counts[:, c], scored, class_sizes[c]))
    if class_upper is not None:
        score[rare, :] = np.minimum(score[rare, :], class_upper)
    if np.any(capacities < required) or capacities.sum() < n_classes:
        return None
    weights = np.repeat(score, capacities, axis=1)
    starts = np.r_[0, np.cumsum(capacities[:-1])]
    mandatory = np.concatenate([start + np.arange(lo) for start, lo in zip(starts, required, strict=True)])
    # Total raw weight is at most len(rare); a larger bonus enforces each mandatory slot.
    weights[:, mandatory] += len(rare) + 1
    color, slots = linear_sum_assignment(weights, maximize=True)
    if not np.isin(mandatory, slots).all():
        raise ValueError("A feasible slot allocation must cover all mandatory slots")
    block_of_slot = np.repeat(np.arange(n_blocks), capacities)
    return {"local": float(simple.max(axis=1).mean()),
            "joint": float(score[color, block_of_slot[slots]].sum() / len(rare)),
            "capacities": capacities.tolist(), "required": required.tolist()}

def score_fixed(table):
    """F1 of a fixed partition, maximizing F1 among maximum-overlap assignments."""
    sizes = table.sum(axis=0)
    rare = sizes == sizes.min()
    f1 = np.zeros(table.shape, dtype=float)
    f1[:, rare] = 2 * table[:, rare] / (table.sum(axis=1)[:, None] + sizes[rare])
    i, j = linear_sum_assignment(table * (1 + int(rare.sum())) + f1, maximize=True)
    return float(f1[i, j].sum() / rare.sum())


# f1_loss_intervals

def score_completions(counts, sizes, edges, fixed, minimum):
    """Enumerate scores for every single final cut extending a fixed K−2 cut set."""
    n = len(counts)
    fixed_set = set(fixed)
    labels = components(n, edges, fixed)
    table = contingency(counts, labels)
    totals = np.bincount(labels, weights=sizes).astype(np.int64)
    neighbors = [[] for _ in range(n)]
    for cut, (left, right) in enumerate(edges):
        if cut not in fixed_set:
            neighbors[left].append((right, cut))
            neighbors[right].append((left, cut))
    subtree = np.column_stack((counts, sizes))
    visited = np.zeros(n, dtype=bool)
    for root in range(n):
        if visited[root]:
            continue
        order = [(root, -1, -1)]
        visited[root] = True
        for node, _, _ in order:
            for child, cut in neighbors[node]:
                if not visited[child]:
                    order.append((child, node, cut))
                    visited[child] = True
        block = labels[root]
        intact = np.delete(table, block, axis=0)
        for node, parent, cut in reversed(order[1:]):
            child_mass = int(subtree[node, -1])
            if child_mass >= minimum and totals[block] - child_mass >= minimum:
                # The unsplit components all meet the minimum because the actual
                # audited endpoint does, and fixed only omits one of its cuts.
                left = subtree[node, :-1]
                partition = np.vstack((intact, left, table[block] - left))
                yield cut, score_fixed(partition)
            subtree[parent] += subtree[node]

def bound_rows(counts, sizes, edges, cuts, minimum):
    """Compute raw bound rows without an exhaustive last split."""
    output = []
    for stage in range(len(cuts) + 1):
        forest = components(len(counts), edges, cuts[:stage])
        local = prefix_bounds(counts, sizes, forest, minimum)
        if local is None:
            raise ValueError("The actual endpoint must meet feasibility checks")
        row = {"joint": local["joint"]}
        if stage < len(cuts):
            parent = forest[edges[cuts[stage], 0]]
            parent_bound = prefix_bounds(counts, sizes, forest, minimum, int(parent))
            if parent_bound is None:
                raise ValueError("The actual parent must be feasible")
            row["parent_upper"] = parent_bound["joint"]
        output.append(row)
    return output

def intervals(counts, sizes, edges, cuts, minimum, prior=None):
    """Return alternating prefix/parent stages and their certified loss intervals."""
    n = len(counts)
    cuts = tuple(map(int, cuts))
    final_labels = components(n, edges, cuts)
    if np.bincount(final_labels, weights=sizes).min() < minimum:
        raise ValueError("The actual endpoint fails the minimum size restriction")
    if len(np.unique(final_labels)) != counts.shape[1]:
        raise ValueError("The actual endpoint must contain K connected parts")
    observed = score_fixed(contingency(counts, final_labels))
    bounds = bound_rows(counts, sizes, edges, cuts, minimum) if prior is None else prior
    uppers = [1.0]
    for t, bound in enumerate(bounds):
        uppers.append(bound["joint"])
        if t < len(cuts):
            uppers.append(bound["parent_upper"])
    uppers = uppers[1:]
    lowers = [(observed, None, None)] * len(uppers)
    witnesses_scored = 1
    same_as_next = {0}  # Before the first cut there is only one possible parent.
    for t, dropped in enumerate(cuts):
        forest = components(n, edges, cuts[:t])
        actual_parent = forest[edges[dropped, 0]]
        candidates_in_parent = (forest[edges] == actual_parent).all(1)
        keep = cuts[:t] + cuts[t + 1:]
        future_fits_parent = bool(candidates_in_parent[list(cuts[t + 1:])].any())
        if np.count_nonzero(candidates_in_parent) == 1:
            same_as_next.add(2 * t + 1)
        for replacement, score in score_completions(counts, sizes, edges, keep, minimum):
            if replacement == dropped:
                continue
            witnesses_scored += 1
            witness = score, dropped, int(replacement)
            if score > lowers[2 * t][0]:
                lowers[2 * t] = witness
            if (future_fits_parent or candidates_in_parent[replacement]) and score > lowers[2 * t + 1][0]:
                lowers[2 * t + 1] = witness
    # A later feasible completion is a witness for every earlier stage.
    for j in range(len(lowers) - 2, -1, -1):
        if lowers[j + 1][0] > lowers[j][0]:
            lowers[j] = lowers[j + 1]
    # The last prefix and parent admit all their completions as one-cut exchanges.
    # The endpoint admits only the archived partition.
    for j in range(max(0, len(uppers) - 3), len(uppers)):
        if lowers[j][0] > uppers[j] + TOL:
            raise ValueError(f"A feasible completion exceeded its upper bound at stage {j}")
        uppers[j] = lowers[j][0]
    uppers = np.minimum.accumulate(uppers)
    stages = []
    for j, ((low, drop, add), upper) in enumerate(zip(lowers, uppers, strict=True)):
        if low > upper + TOL:
            raise ValueError(f"A feasible completion exceeded its upper bound at stage {j}")
        stages.append({"stage": "parent" if j % 2 else "prefix", "cuts_retained": j // 2,
                       "lower": low, "upper": max(float(upper), low),
                       "witness_dropped_edge": drop, "witness_added_edge": add})
    losses = []
    for j, (before, after) in enumerate(zip(stages, stages[1:])):
        lower = max(0., before["lower"] - after["upper"])
        upper = max(0., before["upper"] - after["lower"], lower)
        if j in same_as_next:
            lower = upper = 0.
        losses.append({"step": j // 2 + 1, "type": "edge" if j % 2 else "parent",
                       "lower": lower, "upper": upper})
    return {"observed_tie_max_f1": observed, "stages": stages, "losses": losses,
            "witnesses_scored": witnesses_scored}


# connected_f1_bound

def root_tree(n, edges):
    neighbors = [[] for _ in range(n)]
    for a,b in edges:
        neighbors[a].append(b)
        neighbors[b].append(a)
    children = [[] for _ in range(n)]
    order = [0]
    parents = {0: -1}
    for a in order:
        for b in neighbors[a]:
            if b == parents[a]:
                continue
            if b in parents:
                raise ValueError("Cycle in component")
            parents[b] = a
            children[a].append(b)
            order.append(b)
    assert len(order) == n
    return children,order

def connected_upper(count, mass, edges, budget, global_class_size):
    """Return a certified upper grid point. Edge and vertex counts are integers."""
    children,order = root_tree(len(count), edges)
    q = min(budget, len(count)-1)
    def attainable(threshold):
        tables = {}
        for u in reversed(order):
            table = {0: 2*GRID*int(count[u])-threshold*int(mass[u])}
            for child in children[u]:
                child_values = tables.pop(child)
                next_table = {k+1: v for k,v in table.items() if k<q}
                for k,v in table.items():
                    for j, addition in child_values.items():
                        if k+j <= q:
                            val = v+addition
                            if k+j not in next_table or val>next_table[k+j]:
                                next_table[k+j]=val
                table = next_table
            if any(value >= threshold*global_class_size and k+int(u!=0)<=q for k,value in table.items()):
                return True
            tables[u] = table
        return False
    lo,hi = 0,GRID
    while hi-lo>1:
        mid = (lo+hi)//2
        if attainable(mid):
            lo=mid
        else:
            hi=mid
    return hi/GRID
