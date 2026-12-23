"""Build the synthetic dataset for the machine-learning experiment.

For every network layout we make 16 reliability scenarios. In each one the
computers (nodes) have their own chance of working and the links never fail,
as in the paper's examples. The exact answer comes from the overlap method.

This script also saves:
  * topologies.json : the links of every layout and the node reliabilities
    of every scenario, so anyone can recompute any row.
  * overlap_ms      : how long the overlap method took for that row.
  * feature_ms      : how long it took to compute the ML inputs for that row.

Layout of the dataset:
  * sizes 6, 10, 20, 30, 52 nodes: 60 random layouts each
    (42 train, 9 validation, 9 test). 20 of the 60 have no S-T route.
  * size 9 nodes: 60 random layouts, all in "unseen_size_test".
  * 47 modified copies of the paper's 52-node network (train).
  * the paper's 52-node network itself (test).
Source is node 1 and target is the last node.

Run with: python3 generate_dataset.py   (takes a few minutes)
"""

import csv
import heapq
import json
import math
import random
import time

from overlap_reliability import minimal_node_paths, node_reliability
from monte_carlo_reliability import LINKS as PAPER_LINKS

SEED = 2026
SCENARIOS_PER_LAYOUT = 16
LAYOUTS_PER_SIZE = 60
DISCONNECTED_PER_SIZE = 20
EXTRA_LINKS_MAX = 5            # connected layouts get 0 to 5 links beyond a tree
AUGMENTED_COPIES = 47
MAX_PATHS_AUGMENTED = 400      # keeps the exact calculation practical


# ---------------------------------------------------------------------------
# Making layouts
# ---------------------------------------------------------------------------
def random_tree(nodes, rng):
    """Join the given nodes into one random tree."""
    order = list(nodes)
    rng.shuffle(order)
    links = []
    for i in range(1, len(order)):
        links.append((order[rng.randrange(i)], order[i]))
    return links


def random_layout(node_count, connected, rng):
    nodes = list(range(1, node_count + 1))
    source, target = 1, node_count
    if not connected:
        # Two separate groups, the source in one and the target in the other.
        middle = nodes[1:-1]
        rng.shuffle(middle)
        cut = rng.randint(0, len(middle))
        group_a = [source] + middle[:cut]
        group_b = [target] + middle[cut:]
        return random_tree(group_a, rng) + random_tree(group_b, rng)

    links = random_tree(nodes, rng)
    existing = {frozenset(link) for link in links}
    extra = rng.randint(0, EXTRA_LINKS_MAX)
    while extra > 0:
        a, b = rng.sample(nodes, 2)
        if frozenset((a, b)) in existing:
            continue
        existing.add(frozenset((a, b)))
        links.append((a, b))
        extra -= 1
    return links


def augmented_paper_layout(rng):
    """Remove some links from the paper's network and add a few new ones."""
    while True:
        links = list(PAPER_LINKS)
        rng.shuffle(links)
        links = links[rng.randint(5, 20):]
        existing = {frozenset(link) for link in links}
        for _ in range(rng.randint(1, 3)):
            while True:
                a, b = rng.sample(range(1, 53), 2)
                if frozenset((a, b)) not in existing:
                    existing.add(frozenset((a, b)))
                    links.append((a, b))
                    break
        paths = minimal_node_paths(links, 1, 52)
        if 1 <= len(paths) <= MAX_PATHS_AUGMENTED:
            return links


# ---------------------------------------------------------------------------
# Reliability scenarios
# ---------------------------------------------------------------------------
def scenario_probabilities(node_count, scenario, rng):
    """Scenario 0 gives every node 0.9 (like the paper). Others are random."""
    if scenario == 0:
        return {node: 0.9 for node in range(1, node_count + 1)}
    base = rng.uniform(0.75, 0.95)
    probabilities = {}
    for node in range(1, node_count + 1):
        value = base + rng.uniform(-0.1, 0.1)
        probabilities[node] = round(min(0.99, max(0.70, value)), 5)
    return probabilities


# ---------------------------------------------------------------------------
# ML inputs (all of these are quick to compute, unlike the exact answer)
# ---------------------------------------------------------------------------
def build_neighbors(links):
    neighbors = {}
    for a, b in links:
        neighbors.setdefault(a, set()).add(b)
        neighbors.setdefault(b, set()).add(a)
    return neighbors


def hops_between(neighbors, source, target, removed=None):
    """Fewest links from source to target (breadth-first search), or -1."""
    removed = removed or set()
    if source in removed or target in removed:
        return -1
    seen = {source}
    frontier = [source]
    hops = 0
    while frontier:
        if target in frontier:
            return hops
        next_frontier = []
        for node in frontier:
            for other in neighbors.get(node, ()):
                if other not in seen and other not in removed:
                    seen.add(other)
                    next_frontier.append(other)
        frontier = next_frontier
        hops += 1
    return -1


def bottleneck_nodes(neighbors, source, target, node_count):
    """Nodes (not S or T) that every route must pass through."""
    result = []
    for node in range(1, node_count + 1):
        if node in (source, target):
            continue
        if hops_between(neighbors, source, target, removed={node}) == -1:
            result.append(node)
    return result


def node_disjoint_paths(neighbors, source, target, node_count):
    """How many routes share no middle nodes (max flow with split nodes)."""
    if source == target:
        return 0
    # Each node v becomes v_in -> v_out with capacity 1 (S and T unlimited).
    capacity = {}

    def add(u, v, c):
        capacity.setdefault(u, {})
        capacity.setdefault(v, {})
        capacity[u][v] = capacity[u].get(v, 0) + c
        capacity[v].setdefault(u, 0)

    big = node_count + 5
    for node in range(1, node_count + 1):
        add((node, "in"), (node, "out"), big if node in (source, target) else 1)
    direct = 0
    for node, others in neighbors.items():
        for other in others:
            if {node, other} == {source, target}:
                direct = 1  # a direct S-T link counts as one route
                continue
            add((node, "out"), (other, "in"), big)
    flow = direct
    start, end = (source, "out"), (target, "in")
    while True:
        parent = {start: None}
        queue = [start]
        while queue and end not in parent:
            u = queue.pop(0)
            for v, c in capacity.get(u, {}).items():
                if c > 0 and v not in parent:
                    parent[v] = u
                    queue.append(v)
        if end not in parent:
            return flow
        v = end
        while parent[v] is not None:
            u = parent[v]
            capacity[u][v] -= 1
            capacity[v][u] += 1
            v = u
        flow += 1


def best_single_route(neighbors, probabilities, source, target):
    """Chance that the most reliable single route works (Dijkstra on -log p)."""
    best = {source: -math.log(probabilities[source])}
    heap = [(best[source], source)]
    while heap:
        cost, node = heapq.heappop(heap)
        if node == target:
            return math.exp(-cost)
        if cost > best[node]:
            continue
        for other in neighbors.get(node, ()):
            new_cost = cost - math.log(probabilities[other])
            if new_cost < best.get(other, float("inf")):
                best[other] = new_cost
                heapq.heappush(heap, (new_cost, other))
    return 0.0


def features_for_row(links, node_count, probabilities, source, target):
    neighbors = build_neighbors(links)
    hops = hops_between(neighbors, source, target)
    has_path = hops != -1
    bottlenecks = bottleneck_nodes(neighbors, source, target, node_count) if has_path else []
    internal = [probabilities[n] for n in range(1, node_count + 1) if n not in (source, target)]

    # Every route needs S, T and all bottleneck nodes, so this is an upper bound.
    upper_bound = 0.0
    if has_path:
        upper_bound = probabilities[source] * probabilities[target]
        for node in bottlenecks:
            upper_bound *= probabilities[node]

    return {
        # Basic inputs
        "node_count": node_count,
        "link_count": len(links),
        "has_path": int(has_path),
        "shortest_path_links": hops,
        "bottleneck_count": len(bottlenecks),
        "source_reliability": probabilities[source],
        "target_reliability": probabilities[target],
        "mean_internal_reliability": sum(internal) / len(internal),
        # New inputs
        "min_internal_reliability": min(internal),
        "max_internal_reliability": max(internal),
        "mean_degree": 2 * len(links) / node_count,
        "disjoint_paths": node_disjoint_paths(neighbors, source, target, node_count) if has_path else 0,
        "best_route_reliability": best_single_route(neighbors, probabilities, source, target) if has_path else 0.0,
        "bottleneck_upper_bound": upper_bound,
    }


# ---------------------------------------------------------------------------
# Build everything
# ---------------------------------------------------------------------------
def all_layouts(rng):
    layouts = []  # (topology_id, split, node_count, links)
    for node_count in (6, 9, 10, 20, 30, 52):
        connected_flags = [False] * DISCONNECTED_PER_SIZE + [True] * (LAYOUTS_PER_SIZE - DISCONNECTED_PER_SIZE)
        rng.shuffle(connected_flags)
        if node_count == 9:
            splits = ["unseen_size_test"] * LAYOUTS_PER_SIZE
        else:
            splits = ["train"] * 42 + ["validation"] * 9 + ["test"] * 9
            rng.shuffle(splits)
        for i in range(LAYOUTS_PER_SIZE):
            links = random_layout(node_count, connected_flags[i], rng)
            layouts.append((f"nodes_{node_count:02d}_layout_{i + 1:02d}", splits[i], node_count, links))
    for i in range(AUGMENTED_COPIES):
        layouts.append((f"aug52_{i:02d}", "train", 52, augmented_paper_layout(rng)))
    layouts.append(("paper_example_5", "test", 52, list(PAPER_LINKS)))
    return layouts


def main():
    rng = random.Random(SEED)
    layouts = all_layouts(rng)
    rows = []
    saved = {}
    start_all = time.perf_counter()
    for number, (topology_id, split, node_count, links) in enumerate(layouts, 1):
        source, target = 1, node_count
        path_count = len(minimal_node_paths(links, source, target))
        saved[topology_id] = {"split": split, "node_count": node_count, "source": source,
                              "target": target, "links": [list(link) for link in links],
                              "scenarios": []}
        for scenario in range(SCENARIOS_PER_LAYOUT):
            probabilities = scenario_probabilities(node_count, scenario, rng)

            t0 = time.perf_counter()
            features = features_for_row(links, node_count, probabilities, source, target)
            feature_ms = (time.perf_counter() - t0) * 1000

            t0 = time.perf_counter()
            reliability = node_reliability(links, source, target, probabilities)
            overlap_ms = (time.perf_counter() - t0) * 1000

            row = {"topology_id": topology_id, "split": split, "scenario": scenario}
            row.update(features)
            row["minimal_path_count"] = path_count
            row["overlap_ms"] = round(overlap_ms, 4)
            row["feature_ms"] = round(feature_ms, 4)
            row["network_reliability"] = f"{reliability:.12f}"
            rows.append(row)
            saved[topology_id]["scenarios"].append([probabilities[n] for n in range(1, node_count + 1)])
        if number % 50 == 0:
            print(f"{number}/{len(layouts)} layouts done ({time.perf_counter() - start_all:.0f} s)")

    with open("Dataset.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open("topologies.json", "w") as f:
        json.dump(saved, f)
    print(f"Saved {len(rows)} rows from {len(layouts)} layouts "
          f"in {time.perf_counter() - start_all:.0f} s")


if __name__ == "__main__":
    main()
