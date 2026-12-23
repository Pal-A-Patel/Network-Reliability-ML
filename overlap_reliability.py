"""Exact network reliability with the overlap method.

We want the chance that a message can get from the source to the target.
Based on Sahinoglu and Rice (2010), https://doi.org/10.1002/wics.81

The method has three steps:
  1. Find every route (path) from the source to the target.
  2. Throw away routes that add nothing new.
  3. Add up the route probabilities, then fix the double counting
     (the "overlap") by subtracting, adding back, and so on.

Run with: python3 overlap_reliability.py
"""


# ---------------------------------------------------------------------------
# Step 1. Find every route from the source to the target.
# A route is stored as a set of link numbers, like {0, 1, 2}.
# ---------------------------------------------------------------------------
def minimal_link_paths(links, source, target):
    # Make a neighbor list. Each entry is [other computer, link number].
    neighbors = {}
    link_number = 0
    for link in links:
        first = link[0]
        second = link[1]
        if first not in neighbors:
            neighbors[first] = []
        if second not in neighbors:
            neighbors[second] = []
        neighbors[first].append([second, link_number])
        neighbors[second].append([first, link_number])
        link_number = link_number + 1

    all_paths = []

    # Each item to check holds: where we are, computers visited, links used.
    to_check = [[source, [source], []]]

    while len(to_check) > 0:
        item = to_check.pop()
        here = item[0]
        visited = item[1]
        links_used = item[2]

        # Reached the target: save this route and stop following it.
        if here == target:
            all_paths.append(set(links_used))
            continue

        # Try every neighbor we have not visited yet.
        for neighbor in neighbors.get(here, []):
            next_computer = neighbor[0]
            next_link = neighbor[1]
            if next_computer in visited:
                continue
            new_visited = visited + [next_computer]   # "+" makes a new list
            new_links = links_used + [next_link]
            to_check.append([next_computer, new_visited, new_links])

    return all_paths


# ---------------------------------------------------------------------------
# Step 2. Remove routes that add nothing new.
# If route B contains every link of route A, then B only works when A works.
# So B adds no new cases and we can drop it.
# ---------------------------------------------------------------------------
def remove_redundant_paths(paths):
    kept_paths = []
    paths_small_first = sorted(paths, key=len)   # fewest links first

    for path in paths_small_first:
        is_redundant = False
        for kept_path in kept_paths:
            if kept_path.issubset(path):   # path contains a smaller kept path
                is_redundant = True
                break
        if not is_redundant:
            kept_paths.append(path)

    return kept_paths


# ---------------------------------------------------------------------------
# Step 3. The overlap calculation (inclusion-exclusion).
# For two paths A and B:  P(A or B) = P(A) + P(B) - P(A and B)
# For more paths we keep going: for each path we add its own probability,
# then subtract the part it shares with the earlier paths.
# ---------------------------------------------------------------------------
def path_probability(path, probabilities):
    # Every part on the path must work, so we multiply their probabilities.
    result = 1.0
    for part in path:
        result = result * probabilities[part]
    return result


def calculate_overlap(paths, probabilities):
    paths = remove_redundant_paths(paths)

    total = 0.0
    earlier_paths = []

    for path in paths:
        # Add this path's own probability.
        total = total + path_probability(path, probabilities)

        # Build the overlaps: this path together with each earlier path.
        # A set keeps just one copy of a part that appears in both.
        overlaps = []
        for earlier_path in earlier_paths:
            overlaps.append(path.union(earlier_path))

        # Subtract the chance that the overlaps happen. The overlaps can
        # overlap each other too, so we call this same function again.
        if len(overlaps) > 0:
            total = total - calculate_overlap(overlaps, probabilities)

        earlier_paths.append(path)

    return total


def overlap_probability(paths, probabilities):
    """Chance that at least one path works.

    paths: a list of paths. Each path is a list or set of part numbers.
    probabilities: probabilities[i] is the chance that part i works.
    """
    # Check the inputs.
    for probability in probabilities:
        if probability < 0 or probability > 1:
            raise ValueError("Probabilities must be between 0 and 1.")

    path_sets = []
    for path in paths:
        path_set = set(path)
        for part in path_set:
            if part < 0 or part >= len(probabilities):
                raise ValueError("Path contains an invalid part number.")
        path_sets.append(path_set)

    result = calculate_overlap(path_sets, probabilities)

    # Tiny rounding errors are normal with decimals, so we fix them.
    if result < -1e-12 or result > 1 + 1e-12:
        raise ArithmeticError("The calculated probability is outside [0, 1].")
    if result < 0:
        result = 0.0
    if result > 1:
        result = 1.0
    return result


def two_terminal_reliability(links, source, target):
    """Each link is (computer 1, computer 2, chance the link works)."""
    probabilities = []
    for link in links:
        probabilities.append(link[2])

    paths = minimal_link_paths(links, source, target)
    return overlap_probability(paths, probabilities)


# ---------------------------------------------------------------------------
# Node failures (used by our dataset). Here the computers can fail and the
# links always work, as in the paper's examples. A route is then a set of
# computers instead of a set of links.
# ---------------------------------------------------------------------------
def minimal_node_paths(links, source, target):
    """Find routes from source to target that need no extra computers.

    Same idea as find_node_paths in the test file: if an earlier computer on
    the route is already linked to the next one, a shorter route covers
    every case where this one works, so we skip it.
    """
    neighbors = {}
    for link in links:
        first = link[0]
        second = link[1]
        neighbors.setdefault(first, set()).add(second)
        neighbors.setdefault(second, set()).add(first)

    paths = []
    to_check = [(source, {source})]
    while to_check:
        here, visited = to_check.pop()
        if here == target:
            paths.append(visited)
            continue
        for next_computer in neighbors.get(here, set()):
            if next_computer in visited:
                continue
            earlier = visited - {here}
            if neighbors[next_computer].intersection(earlier):
                continue
            to_check.append((next_computer, visited | {next_computer}))
    return paths


def node_reliability(links, source, target, node_probabilities):
    """Chance that source reaches target when computers fail.

    links: list of (computer 1, computer 2). Links always work.
    node_probabilities: dict, computer -> chance that it works.
    """
    paths = minimal_node_paths(links, source, target)
    if len(paths) == 0:
        return 0.0
    # Number the computers so overlap_probability can look them up.
    names = sorted(node_probabilities)
    index = {name: i for i, name in enumerate(names)}
    numbered = [{index[name] for name in path} for path in paths]
    probabilities = [node_probabilities[name] for name in names]
    return overlap_probability(numbered, probabilities)


if __name__ == "__main__":
    # Two routes from S to T: S-A-B-T and S-A-C-T. They share the link S-A.
    links = [
        ("S", "A", 0.9),
        ("A", "B", 0.9),
        ("B", "T", 0.9),
        ("A", "C", 0.9),
        ("C", "T", 0.9),
    ]

    reliability = two_terminal_reliability(links, "S", "T")
    print("Network reliability (5 nodes):", round(reliability, 5))

    # Each route needs 3 links. Both routes work only when all 5 links work.
    print("By hand (2 x 0.9^3 - 0.9^5):", round(2 * 0.9**3 - 0.9**5, 5))