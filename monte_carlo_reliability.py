"""Estimate the chance that a message can get from the source to the target.

Each trial randomly marks computers (nodes) as working or failed, and can
also mark links as working or failed. A trial succeeds when at least one
route connects the source and target using only working computers and
working links.

Run with: python3 monte_carlo_reliability.py
Network: Sahinoglu and Rice (2010), Example 5, Figure 5.
https://doi.org/10.1002/wics.81
"""

import math
import random
import time


# Each pair is a link from Figure 5. Links work in both directions.
LINKS = [
    (1, 2), (2, 4), (4, 5), (1, 3), (3, 6), (5, 6), (3, 7), (6, 7),
    (7, 8), (8, 10), (7, 9), (9, 10), (5, 11), (5, 12), (12, 14), (11, 14),
    (14, 15), (15, 16), (10, 16), (10, 13), (14, 17), (16, 18), (13, 20),
    (18, 20), (19, 20), (17, 22), (22, 24), (21, 24), (21, 25), (18, 21),
    (20, 26), (26, 27), (19, 26), (25, 29), (24, 28), (28, 23), (23, 30),
    (24, 31), (29, 31), (30, 32), (27, 33), (33, 34), (27, 34), (26, 35),
    (27, 35), (32, 36), (36, 37), (31, 36), (37, 38), (33, 38), (34, 39),
    (35, 39), (39, 40), (35, 42), (39, 42), (40, 42), (37, 43), (41, 43),
    (36, 41), (38, 44), (38, 45), (39, 45), (44, 48), (44, 51), (51, 52),
    (48, 52), (42, 46), (46, 49), (49, 50), (49, 47), (47, 50), (40, 47),
]

# The paper's Example 5 uses 52 computers with a 90% chance of working each.
# The links never fail here (link_reliability = 1.0), as in the paper.
PAPER_EXAMPLE = {
    "node_count": 52,
    "source": 1,
    "target": 52,
    "node_reliability": 0.9,
    "link_reliability": 1.0,
    "trials": 100_000,
    "seed": 42,
}
EXACT_RELIABILITY = 0.5560342377093952  # From the overlap calculation.


def build_neighbors(links, node_count):
    """For each computer, list its neighbors and the number of the link used."""
    # Slot 0 is unused because computers are numbered from 1.
    neighbors = []
    for _ in range(node_count + 1):
        neighbors.append([])

    link_number = 0
    for link in links:
        first = link[0]
        second = link[1]
        neighbors[first].append([second, link_number])
        neighbors[second].append([first, link_number])
        link_number = link_number + 1
    return neighbors


def can_reach_target(neighbors, node_working, link_working, source, target):
    """Check whether this trial has a route through working parts."""
    # The source and target computers must both be working.
    if not node_working[source] or not node_working[target]:
        return False

    visited = [False] * len(node_working)
    visited[source] = True
    computers_to_check = [source]

    while len(computers_to_check) > 0:
        computer = computers_to_check.pop()
        if computer == target:
            return True

        for neighbor in neighbors[computer]:
            next_computer = neighbor[0]
            link_number = neighbor[1]
            # We can only use this step if the link works, the next computer
            # works, and we have not been to that computer already.
            if not link_working[link_number]:
                continue
            if not node_working[next_computer]:
                continue
            if visited[next_computer]:
                continue
            visited[next_computer] = True
            computers_to_check.append(next_computer)

    return False


def monte_carlo(links, node_count, source, target, node_reliability,
                link_reliability, trials, seed):
    """Run the trials and return how many times the target was reachable."""
    neighbors = build_neighbors(links, node_count)

    # Reusing the seed lets us check the same sequence of trials again.
    random_generator = random.Random(seed)
    successes = 0

    for _ in range(trials):
        # Step 1: decide which computers work in this trial.
        node_working = [False] * (node_count + 1)
        for computer in range(1, node_count + 1):
            # For reliability 0.9, a draw like 0.42 means this computer works.
            draw = random_generator.random()
            node_working[computer] = draw < node_reliability

        # Step 2: decide which links work. The paper says a perfect link
        # needs no random number, so we skip the draw when reliability is 1.
        link_working = [True] * len(links)
        if link_reliability < 1.0:
            for link_number in range(len(links)):
                draw = random_generator.random()
                link_working[link_number] = draw < link_reliability

        # Step 3: count at most one success, even when several routes are open.
        if can_reach_target(neighbors, node_working, link_working, source, target):
            successes = successes + 1

    return successes


def monte_carlo_per_node(links, node_probabilities, source, target, trials, seed):
    """Same simulation, but every computer can have its own reliability.

    links: list of (computer 1, computer 2), numbered from 1. Links never fail.
    node_probabilities: list where node_probabilities[i] is the chance that
    computer i works (slot 0 is unused).
    Returns the estimated reliability.
    """
    node_count = len(node_probabilities) - 1
    neighbors = build_neighbors(links, node_count)
    random_generator = random.Random(seed)
    link_working = [True] * len(links)
    successes = 0
    for _ in range(trials):
        node_working = [False] * (node_count + 1)
        for computer in range(1, node_count + 1):
            node_working[computer] = random_generator.random() < node_probabilities[computer]
        if can_reach_target(neighbors, node_working, link_working, source, target):
            successes = successes + 1
    return successes / trials


def margin_of_error(estimate, trials):
    """95% margin of error for a Monte Carlo estimate (normal approximation)."""
    return 1.96 * math.sqrt(estimate * (1 - estimate) / trials)


def main():
    """Run the paper's 52-node network and compare with the exact result."""
    start = time.perf_counter()
    successes = monte_carlo(LINKS, **PAPER_EXAMPLE)
    elapsed = time.perf_counter() - start
    trials = PAPER_EXAMPLE["trials"]
    estimate = successes / trials
    difference = abs(estimate - EXACT_RELIABILITY)
    margin = margin_of_error(estimate, trials)

    print(f"Network: {PAPER_EXAMPLE['node_count']} computers and {len(LINKS)} links")
    print("Successful connections:", successes, "out of", trials)
    print(f"Monte Carlo estimate: {estimate:.5f} (+/- {margin:.5f} at 95%)")
    print(f"Exact overlap result: {EXACT_RELIABILITY:.5f}")
    print(f"Absolute difference: {difference:.5f}")
    print(f"Simulation time: {elapsed:.3f} seconds")


if __name__ == "__main__":
    main()