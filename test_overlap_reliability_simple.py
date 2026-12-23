"""Check our overlap calculation against Examples 1–14 in the paper.

The reference values are saved here so Python can compare its results
with the authors' results. Python calculates the values shown as "Python".

Paper: Sahinoglu and Rice (2010), https://doi.org/10.1002/wics.81.
Run: python3 test_overlap_reliability_simple.py
Keep this file beside overlap_reliability.py.
"""

import math

from overlap_reliability import overlap_probability


# S is the source and T is the destination in every graph below.
# Each link is (first node, second node, probability the link works).
# The links always work in these examples. The nodes can fail.
PAPER_STATIC_CASES = {
    "paper example 1 (5 nodes)": {
        "links": [
            ("S", "A", 1.0), ("A", "C", 1.0), ("C", "T", 1.0), ("S", "B", 1.0),
            ("B", "T", 1.0),
        ],
        "expected_paths": 2,
        "paper_reliability": 0.79461,
    },
    "paper example 2 (6 nodes)": {
        "links": [
            ("S", "A", 1.0), ("A", "C", 1.0), ("S", "B", 1.0), ("B", "C", 1.0),
            ("C", "T", 1.0), ("B", "D", 1.0), ("D", "T", 1.0),
        ],
        "expected_paths": 3,
        "paper_reliability": 0.78732,
    },
    "paper example 3 (8 nodes)": {
        "links": [
            ("S", "A", 1.0), ("A", "D", 1.0), ("A", "E", 1.0), ("S", "B", 1.0),
            ("B", "E", 1.0), ("B", "F", 1.0), ("S", "C", 1.0), ("C", "F", 1.0),
            ("D", "T", 1.0), ("E", "T", 1.0), ("F", "T", 1.0),
        ],
        "expected_paths": 5,
        "paper_reliability": 0.80694,
    },
    "paper example 4 (19 nodes)": {
        "links": [
            ("S", "A", 1.0), ("A", "C", 1.0), ("C", "B", 1.0), ("B", "Q", 1.0),
            ("P", "Q", 1.0), ("F", "P", 1.0), ("F", "Q", 1.0), ("A", "F", 1.0),
            ("C", "E", 1.0), ("F", "G", 1.0), ("G", "K", 1.0), ("F", "H", 1.0),
            ("H", "I", 1.0), ("I", "J", 1.0), ("J", "K", 1.0), ("K", "L", 1.0),
            ("L", "M", 1.0), ("M", "N", 1.0), ("N", "O", 1.0), ("O", "T", 1.0),
            ("Q", "T", 1.0), ("Q", "N", 1.0), ("L", "N", 1.0), ("F", "J", 1.0),
            ("E", "D", 1.0), ("C", "D", 1.0), ("E", "F", 1.0), ("B", "N", 1.0),
            ("E", "P", 1.0), ("S", "B", 1.0), ("J", "L", 1.0), ("E", "J", 1.0),
        ],
        "expected_paths": 8,
        "paper_reliability": 0.784,  # The authors report three decimal places.
        "paper_decimal_places": 3,
    },
    "paper example 5 (52 nodes)": {
        "links": [
            ("S", "A", 1.0), ("A", "C", 1.0), ("C", "D", 1.0), ("S", "B", 1.0),
            ("B", "E", 1.0), ("D", "E", 1.0), ("B", "F", 1.0), ("E", "F", 1.0),
            ("F", "G", 1.0), ("G", "I", 1.0), ("F", "H", 1.0), ("H", "I", 1.0),
            ("D", "J", 1.0), ("D", "K", 1.0), ("K", "M", 1.0), ("J", "M", 1.0),
            ("M", "N", 1.0), ("N", "O", 1.0), ("I", "O", 1.0), ("I", "L", 1.0),
            ("M", "P", 1.0), ("O", "Q", 1.0), ("L", "U", 1.0), ("Q", "U", 1.0),
            ("R", "U", 1.0), ("P", "W", 1.0), ("W", "Y", 1.0), ("V", "Y", 1.0),
            ("V", "Z", 1.0), ("Q", "V", 1.0), ("U", "AA", 1.0), ("AA", "AB", 1.0),
            ("R", "AA", 1.0), ("Z", "AD", 1.0), ("Y", "AC", 1.0), ("AC", "X", 1.0),
            ("X", "AE", 1.0), ("Y", "AF", 1.0), ("AD", "AF", 1.0), ("AE", "AG", 1.0),
            ("AB", "AH", 1.0), ("AH", "AI", 1.0), ("AB", "AI", 1.0), ("AA", "AJ", 1.0),
            ("AB", "AJ", 1.0), ("AG", "AK", 1.0), ("AK", "AL", 1.0), ("AF", "AK", 1.0),
            ("AL", "AM", 1.0), ("AH", "AM", 1.0), ("AI", "AN", 1.0), ("AJ", "AN", 1.0),
            ("AN", "AO", 1.0), ("AJ", "AQ", 1.0), ("AN", "AQ", 1.0), ("AO", "AQ", 1.0),
            ("AL", "AR", 1.0), ("AP", "AR", 1.0), ("AK", "AP", 1.0), ("AM", "AS", 1.0),
            ("AM", "AT", 1.0), ("AN", "AT", 1.0), ("AS", "AW", 1.0), ("AS", "AZ", 1.0),
            ("AZ", "T", 1.0), ("AW", "T", 1.0), ("AQ", "AU", 1.0), ("AU", "AX", 1.0),
            ("AX", "AY", 1.0), ("AX", "AV", 1.0), ("AV", "AY", 1.0), ("AO", "AV", 1.0),
        ],
        "expected_paths": 264,
        "paper_reliability": 0.556,  # Use the analytical result for this check.
        "paper_decimal_places": 3,
    },
}

def find_node_paths(links):
    """Find routes from S to T that need no extra nodes."""
    neighbors = {}
    for first, second, _ in links:
        neighbors.setdefault(first, set()).add(second)
        neighbors.setdefault(second, set()).add(first)

    paths = []
    routes_to_check = [("S", {"S"})]
    while routes_to_check:
        current_node, visited = routes_to_check.pop()
        if current_node == "T":
            paths.append(visited)
            continue

        for next_node in neighbors.get(current_node, set()):
            if next_node in visited:
                continue

            # If an earlier node can reach this neighbor directly, the
            # shorter route already covers every case where this one works.
            earlier_nodes = visited - {current_node}
            if neighbors[next_node].intersection(earlier_nodes):
                continue
            routes_to_check.append((next_node, visited | {next_node}))
    return paths


def number_paths(paths):
    """Give each node a number so the overlap function can look up its probability."""
    node_names = set()
    for path in paths:
        node_names.update(path)
    node_indices = {name: index for index, name in enumerate(sorted(node_names))}
    numbered_paths = [{node_indices[name] for name in path} for path in paths]
    return numbered_paths, len(node_names)


def service_state_probabilities(paths, node_probabilities_by_level):
    # Each overlap result includes the better service levels already counted.
    # Subtract those to get the probability of this service level alone.
    service_states = []
    previous_reliability = 0.0
    for node_probabilities in node_probabilities_by_level:
        reliability = overlap_probability(paths, node_probabilities)
        service_states.append(reliability - previous_reliability)
        previous_reliability = reliability
    service_states.append(1 - previous_reliability)  # No service.
    return service_states


def check_static_examples(check):
    print("\nPaper examples 1–5: static reliability")
    for name, case in PAPER_STATIC_CASES.items():
        paths = find_node_paths(case["links"])
        check(f"{name}, S->T, minimal paths", case["expected_paths"], len(paths))

        numbered_paths, node_count = number_paths(paths)
        # Each node works with probability 0.9 in the static examples.
        reliability = overlap_probability(numbered_paths, [0.9] * node_count)
        # The two larger examples are printed to three decimal places.
        decimal_places = case.get("paper_decimal_places", 5)
        tolerance = 0.5 * 10 ** (-decimal_places)
        check(f"{name}, S->T, reliability", case["paper_reliability"], reliability,
              tolerance, reference_label="paper")


def check_multistate_examples(check, links_19, links_52):
    print("\nPaper examples 6–12: multistate reliability")
    paths_19, node_count_19 = number_paths(find_node_paths(links_19))
    paths_52, node_count_52 = number_paths(find_node_paths(links_52))
    # Thresholds go from strictest (full service) to most permissive
    # (any service). Expected states are separate outcomes and sum to 1.
    multistate_cases = {
        6: {
            "paths": [{1, 2}],
            "node_probabilities_by_level": [
                [1, 0.7, 0.7],  # Full service. Index 0 is unused.
                [1, 0.9, 0.9],  # At least reduced service.
            ],
            "expected_states": {"full service": 0.49, "reduced service": 0.32, "down": 0.19},
        },
        7: {
            "paths": [{1, 2, 4}, {1, 3, 4}],
            "node_probabilities_by_level": [
                [1, 1, 0.7, 0.7, 1],
                [1, 1, 0.9, 0.9, 1],
            ],
            "expected_states": {"full service": 0.91, "reduced service": 0.08, "down": 0.01},
        },
        8: {
            "paths": [{1, 2, 4}, {1, 3, 4}],
            "node_probabilities_by_level": [[0.7] * 5, [0.9] * 5],
            "expected_states": {"full service": 0.4459, "reduced service": 0.356, "down": 0.1981},
        },
        9: {
            "paths": [{1, 2, 4}, {1, 3, 4}],
            "node_probabilities_by_level": [
                [1, 1, 0.4, 0.4, 1],
                [1, 1, 0.7, 0.7, 1],
                [1, 1, 0.9, 0.9, 1],
            ],
            "expected_states": {
                "full service": 0.64,
                "reduced service, level 2": 0.27,
                "reduced service, level 3": 0.08,
                "down": 0.01,
            },
        },
        10: {
            "paths": [{0, 1, 5}, {0, 2, 5}, {0, 3, 5}, {0, 4, 5}],
            "node_probabilities_by_level": [
                [1] + [0.4] * 5,
                [1] + [0.7] * 5,
                [1] + [0.85] * 5,
                [1] + [0.95] * 5,
            ],
            "expected_states": {
                "full service": 0.34816,
                "reduced service, level 2": 0.34617,
                "reduced service, level 3": 0.15524,
                "reduced service, level 4": 0.10042,
                "down": 0.05001,
            },
        },
        11: {
            "paths": paths_19,
            "node_probabilities_by_level": [[0.7] * node_count_19, [0.9] * node_count_19],
            "expected_states": {"full service": 0.35681, "reduced service": 0.42764, "down": 0.21555},
        },
        12: {
            "paths": paths_52,
            "node_probabilities_by_level": [[0.7] * node_count_52, [0.9] * node_count_52],
            # Figure 12 gives 0.04303 for full service. The caption gives 0.05.
            "expected_states": {"full service": 0.04303, "reduced service": 0.513, "down": 0.44397},
        },
    }
    for example, case in multistate_cases.items():
        actual_states = service_state_probabilities(case["paths"], case["node_probabilities_by_level"])
        expected_states = case["expected_states"]
        check(f"paper example {example}: number of service states",
              len(expected_states), len(actual_states))
        for (state, expected), actual in zip(expected_states.items(), actual_states):
            check(f"paper example {example}: {state}", expected, actual, 0.00001,
                  reference_label="paper")


def check_weibull_examples(check, links_19, links_52):
    print("\nPaper examples 13–14: Weibull reliability over time")
    # Figure 14 leaves out the paper's link 6–11, labeled E–J here.
    links_13 = [link for link in links_19 if link[:2] != ("E", "J")]
    cases = {
        "paper example 13 (19 nodes)": {
            "links": links_13,
            "expected_paths": 6,
            "reliability_by_time": [  # Table 3
                1, 0.79467, 0.59842, 0.43235, 0.30315, 0.20812, 0.14079,
                0.09427, 0.06268, 0.04148, 0.02736, 0.01801, 0.01184, 0.00778,
                0.00511, 0.00336, 0.00221, 0.00145, 0.00096, 0.00063, 0.00041,
                0.00027, 0.00018, 0.00012, 0.00008, 0.00005, 0.00003, 0.00002,
                0.00002, 0.00001, 0.00001, 0,
            ],
        },
        "paper example 14 (52 nodes)": {
            "links": links_52,
            "expected_paths": 264,
            "reliability_by_time": [  # Table 7
                1, 0.577760, 0.247430, 0.084700, 0.025000, 0.006710,
                0.001700, 0.000410, 0.000100, 0.000020, 0.000010, 0,
            ],
        },
    }
    shape = 1
    scale = 1
    time_step = 0.1  # The tables start at zero and advance in steps of 0.1.
    for name, case in cases.items():
        paths, node_count = number_paths(find_node_paths(case["links"]))
        check(f"{name}: S->T, minimal paths", case["expected_paths"], len(paths))
        for index, expected in enumerate(case["reliability_by_time"]):
            time = index * time_step
            node_survival = math.exp(-((time / scale) ** shape))
            reliability = overlap_probability(paths, [node_survival] * node_count)
            check(f"{name}: S->T, reliability at t={time:.1f}", expected, reliability,
                  0.000006, reference_label="paper")


def main():
    passed = 0
    total = 0

    def check(name, expected, actual, tolerance=0.0, reference_label="expected"):
        nonlocal passed, total
        total += 1
        ok = abs(actual - expected) <= tolerance
        if ok:
            passed += 1
        status = "PASS" if ok else "FAIL"
        print(f"[{total}] [{status}] {name}: "
              f"{reference_label} : {expected:.10g}, Python : {actual:.10g}")

    links_19 = PAPER_STATIC_CASES["paper example 4 (19 nodes)"]["links"]
    links_52 = PAPER_STATIC_CASES["paper example 5 (52 nodes)"]["links"]
    check_static_examples(check)
    check_multistate_examples(check, links_19, links_52)
    check_weibull_examples(check, links_19, links_52)

    print(f"\nPassed {passed} out of {total} test cases.")
    return passed == total


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
