# Network Reliability: Overlap Method, Monte Carlo and Random Forest

**If some computers in a network fail, what is the chance a message still gets through? This project calculates it exactly, checks it by simulation, and trains a Random Forest that predicts it up to 95 times faster on large networks.**

The overlap method gives the exact source-to-target reliability, but it slows down sharply as the number of routes grows. This project rebuilds the method in Python, checks it against published results, uses it to create a labelled dataset, and trains a model that predicts reliability for many networks at once.

Course project for EE8214 Computer Systems Modeling at Toronto Metropolitan University, Fall 2026, by Pal Patel, Adham Elgowaily and Krish Patel. Full write-up: [report.pdf](report.pdf).

## Results

| Test | Result |
|---|---|
| Exact solver checked against published Examples 1–14 (Sahinoglu and Rice, 2010) | **87 / 87 checks pass** |
| 52-node benchmark: exact vs. Monte Carlo (100,000 trials) | **55.60%** vs. 55.76% |
| Random Forest error on connected test networks, 8 inputs → 14 inputs | **2.84 → 0.57** percentage points (R² 0.996) |
| Network size never seen in training (9 nodes) | **2.35 → 0.29** percentage points |
| Harder test: trained on networks of 30 nodes or fewer, tested on 52 nodes | **6.60 → 1.54** percentage points |
| Speed on 52-node networks, batch prediction vs. exact method | about **95× faster** |

<p align="center"><img src="assets/runtime_vs_routes.png" alt="Calculation time vs number of routes: the exact method grows sharply, the Random Forest stays flat" width="620"></p>
<p align="center"><sub>The exact method slows down sharply as the number of routes grows. The Random Forest takes about the same time on every network.</sub></p>

**When the model helps:** on small networks (6–30 nodes) the exact method takes under 0.06 ms, so it is faster than the model. The gain appears on large networks with many routes: the exact method averaged 35 ms on 52-node networks (354 ms on the 264-route benchmark), while the forest took about 0.37 ms per network in a batch.

## How it works

1. **Exact solver** (`overlap_reliability.py`): finds every minimal route from sender to receiver, then adds and subtracts their overlaps (inclusion–exclusion).
2. **Monte Carlo** (`monte_carlo_reliability.py`): randomly fails computers many times and counts how often a route survives. Used as a second check.
3. **Dataset** (`generate_dataset.py`): 408 network layouts × 16 sets of node reliabilities = **6,528** labelled examples, each with its exact answer. Layouts are split so the same wiring never appears in both training and testing.
4. **Inputs.** The basic model gets 8 simple numbers (nodes, links, shortest route, bottlenecks and so on). The improved model adds 6 more, including separate routes (via maximum flow), the best single route (via Dijkstra) and an upper bound on the answer.
5. **Models** (`reliability_ml_experiment.ipynb`): scikit-learn Random Forest, chosen over Gradient Boosting on validation error (0.0053 vs. 0.0057).

## Limitations

- The networks are generated, and the largest has 52 nodes.
- Even the improved model missed one 52-node case by almost 15 percentage points, so it should not replace the exact answer for a single important decision.
- Two training cases had the same 14 inputs but different answers, so these inputs can miss some differences in wiring.

## Run it

Requires Python 3 with NumPy, pandas, scikit-learn, Matplotlib and Jupyter.

```
python3 test_overlap_reliability_simple.py   # check the exact solver (87 checks)
python3 generate_dataset.py                  # build the dataset, about 20 seconds
# then run reliability_ml_experiment.ipynb top to bottom (about 1 minute)
```

The notebook is already run, so all results are visible without re-running it.

## Where to find the results in the notebook

| Section | What it shows |
|---|---|
| 1 to 6 | Basic model: Random Forest with 8 inputs, test results, timing |
| 7 | Overlap method vs. Random Forest on the same networks: error and milliseconds, runtime vs. number of routes plot |
| 8 | Monte Carlo on the same networks |
| 9 | Improved model with 14 inputs, and Random Forest vs. Gradient Boosting |
| 10 | Harder test: train on small networks, test on 52-node networks |
| 11 | Results summary |
| 12 | Timing both forests in the same session |

## Tools

Python · scikit-learn · NumPy · pandas · Matplotlib · Jupyter

## Files

| File | What it is |
|---|---|
| `report.pdf` | Project report |
| `overlap_reliability.py` | Exact reliability with the overlap method (Sahinoglu and Rice, 2010) |
| `monte_carlo_reliability.py` | Monte Carlo estimate of reliability |
| `test_overlap_reliability_simple.py` | Checks the overlap code against the paper's Examples 1 to 14 (87 checks) |
| `generate_dataset.py` | Builds `Dataset.csv` and `topologies.json` |
| `Dataset.csv` | 6,528 rows (408 networks × 16 reliability scenarios) |
| `topologies.json` | Links of every network and node reliabilities of every scenario |
| `reliability_ml_experiment.ipynb` | Model training and comparison with the overlap method and Monte Carlo (already run, all results visible) |
