# Tree Cut Audit

Code for *Diagnosing Small-Cluster Recovery and Decision Losses in Recursive Tree Partitioning*.

Lianchuan Shi, Siyuan Zhang, and Weikuan Jia

This repository traces the point at which a recursive tree cut rules out recovery of a small reference class. Given a fixed tree, its observed cut order, node masses, class counts and a minimum cluster size, the code measures how much attainable matched accuracy or minority-class F1 is lost when the algorithm chooses a component and then an edge. The reference labels are used for evaluation after the clustering decisions.

## Run a first example

Run the commands from the repository root using Python 3.11 or later. The release was checked with Python 3.13.16, NumPy 2.5.4 and SciPy 1.18.1.

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python example.py

On the eight-node path the best attainable matched counts are 8, 8 and 5. The second cut loses 1.0 in attainable minority-class F1 at the component-selection step. Inspect the arrays at the top of the example to change the labels, tree or cut order.

## Reproduce manuscript results

Create an output directory. Use a fresh output filename for each simulation or suffix-enumeration run.

    mkdir -p replay
    python replay.py --dataset sipu-compound --output replay/compound.json
    python target_audit.py results/transfer.json replay/thresholds.csv
    python transfer_replay.py --simulation --output replay/simulation.json

The first command recomputes the basic F1 intervals for the Compound trajectories and verifies them against the archived values. The second classifies the 89 final-cut outcomes in the manuscript. At a minority-class F1 target of 0.5, 22 outcomes already meet the target, 17 can reach it by changing the edge in the same component, 16 require another component and 34 have no feasible final cut that meets it. The third command generates the four-class data from fixed seeds, fits 96 trajectories and compares the individual results with the archived simulation. It also runs 43 small-tree checks.

To reproduce the staged analysis across all 42 recorded trajectories, run the following commands in order. The exact suffix search can take substantially longer than the single-dataset example.

    python replay.py --output replay/base.json
    python code/revision_stages.py data/stages-trajectories.npz replay/base.json replay/suffix.json
    python code/revision_stage_connected.py data/stages-trajectories.npz replay/base.json replay/connectivity.json
    python code/revision_stage_report.py data/stages-trajectories.npz replay/suffix.json replay/connectivity.json replay/stages.json
    python crossing.py replay/stages.json replay/crossing.csv

The archived output is in `results/stages-combined.json`. Under `summary.by_remaining.nonfinal`, 19 of the 346 decisions have positive exact loss, 204 have zero loss and 123 remain unresolved. To inspect the target-crossing results without repeating the suffix search, use `results/stages-combined.json` as the input to `crossing.py`.

## Inputs and additional scripts

- `data/trajectory-index.json` lists the 42 recorded trajectories, their dataset and rule, minimum size and target cluster count. In `data/stages-trajectories.npz`, the arrays for entry 0 begin with `t0_`. They contain per-node class counts, total sample masses, zero-based endpoint pairs and the edge indices in observed cut order. A node can represent multiple samples. Its mass may include points excluded from scoring.
- `code/tree_diagnostics.py` contains the matched-accuracy dynamic program and minority-class bounds. The `code/revision_stage*.py` files implement and check successive refinements. `code/transfer_rules.py` implements the final-cut comparisons.
- The manuscript's companion archive, `tree-diagnostics.zip`, contains additional inputs for WCNN refitting, solver checks, full benchmark refits and plots. To run those scripts, extract the archive to a separate directory and use its README. For plotting install Matplotlib. Benchmark data and reference-label sources are identified in the manuscript.
- `CITATION.cff` records the manuscript title and authors for software citation.
