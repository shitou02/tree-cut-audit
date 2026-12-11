"""Trace a lost minority class on a synthetic eight-node path."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "code"))
from tree_diagnostics import intervals, legal_prefix, replay


def main():
    # Each node contains one sample. The final two nodes form the smallest class.
    classes = np.array([0, 0, 0, 1, 1, 1, 2, 2])
    counts = np.eye(3, dtype=int)[classes]
    sizes = counts.sum(axis=1)
    edges = np.column_stack((np.arange(7), np.arange(1, 8)))
    cuts = (2, 0)
    steps, _ = replay(len(counts), edges, cuts)
    prefix, _ = legal_prefix(counts, sizes, edges, steps, minimum=1)
    result = intervals(counts, sizes, edges, cuts, minimum=1)
    print("Best matched counts after each cut prefix:", [int(n) for n in prefix])
    for loss in result["losses"]:
        print(f"Cut {loss['step']}, {loss['type']} choice: "
              f"minority F1 loss [{loss['lower']:.3f}, {loss['upper']:.3f}]")


if __name__ == "__main__":
    main()
