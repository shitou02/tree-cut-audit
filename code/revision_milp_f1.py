"""Independently verify the three Heart Disease F1 optima with integer programming."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

from revision_milp import solve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--time-limit", type=float, default=25.0,
                        help="Seconds per linearized fractional subproblem")
    parser.add_argument("--no-contraction", action="store_true",
                        help="Keep all original vertices in the optimization model")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output file")
    data = json.loads(args.input.read_text())
    cases = [entry for entry in data["cases"] if "heart-disease" in entry["name"]]
    case, = cases
    output = []
    for step, forced in ((2, False), (2, True), (3, False)):
        objective = Fraction(0)
        history = []
        certified = None
        while True:
            result = solve(case["counts"], case["sizes"], case["edges"],
                           26, set(case["cuts"][:step]), case["cuts"][step] if forced else None,
                           limit=args.time_limit, fraction=(objective.numerator, objective.denominator),
                           contract=not args.no_contraction)
            history.append({"target": str(objective), **result})
            print(json.dumps({"cuts_retained": step, "forced_parent": forced, **history[-1]}), flush=True)
            if result["status"] != 0:
                break
            attained = Fraction(result["f1_numerator"], result["f1_denominator"])
            if attained < objective:
                raise RuntimeError("The optimal fractional subproblem fell below its own feasible witness")
            if attained == objective:
                certified = objective
                break
            objective = attained
        output.append({"cuts_retained": step, "forced_parent": forced, "certified_f1":
                       None if certified is None else float(certified), "subproblems": history})
    with args.output.open("x") as stream:
        json.dump({"time_limit": args.time_limit, "case": case["name"], "results": output},
                  stream, indent=2)
    expected = [0.2, 0.2, 0.0]
    for actual, truth in zip(output, expected, strict=True):
        if actual["certified_f1"] not in (truth, None):
            raise RuntimeError("MILP disagreed with independent F1 enumeration")


if __name__ == "__main__":
    main()
