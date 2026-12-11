#!/usr/bin/env python3
"""Recheck a decoded candidate and compare its original objective with a supplied bound."""
import argparse
import json
from pathlib import Path
import sys

from check_model import checked_values, load_evaluator, number, validate_contract


def compare_bound(objective, feasible, bound, sense, relation):
    """Use a declared equivalence/relaxation relation; this does not verify a certificate."""
    result = {"bound": bound if number(bound) else None, "sense": sense, "bound_relation": relation,
              "bound_comparison_valid": False, "gap_abs": None, "gap_rel": None}
    if feasible is None:
        reason = "Original feasibility has not been checked"
    elif not feasible:
        reason = "Candidate failed the original-model check"
    elif not number(objective):
        reason = "Original objective is nonfinite"
    elif not number(bound):
        reason = "No finite bound supplied"
    elif sense not in ("min", "max"):
        reason = "Unknown objective sense"
    elif relation not in ("equivalent", "relaxation"):
        reason = "Bound model relation is unverified; no original-model gap is asserted"
    else:
        signed = objective - bound if sense == "min" else bound - objective
        scale = max(1, abs(objective), abs(bound))
        if signed < -1e-9 * scale:
            reason = "Bound is on the wrong side of the original objective"
        else:
            result.update(bound_comparison_valid=True, gap_abs=abs(objective - bound),
                          gap_rel=abs(objective - bound) / scale)
            reason = "Compared against the checked original objective, within the declared feasibility tolerance"
    result["reason"] = reason
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--instance", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True, help="Decoded candidate in original coordinates")
    parser.add_argument("--evaluator", type=Path, required=True)
    parser.add_argument("--bound", type=float)
    parser.add_argument("--bound-relation", choices=("equivalent", "relaxation", "unverified"), default="unverified")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        model = json.loads(args.model.read_text())
        _, tolerances = validate_contract(model)
        values = checked_values(load_evaluator(args.evaluator, "original_candidate_check"),
                                json.loads(args.instance.read_text()), json.loads(args.candidate.read_text()), set(tolerances))
        violated = [key for key, value in values["violations"].items() if value > tolerances[key]]
        feasible = not violated and not model["unresolved"]
        comparison = compare_bound(values["objective"], feasible, args.bound, model["objective"]["sense"], args.bound_relation)
        report = {"scope": "Original evaluator and supplied bound; no bound certificate is verified by this tool",
                  "original_feasible_within_tolerance": feasible, "objective": values["objective"],
                  "violations": values["violations"], "violated_requirements": violated,
                  "tolerances": tolerances, "unresolved": model["unresolved"], **comparison}
        passed = feasible and (args.bound is None or comparison["bound_comparison_valid"])
    except Exception as error:
        report, passed = {"errors": [f"{type(error).__name__}: {error}"]}, False
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
