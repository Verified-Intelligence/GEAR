#!/usr/bin/env python3
"""Run solver-independent formulation checks against a task's original evaluator."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def load_evaluator(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    # Task-local imports work regardless of the caller's working directory.
    sys.path.insert(0, str(Path(path).resolve().parent))
    spec.loader.exec_module(module)
    return module.evaluate


def validate_contract(model):
    require(model["schema_version"] == 1, "Unsupported model schema_version")
    require(bool(model["name"].strip()), "Model needs a name")
    sources = {item["id"] for item in model["sources"] if item["ref"].strip()}
    require(sources and len(sources) == len(model["sources"]), "Sources need unique IDs and references")
    objective = model["objective"]
    require(objective["sense"] in ("min", "max"), "Objective sense must be min or max")
    require(objective["expression"] and objective["unit"], "Describe the objective and its units")
    variables = model["variables"]
    require(variables, "Declare decision variables")
    names = {v["id"] for v in variables}
    require(len(names) == len(variables), "Variable IDs must be unique")
    domains = {"continuous": 0, "integer": 0, "binary": 0}
    for var in variables:
        require(var["domain"] in domains, f"Unknown domain for {var['id']}")
        require(type(var["size"]) is int and var["size"] > 0, "Variable size must be a positive integer")
        require(var["indices"] and var["unit"] and var["bounds_source"], "Describe indices, units and bound provenance")
        # Bounds may be symbolic (e.g. capacity[i]) or null (unbounded/unknown).
        for side in ("lower", "upper"):
            bound = var[side]
            require(bound is None or number(bound) or (isinstance(bound, str) and bound.strip()),
                    f"{var['id']}.{side} must be a number, expression or null")
        if number(var["lower"]) and number(var["upper"]):
            require(var["lower"] <= var["upper"], f"Reversed bounds for {var['id']}")
        domains[var["domain"]] += var["size"]
    requirements = model["requirements"]
    ids = {req["id"] for req in requirements}
    require(len(ids) == len(requirements), "Requirement IDs must be unique")
    for item in [objective, *variables, *requirements]:
        require(item["sources"] and set(item["sources"]) <= sources, "Every model element needs valid source IDs")
    for req in requirements:
        require(req["statement"] and req["expression"], "Describe each requirement and its mathematical expression")
        require(req["variables"] and set(req["variables"]) <= names, "Requirements must reference declared variables")
        require(number(req.get("tolerance", 1e-7)) and req.get("tolerance", 1e-7) >= 0,
                "Requirement tolerance must be finite and nonnegative")
    for var in variables:
        if var["domain"] != "continuous":
            require(any(r.get("kind") == "integrality" and var["id"] in r["variables"] for r in requirements),
                    f"Discrete variable {var['id']} needs an integrality requirement and rejection test")
    require(isinstance(model["assumptions"], list) and isinstance(model["unresolved"], list),
            "assumptions and unresolved must be lists")
    return domains, {req["id"]: req.get("tolerance", 1e-7) for req in requirements}


def checked_values(evaluate, instance, candidate, ids):
    result = evaluate(instance, candidate)
    require(number(result["objective"]), "Evaluator objective must be a finite number")
    violations = result["violations"]
    require(set(violations) == ids, "Evaluator must return every requirement ID, without extras")
    require(all(number(v) and v >= 0 for v in violations.values()),
            "Violation magnitudes must be finite nonnegative numbers")
    return result


def check(model, cases, evaluate, instance=None, graph_evaluate=None, objective_tolerance=1e-9):
    domains, tolerances = validate_contract(model)
    require(number(objective_tolerance) and objective_tolerance >= 0, "Invalid objective tolerance")
    require(cases and len({c["id"] for c in cases}) == len(cases), "Cases need unique IDs")
    ids = set(tolerances)
    rejected, results, graph_checked, objective_anchor = set(), [], 0, False
    has_feasible = False
    for case in cases:
        errors = []
        graph_status = "not_requested" if graph_evaluate is None else "not_executed"
        try:
            data = case.get("instance", instance)
            require(data is not None, "Supply an instance in the case or with --instance")
            expected = case["expect"]
            require(type(expected["feasible"]) is bool, "Expected feasible must be boolean")
            wanted = set(expected.get("violated", []))
            require(wanted <= ids, "Expected violations reference unknown requirements")
            require(expected["feasible"] == (not wanted), "Infeasible cases must name violated requirements")
            actual = checked_values(evaluate, data, case["candidate"], ids)
            violated = {key for key, value in actual["violations"].items() if value > tolerances[key]}
            if violated != wanted:
                errors.append(f"Expected violations {sorted(wanted)}, got {sorted(violated)}")
            if "objective" in expected:
                require(number(expected["objective"]), "Expected objective must be finite")
                if not math.isclose(actual["objective"], expected["objective"],
                                    rel_tol=objective_tolerance, abs_tol=objective_tolerance):
                    errors.append(f"Expected objective {expected['objective']}, got {actual['objective']}")
            if graph_evaluate is not None:
                if case.get("graph", True):
                    graph = checked_values(graph_evaluate, data, case["candidate"], ids)
                    graph_status = "evaluated"
                    pairs = [("objective", actual["objective"], graph["objective"], objective_tolerance)]
                    pairs += [(key, actual["violations"][key], graph["violations"][key], tol)
                              for key, tol in tolerances.items()]
                    for key, a, b, tol in pairs:
                        if not math.isclose(a, b, rel_tol=objective_tolerance, abs_tol=tol):
                            errors.append(f"Graph mismatch for {key}: original {a}, graph {b}")
                    graph_checked += 1
                else:
                    require(case.get("graph_skip_reason"), "Explain why a case cannot be evaluated by the graph")
                    graph_status = "skipped: " + case["graph_skip_reason"]
            if not errors:
                rejected.update(violated)
                has_feasible |= expected["feasible"]
                objective_anchor |= expected["feasible"] and "objective" in expected
        except Exception as error:
            errors.append(f"{type(error).__name__}: {error}")
        results.append({"id": case["id"], "passed": not errors, "errors": errors,
                        "graph_comparison": graph_status})
    uncovered = sorted(ids - rejected)
    blockers = []
    if model["unresolved"]:
        blockers.append("Unresolved modeling questions remain")
    if not has_feasible:
        blockers.append("No checked feasible case (use a hand-checked small instance when needed)")
    if not objective_anchor:
        blockers.append("No feasible case with an independently calculated expected objective")
    if uncovered:
        blockers.append("Requirements without a passing rejection test: " + ", ".join(uncovered))
    if graph_evaluate is not None and not graph_checked:
        blockers.append("No graph comparison was executed")
    return {
        "checks_passed": all(r["passed"] for r in results) and not blockers,
        "scope": "Declared metadata and executable examples; not a proof of formulation equivalence or GEAR support",
        "variable_counts": domains,
        "cases": results,
        "uncovered_requirements": uncovered,
        "blockers": blockers,
        "graph_cases_checked": graph_checked,
        "graph_comparison": "requested" if graph_evaluate is not None else "not_requested",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--evaluator", type=Path, required=True,
                        help="Task module defining evaluate(instance, candidate)")
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--instance", type=Path)
    parser.add_argument("--graph-evaluator", type=Path,
                        help="Optional independent adapter evaluating the tensor graph")
    parser.add_argument("--objective-tolerance", type=float, default=1e-9)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = check(json.loads(args.model.read_text()), json.loads(args.cases.read_text()),
                       load_evaluator(args.evaluator, "original_model_check"),
                       json.loads(args.instance.read_text()) if args.instance else None,
                       load_evaluator(args.graph_evaluator, "graph_model_check") if args.graph_evaluator else None,
                       args.objective_tolerance)
    except Exception as error:
        report = {"checks_passed": False, "errors": [f"{type(error).__name__}: {error}"]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["checks_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
