#!/usr/bin/env python3
"""Run a FrontierOR research baseline and optionally its original checker."""
import argparse
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".agents/skills/gear/scripts"))
from verify_candidate import compare_bound

PROBLEMS = ("hoffman1993", "barnhart2000", "fischetti1998", "bodur2017", "cordeau2006", "nagy2015")


def run(problem, data, deadline, backend, output_dir, device):
    if backend == "gear":
        if problem != "hoffman1993":
            raise ValueError("The checked GEAR binary encoding example currently implements SPP only")
        from binary import solve_spp
        return solve_spp(data, deadline, output_dir, device)
    if problem in ("cordeau2006", "nagy2015"):
        if backend not in ("auto", "routing"):
            raise ValueError("Select routing or auto for this route baseline")
        from routing import solve_darp, solve_vrp
        return (solve_darp if problem == "cordeau2006" else solve_vrp)(data, deadline)
    if backend not in ("auto", "highs"):
        raise ValueError("Select highs or auto for this linear baseline")
    from linear import solve_facilities, solve_flow, solve_op, solve_spp
    return {"hoffman1993": solve_spp, "barnhart2000": solve_flow,
            "fischetti1998": solve_op, "bodur2017": solve_facilities}[problem](data, deadline)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", required=True, choices=PROBLEMS)
    parser.add_argument("--instance", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="Candidate solution JSON; sibling directory holds evidence")
    parser.add_argument("--time-limit", type=float, default=60, help="Soft research-run budget, including model construction")
    parser.add_argument("--backend", choices=("auto", "highs", "gear", "routing"), default="auto")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="GEAR device")
    parser.add_argument("--checker", type=Path, help="Original feasibility_check.py; strongly recommended")
    parser.add_argument("--gap-tolerance", type=float, default=1e-4)
    args = parser.parse_args()
    if not math.isfinite(args.time_limit) or args.time_limit <= 0:
        parser.error("--time-limit must be finite and positive")
    if not math.isfinite(args.gap_tolerance) or args.gap_tolerance < 0:
        parser.error("--gap-tolerance must be finite and nonnegative")
    start = time.monotonic()
    artifacts = args.output.parent / (args.output.stem + "-artifacts")
    artifacts.mkdir(parents=True, exist_ok=True)
    stats, code = {}, 1
    try:
        raw = args.instance.read_bytes()
        solution, stats = run(args.problem, json.loads(raw), start + args.time_limit,
                              args.backend, artifacts, args.device)
        stats["instance_sha256"] = hashlib.sha256(raw).hexdigest()
        stats["solver_reported_optimal"] = stats.pop("optimal", False) or stats.get("solver_reported_optimal", False)
        stats["original_checker_accepted"] = None
        if solution is not None:
            args.output.write_text(json.dumps(solution, allow_nan=False) + "\n")
            stats["objective"] = solution["objective_value"]
            code = 0
            if args.checker is not None:
                (artifacts / "original-check.json").unlink(missing_ok=True)
                checked = subprocess.run([sys.executable, str(args.checker.resolve()),
                                          "--instance_path", str(args.instance.resolve()),
                                          "--solution_path", str(args.output.resolve()),
                                          "--result_path", str((artifacts / "original-check.json").resolve())],
                                         capture_output=True, text=True, timeout=max(1, start + args.time_limit - time.monotonic()))
                (artifacts / "checker.log").write_text(checked.stdout + checked.stderr)
                checked.check_returncode()
                check = json.loads((artifacts / "original-check.json").read_text())
                stats["checker_sha256"] = hashlib.sha256(args.checker.read_bytes()).hexdigest()
                stats["original_checker_accepted"] = check.get("feasible") is True
                code = 0 if stats["original_checker_accepted"] else 1
            stats.update(compare_bound(solution["objective_value"], stats["original_checker_accepted"],
                                       stats.get("bound"), stats.get("sense", "min"), stats.get("bound_relation", "equivalent")))
        stats["optimal_within_gap_tolerance"] = bool(stats.get("bound_comparison_valid")
                                                     and stats["gap_rel"] <= args.gap_tolerance)
    except Exception as error:
        stats["error"] = f"{type(error).__name__}: {error}"
        code = 1
    stats.update(problem=args.problem, elapsed_seconds=time.monotonic() - start,
                 requested_seconds=args.time_limit, gap_tolerance=args.gap_tolerance,
                 scope="Research baseline; checker acceptance and solver status are separate evidence")
    stats["versions"] = {"python": sys.version.split()[0]}
    for package in ("numpy", "scipy", "ortools", "torch"):
        try:
            stats["versions"][package] = version(package)
        except PackageNotFoundError:
            pass
    # JSON has no Infinity/NaN; the raw solver artifact retains its own representation.
    for key, value in list(stats.items()):
        if isinstance(value, float) and not math.isfinite(value):
            stats[key] = None
    (artifacts / "summary.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    print(json.dumps(stats, indent=2, allow_nan=False))
    return code


if __name__ == "__main__":
    sys.exit(main())
