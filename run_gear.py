#!/usr/bin/env python3
"""Start an agent run: understand -> formulate -> validate -> select backend -> solve."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
EXAMPLE = ("Minimize (x0 - 1)^2 + (x1 - 0.5)^2 subject to x0 + x1 <= 1, "
           "with both variables in [-2, 2]. Use CPU and a 30-second solve budget.")


def build_prompt(problem, model_only=False, backend="auto"):
    preference = {
        "auto": "Backend preference: auto. Respect an explicit solver request in the problem; otherwise choose by structure: sparse LP/MILP, routing, or GEAR for bounded nonconvex models.",
        "gear": "Backend preference: GEAR. Inspect native support and mathematically equivalent encodings, including binary equalities when tractable; preserve original domains and verify decoded points.",
        "highs": "Backend preference: HiGHS. Preserve sparse LP/MILP structure and original variable domains; report a concrete incompatibility rather than silently changing the model.",
        "routing": "Backend preference: routing/CP-SAT. Preserve pairing, connectivity, timing and load semantics; check original floating-point constraints after any search-model scaling.",
    }[backend]
    if model_only:
        next_step = (
            "Model-only task: finish with the formulation, executable semantic checks, unresolved "
            "questions and a representation/size plan. Do not compile, solve or install solver dependencies.\n"
        )
    else:
        next_step = (
            "After validating the original model, inspect this checkout's actual capabilities and model size. "
            "Read references/solver-selection.md in the skill and distinguish native support, equivalent encodings "
            "and observed performance. Build sparse constraints, a route model or a GEAR graph as appropriate. "
            "For GEAR, compare the float64 graph with the independent evaluator using --graph-evaluator. "
            "Solve with the selected backend, decode and independently check the original solution; use "
            "scripts/verify_candidate.py to recompute its objective, violations and any justified original-model gap. "
            "If unsupported, deliver the complete model and concrete gaps without silently solving a relaxation.\n"
        )
    return (
        "Use the built-in $gear skill at .agents/skills/gear/SKILL.md in this GEAR checkout.\n"
        "First read the problem's sources, schemas, checker and small instance when available. "
        "Separate data from decisions; preserve units, index sets, continuous/integer/binary domains, "
        "all constraints, shared scenario decisions and required output semantics.\n"
        "Save formulation.md and model.json with source-linked requirements and bound provenance. "
        "Implement an independent original-model evaluator and hand-checked feasible/objective and "
        "rejection cases. Run the skill's scripts/check_model.py and retain model-checks.json. "
        "Do not silently relax the problem or invent missing information.\n"
        + preference + "\n" + next_step
        + "For GEAR, use the standalone solver in this checkout unless the problem explicitly requests "
        "the alpha-beta-CROWN integration. Reuse a compatible environment when available.\n"
        "Keep task artifacts in a task output directory. For an observed solve, also retain the "
        "variable/output mapping, solver representation, effective settings, raw result JSON and log. "
        "Report the original-model check, objective, tolerance and violations; include a dual bound and "
        "recomputed gap only when a usable bound is available. Retain a checked feasible fallback when possible. "
        "Ask only for genuinely missing information that changes the problem.\n\n"
        "User's problem:\n" + problem
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("problem", nargs="?", default=EXAMPLE,
                        help="Natural-language or mathematical problem; defaults to a small example.")
    parser.add_argument("--print-prompt", action="store_true",
                        help="Print the prepared task without starting an agent.")
    parser.add_argument("--model-only", action="store_true",
                        help="Understand, formulate and validate without compiling or solving.")
    parser.add_argument("--backend", choices=("auto", "gear", "highs", "routing"), default="auto",
                        help="Agent's solver preference; auto selects after validating the original model.")
    args = parser.parse_args()
    if not args.problem.strip():
        parser.error("Provide a problem description, formulation or source to investigate.")
    prompt = build_prompt(args.problem, args.model_only, args.backend)
    if args.print_prompt:
        print(prompt)
        return 0
    codex = shutil.which("codex")
    if codex is None:
        parser.exit(1, "Codex CLI is required. Install it and sign in, then rerun this command.\n")
    return subprocess.run([codex, "exec", "--cd", str(ROOT), "-"],
                          input=prompt, text=True).returncode


if __name__ == "__main__":
    sys.exit(main())
