#!/usr/bin/env python3
"""Start an agent run: problem formulation -> PyTorch graph -> GEAR solution."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
EXAMPLE = ("Minimize (x0 - 1)^2 + (x1 - 0.5)^2 subject to x0 + x1 <= 1, "
           "with both variables in [-2, 2]. Use CPU and a 30-second solve budget.")


def build_prompt(problem):
    return (
        "Use the built-in $gear skill at .agents/skills/gear/SKILL.md in this GEAR checkout.\n"
        "Complete the full workflow: formulate the objective, variable bounds and constraints; "
        "implement the user's problem as a float64 PyTorch computation graph; "
        "compile and solve it with GEAR; and re-evaluate the original model's feasibility.\n"
        "Use the standalone solver in this checkout unless the problem explicitly requests "
        "the alpha-beta-CROWN integration. Reuse a compatible environment when available.\n"
        "Save the mathematical formulation and output-index mapping, model/run script, "
        "a readable computation graph, result JSON and solver log under a task output directory. "
        "Report the point, primal and certified dual bounds, relative gap, tolerance and violations. "
        "Ask for genuinely missing bounds or constraints rather than inventing them.\n\n"
        "User's problem:\n" + problem
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("problem", nargs="?", default=EXAMPLE,
                        help="Natural-language or mathematical problem; defaults to a small example.")
    parser.add_argument("--print-prompt", action="store_true",
                        help="Print the prepared task without starting an agent.")
    args = parser.parse_args()
    if not args.problem.strip():
        parser.error("Describe an objective, finite variable bounds and constraints.")
    prompt = build_prompt(args.problem)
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
