# Working with GEAR

For requests to understand, formulate, validate or solve an optimization problem, use
the repository's `gear` skill at `.agents/skills/gear/SKILL.md`. Follow the full
workflow: recover the original requirements, preserve variable domains, formulate
the model, and run independent semantic checks before choosing a computational
representation. Build a PyTorch graph and solve with GEAR when supported; report
concrete capability gaps otherwise. Never silently relax discrete constraints.
The skill is included in this checkout; no separate installation is required.

Put task-specific models, graph exports, results and logs in the task's output
directory. Keep the released solver and benchmark artifacts unchanged unless
the user asks to modify them. Use the existing compatible Python environment
when available; dependency instructions are in `solver/README.md`.

`python3 run_gear.py "<problem description>"` starts a Codex CLI run in this
repository with that workflow and the supplied problem. `--model-only` stops after
formulation, executable checks and a representation plan. `--print-prompt` prints
the task without starting an agent.
