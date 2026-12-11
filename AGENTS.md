# Working with GEAR

For requests to understand, formulate, validate or solve an optimization problem, use
the repository's `gear` skill at `.agents/skills/gear/SKILL.md`. Follow the full
workflow: recover the original requirements, preserve variable domains, formulate
the model, and run independent semantic checks before choosing a computational
representation. Respect an explicit backend; otherwise select GEAR, sparse
LP/MILP or routing by model structure. Distinguish native support, equivalent
encodings and observed performance. Check decoded candidates and recompute any
gap against the original objective. Never silently relax discrete constraints.
The skill is included in this checkout; no separate installation is required.

Put task-specific models, graph exports, results and logs in the task's output
directory. Keep the released solver and benchmark artifacts unchanged unless
the user asks to modify them. Use the existing compatible Python environment
when available; dependency instructions are in `solver/README.md`.

`python3 run_gear.py "<problem description>"` starts a Codex CLI run in this
repository with that workflow and the supplied problem. `--model-only` stops after
formulation, executable checks and a representation plan. `--print-prompt` prints
the task without starting an agent.
`--backend auto|gear|highs|routing` sets the solver preference. Reproducible
six-family research probes are documented in `examples/frontieror/README.md`.
