# Select a representation and solver after validating the original model

Respect an explicit solver request. In `auto` mode, choose from the actual structure and budget, not the problem's title or the presence of a PyTorch implementation. A computation graph is one representation; sparse linear rows and structured routes are others.

| Original structure | First route to investigate | Checks that affect the choice |
| --- | --- | --- |
| Sparse LP or MILP | HiGHS through SciPy/highspy; another explicitly requested compatible solver | Preserve continuous/integer/binary domains and sparse incidence; include all side rows. |
| Routing with pairing, time windows or shared loads | Structured route search or CP-SAT/MILP with explicit connectivity and resource constraints | A standard routing example does not automatically implement ride-time bounds or mixed cargo semantics. |
| Finite-scenario stochastic MILP | Sparse extensive form; investigate scenario LP/Benders decomposition at scale | Opening decisions are shared; recourse is scenario-specific. Fixed decisions can leave an LP that should use an LP solver. |
| Bounded continuous nonconvex problem | GEAR using the selected checkout's API | Check operators, domains, finite bounds, graph/original agreement and batch storage. |
| Small binary model with an explicit GEAR request or comparison goal | [Equivalent binary equalities](binary-encoding.md), when tractable | Mathematical expressibility, native support and observed performance are separate findings. |

Do not discretize arbitrary real data to satisfy an integer-only solver without documenting the changed search model. Routing time/cost scaling can restrict feasible routes or change their ranking. Reconstruct and check the original floating-point schedule and objective; an optimum of a scaled model is not automatically an optimum of the original.

## Evidence for a choice

In `capabilities.md`, record the original domains and size/sparsity, the selected backend and reason, and three separate judgments:

1. **Native support:** inspected API/code and a compile or small environment probe when uncertain.
2. **Equivalent representation:** original-to-solver mapping, reverse mapping, conditions for equivalence and numerical tolerance effects. A relaxation has a different feasible region and must be labeled.
3. **Practical result:** observed candidate, original checker outcome, budget, memory/device conditions and bound/gap when available. A successful toy example supports a limited finding, not a whole problem family or private instances.

Use the chosen backend's own model facilities. Build a GEAR Torch graph only on the GEAR route. For a new task, implement the independent original evaluator and semantic cases before calling a solver. After decoding or repairing a candidate, use [verify_candidate.py](../scripts/verify_candidate.py) to recompute its original objective/violations and compare a usable bound. Keep the raw solver result separate.

## Feasible-first execution

When the goal is a good solution within a deadline, retain a checked feasible fallback before improvement search when the problem permits one. OP can use a feasible depot triangle; ODIMCF can reject all commodities; SCFLP can allocate from all open facilities when total capacity suffices; VRPDDP can serve an indivisible delivery and pickup sequentially on a dedicated route when each fits capacity. DARP needs a verified route and schedule; serving a request independently does not establish fleet feasibility.

Save the best **original-checker-accepted** candidate, not merely the latest solver iterate. Treat a timeout without a candidate as unknown, and a heuristic result as having no global bound unless a separate valid bound exists. For competition use, reserve time for decoding, original checks, serialization and process exit. The research examples' soft budgets are not a hard sandbox runtime guarantee.

A constructive DARP search may return no candidate even on a solvable small instance. When budget permits, try a structure-preserving CP-SAT/MILP formulation or another search strategy before declaring a practical support gap. An unsuccessful search is not an infeasibility certificate.

## Reproduce the practice probes

The repository includes runnable adapters for all six practice families and a separate SPP GEAR encoding. Read [examples/frontieror/README.md](../../../../examples/frontieror/README.md) for dependencies, data provenance, original-checker usage and exact commands. The adapters take a supplied instance and checker; they do not register teams, fetch private instances or submit solutions.
