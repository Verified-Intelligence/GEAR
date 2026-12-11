---
name: gear
description: Turn an optimization problem into a mathematical formulation, a PyTorch computation graph, and a certified GEAR solve. Use for bounded continuous nonlinear minimization or maximization, with the standalone GEAR solver or the GEARSolver integrated into alpha-beta-CROWN.
---

# GEAR

Turn the user's bounded continuous nonlinear program into a runnable model, execute it within the requested budget, and report the feasible point and certified bound separately. GEAR uses linear bound propagation and input branch-and-bound; a good local solution alone is not a global certificate.

This skill is part of the GEAR codebase at `.agents/skills/gear/`. Start from the user's problem rather than the bundled smoke example. The primary workflow is **problem -> computation graph -> solve**; read [the modeling walkthrough](references/modeling.md) when building a new problem.

## Problem -> computation graph -> solve

1. **Formulate.** Translate the user's description into named decision variables, finite bounds, objective direction, inequality residuals `g_i(x) <= 0`, and equality residuals `h_j(x) = 0`. Write a short mathematical formulation and an output-index table. Keep units, constants, and every user constraint. Ask only for information that changes the problem and is genuinely missing.
2. **Build the computation graph.** Implement `[f(x), g_1(x), ..., h_1(x), ...]` in a float64 `torch.nn.Module.forward` with a batch dimension. Each arithmetic operation becomes a graph operation; intermediate values can be reused. Check the output shape and each residual at a known test point. Let GEAR build its solver graph from this model; do not ask the user to export ONNX or write VNNLIB for a new PyTorch problem. Save readable graph text with its output-index mapping. In this checkout's standalone API, `compiled.original.exported().graph_module.graph` exposes the exported source graph after `gr.compile`; for other versions inspect their public graph facilities or label a separate inspection graph as such.
3. **Solve and verify.** Bind the box and output indices to the selected API, set the requested device and time limit, and execute GEAR. Save the model/run script, graph, effective settings, result JSON and log together. Re-evaluate the original objective, bounds and constraints at the returned point, then report `P`, `D`, the gap, tolerance and maximum violations. A prepared model without an observed run is not a completed solve.

## Choose the API from the checkout

Respect an existing environment or an explicit repository choice. Inspect the checked-out code before writing imports; two different APIs use the name `gear`.

| Checkout / task | API | Read next |
| --- | --- | --- |
| `Verified-Intelligence/GEAR`, with `solver/complete_verifier/gear/compile.py`; paper benchmarks or the standalone release | `import gear as gr`, then `gr.compile` and `gr.solve` | [Standalone GEAR](references/standalone.md) |
| `Verified-Intelligence/alpha-beta-CROWN`, with `complete_verifier/gear/solver.py` defining `GEARSolver`; integrated verifier workflows | `GEARSolver.minimize()` / `.maximize()` | [Integrated GEAR](references/abcrown.md) |

For a new task without a repository preference, use the alpha-beta-CROWN integration for a new PyTorch model, and the standalone GEAR repository for the published benchmark artifacts. Do not migrate a working checkout just to follow that default. Read only the reference for the selected API.

Record the repository commit, interpreter, PyTorch version and imported module paths. Do not install an unrelated PyPI package named `gear`, or put both checkouts' `gear` directories on the same `PYTHONPATH`. Use the selected checkout's dependency instructions; the standalone release and the integration have different PyTorch requirements.

## Formulate the actual problem

- Establish objective direction, every variable's finite lower and upper bound, nonlinear inequalities, equalities and requested tolerances. Ask for bounds when they are missing; inventing a box changes the optimization problem. This skill covers continuous bounded problems, not integer or unbounded optimization.
- Express the model as a vectorized `torch.nn.Module`: input shape `[batch, n]`, output shape `[batch, m]`. Keep tensor operations in PyTorch, without NumPy conversion, `.item()`, or data-dependent Python branching inside `forward`.
- Build and evaluate the model and constraint tensors in float64. Check the admitted domain of `log`, `sqrt`, division and powers over the entire box. Re-express unsupported operations only with an equivalent supported formulation; report a modeling limitation rather than quietly approximating the problem.
- Write each inequality as a residual `g_i(x) <= 0`, with the objective in a separate output. The standalone API assigns output indices through `objective`, `le`, and `eq`. The integrated API instead takes a **property whose complement is the feasible region**: for `g_1 <= 0 AND g_2 <= 0`, use the property `(y[1] > 0) | (y[2] > 0)`. Passing an AND of violation tests is not the same problem. Follow the selected reference for equalities and exact constraint constants.
- Evaluate the original objective and residuals at a known point before solving when one is available. Preserve the original formulation for the final feasibility check, including any eliminated variables or objective offsets.

## Run and interpret

Use the selected reference's small example to check a new environment. Then solve the user's model with an explicit device and time limit. CPU is sufficient for a smoke check; use CUDA when requested and available. Avoid launching the entire 505-instance suite for a single-problem request. Keep the model, effective options, command and log with the task's output artifacts.

For minimization, the feasible primal value `P` is an upper bound and the dual value `D` is a certified lower bound. For maximization, `P` is a feasible lower bound and `D` a certified upper bound. Report bounds in the original objective's sense. For finite bounds, calculate `abs(P-D) / max(1, abs(P), abs(D))` and check the configured stopping tolerance.

Solver feasibility is measured at the configured tolerance: an accepted incumbent can slightly violate an exact inequality, and its objective need not bound the optimum of the exactly feasible problem. Report the tolerance and actual violations. If a point satisfying the original inequalities without a positive residual is required, find and check it separately; label any postprocessed point and recompute its objective and gap while preserving the raw solver result.

| Result | Required interpretation |
| --- | --- |
| Standalone `Status.OPTIMAL`; integrated `status == "optimal"` | An incumbent and a closed global gap; check original-model feasibility before reporting success. |
| Standalone `Status.FEASIBLE`; integrated `status == "feasible"` | A feasible point is available; the global gap is still open. Report the bound and remaining gap. |
| Standalone `Status.INFEASIBLE`; integrated `status == "infeasible"` | The solver reports a proof of infeasibility for the modeled region. Verify the region and tolerances match the user's problem. |
| `NO_SOLUTION`, `infeasible_or_no_solution`, timeout, or an error | No conclusion of infeasibility follows. State what was found and why the run stopped. |

Use standalone `result.replay.ok` and its violations when an incumbent exists. For integrated results, independently re-evaluate `result.x_best` on the original model, checking all bounds and constraints; `result.success` only says a point was found. An infeasibility certificate naturally has no incumbent to replay. Handle missing or non-finite bounds explicitly instead of formatting them as a finite gap.

Deliver the model or script, exact run command, repository revision and effective settings (or the shipped configuration plus explicit overrides when no public configuration export exists), status and termination information available from that API, `P`, `D`, gap, candidate point, feasibility tolerance and maximum violations. Include runtime and the log location. If execution was not possible, distinguish prepared code from an observed result and identify the concrete missing dependency or data.

## Reproduction

The paper's 421/505 result refers to released runs and configurations in the standalone repository. Its default `gear-f0` / `f3` preset is not automatically the archived paper configuration. For reproduction, use the recorded command and effective configuration in the released logs, then re-score against the original models. Record hardware and wall-clock limits; do not transfer benchmark claims to another version without running the comparison. See the [standalone reference](references/standalone.md#benchmark-reproduction).
