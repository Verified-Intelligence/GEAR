---
name: gear
description: Formulate and validate optimization problems from descriptions, schemas and instances while preserving domains and constraints. Select GEAR, sparse LP/MILP or routing methods; support equivalent binary encodings and check decoded solutions against original requirements and bounds.
---

# GEAR

Understand and validate the user's actual optimization problem before choosing its computational representation. GEAR uses linear bound propagation and input branch-and-bound for bounded continuous nonlinear programs; this skill can also formulate other problem classes and diagnose what the chosen checkout lacks. A good local solution alone is not a global certificate.

This skill is part of the GEAR codebase at `.agents/skills/gear/`. Start from the user's problem rather than the bundled smoke example. The workflow is **understand -> formulate -> validate -> choose a representation -> solve**. For a new problem, read [formulation and executable checks](references/formulation.md) first. For FrontierOR tasks, also read [the semantic review cases](references/frontieror.md).

## Understand -> formulate -> validate

1. **Understand.** Read the statement, schemas, checker and small instance when available. Separate data from decisions; identify index sets, units, information stages and required output. Resolve source conflicts with evidence. Ask only for genuinely missing information that changes the problem; continue independent work while waiting.
2. **Formulate the original problem.** Save `formulation.md` and `model.json`: named continuous/integer/binary variables, bound provenance, original objective and a source-linked requirement ledger with full quantifiers. Preserve exact cover, connectivity, precedence, shared decisions and optional side constraints. Mark assumptions and unresolved questions. Do not relax the model to fit GEAR.
3. **Validate semantics.** Implement an independent original-model evaluator and hand-checked feasible/objective and rejection cases. Run `scripts/check_model.py` as documented in the formulation reference, saving `model-checks.json`. Reconcile failures with the sources. Record any incomplete coverage honestly; a passing test set is not a proof that no requirement was omitted.

For `--model-only` or an explicit formulation request, deliver those artifacts and a representation plan without starting a solve. Otherwise continue autonomously after validation; no routine user approval is required.

## Select a representation -> solve

4. **Select a backend with evidence.** Read [solver selection](references/solver-selection.md). Respect an explicit backend; in `auto`, inspect domains, structure, sparsity and resources before choosing sparse LP/MILP, routing or GEAR. Write `capabilities.md` distinguishing native support, equivalent representations and observed performance. For a small binary model with a GEAR request, read [equivalent binary equalities](references/binary-encoding.md). Keep an unsupported model intact and report concrete gaps. A relaxed solve is a separate experiment only when requested.
5. **Build the selected representation.** Preserve sparse rows, structured routes or a GEAR graph as appropriate, with packing/output mapping and decoder. On the GEAR route, read [the PyTorch walkthrough](references/modeling.md), implement float64 batched objective/residual outputs, and compare the graph against the independent evaluator with `--graph-evaluator`. Let GEAR build its graph; no user-authored ONNX or VNNLIB is needed. Save the actual exported graph; in standalone use `compiled.original.exported().graph_module.graph`. Label a separate inspection graph as such.
6. **Solve and check the decoded candidate.** Run the chosen backend within the requested budget, retaining a feasible fallback when available. Save effective settings, representation, raw result and log. Independently evaluate the decoded or repaired point on the original model; use `scripts/verify_candidate.py` to check violations and recompute a gap against an equivalent/relaxation bound when justified. Preserve raw and decoded results separately. Report bounds only when available; a heuristic's candidate does not supply a global certificate. Prepared code without an observed run is not a completed solve.

## Choose the GEAR API from the checkout

Respect an existing environment or an explicit repository choice. Inspect the checked-out code before writing imports; two different APIs use the name `gear`.

| Checkout / task | API | Read next |
| --- | --- | --- |
| `Verified-Intelligence/GEAR`, with `solver/complete_verifier/gear/compile.py`; paper benchmarks or the standalone release | `import gear as gr`, then `gr.compile` and `gr.solve` | [Standalone GEAR](references/standalone.md) |
| `Verified-Intelligence/alpha-beta-CROWN`, with `complete_verifier/gear/solver.py` defining `GEARSolver`; integrated verifier workflows | `GEARSolver.minimize()` / `.maximize()` | [Integrated GEAR](references/abcrown.md) |

For a new task without a repository preference, use the alpha-beta-CROWN integration for a new PyTorch model, and the standalone GEAR repository for the published benchmark artifacts. Do not migrate a working checkout just to follow that default. Read only the reference for the selected API.

Record the repository commit, interpreter, PyTorch version and imported module paths. Do not install an unrelated PyPI package named `gear`, or put both checkouts' `gear` directories on the same `PYTHONPATH`. Use the selected checkout's dependency instructions; the standalone release and the integration have different PyTorch requirements.

## Encode a supported continuous problem

- Establish objective direction, every variable's finite lower and upper bound, nonlinear inequalities, equalities and requested tolerances. Ask for missing bounds only when they cannot be derived from the original model. Inventing a box changes the problem. Do not discard integer or structural requirements when a solver cannot enforce them.
- Express the model as a vectorized `torch.nn.Module`: input shape `[batch, n]`, output shape `[batch, m]`. Keep tensor operations in PyTorch, without NumPy conversion, `.item()`, or data-dependent Python branching inside `forward`.
- Build and evaluate the model and constraint tensors in float64. Check the admitted domain of `log`, `sqrt`, division and powers over the entire box. Re-express unsupported operations only with an equivalent supported formulation; report a modeling limitation rather than quietly approximating the problem.
- Write each inequality as a residual `g_i(x) <= 0`, with the objective in a separate output. The standalone API assigns output indices through `objective`, `le`, and `eq`. The integrated API instead takes a **property whose complement is the feasible region**: for `g_1 <= 0 AND g_2 <= 0`, use the property `(y[1] > 0) | (y[2] > 0)`. Passing an AND of violation tests is not the same problem. Follow the selected reference for equalities and exact constraint constants.
- Evaluate the original objective and residuals at a known point before solving when one is available. Preserve the original formulation for the final feasibility check, including any eliminated variables or objective offsets.

## Interpret GEAR results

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
