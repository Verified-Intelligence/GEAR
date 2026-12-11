# Understand and validate the problem before choosing a solver

Use this stage for a new natural-language description, paper, benchmark or instance schema. The output is a solver-independent model of the **original problem**, including discrete decisions. An unsupported GEAR feature is a later capability finding; it is not a reason to simplify the mathematics.

## Recover the problem's contract

Read the supplied statement, instance schema, solution schema, checker and a small instance when available. Record source URLs/paths, versions or hashes for downloaded artifacts. A paper's general formulation may differ from the benchmark's instantiated contract. Check executable behavior against the statement; record discrepancies instead of silently choosing one. Missing private data does not prevent a family-level formulation, but it prevents claims about those instances.

Write `formulation.md`, with:

- **Sets and data:** index domains and external IDs, dimensions, units, constant versus decision-dependent quantities. Distances between fixed coordinates are data, not nonlinear decision expressions. Preserve parallel arc IDs and depot conventions.
- **Decisions:** variable names, meanings, domains (`continuous`, `integer`, `binary`), index sets, and bounds with their derivations. A bounded integer variable remains integer. Leave genuinely unknown bounds/questions explicit; do not invent them to fit a solver.
- **Objective:** original direction, units, offsets, probability weights, and whether costs occur once or per scenario/route. Distinguish penalty/loss from reward and per-unit cost from total cost.
- **Requirements:** one stable ID per independently meaningful constraint family, its source, quantified expression, and implementation location. Include global requirements such as connectedness, same-vehicle service, precedence, nonanticipativity, exact cover and output consistency, not just local row equations.
- **Information and output:** which decisions are shared across scenarios, which adapt, and how a mathematical solution becomes the required external solution. Preserve optional side constraints. State unresolved ambiguities and assumptions with evidence.

Use a requirement-to-code/test table to find omissions. Derive big-M values from valid bounds, specify indicator direction, and explain equivalence of eliminations or transformations. A penalty, relaxation, discretization or added finite box is a **different model** unless equivalence is established. Keep any requested approximation separately named, with its decoder and original-model checks.

## Make semantics executable

Implement `original_check.py` with `evaluate(instance, candidate)`. It returns:

```python
{"objective": 3.0,
 "violations": {"coverage": 0.0, "capacity": 0.0, "integrality": 0.0}}
```

Use original decision/solution coordinates. Recompute quantities directly from the input data and candidate; do not call the compiled solver graph or trust the candidate's claimed objective. For each requirement return a **nonnegative maximum violation**: `max(0, g)` for inequalities, `abs(h)` for equalities, distance to the nearest integer for integrality, and a positive value for a logical/structural failure. Include variable bounds and validate shapes/IDs. Avoid summing unrelated units into one residual. Preserve sparse incidence lists, scenario blocks and route structure.

Build `cases.json` with independently calculated expectations:

1. A hand-checked feasible candidate and its objective, including offsets/weights.
2. Rejection cases targeting each nontrivial requirement family, including bounds and discrete domains. Prefer a mutation of a valid candidate that isolates one semantic mistake; name all violations if they overlap.
3. Boundary and indexing cases relevant to the problem: exact capacity, zero demand, empty optional sets, repeated/missing IDs, first/last depot, optional side rows.
4. For encoded models, test encode/decode round trips and independently recompute the decoded objective and requirements. A round trip alone cannot establish that a route is connected or a constraint is complete.

Construct a smaller instance of the same family when an original feasible witness is unavailable. Keep that fixture separate from the actual instance; passing it establishes a check, not actual-instance feasibility. For a proven empty feasible set or an untestable redundant requirement, retain the explanation/proof and explicitly report incomplete example coverage; do not manufacture a passing test or treat incomplete coverage as infeasibility.

## Run the reusable check tool

Save a `model.json` alongside the evaluator/cases. Its compact metadata records source IDs, the objective, variable groups and requirement IDs; it is **not an algebra parser or a solver input language**. Use [the small exact-cover example](../assets/modeling-example/model.json) as the field template and adapt every element to the user's problem. `size` is the instantiated coordinate count; `indices` states the quantifier. Bounds may be numbers, readable expressions, or `null` with an explanation in `bounds_source`; unknown information belongs in `unresolved`. Record assumptions separately from unanswered questions.

From the repository root, the included example runs without Torch or a solver:

```bash
python3 .agents/skills/gear/scripts/check_model.py \
  .agents/skills/gear/assets/modeling-example/model.json \
  --instance .agents/skills/gear/assets/modeling-example/instance.json \
  --evaluator .agents/skills/gear/assets/modeling-example/original_check.py \
  --cases .agents/skills/gear/assets/modeling-example/cases.json \
  --output outputs/modeling-example/model-checks.json
```

For the user's model, replace those paths with its task artifacts. The evaluator defines `evaluate(instance, candidate)`; each case has `id`, `candidate`, and `expect` (`feasible`, optional hand-calculated `objective`, and exact `violated` IDs for an infeasible case). A case may supply its own `instance` instead of `--instance`. Requirement tolerances default to `1e-7`; set a documented `tolerance` per requirement when its units/checker require another value. The objective comparison defaults to `1e-9` absolute/relative tolerance.

The tool exits nonzero for malformed metadata, failed cases, untested rejection families, unanswered questions or a missing feasible objective anchor. Its JSON report retains the failures. Never edit expected values solely to make the tool pass: resolve them against the source and independent calculations. A passing report checks the declared metadata and supplied examples; it cannot discover an omitted source requirement or prove full formulation equivalence.

## Only then choose the computational representation

Record `capabilities.md` **after** the original model and semantic checks:

| Question | Required evidence |
| --- | --- |
| What mathematical structure is actually present? | Domain counts; LP/MILP/NLP/MINLP or structural model; distinguish constant calculations from decision nonlinearities. |
| How large is an instantiated model? | Variable/row counts, nonzero counts, scenario/route blocks. Estimate storage and batch effects before constructing a dense tensor. |
| Does this checkout accept every feature? | Inspect its API implementation; run a minimal compile probe for uncertain operators/domains. A parameter in a signature is not implementation evidence. |
| What representation preserves the model? | Sparse linear rows, structured constraints, a smooth bounded computation graph, or a justified decomposition. Record packing order, output/residual indices and a decoder. |
| What is missing? | Separate missing data/semantics, encoding/operator support, discrete/global solver capability, scale/performance and deployment/runtime limits. Give concrete evidence and the next smallest experiment. |

Do not force a large sparse MILP into a dense nonlinear tensor. Do not add `round`, relaxed binaries or a generic penalty to hide an unsupported discrete domain. Native domain support, a mathematically equivalent encoding and practical performance are separate findings: see [solver selection](solver-selection.md) and [binary equalities](binary-encoding.md). The public standalone release rejects integer/binary `vtype`; recheck the chosen commit. No solver failure proves that the mathematical problem is infeasible.

For supported bounded continuous models, continue with [the PyTorch walkthrough](modeling.md) and the selected API reference. Add `--graph-evaluator graph_check.py` to the check tool: implement the same `evaluate` interface using the actual tensor graph and output mapping, then compare objectives and per-family violations with the independent original evaluator on feasible and invalid cases. A case outside an operator's admitted domain may use `"graph": false` with a nonempty `graph_skip_reason`; report skipped probes. Keep integrality checks in the original evaluator even if a graph represents only a relaxation.

For an unsupported original model, deliver its formulation, executable checks and evidence-backed capability gaps. Do not present a continuous relaxation's certificate as a certificate for the discrete problem. A `--model-only` request ends after formulation and checks, with a representation plan; it does not need a solver run or environment installation.
