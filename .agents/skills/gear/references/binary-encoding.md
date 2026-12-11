# Equivalent binary equalities with GEAR

Use this route for a small binary model when GEAR is explicitly requested or an encoding comparison is useful. Keep native sparse MILP as the baseline for a linear model. The released standalone `vtype` path rejects discrete coordinates, but that does not rule out an equivalent continuous formulation.

## Preserve the original binary semantics

For each original binary decision `b`, impose **both**:

```text
0 <= b <= 1
b - b*b = 0
```

The roots are exactly zero and one. Keep the original variable domain `binary` and integrality requirement in `model.json`; document this as the solver encoding. The polynomial is an equality constraint, not an objective penalty. Dropping it gives a continuous relaxation. An arbitrary bounded integer variable requires another justified representation; do not apply this binary identity to it.

Express each scalar residual as `v - v*v` in this frozen standalone checkout. The spelling `v*(1-v)` introduces `rsub.Scalar`, which its direct export table rejects. They are mathematically equivalent, but graph compatibility depends on actual exported operators. Recheck the selected version.

For standalone GEAR, add every polynomial output to `eq`, with the original coverage/equality outputs also retained and all original inequality rows in `le`. Do not pass `vtype=binary` and assume that the polynomial has enabled the unfinished native integer entry. Preserve packing order and original IDs.

Graph/original checks must use the documented mapping: a polynomial residual `b-b*b` is not numerically equal to distance from the nearest integer. Compare original-unit objective/residual outputs where they are unchanged, and separately test the transformed requirement's truth and its equivalence conditions. Do not label a comparison of different residual scales as a graph error, or normalize away a genuine violation. Retain the fractional-cover counterexample as a rejection case.

## Tolerances, decoding and bounds

With a positive equality tolerance, near-binary points become admissible. A point accepted by the encoded solver may fail the original discrete model. Keep the raw result, decode the candidate, snap binary coordinates when appropriate, and then independently recompute **every** original constraint and objective. Snapping alone is not a feasibility repair; it can damage coverage, capacities or continuous couplings. If a repair is needed, check that repaired point separately.

For minimization, a certified lower bound on an equivalent formulation or a relaxation remains a lower bound on the original optimum, provided the original feasible set is contained in the bound model and the objective sense, scale and offsets are preserved. Use the checked decoded objective as the primal value and recalculate the gap. For maximization use a certified upper bound with the same containment/objective conditions. An inner approximation, a penalty formulation or an unverified transformation does not establish this bound relation.

From the repository root, run `python3 .agents/skills/gear/scripts/verify_candidate.py model.json --instance instance.json --candidate decoded.json --evaluator original_check.py --bound D --bound-relation relaxation --output candidate-checks.json`, replacing `D` with the observed numeric bound. The tool checks the candidate, bound orientation and recomputed gap using the declared relation; it does not prove equivalence or validate the solver's bound certificate. Keep the derivation and solver receipt with it. No finite bound means no finite gap.

## Observed scope

The CPU probe of upstream `hoffman1993` tiny (25 binary decisions, 30 coverage rows, no base rows) returned a decoded objective of 16 accepted by the upstream checker; the GEAR bound was approximately 15.99999974. A six-variable fractional-cover counterexample was also solved with the binary equalities retained. These are small-instance feasibility and gap observations; the other five families have not been validated with this GEAR encoding.

Use the [reproducible SPP runner](../../../../examples/frontieror/README.md) to test the chosen commit/environment. Compare with its HiGHS route using the same instance and original checker. A binary encoding adds nonconvex constraints and can be much slower than a native MILP model. Record failures and resource limits rather than silently switching models.
