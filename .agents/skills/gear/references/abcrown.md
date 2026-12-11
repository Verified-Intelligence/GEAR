# GEAR integrated into alpha-beta-CROWN

Use this reference for [`complete_verifier/gear`](https://github.com/Verified-Intelligence/alpha-beta-CROWN/tree/main/complete_verifier/gear) and `GEARSolver`. This API was included in the public 0.8.1 release. Check the actual checkout's [solver](https://github.com/Verified-Intelligence/alpha-beta-CROWN/blob/main/complete_verifier/gear/solver.py) and [example](https://github.com/Verified-Intelligence/alpha-beta-CROWN/blob/main/complete_verifier/gear/example.py) when working with a later revision.

## Environment and smoke check

The 0.8.1 project specifies Python 3.11 and PyTorch 2.11.0. Use its own [installation instructions](https://github.com/Verified-Intelligence/alpha-beta-CROWN#installation-and-setup); do not reuse the standalone release's dependency pins. For a fresh CPU environment:

```bash
git clone --recursive https://github.com/Verified-Intelligence/alpha-beta-CROWN.git
cd alpha-beta-CROWN
uv sync --extra cpu
uv run --extra cpu python -m complete_verifier.gear.example
```

For an existing checkout, initialize its pinned submodules with `git submodule update --init --recursive` if needed. Select a CUDA extra supported by the host driver from the checked-out README when using a GPU. Reuse an existing compatible environment rather than replacing it.

The skill's [integrated example](../scripts/abcrown_example.py) additionally re-evaluates the original constraints and reports a JSON summary. From the alpha-beta-CROWN repository root:

```bash
PYTHONPATH="$PWD" OMP_NUM_THREADS=1 uv run --extra cpu python /absolute/path/to/gear/scripts/abcrown_example.py --device cpu --time-limit 30
```

The example's optimum is `0.125` at `(0.75, 0.25)`. It is a smoke check, not a generic runner for arbitrary models.

## Model and constraint semantics

```python
import torch
from complete_verifier import ConfigBuilder, IOConstraints, input_vars, output_vars
from complete_verifier.gear.solver import GEARSolver

torch.set_default_dtype(torch.float64)

class Problem(torch.nn.Module):
    def forward(self, x):
        return torch.stack(((x[:, 0] - 1)**2 + (x[:, 1] - 0.5)**2,
                            x[:, 0] + x[:, 1] - 1), dim=1)

x, y = input_vars(2), output_vars(2)
constraints = IOConstraints(
    input_vars=x, output_vars=y,
    input_constraint=(x >= -2.) & (x <= 2.),
    output_constraint=y[1] > 0,  # property; the feasible region is y[1] <= 0
)
config = (ConfigBuilder.from_defaults()
          .set("general/device", "cuda")
          .set("bab/override_timeout", 180.0))
result = GEARSolver(Problem(), x, y, config=config).minimize(y[0], constraints)
print(result.status, result.primal_value, result.stats["dual_bound"], result.x_best)
```

The `output_constraint` is a verification property. Optimization searches its complement:

| Desired feasible region | Property passed as `output_constraint` |
| --- | --- |
| `g1(x) <= 0` | `y[1] > 0` |
| `g1(x) <= 0 AND g2(x) <= 0` | `(y[1] > 0) | (y[2] > 0)` |

Pass a **single strict comparison or an OR of strict comparisons**, forming one conjunction of feasible inequalities after negation. A property that ANDs violation comparisons describes a different region and is rejected by this GEAR adapter. It accepts one input box and one conjunction; do not split or discard user constraints to get around the validation.

For an equality `h(x) = 0`, represent its admitted feasibility tolerance explicitly as two residual outputs, `h(x)-tol` and `-h(x)-tol`, and OR their positive violation tests with the others. Check the original equality afterward against the intended tolerance. The adapter builds expression-based output rows in float32 even when PyTorch's default dtype is float64; express residuals in the float64 model and compare them with zero to avoid rounding a nonzero comparison threshold, or construct an explicit float64 `VerificationSpec` for exact row constants.

Optional linear input rows use the constructor argument `input_linear_constraints=(A, b)` with `A @ x.flatten() <= b`. The objective must be a scalar linear expression of output variables; represent a nonlinear objective inside `forward` and select its output. Call `.maximize(y[0], constraints)` for maximization. Use the explicit `GEARSolver` class; the generic `ABCrownSolver` optimization entry does not select this subclass for you.

GEAR loads its schema and `gear.yaml`, then applies config leaves that differ from the base verifier defaults. Setting a leaf to the verifier's own default cannot override a different value in `gear.yaml` through this adapter, because it looks unset; inspect effective configuration when that distinction matters. `return_bound_history=True` is unsupported.

## Results and original-model checking

The result fields are `status`, `success`, `primal_value`, `x_best`, and `stats`. GEAR adds `stats['dual_bound']`, `gap`, `direction`, `elapsed`, `nodes` and `gear_status`. `stats['gap']` is an absolute gap; calculate a relative gap separately. There is no standalone `result.replay` field here.

When `x_best` exists, evaluate the original PyTorch model at `x_best.reshape(1, -1)` in float64. Check every input bound, linear row, inequality and equality, as well as the reported objective. A finite incumbent without a closed global gap is only feasible. For minimization the dual is a lower bound; for maximization it is an upper bound. `success` indicates an incumbent exists, not global optimality.

The integration is a different code path from the standalone paper release. Record its commit and effective configuration when comparing results; the existence of the integrated API alone does not reproduce the standalone 505-instance experiment.
