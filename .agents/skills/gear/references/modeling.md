# From a problem to a computation graph and a solve

Use this walkthrough after [understanding and independently validating the original model](formulation.md) and checking that the chosen GEAR checkout supports it. Adapt the formulation and outputs to the user's actual task. The two API references cover their different constraint conventions. The Torch graph implements an already validated model; it should not decide which original constraints to keep.

## 1. Formulate the problem

For example, the user asks to minimize the distance from `(1, 0.5)`, while keeping `x0 + x1 <= 1`, with each variable between `-2` and `2`. The formulation is:

```text
minimize  f(x) = (x0 - 1)^2 + (x1 - 0.5)^2
subject to g1(x) = x0 + x1 - 1 <= 0
           -2 <= x0 <= 2
           -2 <= x1 <= 2
```

| Output index | Meaning | Role |
| --- | --- | --- |
| 0 | `(x0 - 1)^2 + (x1 - 0.5)^2` | Minimize |
| 1 | `x0 + x1 - 1` | Must be `<= 0` |

Represent an inequality `a(x) >= b(x)` as `b(x)-a(x) <= 0`. Represent an equality with an equality residual for standalone GEAR; follow the integrated reference's tolerance-aware construction for `GEARSolver`. Bounds belong to the input box. Do not introduce arbitrary finite bounds for an unbounded variable, or silently drop a constraint.

## 2. Build the computation graph

The model expresses operations on tensors, not a hand-built neural network:

```python
import torch

torch.set_default_dtype(torch.float64)

class Problem(torch.nn.Module):
    def forward(self, x):
        x0, x1 = x[:, 0:1], x[:, 1:2]
        d0, d1 = x0 - 1, x1 - 0.5
        objective = d0**2 + d1**2
        g1 = x0 + x1 - 1
        return torch.cat((objective, g1), dim=1)

model = Problem()
probe = torch.tensor([[0., 0.]], dtype=torch.float64)
assert torch.allclose(model(probe), torch.tensor([[1.25, -1.]]))
```

The first output follows `subtract -> square -> add`; the second follows `add -> subtract`. Both reuse the same input nodes. GEAR converts `forward` into its computational representation and applies its operator relaxations to that graph. It does not require an ONNX model or a manually authored VNNLIB specification for this workflow.

Keep all operations in PyTorch inside `forward`. Avoid `.item()`, NumPy, Python branching on tensor values, and unsupported operations. Check domains of logarithms, roots and quotients over the whole box. Do not replace an unsupported operation with an approximation while claiming to solve the original problem.

The standalone release's export table accepts `**2` in this example but rejects the separate `Tensor.square()` operator. If compilation rejects an operation, use a supported, mathematically equivalent expression and recheck its values; do not assume all PyTorch spellings lower to the same graph node.

## 3. Compile, solve, and retain the graph

After preparing the [standalone environment](standalone.md#environment), run from the GEAR repository root with its documented `PYTHONPATH`:

```python
import json
from pathlib import Path
import numpy as np
import gear as gr

out = Path("outputs/my-problem")
out.mkdir(parents=True, exist_ok=True)
options = gr.Options(preset="gear-f0", device="cpu", time_limit=30,
                     log=str(out / "solver.log"))
compiled = gr.compile(model,
    box=(np.array([-2., -2.]), np.array([2., 2.])),
    objective=0, le=[1], options=options)

# The source graph actually exported by this standalone release.
graph = compiled.original.exported().graph_module.graph
(out / "graph.txt").write_text(str(graph) + "\n")
result = gr.solve(compiled, options)
(out / "result.json").write_text(json.dumps(result.to_json(), indent=2) + "\n")
print(result.status, result.primal_bound, result.dual_bound, result.gap_rel)
print(result.x, result.replay)
```

Save the model and the mathematical formulation/output table beside these outputs. A second inequality becomes another model output and another entry in `le`; use `eq` for an equality output. Set `sense=gr.MAX` when compiling a maximization problem. Keep user-requested budgets and tolerances explicit.

Before solving the actual problem, expose a `graph_check.py` adapter with the same `evaluate(instance, candidate)` interface as the original evaluator. Evaluate `model` on packed float64 inputs, map the outputs back to per-requirement violation magnitudes (including input bounds), and run `check_model.py --graph-evaluator graph_check.py` on the task's cases. Do not implement the original evaluator by calling this adapter: the two paths are meant to catch sign, index, equality and objective errors in each other.

For this example the exact optimum is `0.125` at `(0.75, 0.25)`. Solver points are accepted within the configured feasibility tolerance, so always report actual violations alongside the bounds. Check the original model instead of relying solely on a printed internal status. See the main skill for feasible versus optimal results and for handling timeouts.

For the alpha-beta-CROWN integration, use [the integrated API reference](abcrown.md): the same PyTorch model represents the graph, but `GEARSolver` uses the complement of the desired feasible region as its verification property. Do not transplant the standalone `le` arguments into that API.
