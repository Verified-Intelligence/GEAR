# Standalone GEAR

Use this reference for the [GEAR repository](https://github.com/Verified-Intelligence/GEAR), its `gr.compile` / `gr.solve` API, and published benchmark artifacts. Dependency and API details come from [solver/README.md](https://github.com/Verified-Intelligence/GEAR/blob/main/solver/README.md) and the [tutorial](https://verified-intelligence.github.io/GEAR/tutorial.html).

## Environment

Commands below start at the GEAR repository root. Reuse a compatible environment if available. The standalone release documents Python 3.11, PyTorch 2.8.0 and `cyipopt`; this is different from the alpha-beta-CROWN integration.

```bash
git clone https://github.com/Verified-Intelligence/GEAR.git
cd GEAR
conda create -y -p ./env -c conda-forge python=3.11 cyipopt
./env/bin/python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
./env/bin/python -m pip install -r solver/requirements.txt
export PYTHONPATH="$PWD/solver:$PWD/solver/complete_verifier"
export PYTHONNOUSERSITE=1
```

The documented CUDA wheels need a compatible driver for GPU execution. The same release can run on CPU; for a host without CUDA, choose CPU wheels for the same PyTorch/torchvision versions rather than changing the solver's version requirements. Inspect `gear.__file__` to confirm the intended checkout is imported.

## Smoke check and a new model

After the environment is ready, run the bundled [standalone example](../scripts/standalone_example.py), substituting its absolute installed-skill path when it is outside this checkout:

```bash
OMP_NUM_THREADS=1 ./env/bin/python .agents/skills/gear/scripts/standalone_example.py --device cpu --time-limit 30
```

It minimizes `(x0-1)^2 + (x1-0.5)^2` on `[-2,2]^2` subject to `x0+x1 <= 1`. The known optimum is `0.125` at `(0.75, 0.25)`. The script checks the certificate and replay and prints a JSON summary after the solver log. Its expected-value checks are specific to this smoke problem; implement the user's model in a separate script.

The relevant API calls are:

```python
import numpy as np
import torch
import gear as gr

torch.set_default_dtype(torch.float64)

class Problem(torch.nn.Module):
    def forward(self, x):
        x0, x1 = x[:, 0:1], x[:, 1:2]
        return torch.cat(((x0 - 1)**2 + (x1 - 0.5)**2, x0 + x1 - 1), dim=1)

options = gr.Options(preset="gear-f0", device="cuda", time_limit=180)
compiled = gr.compile(Problem(), box=(np.array([-2., -2.]), np.array([2., 2.])),
                      objective=0, le=[1], options=options)
result = gr.solve(compiled, options)
print(result.status, result.primal_bound, result.dual_bound, result.gap_rel)
print(result.x, result.replay)
```

`le=[1, 2]` means both corresponding outputs must be `<= 0`; `eq=[3]` assigns output 3 as an equality residual. Use `sense=gr.MAX` in `gr.compile` for maximization. Pass the same options to compilation and solving so their compile-sensitive settings agree. The public [compile implementation](https://github.com/Verified-Intelligence/GEAR/blob/main/solver/complete_verifier/gear/compile.py) and [result schema](https://github.com/Verified-Intelligence/GEAR/blob/main/solver/complete_verifier/gear/result.py) are authoritative if the checkout changes.

Check `result.replay is not None and result.replay.ok` before reporting an incumbent as feasible. `result.solved` also includes proved infeasibility; it does not imply a candidate exists. `result.to_json()` preserves status, termination, bounds, point, replay, statistics and provenance for an output artifact.

## Benchmarks

Extract the released data only when needed:

```bash
(cd benchmarks && sha256sum -c SHA256SUMS && tar -xJf gear-benchmarks.tar.xz)
```

Use an absolute benchmark root with `gr.read_legacy`: a relative root is resolved against `solver/complete_verifier`, not the caller's working directory.

```python
from pathlib import Path
import gear as gr

compiled = gr.compile(gr.read_legacy("hs071", root=Path("benchmarks").resolve(), family="gams_world"))
result = gr.solve(compiled, gr.Options(preset="gear-f0", device="cuda", time_limit=180))
```

The legacy CLI, from `solver/complete_verifier`, is:

```bash
../../env/bin/python nlp_example.py --problem_name hs030 --benchmark gams_world \
  --benchmark_root ../../benchmarks --config exp_configs/NLP_solver/f3.yaml \
  --device cuda --use_beta False --override_timeout 180 --batch_size 1 \
  --result_json ../../hs030.json
```

## Benchmark reproduction

The standalone default preset `gear-f0` corresponds to `f3.yaml`. The paper-run configuration is archived separately at `logs/configs/int3p_crownmerge.yaml`, also linked from the project page. Read the selected instance's archived log for its actual command and use that configuration for a paper-run comparison; the log's `Configurations:` block contains argument defaults, not the effective settings. `logs/gear_results.tsv`, `logs/gear.tar.xz`, the manifests and checksums are the released evidence.

The published scoring requires original-model feasibility within `1e-6` and relative primal-dual gap at most `1e-4`, under a 180-second limit. These benchmark settings do not override tolerances or budgets the user requests for a different task. Follow [benchmarks/README.md](https://github.com/Verified-Intelligence/GEAR/blob/main/benchmarks/README.md) and the repository's scoring instructions rather than treating every internal `verified` line as a final benchmark score.
