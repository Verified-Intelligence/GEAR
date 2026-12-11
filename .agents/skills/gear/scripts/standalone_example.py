#!/usr/bin/env python3
"""Smoke check for the standalone GEAR API; run in its documented environment."""
import argparse
import json
import math

import numpy as np
import torch
import gear as gr


class Problem(torch.nn.Module):
    def forward(self, x):
        x0, x1 = x[:, 0:1], x[:, 1:2]
        return torch.cat(((x0 - 1)**2 + (x1 - 0.5)**2, x0 + x1 - 1), dim=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--time-limit", type=float, default=30.0)
    args = parser.parse_args()
    torch.set_default_dtype(torch.float64)
    options = gr.Options(preset="gear-f0", device=args.device, time_limit=args.time_limit)
    compiled = gr.compile(Problem(), box=(np.array([-2., -2.]), np.array([2., 2.])),
                          objective=0, le=[1], options=options)
    result = gr.solve(compiled, options)
    print(json.dumps(result.to_json(), sort_keys=True))
    if not (result.status == gr.Status.OPTIMAL and result.replay is not None
            and result.replay.ok and math.isclose(result.primal_bound, 0.125, abs_tol=1e-4)):
        raise SystemExit("Smoke check did not certify the expected optimum; inspect the result and log.")


if __name__ == "__main__":
    main()
