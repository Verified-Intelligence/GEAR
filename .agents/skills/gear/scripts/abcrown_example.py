#!/usr/bin/env python3
"""Smoke check for integrated GEARSolver, including original-model feasibility."""
import argparse
import json
import math

import torch
from complete_verifier import ConfigBuilder, IOConstraints, input_vars, output_vars
from complete_verifier.gear.solver import GEARSolver


class Problem(torch.nn.Module):
    def forward(self, x):
        return torch.stack(((x[:, 0] - 1)**2 + (x[:, 1] - 0.5)**2,
                            x[:, 0] + x[:, 1] - 1), dim=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--time-limit", type=float, default=30.0)
    args = parser.parse_args()
    torch.set_default_dtype(torch.float64)
    x, y = input_vars(2), output_vars(2)
    constraints = IOConstraints(input_vars=x, output_vars=y,
                                input_constraint=(x >= -2.) & (x <= 2.),
                                output_constraint=y[1] > 0)
    config = (ConfigBuilder.from_defaults().set("general/device", args.device)
              .set("bab/override_timeout", args.time_limit))
    model = Problem()
    result = GEARSolver(model, x, y, config=config).minimize(y[0], constraints)
    primal, dual = result.primal_value, result.stats["dual_bound"]
    point, replay = None, None
    if result.x_best is not None:
        point = result.x_best.detach().cpu().double().reshape(-1)
        with torch.no_grad():
            output = model(point.reshape(1, -1))[0]
        replay = {"objective": output[0].item(),
                  "max_bound_violation": max(0.0, (point.abs() - 2).max().item()),
                  "max_row_violation": max(0.0, output[1].item())}
        replay["ok"] = max(replay["max_bound_violation"], replay["max_row_violation"]) <= 1e-6
    primal_finite = primal is not None and math.isfinite(primal)
    finite = primal_finite and math.isfinite(dual)
    summary = {"status": result.status, "primal": primal if primal_finite else None,
               "dual": dual if math.isfinite(dual) else None,
               "gap_rel": abs(primal - dual) / max(1., abs(primal), abs(dual)) if finite else None,
               "x": point.tolist() if point is not None else None,
               "replay": replay, "elapsed": result.stats["elapsed"]}
    print(json.dumps(summary, sort_keys=True, allow_nan=False))
    if not (result.status == "optimal" and replay is not None and replay["ok"]
            and finite and summary["gap_rel"] <= 1e-4
            and math.isclose(primal, replay["objective"], abs_tol=1e-6)
            and math.isclose(primal, 0.125, abs_tol=1e-4)):
        raise SystemExit("Smoke check did not certify the expected optimum; inspect the result and log.")


if __name__ == "__main__":
    main()
