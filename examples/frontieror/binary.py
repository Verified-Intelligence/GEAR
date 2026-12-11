"""SPP binary decisions encoded as exact polynomial equalities for standalone GEAR."""
import json
from pathlib import Path
import time


def solve_spp(data, deadline, output_dir, device="cpu"):
    import numpy as np
    import torch
    import gear as gr

    torch.set_default_dtype(torch.float64)
    n, m = data["dimensions"]["num_cols"], data["dimensions"]["num_rows"]
    costs, columns = data["cost_vector"], data["constraint_matrix_A"]["columns"]
    if len(costs) != n or len(columns) != n:
        raise ValueError("SPP data dimensions disagree")
    if any(len(set(legs)) != len(legs) or any(type(i) is not int or not 0 <= i < m for i in legs) for legs in columns):
        raise ValueError("SPP incidence lists must contain distinct in-range leg indices")
    rows = [[j for j, legs in enumerate(columns) if i in legs] for i in range(m)]
    if any(not row for row in rows):
        return None, {"status": "no_candidate", "reason": "A flight leg has no covering rotation"}
    base = data["base_constraints"] if data["has_base_constraints"] else None

    class BinaryPartition(torch.nn.Module):
        def forward(self, x):
            values = [x[:, j:j + 1] for j in range(n)]
            objective = values[0] * costs[0]
            for j in range(1, n):
                objective = objective + values[j] * costs[j]
            residuals = []
            for row in rows:
                total = values[row[0]]
                for j in row[1:]:
                    total = total + values[j]
                residuals.append(total - 1)
            # x - x*x avoids the frozen direct export table's unsupported rsub.Scalar.
            residuals += [v - v * v for v in values]
            if base is not None:
                for row, lower, upper in zip(base["D_matrix"]["rows"], base["lower_bounds_d1"], base["upper_bounds_d2"], strict=True):
                    if len(row) != n:
                        raise ValueError("SPP base row has the wrong width")
                    total = values[0] * row[0]
                    for j in range(1, n):
                        total = total + values[j] * row[j]
                    residuals += [total - upper, -total + lower]
            return torch.cat([objective] + residuals, dim=1)

    options = gr.Options(preset="gear-f0", device=device, time_limit=max(.001, deadline - time.monotonic()),
                         feas_tol=1e-8, gap=gr.Gap(abs=1e-5, rel=1e-5), log=str(Path(output_dir) / "gear.log"))
    base_rows = 0 if base is None else 2 * len(base["D_matrix"]["rows"])
    compiled = gr.compile(BinaryPartition(), box=(np.zeros(n), np.ones(n)), objective=0,
                          eq=list(range(1, 1 + m + n)), le=list(range(1 + m + n, 1 + m + n + base_rows)), options=options)
    Path(output_dir, "graph.txt").write_text(str(compiled.original.exported().graph_module.graph) + "\n")
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return None, {"status": "no_candidate", "reason": "Budget exhausted while compiling the GEAR graph"}
    result = gr.solve(compiled, options.replace(time_limit=remaining))
    Path(output_dir, "raw-result.json").write_text(json.dumps(result.to_json(), indent=2) + "\n")
    stats = {"backend": "gear-binary-equalities", "status": "no_candidate", "optimal": False,
             "solver_status": result.status.value, "bound": result.dual_bound, "sense": "min",
             "bound_relation": "relaxation", "encoding": "0<=x<=1; x-x*x=0",
             "encoding_feasibility_tolerance": 1e-8,
             "bound_relation_evidence": "Original binary points satisfy every polynomial equality; tolerance enlarges the feasible set"}
    if result.x is None:
        return None, stats
    raw = np.array([float(result.x["X_" + str(i)]) for i in range(n)])
    x = np.rint(raw)
    stats.update(status="candidate", solver_reported_optimal=result.status == gr.Status.OPTIMAL,
                 max_integrality_distance=float(max(abs(raw - x))), postprocessing="round to nearest integer, then run original checker")
    return {"objective_value": float(np.array(costs) @ x), "selected_rotations": np.flatnonzero(x).tolist(),
            "variable_values": {str(i): float(v) for i, v in enumerate(x)}}, stats
