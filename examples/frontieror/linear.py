"""Sparse HiGHS baselines for the four linear practice formulations."""
import math
import time
import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


def optimize(c, lower, upper, integrality, rows, row_lower, row_upper, deadline):
    rr, cc, vv = [], [], []
    for i, row in enumerate(rows):
        for j, value in row.items():
            rr.append(i)
            cc.append(j)
            vv.append(value)
    matrix = coo_matrix((vv, (rr, cc)), shape=(len(rows), len(c))).tocsc()
    return optimize_sparse(c, lower, upper, integrality, matrix, row_lower, row_upper, deadline)


def optimize_sparse(c, lower, upper, integrality, matrix, row_lower, row_upper, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return None
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected")
        return milp(np.asarray(c, dtype=float), integrality=integrality, bounds=Bounds(lower, upper),
                    constraints=LinearConstraint(matrix, row_lower, row_upper),
                    options={"time_limit": remaining, "mip_rel_gap": 1e-8, "threads": 1})


def metadata(result, sense="min"):
    bound = getattr(result, "mip_dual_bound", None)
    if bound is not None and math.isfinite(bound):
        bound = float(bound) * (1 if sense == "min" else -1)
    else:
        bound = None
    return {"backend": "scipy-highs", "status": "candidate" if result is not None and result.x is not None else "no_candidate",
            "solver_status": None if result is None else int(result.status),
            "solver_message": "Budget exhausted" if result is None else result.message,
            "optimal": bool(result is not None and result.status == 0), "bound": bound, "sense": sense}


def solve_spp(data, deadline):
    n, m = data["dimensions"]["num_cols"], data["dimensions"]["num_rows"]
    rows = [{} for _ in range(m)]
    columns = data["constraint_matrix_A"]["columns"]
    if len(columns) != n or len(data["cost_vector"]) != n:
        raise ValueError("SPP dimensions disagree with supplied data")
    for j, legs in enumerate(columns):
        if len(set(legs)) != len(legs) or any(type(i) is not int or not 0 <= i < m for i in legs):
            raise ValueError("SPP incidence lists must contain distinct in-range leg indices")
        for i in legs:
            rows[i][j] = 1
    lower, upper = [1] * m, [1] * m
    if data["has_base_constraints"]:
        base = data["base_constraints"]
        if not len(base["D_matrix"]["rows"]) == len(base["lower_bounds_d1"]) == len(base["upper_bounds_d2"]):
            raise ValueError("SPP base row dimensions disagree")
        for row, lo, hi in zip(base["D_matrix"]["rows"], base["lower_bounds_d1"], base["upper_bounds_d2"]):
            if len(row) != n:
                raise ValueError("SPP base row has the wrong width")
            rows.append({j: value for j, value in enumerate(row) if value})
            lower.append(lo)
            upper.append(hi)
    result = optimize(data["cost_vector"], 0, 1, np.ones(n), rows, lower, upper, deadline)
    stats = metadata(result)
    if result is None or result.x is None:
        return None, stats
    x = np.rint(result.x)
    return {"objective_value": float(np.array(data["cost_vector"]) @ x),
            "selected_rotations": np.flatnonzero(x).tolist(),
            "variable_values": {str(i): float(v) for i, v in enumerate(x)}}, stats


def solve_flow(data, deadline):
    arcs, nodes = data["network"]["arcs"], data["network"]["nodes"]
    commodities = data["commodities"]["commodity_list"]
    if any(arc["cost"] != 0 for arc in arcs):
        raise ValueError("This ODIMCF baseline implements the documented zero-cost physical network")
    m, k = len(arcs), len(commodities)
    c, rows, lower, upper = np.zeros(k * (m + 1)), [], [], []
    for a, arc in enumerate(arcs):
        rows.append({z * (m + 1) + a: comm["demand"] for z, comm in enumerate(commodities)})
        lower.append(-np.inf)
        upper.append(arc["capacity"])
    for z, comm in enumerate(commodities):
        c[z * (m + 1) + m] = comm["demand"] * comm["artificial_arc_cost"]
        for node in nodes:
            row = {}
            for a, arc in enumerate(arcs):
                value = int(arc["from_node"] == node) - int(arc["to_node"] == node)
                if value:
                    row[z * (m + 1) + a] = value
            value = int(comm["origin"] == node) - int(comm["destination"] == node)
            if value:
                row[z * (m + 1) + m] = value
            rows.append(row)
            lower.append(value)
            upper.append(value)
    result = optimize(c, 0, 1, np.ones(len(c)), rows, lower, upper, deadline)
    stats = metadata(result)
    # All-rejected is a valid fallback even when the MIP finds no incumbent.
    entries = []
    for z, comm in enumerate(commodities):
        rejected = result is None or result.x is None or result.x[z * (m + 1) + m] > .5
        path = []
        if not rejected:
            selected = [arc for a, arc in enumerate(arcs) if result.x[z * (m + 1) + a] > .5]
            # Extract one simple path and discard zero-cost cycles; capacity use only decreases.
            todo, parent = [comm["origin"]], {comm["origin"]: None}
            for node in todo:
                for arc in selected:
                    if arc["from_node"] == node and arc["to_node"] not in parent:
                        parent[arc["to_node"]] = arc
                        todo.append(arc["to_node"])
            node = comm["destination"]
            if node not in parent:
                raise ValueError("Flow incumbent cannot be decoded as the required directed path")
            while node != comm["origin"]:
                arc = parent[node]
                path.append({"from": arc["from_node"], "to": arc["to_node"], "arc_id": arc["arc_id"]})
                node = arc["from_node"]
            path.reverse()
        entries.append({"commodity_id": comm["commodity_id"], "rejected": bool(rejected), "path_arcs": path})
    objective = sum(comm["demand"] * comm["artificial_arc_cost"] for comm, entry in zip(commodities, entries) if entry["rejected"])
    stats["status"] = "candidate"
    return {"objective_value": objective, "commodities": entries}, stats


def solve_op(data, deadline):
    nodes, depot = list(range(1, data["n"] + 1)), data["depot"]
    edges = [tuple(map(int, key.strip("()").split(","))) for key in data["travel_times"]]
    costs = list(data["travel_times"].values())
    m, n = len(edges), len(edges) + len(nodes)
    c = np.zeros(n)
    c[m:] = [-data["prizes"][str(v)] for v in nodes]
    rows, lower, upper = [{i: value for i, value in enumerate(costs)}], [-np.inf], [data["t0"]]
    for v in nodes:
        row = {i: 1 for i, edge in enumerate(edges) if v in edge}
        row[m + v - 1] = -2
        rows.append(row)
        lower.append(0)
        upper.append(0)
    rows.append({m + v - 1: 1 for v in nodes})
    lower.append(3)
    upper.append(np.inf)
    lo, hi = np.zeros(n), np.ones(n)
    lo[m + depot - 1] = 1
    best = None
    travel = {tuple(sorted(edge)): value for edge, value in zip(edges, costs)}
    for a in nodes:
        for b in nodes:
            if a == depot or b == depot or a >= b:
                continue
            if time.monotonic() >= deadline:
                break
            if travel[tuple(sorted((depot, a)))] + travel[a, b] + travel[tuple(sorted((depot, b)))] <= data["t0"]:
                objective = data["prizes"][str(a)] + data["prizes"][str(b)]
                if best is None or objective > best["objective_value"]:
                    best = {"objective_value": objective, "visited_nodes": [depot, a, b],
                            "edges": [[depot, a], [a, b], [b, depot]], "tour": [depot, a, b, depot]}
    rounds, best_bound = 0, None
    while time.monotonic() < deadline:
        result = optimize(c, lo, hi, np.ones(n), rows, lower, upper, deadline)
        stats = metadata(result, sense="max")
        if stats["bound"] is not None:
            best_bound = stats["bound"] if best_bound is None else min(best_bound, stats["bound"])
        if result is None or result.x is None:
            break
        chosen = [edges[i] for i in range(m) if result.x[i] > .5]
        visits = [v for v in nodes if result.x[m + v - 1] > .5]
        adjacent = {v: [] for v in visits}
        for a, b in chosen:
            adjacent[a].append(b)
            adjacent[b].append(a)
        unseen, components = set(visits), []
        while unseen:
            todo, component = [next(iter(unseen))], set()
            while todo:
                v = todo.pop()
                if v not in component:
                    component.add(v)
                    todo.extend(adjacent[v])
            unseen -= component
            components.append(component)
        if len(components) == 1:
            tour, previous, current = [depot], None, depot
            while True:
                nxt = next(v for v in adjacent[current] if v != previous)
                tour.append(nxt)
                if nxt == depot:
                    break
                previous, current = current, nxt
            stats.update(bound=best_bound, connectivity_cut_rounds=rounds, bound_relation="relaxation")
            candidate = {"objective_value": sum(data["prizes"][str(v)] for v in visits),
                         "visited_nodes": visits, "edges": [list(edge) for edge in chosen], "tour": tour}
            if best is None or candidate["objective_value"] > best["objective_value"]:
                best = candidate
            return best, stats
        for component in components:
            if depot in component:
                continue
            crossing = {i: 1 for i, (a, b) in enumerate(edges) if (a in component) != (b in component)}
            for v in component:
                rows.append(dict(crossing))
                rows[-1][m + v - 1] = -2
                lower.append(0)
                upper.append(np.inf)
        rounds += 1
    return best, {"backend": "scipy-highs", "status": "candidate" if best is not None else "no_candidate", "optimal": False,
                  "bound": best_bound, "sense": "max", "bound_relation": "relaxation", "connectivity_cut_rounds": rounds,
                  "reason": "Used the feasible triangle fallback" if best else "No connected tour observed; no infeasibility conclusion"}


def solve_facilities(data, deadline):
    I, J, S = data["num_facilities"], data["num_customers"], data["num_scenarios"]
    capacity = np.array([f["capacity"] for f in data["facilities"]])
    opening = np.array([f["opening_cost"] for f in data["facilities"]])
    cost = np.array(data["transportation_costs"])
    probability = np.array([s["probability"] for s in data["scenarios"]])
    demand = np.array([s["demands"] for s in data["scenarios"]])
    if capacity.shape != (I,) or cost.shape != (I, J) or probability.shape != (S,) or demand.shape != (S, J):
        raise ValueError("SCFLP dimensions disagree with supplied data")

    def decode(x, y):
        return {"objective_value": float(opening @ x + np.sum(probability[:, None, None] * cost[None, :, :] * y)),
                "open_facilities": np.flatnonzero(x > .5).tolist(), "x": {str(i): float(v) for i, v in enumerate(x)},
                "y": {str(s): {str(i): {str(j): float(v) for j, v in enumerate(y[s, i]) if v > 0}
                               for i in range(I)} for s in range(S)}}

    # Feasible fallback in the complete bipartite network, built before MIP search.
    y, order = np.zeros((S, I, J)), np.argsort(cost, axis=None)
    for s in range(S):
        supply, need = capacity.copy(), demand[s].copy()
        for ij in order:
            i, j = divmod(int(ij), J)
            quantity = min(supply[i], need[j])
            y[s, i, j] = quantity
            supply[i] -= quantity
            need[j] -= quantity
        if np.max(need) > 1e-7:
            return None, {"status": "no_candidate", "reason": "All-open construction cannot meet demand"}
    best = decode(np.ones(I), y)
    Y = S * I * J
    t = np.arange(Y)
    s, i, j = t // (I * J), (t // J) % I, t % J
    rr = np.concatenate((s * J + j, S * J + s * I + i, S * J + np.arange(S * I), np.full(I, S * J + S * I)))
    cc = np.concatenate((I + t, I + t, np.tile(np.arange(I), S), np.arange(I)))
    vv = np.concatenate((np.ones(2 * Y), -np.tile(capacity, S), capacity))
    matrix = coo_matrix((vv, (rr, cc)), shape=(S * J + S * I + 1, I + Y)).tocsc()
    lower = np.concatenate((demand.ravel(), np.full(S * I, -np.inf), [max(demand.sum(axis=1))]))
    upper = np.concatenate((np.full(S * J, np.inf), np.zeros(S * I), [np.inf]))
    c = np.concatenate((opening, (probability[:, None, None] * cost[None, :, :]).ravel()))
    hi = np.concatenate((np.ones(I), np.tile(np.repeat(capacity, J), S)))
    result = optimize_sparse(c, 0, hi, np.concatenate((np.ones(I), np.zeros(Y))), matrix, lower, upper, deadline)
    stats = metadata(result)
    if result is not None and result.x is not None:
        x, shipments = np.rint(result.x[:I]), np.maximum(0, result.x[I:].reshape(S, I, J))
        candidate = decode(x, shipments)
        # Reject snapping damage before replacing the feasible construction.
        feasible = (np.all(shipments.sum(axis=1) >= demand - 1e-7)
                    and np.all(shipments.sum(axis=2) <= capacity[None, :] * x[None, :] + 1e-7)
                    and capacity @ x >= max(demand.sum(axis=1)) - 1e-7)
        if feasible and candidate["objective_value"] < best["objective_value"]:
            best = candidate
    stats.update(status="candidate", sparse_nonzeros=int(matrix.nnz), rows=matrix.shape[0],
                 binary_variables=I, continuous_variables=Y)
    return best, stats
