"""Construct route candidates; DARP search is heuristic and has no optimality bound."""
import math
import time
import warnings


def solve_darp(data, deadline):
    import numpy as np
    from ortools.sat.python import cp_model
    from scipy.optimize import linprog

    n, vehicles = data["num_users"], data["num_vehicles"]
    nodes = {node["node_id"]: node for node in data["nodes"]}
    end, scale = 2 * n + 1, 1_000_000
    if set(nodes) != set(range(end + 1)):
        raise ValueError("DARP example requires the documented 0,...,2*n+1 node IDs")
    distance = [[math.hypot(nodes[a]["x"] - nodes[b]["x"], nodes[a]["y"] - nodes[b]["y"])
                 for b in range(end + 1)] for a in range(end + 1)]
    model = cp_model.CpModel()
    clocks = {i: model.new_int_var(math.ceil(scale * nodes[i]["earliest_time"]),
                                   math.floor(scale * nodes[i]["latest_time"]), f"time_{i}") for i in range(1, end)}
    loads = {i: model.new_int_var(max(0, nodes[i]["load"]),
                                  min(data["vehicle_capacity"], data["vehicle_capacity"] + nodes[i]["load"]),
                                  f"load_{i}") for i in range(1, end)}
    order = {i: model.new_int_var(1, 2 * n, f"order_{i}") for i in range(1, end)}
    arcs, starts, finishes = {}, {}, {}
    for vehicle in range(vehicles):
        start = model.new_int_var(math.ceil(scale * nodes[0]["earliest_time"]),
                                  math.floor(scale * nodes[0]["latest_time"]), f"start_{vehicle}")
        finish = model.new_int_var(math.ceil(scale * nodes[end]["earliest_time"]),
                                   math.floor(scale * nodes[end]["latest_time"]), f"end_{vehicle}")
        starts[vehicle], finishes[vehicle] = start, finish
        model.add(finish - start <= math.floor(scale * data["maximum_route_duration"]))
        for a in range(end):
            for b in range(1, end + 1):
                if a == b or nodes[a]["earliest_time"] + nodes[a]["service_duration"] + distance[a][b] > nodes[b]["latest_time"]:
                    continue
                x = model.new_bool_var(f"arc_{vehicle}_{a}_{b}")
                arcs[vehicle, a, b] = x
                ta = start if a == 0 else clocks[a]
                tb = finish if b == end else clocks[b]
                model.add(tb >= ta + math.ceil(scale * (nodes[a]["service_duration"] + distance[a][b]))).only_enforce_if(x)
                qa = 0 if a == 0 else loads[a]
                qb = 0 if b == end else loads[b]
                model.add(qb == qa + nodes[b]["load"]).only_enforce_if(x)
                if a != 0 and b != end:
                    model.add(order[b] >= order[a] + 1).only_enforce_if(x)
        outgoing = lambda i: sum(x for (v, a, _), x in arcs.items() if v == vehicle and a == i)
        incoming = lambda i: sum(x for (v, _, b), x in arcs.items() if v == vehicle and b == i)
        model.add(outgoing(0) == 1)
        model.add(incoming(end) == 1)
        for i in range(1, end):
            model.add(incoming(i) == outgoing(i))
        for pickup in range(1, n + 1):
            model.add(outgoing(pickup) == outgoing(pickup + n))
    for i in range(1, end):
        model.add(sum(x for (_, a, _), x in arcs.items() if a == i) == 1)
    for pickup in range(1, n + 1):
        duration = clocks[pickup + n] - clocks[pickup]
        model.add(duration >= math.ceil(scale * (nodes[pickup]["service_duration"] + distance[pickup][pickup + n])))
        model.add(duration <= math.floor(scale * (nodes[pickup]["service_duration"] + data["maximum_ride_time"])))
    model.minimize(sum(round(scale * distance[a][b]) * x for (_, a, b), x in arcs.items()))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max(0.001, deadline - time.monotonic() - 1.0)
    solver.parameters.num_search_workers = 2
    solver.parameters.random_seed = 0
    status = solver.solve(model)
    metadata = {"backend": "ortools-cp-sat", "optimal": False, "bound": None,
                "bound_relation": "unverified",
                "search_status": solver.status_name(status), "time_scale": scale,
                "search_model": "conservative integer time rounding; rounded distance objective"}
    if status not in (cp_model.FEASIBLE, cp_model.OPTIMAL):
        return None, dict(metadata, status="no_candidate", reason="No route observed in the rounded search model")
    routes = {}
    for vehicle in range(vehicles):
        following = {a: b for (v, a, b), x in arcs.items() if v == vehicle and solver.value(x)}
        route = [0]
        while route[-1] != end:
            route.append(following[route[-1]])
            if len(route) > end + 1:
                raise ValueError("Route extraction found a cycle")
        routes[str(vehicle)] = route

    # Independently schedule these routes using original, unrounded distances.
    size = 2 * n + 2 * vehicles
    bounds = [(nodes[i]["earliest_time"], nodes[i]["latest_time"]) for i in range(1, end)]
    bounds += [(nodes[node]["earliest_time"], nodes[node]["latest_time"])
               for _ in range(vehicles) for node in (0, end)]
    rows, rhs = [], []

    def slot(node, vehicle):
        return 2 * n + 2 * vehicle + int(node == end) if node in (0, end) else node - 1

    def difference(a, b, limit):
        row = np.zeros(size)
        row[a], row[b] = 1, -1
        rows.append(row)
        rhs.append(limit)

    for vehicle in range(vehicles):
        route = routes[str(vehicle)]
        for a, b in zip(route, route[1:]):
            difference(slot(a, vehicle), slot(b, vehicle), -nodes[a]["service_duration"] - distance[a][b])
        difference(slot(end, vehicle), slot(0, vehicle), data["maximum_route_duration"])
    for p in range(1, n + 1):
        d = p + n
        difference(d - 1, p - 1, nodes[p]["service_duration"] + data["maximum_ride_time"])
        difference(p - 1, d - 1, -nodes[p]["service_duration"] - distance[p][d])
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return None, dict(metadata, status="no_candidate", reason="No time left for original schedule verification")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected")
        schedule = linprog(np.zeros(size), A_ub=np.array(rows), b_ub=rhs, bounds=bounds,
                           method="highs", options={"time_limit": remaining, "threads": 1})
    if not schedule.success:
        return None, dict(metadata, status="no_candidate", reason="Original floating-point schedule was not verified")
    service = {str(i): float(schedule.x[i - 1]) for i in range(1, end)}
    for vehicle in range(vehicles):
        service[f"depot_start_{vehicle}"] = float(schedule.x[slot(0, vehicle)])
        service[f"depot_end_{vehicle}"] = float(schedule.x[slot(end, vehicle)])
    rides = {str(p): service[str(p + n)] - service[str(p)] - nodes[p]["service_duration"] for p in range(1, n + 1)}
    solution = {"objective_value": sum(distance[a][b] for route in routes.values() for a, b in zip(route, route[1:])),
                "routes": routes, "service_times": service, "ride_times": rides}
    return solution, dict(metadata, status="candidate", original_schedule="LP checked with original distances")


def solve_vrp(data, deadline):
    n, capacity = data["num_customers"], data["vehicle_capacity"]
    customers = {c["id"]: c for c in data["customers"]}
    if set(customers) != set(range(1, n + 1)):
        raise ValueError("VRPDDP example requires the documented customer IDs 1,...,n")
    if any(c[key] > capacity for c in customers.values() for key in ("delivery_demand", "pickup_demand")):
        return None, {"status": "no_candidate", "reason": "An indivisible request exceeds vehicle capacity"}

    def original(v):
        return v - n if v > n else v

    def distance(route):
        return sum(data["distance_matrix"][original(a)][original(b)] for a, b in zip(route, route[1:]))

    def feasible(route):
        delivery = sum(customers[v]["delivery_demand"] for v in route if 0 < v <= n)
        pickup = 0
        if delivery > capacity:
            return False
        for v in route[1:-1]:
            if v <= n:
                delivery -= customers[v]["delivery_demand"]
            else:
                pickup += customers[v - n]["pickup_demand"]
            if delivery + pickup > capacity or delivery < 0:
                return False
        return delivery == 0

    routes = [[0, i, n + i, 0] for i in sorted(customers)]
    # Try both ordinary concatenation and delivery-before-pickup concatenation.
    while time.monotonic() < deadline:
        best = None
        for a in range(len(routes)):
            for b in range(len(routes)):
                if a == b:
                    continue
                visits = routes[a][1:-1] + routes[b][1:-1]
                variants = [visits, [v for v in visits if v <= n] + [v for v in visits if v > n]]
                for visits in variants:
                    merged = [0] + visits + [0]
                    saving = distance(routes[a]) + distance(routes[b]) - distance(merged)
                    if saving > 0 and feasible(merged) and (best is None or saving > best[0]):
                        best = saving, a, b, merged
                if time.monotonic() >= deadline:
                    break
            if time.monotonic() >= deadline:
                break
        if best is None:
            break
        _, a, b, merged = best
        routes = [r for index, r in enumerate(routes) if index not in (a, b)] + [merged]

    def detail(v):
        if v == 0:
            return {"node_id": 0, "role": "depot", "original_customer": 0, "delivery_quantity": 0, "pickup_quantity": 0}
        customer = customers[original(v)]
        return {"node_id": v, "role": "linehaul" if v <= n else "backhaul", "original_customer": original(v),
                "delivery_quantity": customer["delivery_demand"] if v <= n else 0,
                "pickup_quantity": customer["pickup_demand"] if v > n else 0}

    return {"objective_value": sum(distance(r) for r in routes), "routes": routes,
            "routes_detailed": [[detail(v) for v in route] for route in routes]}, {
                "backend": "route-construction", "status": "candidate", "optimal": False, "bound": None}
