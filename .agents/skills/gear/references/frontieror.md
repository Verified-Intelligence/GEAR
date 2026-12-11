# FrontierOR formulation review cases

Use these cases to review a formulation, not as a solver support matrix. Checked against the six [practice problem pages](https://frontieror-challenge.com/problems) on 2026-12-11. Re-read the current statement, schemas and downloaded checker for a real task; the broader upstream benchmark and the competition bundle are not interchangeable evidence.

## DARP — `cordeau2006`

[Problem and schemas](https://frontieror-challenge.com/problems/cordeau2006).

Preserve binary vehicle/arc choices, pickup/drop-off pairing on the same vehicle, pickup precedence, service-time windows, capacity, ride-time limits and route duration. Service start, service duration and travel time have distinct roles. Distances between given coordinates are fixed data. Depot start/end nodes and vehicle-specific depot times must survive output decoding.

Reject a candidate that serves each node once but splits a pair across vehicles. Also test a route whose load is valid but whose pickup/drop-off order, ride time or service window is invalid. Conditional time/load propagation applies to selected arcs; an unconditional inequality on every arc changes the model. Derive any big-M from the corresponding time/load bounds.

## OP — `fischetti1998`

[Problem and schemas](https://frontieror-challenge.com/problems/fischetti1998).

Maximize collected prize on one connected closed depot tour within the travel budget, with at least three distinct cities. Edge selection and city selection are binary, linked by degree equations. Degree two at every selected node alone permits disjoint cycles; connectivity remains a separate requirement. Use the instance's depot ID and symmetric edge convention.

Reject two disconnected triangles even when all selected degrees are two and the budget holds. Reject a two-city back-and-forth route. Recompute prizes once per distinct visited city and compare the ordered tour, visited set and edge witness.

## ODIMCF — `barnhart2000`

[Problem and schemas](https://frontieror-challenge.com/problems/barnhart2000).

Each commodity is routed whole on one directed path or rejected whole. Shared physical-arc capacity is weighted by commodity demand. Physical routing costs are zero in this contract; use demand times the artificial per-unit rejection cost, rather than substituting a similarly named revenue field without checking its meaning. Keep original arc IDs, including parallel arcs, through encoding and output.

Reject a fractional split between paths, a path with the wrong destination or direction, and two individually feasible commodities that jointly overload an arc. All-rejected is a useful feasible witness; independently calculate its objective. Flow balance alone can admit extra cycles, so verify the required single-path output.

## SPP — `hoffman1993`

[Problem and schemas](https://frontieror-challenge.com/problems/hoffman1993).

The supplied rotations are indivisible binary selections. Every flight leg is covered **exactly once**, with all optional lower/upper base side constraints retained. Preserve the sparse column incidence representation and consistency between selected rotation IDs and variable values.

The bundled [executable example](../assets/modeling-example/model.json) targets two mistakes: changing exact cover to set cover, and dropping integrality. Three pair-cover rotations on three legs, each selected at `0.5`, cover every leg exactly once at cost `1.5`; they are not a legal selection. With unit pair costs and singleton costs of two, the integer optimum is three. The example's optional base row also has a rejection case.

## SCFLP — `bodur2017`

[Problem and schemas](https://frontieror-challenge.com/problems/bodur2017).

Opening decisions `x_i` are binary and **shared across all scenarios**. Shipment decisions `y_sij >= 0` adapt by scenario. Minimize `sum_i f_i*x_i + sum_s p_s*sum_ij c_ij*y_sij`; opening cost occurs once. For each scenario, require `sum_i y_sij >= demand_sj` and `sum_j y_sij <= capacity_i*x_i`, plus total opened capacity at least the maximum total demand across scenarios. Demand satisfaction here is an inequality, not an equality. An equality can preserve an optimum under additional cost assumptions while still changing the feasible set; do not silently substitute it.

Reject scenario-specific opening choices that look feasible separately but cannot correspond to one shared `x`. Test under-supply, shipping from a closed facility, and nonuniform probabilities; hand-calculate an objective that distinguishes once-only opening cost from a scenario sum. Precompute fixed transportation costs; do not treat them as decision nonlinearities. Count the `S*I*J` continuous coordinates and sparse per-scenario rows before choosing a tensor layout.

## VRPDDP — `nagy2015`

[Problem and schemas](https://frontieror-challenge.com/problems/nagy2015).

“Divisible” allows a customer's delivery and pickup to occur on separate visits/vehicles; each individual delivery or pickup request is served whole in a single visit. There is no fleet-size limit in the contract. Delivery and pickup nodes can be expanded into colocated nodes with distinct roles and IDs. Goods originate from/return to the depot; customer-to-customer transfers are forbidden.

Reject splitting one delivery request over two routes, even if quantities add up. Reject a route where remaining delivery cargo plus collected pickup cargo exceeds capacity, although the two cargo types separately fit. Accept a valid delivery/pickup separation; do not impose same-vehicle service as in DARP. Keep the supplied rounded distance matrix instead of recomputing a different metric.

## Modeling versus execution conditions

The [Main-track execution contract](https://frontieror-challenge.com/docs/main/submission-format) is a separate input to the later solver assessment: currently two CPU cores, 4 GB and no network. An agent builds the algorithm before evaluation; a submitted solver cannot depend on an online agent. A correct formulation, a supported solver interface, a feasible solution and a competition-ready deployment are four separate findings. Do not start a competition submission as part of a modeling request.
