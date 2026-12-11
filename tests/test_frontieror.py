"""Semantic regressions for the small research adapters and decoded bound checks."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".agents/skills/gear/scripts"))
from verify_candidate import compare_bound


def load(name):
    path = ROOT / "examples/frontieror" / (name + ".py")
    spec = importlib.util.spec_from_file_location("frontieror_" + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


try:
    linear = load("linear")
except ImportError:
    linear = None
routing = load("routing")


class CandidateBounds(unittest.TestCase):
    def test_recompute_gap_from_decoded_objective(self):
        result = compare_bound(3, True, 1.5, "min", "relaxation")
        self.assertTrue(result["bound_comparison_valid"])
        self.assertEqual(result["gap_abs"], 1.5)
        self.assertEqual(result["gap_rel"], .5)

    def test_maximum_bound_orientation(self):
        self.assertTrue(compare_bound(7, True, 9, "max", "equivalent")["bound_comparison_valid"])
        self.assertFalse(compare_bound(7, True, 6, "max", "equivalent")["bound_comparison_valid"])
        self.assertFalse(compare_bound(7, True, 8, "min", "equivalent")["bound_comparison_valid"])

    def test_no_gap_for_infeasible_candidate_or_unusable_bound(self):
        for feasible, bound, relation in [(False, 1, "equivalent"), (True, float("inf"), "equivalent"),
                                           (True, 1, "unverified"), (True, None, "equivalent")]:
            with self.subTest(feasible=feasible, bound=bound, relation=relation):
                result = compare_bound(3, feasible, bound, "min", relation)
                self.assertFalse(result["bound_comparison_valid"])
                self.assertIsNone(result["gap_rel"])

    def test_candidate_cli_checks_integrality_before_using_a_bound(self):
        fixture = ROOT / ".agents/skills/gear/assets/modeling-example"
        with tempfile.TemporaryDirectory() as tmp:
            candidate, report = Path(tmp) / "candidate.json", Path(tmp) / "report.json"
            for x, expected_code in [([1, 0, 0, 0, 0, 1], 0), ([.5, .5, .5, 0, 0, 0], 1)]:
                candidate.write_text(json.dumps({"x": x}))
                run = subprocess.run([sys.executable, str(ROOT / ".agents/skills/gear/scripts/verify_candidate.py"),
                                      str(fixture / "model.json"), "--instance", str(fixture / "instance.json"),
                                      "--evaluator", str(fixture / "original_check.py"), "--candidate", str(candidate),
                                      "--bound", "1.5", "--bound-relation", "relaxation", "--output", str(report)],
                                     capture_output=True, text=True)
                self.assertEqual(run.returncode, expected_code, run.stdout + run.stderr)
                result = json.loads(report.read_text())
                self.assertEqual(result["original_feasible_within_tolerance"], expected_code == 0)
                if expected_code:
                    self.assertIsNone(result["gap_rel"])
                else:
                    self.assertEqual(result["gap_rel"], .5)


class ResearchRunner(unittest.TestCase):
    def test_unverified_and_rejected_candidates_never_gain_an_original_gap(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            instance, output = tmp / "input.json", tmp / "solution.json"
            instance.write_text(json.dumps({"num_customers": 1, "vehicle_capacity": 10,
                                           "customers": [{"id": 1, "delivery_demand": 8, "pickup_demand": 9}],
                                           "distance_matrix": [[0, 3], [3, 0]]}))
            command = [sys.executable, str(ROOT / "examples/frontieror/solve.py"), "--problem", "nagy2015",
                       "--instance", str(instance), "--output", str(output), "--time-limit", "1"]
            run = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            report_path = tmp / "solution-artifacts/summary.json"
            report = json.loads(report_path.read_text())
            self.assertIsNone(report["original_checker_accepted"])
            self.assertFalse(report["optimal_within_gap_tolerance"])
            checker = tmp / "checker.py"
            checker.write_text("import json,sys\nfrom pathlib import Path\nPath(sys.argv[sys.argv.index('--result_path')+1]).write_text(json.dumps({'feasible':False}))\n")
            run = subprocess.run(command + ["--checker", str(checker)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 1)
            self.assertFalse(json.loads(report_path.read_text())["original_checker_accepted"])
            # A checker that writes nothing cannot reuse a stale accepted receipt.
            (tmp / "solution-artifacts/original-check.json").write_text('{"feasible":true}')
            checker.write_text("pass\n")
            run = subprocess.run(command + ["--checker", str(checker)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 1)
            self.assertIn("error", json.loads(report_path.read_text()))


@unittest.skipIf(linear is None, "NumPy/SciPy are required for linear probe regressions")
class SparseBaselines(unittest.TestCase):
    def test_spp_base_constraint_changes_selection(self):
        data = {"dimensions": {"num_rows": 2, "num_cols": 3}, "cost_vector": [1, 2, 3],
                "constraint_matrix_A": {"columns": [[0, 1], [0], [1]]}, "has_base_constraints": True,
                "base_constraints": {"D_matrix": {"rows": [[1, 0, 0]]}, "lower_bounds_d1": [0], "upper_bounds_d2": [0]}}
        solution, _ = linear.solve_spp(data, time.monotonic() + 5)
        self.assertEqual(solution["objective_value"], 5)
        self.assertEqual(solution["selected_rotations"], [1, 2])

    def test_flow_preserves_parallel_arc_ids_and_joint_capacity(self):
        data = {"network": {"nodes": [0, 1], "arcs": [
                    {"arc_id": 10, "from_node": 0, "to_node": 1, "capacity": 1, "cost": 0},
                    {"arc_id": 20, "from_node": 0, "to_node": 1, "capacity": 1, "cost": 0}]},
                "commodities": {"commodity_list": [
                    {"commodity_id": 3, "origin": 0, "destination": 1, "demand": 1, "artificial_arc_cost": 5},
                    {"commodity_id": 9, "origin": 0, "destination": 1, "demand": 1, "artificial_arc_cost": 7}]}}
        solution, _ = linear.solve_flow(data, time.monotonic() + 5)
        self.assertEqual(solution["objective_value"], 0)
        self.assertEqual({e["path_arcs"][0]["arc_id"] for e in solution["commodities"]}, {10, 20})
        data["network"]["arcs"].pop()
        solution, _ = linear.solve_flow(data, time.monotonic() + 5)
        self.assertEqual(solution["objective_value"], 5)
        solution, _ = linear.solve_flow(data, time.monotonic() - 1)
        self.assertEqual(solution["objective_value"], 12)
        self.assertTrue(all(e["rejected"] for e in solution["commodities"]))

    def test_op_rejects_disconnected_prize_cycles(self):
        times = {f"({a},{b})": 1 if (a <= 3) == (b <= 3) else 10
                 for a in range(1, 7) for b in range(a + 1, 7)}
        data = {"n": 6, "depot": 1, "t0": 6, "prizes": {str(v): (0 if v == 1 else 1 if v <= 3 else 10)
                                                                      for v in range(1, 7)}, "travel_times": times}
        solution, stats = linear.solve_op(data, time.monotonic() + 5)
        self.assertEqual(solution["objective_value"], 2)
        self.assertEqual(set(solution["visited_nodes"]), {1, 2, 3})
        self.assertGreater(stats["connectivity_cut_rounds"], 0)

    def test_scenarios_share_openings_and_weight_recourse_once(self):
        data = {"num_facilities": 2, "num_customers": 1, "num_scenarios": 2,
                "facilities": [{"capacity": 2, "opening_cost": 1}, {"capacity": 2, "opening_cost": 0}],
                "transportation_costs": [[1], [3]], "scenarios": [
                    {"probability": .25, "demands": [1]}, {"probability": .75, "demands": [2]}]}
        solution, stats = linear.solve_facilities(data, time.monotonic() + 5)
        self.assertAlmostEqual(solution["objective_value"], 2.75)
        self.assertEqual(solution["x"]["0"], 1)
        self.assertEqual(stats["continuous_variables"], 4)
        self.assertEqual(stats["sparse_nonzeros"], 14)


class RouteBaselines(unittest.TestCase):
    def test_individual_delivery_and_pickup_share_cargo_capacity(self):
        data = {"num_customers": 1, "vehicle_capacity": 10,
                "customers": [{"id": 1, "delivery_demand": 8, "pickup_demand": 9}],
                "distance_matrix": [[0, 3], [3, 0]]}
        solution, _ = routing.solve_vrp(data, time.monotonic() + 1)
        self.assertEqual(solution["routes"], [[0, 1, 2, 0]])
        self.assertEqual(solution["objective_value"], 6)

    def test_vrp_merge_preserves_combined_load_capacity(self):
        data = {"num_customers": 2, "vehicle_capacity": 10,
                "customers": [{"id": 1, "delivery_demand": 6, "pickup_demand": 8},
                              {"id": 2, "delivery_demand": 4, "pickup_demand": 2}],
                "distance_matrix": [[0, 3, 3], [3, 0, 1], [3, 1, 0]]}
        solution, _ = routing.solve_vrp(data, time.monotonic() + 1)
        self.assertEqual(len(solution["routes"]), 1)
        self.assertEqual(solution["objective_value"], 7)
        delivery, pickup = 10, 0
        for node in solution["routes"][0][1:-1]:
            if node <= 2:
                delivery -= data["customers"][node - 1]["delivery_demand"]
            else:
                pickup += data["customers"][node - 3]["pickup_demand"]
            self.assertLessEqual(delivery + pickup, 10)

    def test_darp_pairing_capacity_and_original_schedule(self):
        try:
            import ortools
            import scipy
        except ImportError:
            self.skipTest("OR-Tools and SciPy required")
        nodes = [{"node_id": i, "x": x, "y": 0, "earliest_time": 0, "latest_time": 20,
                  "service_duration": 0, "load": load}
                 for i, x, load in [(0, 0, 0), (1, 1, 1), (2, 3, 1), (3, 2, -1), (4, 4, -1), (5, 0, 0)]]
        data = {"num_users": 2, "num_vehicles": 1, "vehicle_capacity": 1, "nodes": nodes,
                "maximum_route_duration": 20, "maximum_ride_time": 10}
        solution, stats = routing.solve_darp(data, time.monotonic() + 5)
        self.assertIsNotNone(solution)
        self.assertEqual(set(solution["routes"]["0"]), set(range(6)))
        route = solution["routes"]["0"]
        for p in (1, 2):
            self.assertLess(route.index(p), route.index(p + 2))
            self.assertGreaterEqual(solution["ride_times"][str(p)], 1 - 1e-7)
        self.assertIsNone(stats["bound"])
        self.assertFalse(stats["optimal"])


if __name__ == "__main__":
    unittest.main()
