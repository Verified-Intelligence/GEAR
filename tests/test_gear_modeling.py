"""Regression checks for formulation evidence and graph/original-model agreement."""
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / ".agents/skills/gear"
EXAMPLE = SKILL / "assets/modeling-example"


def module_at(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


checker = module_at("gear_model_checker", SKILL / "scripts/check_model.py")
original = module_at("gear_original_example", EXAMPLE / "original_check.py")
launcher = module_at("gear_agent_launcher", ROOT / "run_gear.py")


class ModelingChecks(unittest.TestCase):
    def setUp(self):
        self.model = json.loads((EXAMPLE / "model.json").read_text())
        self.cases = json.loads((EXAMPLE / "cases.json").read_text())
        self.instance = json.loads((EXAMPLE / "instance.json").read_text())

    def run_checks(self, evaluate=original.evaluate, **kwargs):
        return checker.check(self.model, self.cases, evaluate, self.instance, **kwargs)

    def test_exact_cover_example_preserves_binary_domain(self):
        report = self.run_checks()
        self.assertTrue(report["checks_passed"])
        self.assertEqual(report["variable_counts"]["binary"], 6)
        fractional = original.evaluate(self.instance, self.cases[1]["candidate"])
        self.assertEqual(fractional["objective"], 1.5)
        self.assertEqual(fractional["violations"]["partition"], 0)
        self.assertEqual(fractional["violations"]["integrality"], 0.5)

    def test_dropped_integer_or_exact_cover_check_is_detected(self):
        for requirement in ("integrality", "partition", "base", "box"):
            with self.subTest(requirement=requirement):
                def broken(instance, candidate):
                    values = original.evaluate(instance, candidate)
                    values["violations"][requirement] = 0
                    return values
                report = self.run_checks(broken)
                self.assertFalse(report["checks_passed"])
                self.assertIn(requirement, report["uncovered_requirements"])

    def test_incorrect_objective_is_detected(self):
        def offset(instance, candidate):
            values = original.evaluate(instance, candidate)
            values["objective"] += 1
            return values
        self.assertFalse(self.run_checks(offset)["checks_passed"])

    def test_graph_mapping_error_is_detected(self):
        def wrong_graph(instance, candidate):
            values = original.evaluate(instance, candidate)
            values["violations"]["partition"] = 0
            return values
        report = self.run_checks(graph_evaluate=wrong_graph)
        self.assertFalse(report["checks_passed"])
        self.assertTrue(any("Graph mismatch" in e for row in report["cases"] for e in row["errors"]))

    def test_graph_skips_need_reasons_and_are_reported(self):
        self.cases[-1]["graph"] = False
        self.assertFalse(self.run_checks(graph_evaluate=original.evaluate)["checks_passed"])
        self.cases[-1]["graph_skip_reason"] = "Out-of-box probe; inspect original bounds only"
        report = self.run_checks(graph_evaluate=original.evaluate)
        self.assertTrue(report["checks_passed"])
        self.assertEqual(report["graph_cases_checked"], len(self.cases) - 1)
        self.assertIn("skipped:", report["cases"][-1]["graph_comparison"])

    def test_cases_require_an_independent_feasible_objective_anchor(self):
        del self.cases[0]["expect"]["objective"]
        report = self.run_checks()
        self.assertFalse(report["checks_passed"])
        self.assertTrue(any("objective" in reason for reason in report["blockers"]))

    def test_missing_requirement_value_or_nonfinite_value_is_rejected(self):
        for mode in ("missing", "nan", "negative"):
            def broken(instance, candidate):
                values = original.evaluate(instance, candidate)
                if mode == "missing":
                    del values["violations"]["integrality"]
                else:
                    values["violations"]["integrality"] = float("nan") if mode == "nan" else -1
                return values
            with self.subTest(mode=mode):
                self.assertFalse(self.run_checks(broken)["checks_passed"])

    def test_unanswered_questions_and_missing_negative_case_stay_visible(self):
        self.model["unresolved"] = ["Unclear base constraint interpretation"]
        self.cases = self.cases[:1]
        report = self.run_checks()
        self.assertFalse(report["checks_passed"])
        self.assertIn("integrality", report["uncovered_requirements"])
        self.assertIn("Unresolved modeling questions remain", report["blockers"])

    def test_metadata_rejects_missing_integrality_or_invalid_provenance(self):
        for mode in ("integrality", "source", "bounds", "size", "sense", "tolerance"):
            model = copy.deepcopy(self.model)
            if mode == "integrality":
                model["requirements"] = [r for r in model["requirements"] if r["id"] != "integrality"]
            elif mode == "source":
                model["objective"]["sources"] = ["nonexistent"]
            elif mode == "bounds":
                model["variables"][0]["lower"] = 2
            elif mode == "size":
                model["variables"][0]["size"] = True
            elif mode == "sense":
                model["objective"]["sense"] = "unknown"
            else:
                model["requirements"][0]["tolerance"] = float("nan")
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                checker.validate_contract(model)

    def test_cli_retains_failed_report_and_returns_nonzero(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.json"
            bad.write_text("{}")
            output = Path(tmp) / "report.json"
            run = subprocess.run([sys.executable, str(SKILL / "scripts/check_model.py"), str(bad),
                                  "--evaluator", str(EXAMPLE / "original_check.py"),
                                  "--cases", str(EXAMPLE / "cases.json"), "--output", str(output)],
                                 capture_output=True, text=True)
            self.assertEqual(run.returncode, 1)
            self.assertFalse(json.loads(output.read_text())["checks_passed"])


class LauncherChecks(unittest.TestCase):
    def test_model_only_prompt_preserves_input_and_stops_before_solving(self):
        problem = 'Choose binary x; keep literal $(touch /tmp/gear-unwanted) and Unicode α.\nSecond line.'
        prompt = launcher.build_prompt(problem, model_only=True)
        self.assertTrue(prompt.endswith(problem))
        self.assertIn("Do not compile, solve or install", prompt)
        self.assertIn("scripts/check_model.py", prompt)

    def test_print_prompt_does_not_start_an_agent(self):
        with patch.object(sys, "argv", ["run_gear.py", "--model-only", "--print-prompt"]), \
             patch.object(launcher.subprocess, "run") as run, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(launcher.main(), 0)
            run.assert_not_called()

    def test_handoff_uses_stdin_and_propagates_exit_status(self):
        problem = 'Binary x and literal "$()"'
        with patch.object(sys, "argv", ["run_gear.py", "--model-only", problem]), \
             patch.object(launcher.shutil, "which", return_value="/mock/codex"), \
             patch.object(launcher.subprocess, "run", return_value=subprocess.CompletedProcess([], 17)) as run:
            self.assertEqual(launcher.main(), 17)
            args, kwargs = run.call_args
            self.assertEqual(args[0], ["/mock/codex", "exec", "--cd", str(ROOT), "-"])
            self.assertTrue(kwargs["input"].endswith(problem))
            self.assertNotIn("shell", kwargs)


if __name__ == "__main__":
    unittest.main()
