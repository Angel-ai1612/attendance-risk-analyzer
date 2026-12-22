import ast
from contextlib import nullcontext
from pathlib import Path
import unittest

import pandas as pd
from src.student_filters import filter_students_by_risk


class ProfileReached(Exception):
    pass


class StreamlitFixture:
    def __init__(self, selected):
        self.selected = selected
        self.options = None
        self.student = None
        self.messages = []

    def markdown(self, *args, **kwargs):
        pass

    def columns(self, count):
        return [nullcontext() for _ in range(count if isinstance(count, int) else len(count))]

    def multiselect(self, *args, **kwargs):
        return self.selected

    def selectbox(self, *args, **kwargs):
        self.options = list(kwargs["options"])
        return self.options[0]

    def info(self, message):
        self.messages.append(message)

    def metric(self, label, value):
        self.student = value
        raise ProfileReached


class StudentFilterTests(unittest.TestCase):
    def setUp(self):
        self.students = pd.DataFrame({
            "student_id": ["safe-1", "high-1", "warning-1"],
            "risk_label": ["Safe", "High Risk", "Warning"],
        })

    def render_lookup(self, selected):
        ui = StreamlitFixture(selected)
        tree = ast.parse((Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8"))
        lookup = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "student_lookup_tab")
        namespace = {"st": ui, "filter_students_by_risk": filter_students_by_risk}
        exec(compile(ast.Module(body=[lookup], type_ignores=[]), "app.py", "exec"), namespace)
        try:
            namespace["student_lookup_tab"](self.students, None, {})
        except ProfileReached:
            pass
        return ui

    def test_high_risk_filter_limits_selector_and_profile(self):
        ui = self.render_lookup(["High Risk"])
        self.assertEqual(ui.options, ["high-1"])
        self.assertEqual(ui.student, "high-1")

    def test_multiple_categories_preserve_matching_students(self):
        ui = self.render_lookup(["Safe", "Warning"])
        self.assertEqual(ui.options, ["safe-1", "warning-1"])
        self.assertEqual(ui.student, "safe-1")

    def test_no_selection_or_no_matches_stops_before_lookup(self):
        for selected in ([], ["unavailable"]):
            with self.subTest(selected=selected):
                ui = self.render_lookup(selected)
                self.assertIsNone(ui.options)
                self.assertIsNone(ui.student)
                self.assertEqual(ui.messages, ["No students match the selected risk levels."])

    def test_filter_result_can_change_without_mutating_source(self):
        result = filter_students_by_risk(self.students, ["Safe"])
        result.loc[:, "student_id"] = "edited"
        self.assertEqual(self.students.iloc[0]["student_id"], "safe-1")


if __name__ == "__main__":
    unittest.main()
