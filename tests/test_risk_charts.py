import unittest
from types import SimpleNamespace

from src.risk_charts import risk_distribution_chart


class RiskDistributionChartTests(unittest.TestCase):
    def assert_slice_colors(self, labels, counts):
        chart = risk_distribution_chart(SimpleNamespace(index=labels, values=counts))
        trace = chart.data[0]
        expected = {"Safe": "#10B981", "Warning": "#F59E0B", "High Risk": "#EF4444"}
        self.assertEqual(dict(zip(trace.labels, trace.marker.colors)),
                         {label: expected[label] for label in labels})
        self.assertEqual(list(trace.values), counts)
        self.assertEqual(list(trace.labels), labels)

    def test_safe_majority_keeps_green(self):
        self.assert_slice_colors(["Safe", "High Risk", "Warning"], [80, 15, 5])

    def test_warning_majority_keeps_amber(self):
        self.assert_slice_colors(["Warning", "Safe", "High Risk"], [60, 30, 10])

    def test_missing_categories_do_not_shift_colors(self):
        self.assert_slice_colors(["Safe", "Warning"], [70, 30])
        self.assert_slice_colors(["High Risk"], [100])

    def test_empty_distribution_has_no_slices(self):
        chart = risk_distribution_chart(SimpleNamespace(index=[], values=[]))
        self.assertEqual(list(chart.data[0].labels), [])
        self.assertEqual(list(chart.data[0].marker.colors), [])


if __name__ == "__main__":
    unittest.main()
