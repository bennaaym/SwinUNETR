import math
import unittest
from types import SimpleNamespace

import evaluate_fold2_statistics as statistics


class Fold2StatisticsTests(unittest.TestCase):
    def test_fold2_json_has_expected_scan_and_patient_counts(self):
        args = SimpleNamespace(
            json_list="jsons/brats2024_folds.json",
            data_dir="data/brats2024",
            fold=2,
        )
        cases = statistics.validation_cases(args)
        self.assertEqual(len(cases), 261)
        self.assertEqual(len({case["patient"] for case in cases}), 123)
        self.assertEqual(
            statistics.case_identity(cases[0]),
            ("BraTS-GLI-00009-100", "BraTS-GLI-00009"),
        )

    def test_patient_aggregation_averages_available_scan_values(self):
        scans = [
            {"model": "b0", "condition": "no_t1c", "patient_id": "p1",
             "ET": math.nan, "TC": 0.2, "WT": 0.8, "mean": 0.5},
            {"model": "b0", "condition": "no_t1c", "patient_id": "p1",
             "ET": 0.4, "TC": 0.6, "WT": 1.0, "mean": 2.0 / 3.0},
        ]
        patient = statistics.patient_rows(scans)[0]
        self.assertEqual(patient["n_scans"], 2)
        self.assertAlmostEqual(patient["ET"], 0.4)
        self.assertAlmostEqual(patient["TC"], 0.4)
        self.assertAlmostEqual(patient["WT"], 0.9)
        self.assertAlmostEqual(patient["mean"], 7.0 / 12.0)

    def test_dependency_free_student_t_critical_value(self):
        values = [(1, 12.706204736), (2, 4.302652730),
                  (10, 2.228138852), (120, 1.979930405)]
        for degrees_freedom, expected in values:
            with self.subTest(degrees_freedom=degrees_freedom):
                self.assertAlmostEqual(
                    statistics.student_t_critical_975(degrees_freedom), expected, places=8
                )

    def test_paired_delta_is_second_model_minus_first(self):
        patients = []
        for patient, a, b in (("p1", 0.2, 0.5), ("p2", 0.7, 0.6)):
            for model, value in (("b0", a), ("b1_weighted", b)):
                patients.append({
                    "model": model, "condition": "no_t1c", "patient_id": patient,
                    "ET": value, "TC": value, "WT": value, "mean": value, "n_scans": 1,
                })
        rows = statistics.paired_comparisons(patients)
        et = next(
            row for row in rows if row["condition"] == "no_t1c" and row["metric"] == "ET"
        )
        self.assertEqual(et["n_paired_patients"], 2)
        self.assertAlmostEqual(et["mean_delta"], 0.1)
        self.assertEqual(et["percentage_improved"], 50.0)

    def test_compatibility_failure_reports_every_difference(self):
        observed = {"ET": 0.7, "TC": 0.6, "WT": 0.8, "mean": 0.7}
        checks = statistics.check_reference("b1_weighted", "all", observed, 1e-6)
        self.assertFalse(all(item["match"] for item in checks.values()))
        message = statistics.compatibility_failure_message(
            "b1_weighted", "all", checks, 1e-6
        )
        self.assertIn("ET: old=", message)
        self.assertIn("new=0.700000000000", message)
        self.assertIn("Completed results were saved", message)

    def test_default_reference_tolerance_allows_normal_gpu_variation(self):
        cli = statistics._parser().parse_args(
            ["--model", "b1_weighted", "--checkpoint", "model.pt"]
        )
        self.assertEqual(cli.reference_tolerance, 1e-4)
        observed = {
            "ET": 0.759216070175,
            "TC": 0.753172695637,
            "WT": 0.892077565193,
            "mean": 0.801488816738,
        }
        checks = statistics.check_reference(
            "b1_weighted", "all", observed, cli.reference_tolerance
        )
        self.assertTrue(all(item["match"] for item in checks.values()))

    def test_default_tolerance_accepts_observed_t2f_tc_threshold_variation(self):
        observed = {
            "ET": 0.7497043609619141,
            "TC": 0.7457411885261536,
            "WT": 0.831560492515564,
            "mean": 0.7756686806678772,
        }
        checks = statistics.check_reference(
            "specialist_t2f", "no_t2f", observed, 1e-4
        )
        self.assertTrue(all(item["match"] for item in checks.values()))


if __name__ == "__main__":
    unittest.main()
