import unittest
from pathlib import Path

import pandas as pd

from evaluate_external import build_summary, evaluate, scientific_genus


class ExternalGenusEvaluationTests(unittest.TestCase):
    def test_scientific_genus_uses_first_word(self):
        self.assertEqual(scientific_genus("  Quercus\u00a0robur L.  "), "Quercus")
        self.assertEqual(scientific_genus(""), "")

    def test_species_remains_primary_and_genus_is_reported(self):
        truth = pd.DataFrame(
            [
                {"number": 1, "true_species_id": "0001", "true_species_name": "Quercus robur L."},
                {"number": 2, "true_species_id": "0003", "true_species_name": "Pinus pinea L."},
                {"number": 3, "true_species_id": "0003", "true_species_name": "Pinus pinea L."},
            ]
        )
        predictions = {
            1: (Path("1.json"), {
                "image": "1.jpg", "model": "fusion_rf", "predicted_species": "0002",
                "predicted_species_name": "Quercus ilex L.",
                "top_k": [
                    {"species_id": "0002", "probability": .7},
                    {"species_id": "0001", "probability": .3},
                ],
            }),
            2: (Path("2.json"), {
                "image": "2.jpg", "model": "fusion_rf", "predicted_species": "0002",
                "predicted_species_name": "Quercus ilex L.",
                "top_k": [
                    {"species_id": "0002", "probability": .8},
                    {"species_id": "0003", "probability": .2},
                ],
            }),
            3: (Path("3.json"), {
                "image": "3.jpg", "model": "fusion_rf", "predicted_species": "0003",
                "predicted_species_name": "Pinus pinea L.",
                "top_k": [
                    {"species_id": "0003", "probability": .9},
                    {"species_id": "0002", "probability": .1},
                ],
            }),
        }

        detail = evaluate(truth, predictions, {"0001", "0002", "0003"}, top_k=2)
        self.assertFalse(bool(detail.loc[0, "prediction_correct"]))
        self.assertTrue(bool(detail.loc[0, "genus_correct"]))
        self.assertEqual(detail.loc[0, "true_genus"], "Quercus")
        self.assertEqual(detail.loc[0, "predicted_genus"], "Quercus")
        self.assertFalse(bool(detail.loc[1, "genus_correct"]))

        summary = build_summary(
            "experiment", Path("truth.xlsx"), "ordenadas", truth, predictions, [], detail, top_k=2
        )
        self.assertAlmostEqual(summary["direct_accuracy"], 1 / 3)
        self.assertAlmostEqual(summary["direct_genus_accuracy"], 2 / 3)


if __name__ == "__main__":
    unittest.main()
