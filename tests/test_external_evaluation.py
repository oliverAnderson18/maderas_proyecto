import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import numpy as np

from evaluate_external import build_summary, evaluate, load_experiment_config, main, scientific_genus
import json
import shutil
import uuid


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

        detail["predicted_genus_distance"] = ["Quercus", "Pinus", "Pinus"]
        detail["genus_distance_metric"] = "cosine"
        detail["genus_distance_supported"] = [True, True, True]
        detail["genus_distance_top_1"] = detail.predicted_genus_distance
        detail["genus_distance_top_2"] = ["Pinus", "Quercus", "Quercus"]
        summary = build_summary(
            "experiment", Path("truth.xlsx"), "ordenadas", truth, predictions, [], detail, top_k=2)
        self.assertAlmostEqual(summary["direct_accuracy"], 1 / 3)
        self.assertAlmostEqual(summary["direct_genus_accuracy"], 2 / 3)
        self.assertEqual(summary["genus_distance_accuracy"], 1.)
        self.assertEqual(summary["genus_distance_top_3_accuracy"], 1.)
        detail.loc[1, "genus_distance_supported"] = False
        detail.loc[2, "genus_distance_supported"] = False
        summary = build_summary(
            "experiment", Path("truth.xlsx"), "ordenadas", truth, predictions, [], detail, top_k=2)
        self.assertEqual(summary["genus_distance_supported_images"], 1)

    def test_existing_experiment_uses_saved_genus_settings(self):
        root = Path(__file__).resolve().parents[1] / "artifacts/test_tmp" / uuid.uuid4().hex
        root.mkdir(parents=True)
        try:
            (root / "dataset").mkdir()
            (root / "features").mkdir()
            (root / "genus_distance").mkdir()
            (root / "dataset/config_snapshot.json").write_text(json.dumps({"run_dir": "old"}))
            (root / "features/schema.json").write_text(json.dumps({
                "extraction_config": {"filter": {}, "yolo": {}, "dino": {}}}))
            settings = {"enabled": True, "metric": "mahalanobis"}
            (root / "genus_distance/config.json").write_text(json.dumps(settings))
            config, _ = load_experiment_config(root)
            self.assertEqual(config["genus_distance"], settings)
            self.assertEqual(config["run_dir"], str(root.resolve()))
        finally:
            shutil.rmtree(root)

    def test_external_main_adds_centroids_without_changing_species_results(self):
        from maderas.classify import GenusDistance
        root = Path(__file__).resolve().parents[1] / "artifacts/test_tmp" / uuid.uuid4().hex
        root.mkdir(parents=True)
        try:
            experiment = root / "artifacts/trial"
            (experiment / "classifiers").mkdir(parents=True)
            (experiment / "classifiers/selection.json").write_text(json.dumps({"candidate": "dino_rf"}))
            (experiment / "classifiers/dino_rf.joblib").touch()
            excel = root / "labels.xlsx"
            excel.touch()
            images = root / "images"
            images.mkdir()
            for number in (1, 2):
                (images / f"{number}.jpg").touch()
            train = pd.DataFrame({
                "species_id": ["0001", "0001", "0003", "0003"],
                "species_name": ["Quercus robur"] * 2 + ["Pinus pinea"] * 2,
                "split": ["train"] * 4, "dino_0": [-2., -1.8, 2., 1.8], "dino_1": [-1., -.9, 1., .9],
            })
            genus = GenusDistance().fit(train)
            vectors = pd.DataFrame({"dino_0": [-2., 2.], "dino_1": [-1., 1.]})
            truth = pd.DataFrame({"number": [1, 2], "true_species_id": ["0001", "9999"],
                                  "true_species_name": ["Quercus robur", "Fagus sylvatica"]})
            classifier = SimpleNamespace(
                steps=[("model", object())], classes_=["0001", "0002", "0003"],
                predict=lambda rows: ["0002", "0003"],
                predict_proba=lambda rows: np.array([[.2, .7, .1], [.05, .05, .9]]),
            )
            config = {"run_dir": str(experiment), "genus_distance": {"enabled": True, "metric": "cosine"}}
            argv = ["evaluate_external.py", "trial", "--images-dir", str(images), "--xlsx", str(excel), "--top-k", "2"]
            with patch("evaluate_external.ROOT", root), patch("sys.argv", argv), \
                 patch("evaluate_external.load_truth", return_value=truth), \
                 patch("evaluate_external.load_experiment_config", return_value=(config, {})), \
                 patch("evaluate_external.load_species_names", return_value={
                     "0001": "Quercus robur", "0002": "Quercus ilex", "0003": "Pinus pinea"}), \
                 patch("evaluate_external.extract_external_vectors", return_value=vectors), \
                 patch("maderas.classify.load_genus_model", return_value=genus), \
                 patch("evaluate_external.joblib.load", return_value=classifier):
                main()
            detail = pd.read_csv(experiment / "external_evaluation/dino_rf/external_predictions.csv")
            self.assertEqual(detail.predicted_genus_distance.tolist(), ["Quercus", "Pinus"])
            self.assertEqual(detail.genus_distance_supported.tolist(), [True, False])
            summary = json.loads((experiment / "external_evaluation/dino_rf/summary.json").read_text())
            self.assertEqual(summary["direct_accuracy"], 0.)
            self.assertEqual(summary["genus_distance_accuracy"], .5)
            self.assertEqual(summary["genus_distance_supported_accuracy"], 1.)
        finally:
            shutil.rmtree(root)


if __name__ == "__main__":
    unittest.main()
