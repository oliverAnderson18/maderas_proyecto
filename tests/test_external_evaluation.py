import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import numpy as np

from evaluate_external import build_summary, evaluate, load_experiment_config, main, model_predictions, scientific_genus
import json
import importlib.util
import shutil
import uuid


class ExternalGenusEvaluationTests(unittest.TestCase):
    def test_rotation_pooling_averages_species_probabilities(self):
        class Model:
            classes_ = np.array(["0001", "0002"])
            steps = [("model", SimpleNamespace())]

            def predict_proba(self, frame):
                probability = frame["p"].to_numpy()
                return np.column_stack((probability, 1 - probability))

            def predict(self, frame):
                return np.where(frame["p"].to_numpy() > .5, "0001", "0002")

        first = pd.DataFrame({"p": [.8]})
        second = pd.DataFrame({"p": [.1]})
        predictions, _ = model_predictions(Model(), "dino_svm", [1], [Path("1.jpg")], first, 2,
                                           {"0001": "A a", "0002": "B b"}, [first, second])
        payload = predictions[1][1]
        self.assertEqual(payload["predicted_species"], "0002")
        self.assertAlmostEqual(payload["top_k"][0]["probability"], .55)

    @unittest.skipUnless(importlib.util.find_spec("streamlit"), "Streamlit demo dependency is optional")
    def test_zoom_viewer_uses_saved_rankings_without_loading_models(self):
        import external_evaluation_app as viewer
        root = Path(__file__).resolve().parents[1] / "artifacts/test_tmp" / uuid.uuid4().hex
        directory = root / "trial/external_evaluation_zoom/dino_rf"
        directory.mkdir(parents=True)
        try:
            image = root / "1.jpg"
            pd.DataFrame({"candidate": ["dino_rf"]}).to_csv(directory.parent / "model_comparison.csv", index=False)
            (directory / "external_predictions.csv").touch()
            (directory / "summary.json").write_text("{}")
            # A stale model directory must not appear in this evaluation's model selector.
            stale = directory.parent / "dino_svm"
            stale.mkdir()
            (stale / "external_predictions.csv").touch()
            (stale / "summary.json").write_text("{}")
            pd.DataFrame([
                {"image": str(image), "rank": 1, "species_id": "0001", "species_name": "Quercus robur",
                 "probability": .7, "predicted_species": "0001"},
                {"image": str(image), "rank": 2, "species_id": "0003", "species_name": "Pinus pinea",
                 "probability": .3, "predicted_species": "0001"},
            ]).to_csv(directory / "rankings.csv", index=False)
            with patch.object(viewer, "ARTIFACTS", root), \
                 patch.object(viewer, "load_runtime", side_effect=AssertionError("No neural extraction in viewer")):
                self.assertEqual(viewer.available_experiments(), ["trial"])
                self.assertEqual(viewer.available_evaluations("trial"), ["external_evaluation_zoom"])
                self.assertEqual(viewer.available_models("trial", "external_evaluation_zoom"), ["dino_rf"])
                direct, ranking = viewer.calculate_ranking("trial", "dino_rf", image,
                                                           evaluation="external_evaluation_zoom")
            self.assertEqual(direct, "0001")
            self.assertEqual(ranking["Species ID"].tolist(), ["0001", "0003"])
            self.assertEqual(ranking.Confidence.tolist(), [.7, .3])
        finally:
            shutil.rmtree(root)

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
        self.check_external_main()

    def test_cpu_override_does_not_modify_saved_extraction_config(self):
        self.check_external_main(device="cpu")

    def test_manual_zoom_skips_yolo_and_preserves_baseline_results(self):
        self.check_external_main(zoom="2", models=["dino_rf"])

    def test_explicit_exclusions_omit_missing_images_and_keep_metrics_denominator(self):
        self.check_external_main(exclude=True)

    def test_unexcluded_missing_images_still_raise(self):
        from evaluate_external import find_numbered_images
        root = Path(__file__).resolve().parents[1] / "artifacts/test_tmp" / uuid.uuid4().hex
        root.mkdir(parents=True)
        try:
            (root / "1.jpg").touch()
            with self.assertRaisesRegex(FileNotFoundError, r"\[17, 23\]"):
                find_numbered_images(root, [1, 17, 23])
        finally:
            shutil.rmtree(root)

    def check_external_main(self, device=None, zoom=None, models=None, exclude=False):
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
            if exclude:
                truth = pd.concat([truth, pd.DataFrame({"number": [17, 23],
                    "true_species_id": ["0001", "0001"],
                    "true_species_name": ["Quercus robur", "Quercus robur"]})], ignore_index=True)
            classifier = SimpleNamespace(
                steps=[("model", object())], classes_=["0001", "0002", "0003"],
                predict=lambda rows: ["0002", "0003"],
                predict_proba=lambda rows: np.array([[.2, .7, .1], [.05, .05, .9]]),
            )
            saved_yolo = {"device": "auto", "imgsz": 800, "max_det": 600}
            config = {"run_dir": str(experiment), "yolo": saved_yolo,
                      "dino": {"tiles": 1},
                      "genus_distance": {"enabled": True, "metric": "cosine"}}
            argv = ["evaluate_external.py", "trial", "--images-dir", str(images), "--xlsx", str(excel), "--top-k", "2"]
            if device is not None:
                argv += ["--device", device]
            if exclude:
                argv += ["--exclude-numbers", "17", "23"]
            if zoom is not None:
                argv += ["--zoom", zoom]
                (experiment / "external_evaluation").mkdir()
                (experiment / "external_evaluation/model_comparison.csv").write_text("old baseline")
            if models:
                argv += ["--models", *models]
                (experiment / "classifiers/fusion_rf.joblib").touch()
            with patch("evaluate_external.ROOT", root), patch("sys.argv", argv), \
                 patch("evaluate_external.load_truth", return_value=truth), \
                 patch("evaluate_external.load_experiment_config", return_value=(config, {})), \
                 patch("evaluate_external.load_species_names", return_value={
                     "0001": "Quercus robur", "0002": "Quercus ilex", "0003": "Pinus pinea"}), \
                 patch("evaluate_external.extract_external_vectors", return_value=vectors) as extraction, \
                 patch("maderas.classify.load_genus_model", return_value=genus), \
                 patch("maderas.features.Extractor", return_value=SimpleNamespace()) as factory, \
                 patch("evaluate_external.joblib.load", return_value=classifier):
                main()
            actual_yolo = extraction.call_args.args[0]["yolo"]
            self.assertEqual(actual_yolo["device"], device or "auto")
            self.assertEqual(actual_yolo["imgsz"], 800)
            self.assertEqual(actual_yolo["max_det"], 600)
            self.assertEqual(saved_yolo["device"], "auto")
            self.assertFalse(extraction.call_args.kwargs["include_yolo"])
            self.assertEqual(extraction.call_args.kwargs["tiles"], 2 if zoom else 1)
            output = experiment / ("external_evaluation_zoom" if zoom else "external_evaluation")
            detail = pd.read_csv(output / "dino_rf/external_predictions.csv")
            self.assertEqual(detail.predicted_genus_distance.tolist(), ["Quercus", "Pinus"])
            self.assertEqual(detail.genus_distance_supported.tolist(), [True, False])
            summary = json.loads((output / "dino_rf/summary.json").read_text())
            self.assertEqual(summary["direct_accuracy"], 0.)
            self.assertEqual(summary["genus_distance_accuracy"], .5)
            self.assertEqual(summary["genus_distance_supported_accuracy"], 1.)
            self.assertEqual(summary["requested_inference_device"], device or "auto")
            self.assertEqual(summary["excluded_numbers"], [17, 23] if exclude else [])
            self.assertEqual(summary["truth_rows_before_exclusion"], 4 if exclude else 2)
            self.assertEqual(summary["evaluated_images"], 2)
            self.assertEqual(extraction.call_args.args[2], [images / "1.jpg", images / "2.jpg"])
            self.assertEqual(detail.number.tolist(), [1, 2])
            rankings = pd.read_csv(output / "dino_rf/rankings.csv", dtype={"species_id": str})
            self.assertEqual(len(rankings), 4)
            self.assertEqual(rankings.species_id.iloc[0], "0002")
            if zoom:
                self.assertEqual(summary["magnification"]["grid"], 2)
                self.assertEqual((experiment / "external_evaluation/model_comparison.csv").read_text(), "old baseline")
                factory.assert_called_once_with(config, load_yolo=False)
        finally:
            shutil.rmtree(root)


if __name__ == "__main__":
    unittest.main()
