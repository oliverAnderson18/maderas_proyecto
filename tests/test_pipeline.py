"""Small-scale tests without downloads or network training."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
import uuid
from contextlib import contextmanager
import shutil
from types import SimpleNamespace
from unittest.mock import patch
import zipfile

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from pycocotools import mask as coco_mask
import yaml

from maderas.common import load_config, read_json, file_hash, write_json, dataset_metadata
from maderas.prepare import annotation_polygons, filtered_labels, polygon_area, prepare
from maderas.splits import balanced_splits, quotas, species_quotas
from maderas.classify import BlockFeatures, GenusDistance, load_genus_model, train_classifiers, train_genus
from maderas.analyze import analyze
from maderas.features import anatomy_vector
from maderas.xlsx import load_species_ids

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def test_directory():
    """
    Prepares the dir. before the tests and cleans after finishing the tests.
    """
    # Standard mkdir also works under the Windows sandbox; tempfile uses private ACLs.
    path = ROOT / "artifacts" / "test_tmp" / uuid.uuid4().hex
    path.mkdir(parents=True)
    try:
        yield path
    finally:
        shutil.rmtree(path)


def fixture(directory):
    """
    Prepares controlled data for the tests, by creating a small artificial dataset.
    """
    directory = Path(directory)
    raw = directory / "raw_selected"
    (raw / "images").mkdir(parents=True)
    coco = {"images": [], "annotations": [], "categories": [{"id": 5, "name": "vaso"}, {"id": 9, "name": "radio"}]}
    for species in range(3):
        for number in range(6):
            index = species * 6 + number
            name = f"{species+1:04d}-{number+1}.png"
            image = np.zeros((64, 64, 3), dtype=np.uint8)
            image[:, :, species] = 90 + number * 20
            image[number:32+number, 16:48] = 230
            Image.fromarray(image).save(raw / "images" / name)
            coco["images"].append({"id": index, "file_name": name, "width": 64, "height": 64})
            coco["annotations"].append({"id": index, "image_id": index, "category_id": 5 if species != 2 else 9,
                                       "segmentation": [[16, 16, 48, 16, 48, 48, 16, 48]]})
    write_json(raw / "instances_selected.json", coco)
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    cfg["run_dir"] = str(directory / "run")
    cfg["data"]["raw_dir"] = str(raw)
    cfg["data"]["species_map"] = None
    cfg["data"]["eutr_species_xlsx"] = None
    cfg["split"]["balance_attempts"] = 20
    cfg["classifier"].update(rf_trees=15, n_jobs=1)
    cfg["genus_distance"]["enabled"] = False  # This fixture intentionally has no scientific names.
    cfg["yolo"].update(epochs=1, imgsz=64, batch=2, device="cpu", amp=False, patience=1)
    path = directory / "config.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return load_config(path)


def eutr_workbook(path, codes):
    """Create a minimal XLSX catalogue without adding an Excel dependency."""
    rows = ['<row r="1"><c r="A1" t="inlineStr"><is><t>CODIGO</t></is></c></row>']
    for row, code in enumerate(codes, start=2):
        rows.append(
            f'<row r="{row}"><c r="A{row}" t="inlineStr"><is><t>{code}</t></is></c></row>'
        )
    worksheet = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<sheetData>{"".join(rows)}</sheetData></worksheet>'
    )
    workbook = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets><sheet name="EUTR" sheetId="1" r:id="rId1"/></sheets></workbook>'
    )
    relationships = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
        'Target="worksheets/sheet1.xml"/></Relationships>'
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("xl/workbook.xml", workbook)
        archive.writestr("xl/_rels/workbook.xml.rels", relationships)
        archive.writestr("xl/worksheets/sheet1.xml", worksheet)


class PipelineTests(unittest.TestCase):
    """
    Groups all tests. Verifies that two values are equal, decimals with tolerance, True or False and
    that whilst executing, the errors launched are the ones that are expected.
    """
    def test_anatomy_from_predictions_and_empty_images(self):
        """
        Simulates YOLO prediction and verfies its structure.
        """
        import torch
        result = SimpleNamespace(
            boxes=SimpleNamespace(cls=torch.tensor([0, 1]), conf=torch.tensor([.8, .9])),
            masks=SimpleNamespace(xyn=[np.array([[0, 0], [.4, 0], [.4, .4], [0, .4]]),
                                       np.array([[0, 0], [.04, 0], [.04, .04], [0, .04]])]))
        vector = anatomy_vector(result, 2, .003)
        self.assertEqual(len(vector), 15)
        self.assertEqual(vector[0], 1)
        self.assertAlmostEqual(vector[2], .16)
        self.assertEqual(vector[8], 0)
        np.testing.assert_array_equal(anatomy_vector(SimpleNamespace(boxes=None, masks=None), 2, .003), np.zeros(15))

    def test_area_and_threshold(self):
        """
        Verifies that the area is calculated properly and the filtered areas are aswell.
        """
        self.assertAlmostEqual(polygon_area([[0, 0], [.5, 0], [.5, .5], [0, .5]]), .25)
        anns = [{"category_id": 5, "segmentation": [[0, 0, 50, 0, 50, 50, 0, 50]]}]
        self.assertEqual(len(filtered_labels(anns, 100, 100, {5: 0}, .25)[0]), 1)
        self.assertEqual(len(filtered_labels(anns, 100, 100, {5: 0}, .251)[0]), 0)

    def test_eutr_catalog_filters_dataset_before_splitting(self):
        with test_directory() as directory:
            cfg = fixture(directory)
            workbook = directory / "eutr.xlsx"
            eutr_workbook(workbook, ["0001", "0002", "0700/0701", ""])
            self.assertEqual(load_species_ids(workbook, "EUTR"), {"0001", "0002", "0700", "0701"})
            cfg["data"]["eutr_species_xlsx"] = str(workbook)
            cfg["data"]["eutr_species_sheet"] = "EUTR"

            report = prepare(cfg)

            manifest = pd.read_csv(
                Path(cfg["run_dir"]) / "dataset" / "manifest.csv",
                dtype={"species_id": str},
            )
            self.assertEqual(set(manifest.species_id), {"0001", "0002"})
            self.assertEqual(report["available_images"], 12)
            self.assertEqual(report["species"], 2)
            self.assertEqual(report["excluded_non_eutr_images"], 6)
            self.assertEqual(report["excluded_non_eutr_species"], {"0003": 6})

    def test_rle_support_and_holes(self):
        """
        Verifies that the pipeline can use RLE and polygons.
        """
        mask = np.zeros((32, 32), np.uint8)
        mask[3:29, 3:29] = 1
        mask[12:17, 12:17] = 0
        rle = coco_mask.encode(np.asfortranarray(mask))
        rle["counts"] = rle["counts"].decode()
        parts, holes = annotation_polygons({"segmentation": rle}, 32, 32)
        self.assertEqual(len(parts), 1)
        self.assertEqual(holes, 1)
        self.assertGreater(polygon_area(parts[0]), 0)

    def test_stratification_duplicates_and_reproducibility(self):
        """
        Creates a small set with 2 speceis and duplicated images, and sees if the 
        reproducibility, duplicates, stratification and representation of low image species
        mechanisms work.
        """
        frame = pd.DataFrame({"species_id": ["0001"]*7+["0002"]*6,
                              "sha256": ["a", "a", "b", "c", "d", "e", "f"]+[f"x{i}" for i in range(6)]})
        presence = np.ones((len(frame), 2), dtype=int)
        one, _ = balanced_splits(frame, presence, [.7, .15, .15], 42, 10)
        two, _ = balanced_splits(frame, presence, [.7, .15, .15], 42, 10)
        np.testing.assert_array_equal(one, two)
        self.assertEqual(one[0], one[1])
        for species in frame.species_id.unique():
            self.assertEqual(set(one[frame.species_id == species]), {"train", "val", "test"})
        with self.assertRaises(ValueError):
            quotas(2, [.7, .15, .15])
        allocations = species_quotas([11] * 96, [.7, .15, .15])
        np.testing.assert_array_equal(allocations.sum(axis=0), quotas(1056, [.7, .15, .15]))
        self.assertTrue((allocations >= 1).all())

    def test_no_validation_fit_in_transformer(self):
        """
        Verifies that data leakage is no ocurring.
        """
        train = pd.DataFrame({"yolo_a": [1., 3.], "dino_a": [2., 4.]})
        transform = BlockFeatures().fit(train)
        before = transform.blocks_[0][1].mean_.copy()
        transform.transform(pd.DataFrame({"yolo_a": [1000.], "dino_a": [-2000.]}))
        np.testing.assert_array_equal(transform.blocks_[0][1].mean_, before)

    def test_verification_reports_are_scoped_to_each_experiment(self):
        """Audit and preparation export reports without changing another experiment."""
        with test_directory() as directory:
            cfg = fixture(directory)
            prepare(cfg, audit_only=True)
            first = Path(cfg["run_dir"]) / "verification"
            filenames = ("preparation_report.json", "species_by_split.csv", "traits_by_split.csv")
            original = {name: file_hash(first / name) for name in filenames}
            for name in filenames:
                self.assertEqual(original[name], file_hash(Path(cfg["run_dir"]) / "data_audit" / name))
            other = copy.deepcopy(cfg)
            other["run_dir"] = str(directory / "second_run")
            prepare(other)
            for name in filenames:
                self.assertEqual(original[name], file_hash(first / name))
                self.assertEqual(file_hash(Path(other["run_dir"]) / "verification" / name),
                                 file_hash(Path(other["run_dir"]) / "dataset" / name))
            prepare(cfg)
            self.assertFalse(read_json(first / "preparation_report.json")["audit_only"])

    def test_preparation_classification_and_analysis(self):
        """
        Integrates all tests.
        """
        with test_directory() as directory:
            cfg = fixture(directory)
            source = Path(cfg["data"]["raw_dir"]) / "instances_selected.json"
            original = file_hash(source)
            report = prepare(cfg)
            self.assertEqual(report["available_images"], 18)
            self.assertEqual(file_hash(source), original)
            out = Path(cfg["run_dir"])
            manifest = pd.read_csv(out / "dataset/manifest.csv", dtype={"species_id": str, "image_id": str})
            self.assertEqual(manifest.groupby(["species_id", "split"]).size().min(), 1)
            self.assertFalse((out / "dataset/data.yaml").read_text().find("images/train") == -1)
            # Informative synthetic descriptors test the tabular stages without neural networks.
            rng = np.random.default_rng(10)
            ids = manifest.species_id.astype(int).to_numpy() - 1
            yolo = np.eye(3)[ids] + rng.normal(0, .015, (18, 3))
            dino = np.eye(3)[ids] + rng.normal(0, .015, (18, 3))
            columns = [f"yolo_{i}" for i in range(3)] + [f"dino_{i}" for i in range(3)]
            vectors = manifest[["image_id", "file_name", "species_id", "species_name", "split"]].copy()
            vectors[columns] = np.concatenate([yolo, dino], axis=1)
            features = out / "features"
            features.mkdir()
            vectors.to_csv(features / "vectors.csv", index=False)
            write_json(features / "schema.json", {"columns": columns,
                       "manifest_sha256": dataset_metadata(cfg)["manifest_sha256"],
                       "vectors_sha256": file_hash(features / "vectors.csv")})
            result = train_classifiers(cfg)
            self.assertGreaterEqual(result["accuracy"], .9)
            self.assertGreaterEqual(result["genus_accuracy"], .9)
            validation = pd.read_csv(out / "classifiers/validation_comparison.csv")
            self.assertIn("genus_accuracy", validation.columns)
            self.assertTrue({"train_accuracy", "train_genus_accuracy"}.issubset(validation.columns))
            test_predictions = pd.read_csv(out / "classifiers/test_predictions.csv")
            self.assertTrue({"true_genus", "predicted_genus", "genus_correct"}.issubset(test_predictions.columns))
            self.assertTrue((out / "classifiers/per_genus_report.csv").is_file())
            self.assertTrue((out / "classifiers/genus_confusion_matrix.csv").is_file())
            self.assertEqual(len(list((out / "classifiers").glob("*.joblib"))), 10)
            best = joblib.load(out / "classifiers/best.joblib")
            cols, scaler = best.named_steps["features"].blocks_[0]
            np.testing.assert_allclose(scaler.mean_, vectors.loc[vectors.split == "train", cols].mean().to_numpy())
            cfg["analysis"]["split"] = "train"  # Train has multiple images per species to test within-species distances.
            summary = analyze(cfg)
            self.assertEqual(set(summary), {"yolo", "dino", "fusion"})
            self.assertGreater(summary["fusion"]["intra_pairs"], 0)
            self.assertLess(summary["fusion"]["mean_intra_distance"], summary["fusion"]["mean_inter_distance"])
            self.assertTrue((out / "analysis/fusion/pca.png").is_file())
            # Changed preparation settings must not silently reuse an existing dataset.
            altered = copy.deepcopy(cfg)
            altered["filter"]["min_area_fraction"] = .1
            with self.assertRaises(ValueError):
                dataset_metadata(altered)


class GenusDistanceTests(unittest.TestCase):
    def frame(self):
        rng = np.random.default_rng(4)
        rows = []
        for i, (name, center) in enumerate([
            ("Quercus robur", [3., .2, .5]), ("Quercus ilex", [.2, 3., .5]),
            ("Pinus pinea", [-3., -.2, -.5]), ("Pinus sylvestris", [-.2, -3., -.5]),
        ], start=1):
            for j in range(5):
                vector = np.asarray(center) + rng.normal(0, .02, 3)
                rows.append({"species_id": f"{i:04d}", "species_name": name,
                             "image_id": str(len(rows)), "file_name": f"{i}_{j}.jpg",
                             "split": "train" if j < 3 else "val" if j == 3 else "test",
                             **{f"dino_{k}": value for k, value in enumerate(vector)}})
        return pd.DataFrame(rows)

    def test_metrics_and_scaler_fit_only_on_train(self):
        frame = self.frame()
        train = frame[frame.split == "train"]
        test = frame[frame.split == "test"]
        for metric in ("cosine", "euclidean", "mahalanobis"):
            model = GenusDistance(metric).fit(train)
            columns, scaler = model.features_.blocks_[0]
            np.testing.assert_allclose(scaler.mean_, train[columns].mean())
            original = scaler.mean_.copy()
            detail = model.predict_details(test)
            self.assertEqual(detail.predicted_genus_distance.tolist(), ["Quercus", "Quercus", "Pinus", "Pinus"])
            self.assertTrue((detail.genus_distance_margin >= 0).all())
            shifted = test.copy()
            shifted[columns] += 1000
            model.predict(shifted)
            np.testing.assert_array_equal(scaler.mean_, original)
            with self.assertRaisesRegex(ValueError, "training rows"):
                GenusDistance(metric).fit(frame)

    def test_centroids_and_mahalanobis_formula(self):
        frame = self.frame()
        train = frame[frame.split == "train"]
        query = frame[frame.split == "val"]
        model = GenusDistance("mahalanobis").fit(train)
        reference = model.features_.transform(train)
        labels = train.species_id.to_numpy()
        for i, species in enumerate(model.classes_):
            np.testing.assert_allclose(model.means_[i], reference[labels == species].mean(axis=0))
        vectors = model.features_.transform(query)
        difference = vectors[:, None, :] - model.means_[None, :, :]
        precision = model.whiten_ @ model.whiten_.T
        squared = np.einsum("nsi,ij,nsj->ns", difference, precision, difference)
        np.testing.assert_allclose(model.predict_details(query).genus_distance_value,
                                   np.sqrt(squared.min(axis=1)), rtol=1e-6, atol=1e-6)

    def test_euclidean_formula_without_covariance_whitening(self):
        frame = self.frame()
        train = frame[frame.split == "train"]
        query = frame[frame.split == "val"]
        model = GenusDistance("euclidean").fit(train)
        vectors = model.features_.transform(query)
        distances = np.linalg.norm(vectors[:, None, :] - model.means_[None, :, :], axis=2)
        detail = model.predict_details(query)
        np.testing.assert_allclose(detail.genus_distance_value, distances.min(axis=1), atol=1e-7)
        self.assertFalse(hasattr(model, "whiten_"))
        self.assertEqual(set(detail.genus_distance_metric), {"euclidean"})

    def test_margin_uses_distinct_genera_and_single_genus_is_null(self):
        frame = self.frame()
        train = frame[frame.split == "train"]
        model = GenusDistance().fit(train)
        query = frame.iloc[[3]]
        from sklearn.metrics.pairwise import cosine_distances
        distances = cosine_distances(model.features_.transform(query), model.means_)[0]
        genus_distances = sorted(distances[model.species_genera_ == g].min() for g in model.genera_)
        self.assertAlmostEqual(model.predict_details(query).genus_distance_margin.iloc[0],
                               genus_distances[1] - genus_distances[0])
        one = train.copy()
        one["species_name"] = one.species_name.str.replace("Pinus", "Quercus")
        result = GenusDistance().fit(one).predict_details(query)
        self.assertIsNone(result.genus_distance_margin.iloc[0])

    def test_train_exports_and_model_provenance(self):
        frame = self.frame()
        with test_directory() as directory:
            cfg = {"run_dir": str(directory), "genus_distance": {"enabled": True, "metric": "cosine"}}
            schema = {"vectors_sha256": "original-vectors"}
            with patch("maderas.classify.load_vectors", return_value=(frame, schema)):
                scores = train_genus(cfg)
                self.assertEqual(scores["val"]["accuracy"], 1.)
                self.assertEqual(scores["test"]["accuracy"], 1.)
                with self.assertRaises(FileExistsError):
                    train_genus(cfg)
            model = load_genus_model(cfg, schema)
            self.assertEqual(model.metric, "cosine")
            metadata = read_json(directory / "genus_distance/cosine/metadata.json")
            self.assertEqual(metadata["n_train_images"], 12)
            self.assertEqual(metadata["fit_split"], "train")
            self.assertTrue((directory / "genus_distance/cosine/per_genus_report.csv").is_file())
            with self.assertRaisesRegex(ValueError, "different vectors"):
                load_genus_model(cfg, {"vectors_sha256": "changed"})
            cfg["genus_distance"]["metric"] = "mahalanobis"
            with patch("maderas.classify.load_vectors", return_value=(frame, schema)):
                train_genus(cfg)
            self.assertTrue((directory / "genus_distance/cosine/model.joblib").is_file())
            self.assertEqual(load_genus_model(cfg, schema).metric, "mahalanobis")
            cfg["genus_distance"]["metric"] = "euclidean"
            with patch("maderas.classify.load_vectors", return_value=(frame, schema)):
                train_genus(cfg)
            self.assertEqual(load_genus_model(cfg, schema).metric, "euclidean")
            metadata = read_json(directory / "genus_distance/euclidean/metadata.json")
            self.assertIsNone(metadata["covariance_estimator"])
            cfg["genus_distance"]["enabled"] = False
            self.assertIsNone(load_genus_model(cfg, schema))

    def test_invalid_metric_names_and_degenerate_covariance(self):
        frame = self.frame()
        train = frame[frame.split == "train"].copy()
        with self.assertRaisesRegex(ValueError, "metric"):
            GenusDistance("manhattan").fit(train)
        invalid = train.copy()
        invalid["species_name"] = invalid.species_id
        with self.assertRaisesRegex(ValueError, "scientific"):
            GenusDistance().fit(invalid)
        for species, rows in train.groupby("species_id"):
            train.loc[rows.index, ["dino_0", "dino_1", "dino_2"]] = rows.iloc[0][["dino_0", "dino_1", "dino_2"]].to_numpy()
        detail = GenusDistance("mahalanobis").fit(train).predict_details(train)
        self.assertTrue(np.isfinite(detail.genus_distance_value).all())

    def test_config_rejects_invalid_genus_settings(self):
        with test_directory() as directory:
            cfg = fixture(directory)
            path = directory / "config.yaml"
            cfg["genus_distance"] = {"enabled": True, "metric": "euclidean"}
            path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
            self.assertEqual(load_config(path)["genus_distance"]["metric"], "euclidean")
            for settings in ({"enabled": True, "metric": "manhattan"},
                             {"enabled": "false", "metric": "cosine"}, "cosine"):
                cfg["genus_distance"] = settings
                path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "genus_distance"):
                    load_config(path)

    def test_predict_json_keeps_species_and_adds_genus(self):
        from maderas.features import anatomy_columns
        from maderas.predict import Predictor
        frame = self.frame()
        genus = GenusDistance().fit(frame[frame.split == "train"])
        query = frame[frame.split == "val"].iloc[[0]]
        predictor = Predictor.__new__(Predictor)
        predictor.genus_model = genus
        predictor.selection = {"candidate": "dino_rf"}
        predictor.species_map = {"0001": "Quercus robur", "0003": "Pinus pinea"}
        predictor.schema = {"columns": anatomy_columns(1) + [f"dino_{k:03d}" for k in range(3)]}
        # Align the synthetic training feature names with the real extractor schema.
        train = frame[frame.split == "train"].rename(columns={f"dino_{k}": f"dino_{k:03d}" for k in range(3)})
        predictor.genus_model = GenusDistance().fit(train)
        predictor.extractor = SimpleNamespace(class_names=["trait"], batch=lambda paths: (
            np.zeros((1, 8)), query[["dino_0", "dino_1", "dino_2"]].to_numpy()))
        predictor.pipeline = SimpleNamespace(
            classes_=np.asarray(["0001", "0003"]), predict=lambda rows: np.asarray(["0003"]),
            predict_proba=lambda rows: np.asarray([[.1, .9]]))
        result = predictor.predict(Path("image.jpg"))
        self.assertEqual(result["predicted_species"], "0003")
        self.assertEqual(result["predicted_genus_distance"], "Quercus")
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
