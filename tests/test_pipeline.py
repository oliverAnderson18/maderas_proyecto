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

from maderas.common import dino_signature, load_config, magnification_settings, read_json, file_hash, write_json, dataset_metadata
from maderas.prepare import annotation_polygons, filtered_labels, polygon_area, prepare
from maderas.splits import balanced_splits, quotas, species_quotas
from maderas.classify import BlockFeatures, GenusDistance, SpeciesRejector, load_genus_model, train_classifiers, train_genus
from maderas.analyze import analyze
from maderas.features import anatomy_vector, Extractor, resolve_magnification, tile_boxes, extract, load_vectors
from maderas.xlsx import load_species_ids

ROOT = Path(__file__).resolve().parents[1]


class SpeciesRejectionTests(unittest.TestCase):
    def test_train_only_threshold_and_unknown_decision(self):
        train = pd.DataFrame({"species_id": ["0001"] * 3 + ["0002"] * 3 + ["0003"] * 3,
                              "split": ["train"] * 9,
                              "dino_000": [3, 3.1, 2.9, -3, -3.1, -2.9, 0, .1, -.1],
                              "dino_001": [0, .1, -.1, 0, .1, -.1, 3, 3.1, 2.9]})
        model = SpeciesRejector(.95).fit(train)
        self.assertEqual(model.calibration_["known_calibration_images"], 9)
        self.assertLess(model.calibration_["other_species_proxy_false_acceptance"], 1)
        detail = model.predict_details(pd.DataFrame({"dino_000": [3, 0], "dino_001": [0, -3]}))
        self.assertTrue(bool(detail.species_rejection_accepted.iloc[0]))
        self.assertFalse(bool(detail.species_rejection_accepted.iloc[1]))
        with self.assertRaises(ValueError):
            SpeciesRejector().fit(train.assign(split="val"))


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
    cfg["classifier"].update(target="species", average_training_views=False)
    cfg["genus_rejection"] = {"enabled": False}  # These fixtures classify species.
    cfg["data"]["mode"] = "coco"
    cfg["wide_augment"] = {"copies": 0}  # These fixtures test legacy augmentation separately.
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
        predictor.cfg = {"dino": {"tiles": 1}}
        predictor.genus_model = genus
        predictor.selection = {"candidate": "dino_rf"}
        predictor.species_map = {"0001": "Quercus robur", "0003": "Pinus pinea"}
        predictor.schema = {"columns": anatomy_columns(1) + [f"dino_{k:03d}" for k in range(3)]}
        # Align the synthetic training feature names with the real extractor schema.
        train = frame[frame.split == "train"].rename(columns={f"dino_{k}": f"dino_{k:03d}" for k in range(3)})
        predictor.genus_model = GenusDistance().fit(train)
        predictor.extractor = SimpleNamespace(class_names=["trait"], batch=lambda paths, **kwargs: (
            np.zeros((1, 8)), query[["dino_0", "dino_1", "dino_2"]].to_numpy()))
        predictor.pipeline = SimpleNamespace(
            classes_=np.asarray(["0001", "0003"]), predict=lambda rows: np.asarray(["0003"]),
            predict_proba=lambda rows: np.asarray([[.1, .9]]))
        result = predictor.predict(Path("image.jpg"))
        self.assertEqual(result["predicted_species"], "0003")
        self.assertEqual(result["predicted_genus_distance"], "Quercus")
        json.dumps(result, allow_nan=False)


class MagnificationTests(unittest.TestCase):
    def extractor(self):
        import torch
        extractor = Extractor.__new__(Extractor)
        extractor.cfg = {"dino": {"batch": 2, "tile_batch": 2}}
        extractor.device = torch.device("cpu")
        extractor.tiles = 1
        extractor.class_names = ["vessel", "ray"]
        extractor.yolo = None
        extractor.transform = lambda image: torch.tensor(np.asarray(image).copy()).permute(2, 0, 1).float()
        extractor.tile_transform = extractor.transform
        extractor.batch_sizes = []
        def forward(tensors):
            extractor.batch_sizes.append(len(tensors))
            return tensors.mean(dim=(2, 3))
        extractor.dino = forward
        return extractor

    def test_grid_covers_odd_sized_image_without_overlap(self):
        coverage = np.zeros((7, 11), int)
        boxes = tile_boxes(11, 7, 3)
        self.assertEqual(len(boxes), 9)
        for left, top, right, bottom in boxes:
            coverage[top:bottom, left:right] += 1
        np.testing.assert_array_equal(coverage, np.ones((7, 11)))
        for invalid in (0, -1, 8, 1.5, True):
            with self.assertRaises(ValueError):
                tile_boxes(11, 7, invalid)

    def test_streaming_dino_averages_views_and_preserves_dimensions(self):
        rng = np.random.default_rng(15)
        images = [Image.fromarray(rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)) for _ in range(2)]
        extractor = self.extractor()
        expected = np.stack([np.asarray(image).mean(axis=(0, 1)) for image in images])
        np.testing.assert_allclose(extractor.dino_vectors(images, tiles=2), expected)
        self.assertEqual(max(extractor.batch_sizes), 2)
        self.assertEqual(sum(extractor.batch_sizes), 8)
        np.testing.assert_allclose(extractor.dino_vectors(images, tiles=1), expected)
        with test_directory() as directory:
            paths = []
            for i, image in enumerate(images):
                path = directory / f"{i}.png"
                image.save(path)
                paths.append(path)
            anatomy, dino = extractor.batch(paths, tiles=2, include_yolo=False)
            np.testing.assert_array_equal(anatomy, np.zeros((2, 15)))
            np.testing.assert_allclose(dino, expected)
            with self.assertRaisesRegex(ValueError, "YOLO was not loaded"):
                extractor.batch(paths)

    def test_manual_zoom_and_legacy_descriptor_signature(self):
        cfg = {"dino": {"tiles": 4}, "magnification": {"enabled": True, "zoom": 2.0}}
        report, table = resolve_magnification(cfg, None, [])
        self.assertEqual((report["training_grid"], report["grid"]), (4, 8))
        self.assertEqual(report["effective_zoom"], 2.)
        self.assertTrue(table.empty)
        cfg["magnification"]["enabled"] = False
        self.assertEqual(resolve_magnification(cfg, None, [])[0]["grid"], 4)
        old = {"model": "dinov2_vits14", "image_size": 224, "batch": 2}
        self.assertEqual(dino_signature(old), dino_signature({**old, "tiles": 1, "tile_batch": 3, "batch": 8}))
        self.assertNotEqual(dino_signature(old), dino_signature({**old, "tiles": 4}))

    def test_auto_zoom_uses_only_training_vectors_and_no_truth(self):
        frame = pd.DataFrame({"split": ["train"] * 4 + ["val", "test"],
                              "dino_0": [-2., -1., 1., 2., 9000., -9000.],
                              "dino_1": [-.1, -.2, .2, .1, -9000., 9000.]})
        cfg = {"seed": 42, "dino": {"tiles": 1}, "magnification": {
            "enabled": True, "mode": "auto", "grids": [2, 3], "sample_size": 2}}
        calls = []
        def vectors(images, tiles):
            calls.append(tiles)
            return np.array([[0., 10.] if tiles == 1 else [-2., -.1]])
        extractor = SimpleNamespace(dino_vectors=vectors)
        with test_directory() as directory:
            paths = []
            for i in range(3):
                path = directory / f"{i}.png"
                Image.new("RGB", (8, 8)).save(path)
                paths.append(path)
            with patch("maderas.features.load_vectors", return_value=(frame, {})):
                first, table = resolve_magnification(cfg, extractor, paths)
                second, again = resolve_magnification(cfg, extractor, paths)
            self.assertEqual(first["grid"], 2)
            self.assertEqual(first, second)
            pd.testing.assert_frame_equal(table, again)
            self.assertEqual(table.file.nunique(), 2)
            self.assertEqual(set(calls), {1, 2, 3})
            self.assertIn("not physical scale", first["warning"])
            # Equal distance at every scale must retain the training grid.
            extractor.dino_vectors = lambda images, tiles: np.array([[-2., -.1]])
            with patch("maderas.features.load_vectors", return_value=(frame, {})):
                unchanged, _ = resolve_magnification(cfg, extractor, paths)
            self.assertEqual(unchanged["grid"], 1)

    def test_invalid_zoom_settings(self):
        for values in ({"zoom": 0}, {"zoom": float("nan")}, {"zoom": -2}, {"mode": "bad"},
                       {"sample_size": 0}, {"grids": []}, {"grids": [1.2]}, {"min_gain": 1}, {"enabled": "false"}):
            with self.assertRaises(ValueError):
                magnification_settings({"magnification": values})


class AugmentationAndCropTests(unittest.TestCase):
    def test_augmentation_reproducible_and_can_be_identity(self):
        from maderas.common import augment_settings
        from maderas.features import augment_image
        image = Image.fromarray(np.arange(48 * 64 * 3, dtype=np.uint8).reshape(48, 64, 3))
        settings = augment_settings({})
        first, log = augment_image(image, np.random.default_rng(42), settings)
        again, second_log = augment_image(image, np.random.default_rng(42), settings)
        np.testing.assert_array_equal(np.asarray(first), np.asarray(again))
        self.assertEqual(log, second_log)
        settings.update(scale=[1, 1], rotation_angles=[0], flip_types=["none"], color=0, clahe_probability=0)
        identity, _ = augment_image(image, np.random.default_rng(7), settings)
        np.testing.assert_array_equal(np.asarray(identity), np.asarray(image))

    def test_augmented_vectors_train_only_and_both_extractors_recomputed(self):
        from maderas.features import augmented_vectors, load_training_views
        from maderas.common import augment_settings
        with test_directory() as directory:
            paths = []
            for i in range(3):
                p = directory / f"{i}.png"
                Image.new("RGB", (32, 32), (i * 30 + 40, 80, 90)).save(p)
                paths.append(p)
            frame = pd.DataFrame({"image_id": ["1", "2", "3"], "file_name": [p.name for p in paths],
                "species_id": ["0001"] * 3, "species_name": ["Quercus robur"] * 3,
                "split": ["train", "val", "test"], "image_path": paths,
                "sha256": [file_hash(p) for p in paths], "yolo_0": [1.] * 3, "dino_0": [2.] * 3})
            calls = []
            extractor = SimpleNamespace(
                dino_vectors=lambda images: np.asarray([[3.]]),
                yolo_vectors=lambda images: calls.append(images[0].size) or np.asarray([[7.]]))
            cfg = {"seed": 42, "augment": {"views_per_image": 2}, "run_dir": str(directory)}
            augmented = augmented_vectors(cfg, extractor, frame, ["yolo_0", "dino_0"])
            self.assertEqual(len(augmented), 2)
            self.assertEqual(set(augmented.image_id), {"1"})
            self.assertEqual(set(augmented.split), {"train"})
            self.assertEqual(augmented.yolo_0.tolist(), [7., 7.])
            self.assertEqual(len(calls), 2)
            features = directory / "features"
            features.mkdir()
            augmented.to_csv(features / "augmented.csv", index=False)
            schema = {"columns": ["yolo_0", "dino_0"], "augmented_rows": 2,
                      "augment": augment_settings(cfg), "augmented_sha256": file_hash(features / "augmented.csv")}
            with patch("maderas.features.manifest", return_value=frame):
                pool = load_training_views(cfg, frame, schema)
                self.assertEqual(len(pool), 3)
                self.assertTrue(pool.split.eq("train").all())
                augmented.loc[0, "image_id"] = "2"
                augmented.to_csv(features / "augmented.csv", index=False)
                schema["augmented_sha256"] = file_hash(features / "augmented.csv")
                with self.assertRaisesRegex(ValueError, "not in train"):
                    load_training_views(cfg, frame, schema)

    def test_wood_crop_dark_edges_and_dark_holes(self):
        from maderas.common import external_preprocess_settings
        from maderas.prepare import wood_crop_box
        import cv2
        pixels = np.zeros((300, 400, 3), np.uint8)
        cv2.circle(pixels, (200, 150), 130, (160, 145, 120), -1)
        cv2.circle(pixels, (200, 150), 15, (0, 0, 0), -1)
        image = Image.fromarray(pixels)
        box, threshold = wood_crop_box(image, external_preprocess_settings({}))
        self.assertEqual(box[2] - box[0], box[3] - box[1])
        self.assertGreater(box[2] - box[0], 140)
        self.assertGreater(threshold, 30)
        self.assertGreater(box[0], 40)
        disabled = external_preprocess_settings({"external_preprocess": {"crop_wood": False}})
        self.assertEqual(wood_crop_box(image, disabled)[0], (0, 0, 400, 300))
        with self.assertRaisesRegex(ValueError, "No bright"):
            wood_crop_box(Image.new("RGB", (100, 100)), external_preprocess_settings({}))

    def test_external_preparation_preserves_source_and_verifies_crop(self):
        from maderas.prepare import prepare_external
        from evaluate_external import load_external_manifest
        with test_directory() as directory:
            source = directory / "original"
            source.mkdir()
            photo = source / "0001-1.png"
            Image.new("RGB", (80, 60), (160, 130, 100)).save(photo)
            digest = file_hash(photo)
            names = directory / "species.json"
            write_json(names, {"0001": "Quercus robur"})
            cfg = {"data": {"species_map": str(names)}}
            train = pd.DataFrame({"split": ["train"], "species_id": ["0001"],
                                  "species_name": ["Quercus robur"], "sha256": ["different"]})
            output = directory / "prepared"
            with patch("maderas.prepare.manifest", return_value=train):
                table = prepare_external(cfg, source, output)
            self.assertEqual(file_hash(photo), digest)
            self.assertEqual(len(table), 1)
            truth, paths = load_external_manifest(output / "manifest.csv")
            self.assertEqual(truth.true_species_id.tolist(), ["0001"])
            self.assertEqual(len(paths), 1)
            self.assertTrue(list((output / "review").glob("*.jpg")))
            Image.new("RGB", (10, 10)).save(paths[0])
            with self.assertRaisesRegex(ValueError, "changed"):
                load_external_manifest(output / "manifest.csv")

    def test_invalid_augmentation_and_crop_configuration(self):
        from maderas.common import augment_settings, external_preprocess_settings
        for values in ({"views_per_image": -1}, {"scale": [.9, .5]}, {"rotation_angles": [45]},
                       {"flip_types": ["bad"]}, {"color": 2}, {"clahe_probability": float("nan")}):
            with self.assertRaises(ValueError):
                augment_settings({"augment": values})
        for values in ({"mask_side": 0}, {"relative_level": -1}, {"erosion": 2}):
            with self.assertRaises(ValueError):
                external_preprocess_settings({"external_preprocess": values})

    def test_all_classifiers_and_centroids_fit_augmented_train_not_val_test(self):
        from maderas.common import augment_settings
        with test_directory() as directory:
            cfg = fixture(directory)
            cfg["genus_distance"] = {"enabled": True, "metric": "mahalanobis"}
            cfg["augment"] = {"views_per_image": 1}
            rng = np.random.default_rng(4)
            records = []
            for species in range(3):
                for index, split in enumerate(["train", "train", "train", "val", "test"]):
                    vector = np.eye(3)[species] + rng.normal(0, .03, 3)
                    records.append({"image_id": str(len(records)), "file_name": f"{len(records)}.png",
                        "species_id": f"{species + 1:04d}", "species_name": f"Genus{species} species",
                        "sha256": f"hash{len(records)}", "split": split,
                        **{f"yolo_{j}": value for j, value in enumerate(vector)},
                        **{f"dino_{j}": value for j, value in enumerate(vector)}})
            frame = pd.DataFrame(records)
            augmented = frame.loc[frame.split.eq("train")].copy().reset_index(drop=True)
            augmented["view"] = 0
            augmented["source_sha256"] = augmented.sha256
            augmented["dino_0"] += .12
            features = Path(cfg["run_dir"]) / "features"
            features.mkdir(parents=True)
            augmented.to_csv(features / "augmented.csv", index=False)
            columns = [f"{prefix}_{j}" for prefix in ("yolo", "dino") for j in range(3)]
            schema = {"columns": columns, "vectors_sha256": "fixture", "augmented_rows": len(augmented),
                      "augmented_sha256": file_hash(features / "augmented.csv"), "augment": augment_settings(cfg)}
            with patch("maderas.classify.load_vectors", return_value=(frame, schema)), \
                 patch("maderas.features.manifest", return_value=frame):
                train_classifiers(cfg)
            out = Path(cfg["run_dir"])
            comparison = pd.read_csv(out / "classifiers/validation_comparison.csv")
            self.assertTrue(comparison.fit_vectors.eq(18).all())
            self.assertTrue(comparison.original_train_images.eq(9).all())
            pool = pd.concat([frame.loc[frame.split.eq("train")], augmented])
            for name in comparison.candidate:
                model = joblib.load(out / "classifiers" / f"{name}.joblib")
                for names, scaler in model.named_steps["features"].blocks_:
                    np.testing.assert_allclose(scaler.mean_, pool[names].mean())
            meta = read_json(out / "genus_distance/mahalanobis/metadata.json")
            self.assertEqual((meta["n_train_images"], meta["n_fit_vectors"]), (9, 18))
            self.assertEqual(meta["augmented_sha256"], schema["augmented_sha256"])
            self.assertEqual(read_json(out / "classifiers/test_metrics.json")["n_images"], 3)


class DinoOnlyTests(unittest.TestCase):
    def test_flat_folder_trains_without_coco_or_yolo(self):
        with test_directory() as directory:
            raw = directory / "flat_photos"
            raw.mkdir()
            names = {"0001": "Acer alpha", "0002": "Cedrela beta", "0003": "Quercus gamma"}
            species_map = directory / "species.json"
            write_json(species_map, names)
            for species in range(3):
                for index in range(6):
                    image = np.zeros((64, 64, 3), dtype=np.uint8)
                    image[:, :, species] = 140 + index
                    Image.fromarray(image).save(raw / f"{species + 1:04d}-{index + 1}.png")
            cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
            cfg["classifier"].update(target="species", average_training_views=False)
            cfg["genus_rejection"] = {"enabled": False}  # These fixtures classify species.
            cfg["wide_augment"] = {"copies": 0}
            cfg["data"].update(mode="dino", raw_dir=str(raw), species_map=str(species_map),
                               eutr_species_xlsx=None)
            cfg["run_dir"] = str(directory / "experiment")
            cfg["classifier"].update(select_representation="dino", rf_trees=10, n_jobs=1)
            cfg["genus_distance"] = {"enabled": True, "metric": "euclidean"}
            cfg["augment"] = {"views_per_image": 1, "rotation_angles": [0],
                              "flip_types": ["none"], "scale": [1.0, 1.0],
                              "color": 0.0, "clahe_probability": 0.0}
            config_path = directory / "dino.yaml"
            config_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
            cfg = load_config(config_path)

            class FakeExtractor:
                def __init__(self, config, load_yolo=True):
                    if load_yolo:
                        raise AssertionError("DINO-only extraction must not load YOLO")
                    self.class_names = []
                    self.tiles = 1
                    self.dino = SimpleNamespace(state_dict=lambda: {})

                def dino_vectors(self, images, tiles=None):
                    vectors = []
                    for image in images:
                        vector = np.zeros(384, dtype=np.float32)
                        vector[:3] = np.asarray(image.convert("RGB")).mean(axis=(0, 1))
                        vectors.append(vector)
                    return np.stack(vectors)

                def batch(self, paths, tiles=None, include_yolo=True):
                    if include_yolo:
                        raise AssertionError("DINO-only extraction must not infer with YOLO")
                    with_images = []
                    for path in paths:
                        with Image.open(path) as image:
                            with_images.append(image.convert("RGB"))
                    return np.zeros((len(paths), 1), dtype=np.float32), self.dino_vectors(with_images)

            audit = prepare(cfg, audit_only=True)
            self.assertEqual((audit["available_images"], audit["species"]), (18, 3))
            prepare(cfg)
            with patch("maderas.features.Extractor", FakeExtractor):
                extract(cfg)
                train_classifiers(cfg)
                from maderas.predict import Predictor
                result = Predictor(cfg).predict(raw / "0001-1.png")
            frame, schema = load_vectors(cfg)
            self.assertEqual((len(frame), schema["yolo_dimensions"], schema["dino_dimensions"]), (18, 0, 384))
            self.assertEqual(schema["augmented_rows"], int(frame.split.eq("train").sum()))
            self.assertTrue(all(column.startswith("dino_") for column in schema["columns"]))
            self.assertEqual(set(pd.read_csv(directory / "experiment/classifiers/validation_comparison.csv").candidate),
                             {"dino_rf", "dino_svm", "dino_knn"})
            self.assertIn(result["predicted_species"], names)
            self.assertIn("predicted_genus_distance", result)
            summary = analyze(cfg)
            self.assertEqual(set(summary), {"dino"})


if __name__ == "__main__":
    unittest.main()
