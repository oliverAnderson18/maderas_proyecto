"""Tests for combined image transforms and configuration compatibility."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from PIL import Image

from maderas.augment import augment_settings, augmented_image, copy_rng, deterministic_image, same_augmentation
from maderas.features import Extractor, augmented_vectors, tile_boxes


class AugmentTests(unittest.TestCase):
    def test_modes_combine_and_remove_copies_parameter(self):
        for mode in ("flip", "scale", "color"):
            self.assertEqual(augment_settings({"augment": {"mode": mode}})["mode"], [mode])
        for mode in ("none", "equalize", "grayscale"):
            self.assertEqual(augment_settings({"augment": {"mode": mode}})["mode"],
                             [] if mode == "none" else [mode])
        combined = augment_settings({"augment": {"mode": ["grayscale", "flip", "scale"]}})
        self.assertEqual(combined["mode"], ["scale", "flip", "grayscale"])
        self.assertTrue(same_augmentation({"mode": "none", "copies": 0}, {"augment": {"mode": []}}))
        with self.assertRaises(ValueError):
            augment_settings({"augment": {"mode": "flip", "copies": 2}})
        with self.assertRaises(ValueError):
            augment_settings({"augment": {"mode": ["flip", "flip"]}})
        with self.assertRaises(ValueError):
            augment_settings({"augment": {"mode": ["flip"], "flip_types": ["diagonal"]}})

    def test_deterministic_modes_keep_rgb_shape(self):
        sample = Image.fromarray(np.arange(96, dtype=np.uint8).reshape(4, 8, 3))
        gray = deterministic_image(sample, augment_settings({"augment": {"mode": "grayscale"}}))
        self.assertEqual(gray.mode, "RGB")
        pixels = np.asarray(gray)
        self.assertTrue(np.array_equal(pixels[:, :, 0], pixels[:, :, 1]))
        self.assertEqual(gray.size, sample.size)
        equalized = deterministic_image(sample, augment_settings({"augment": {"mode": "equalize"}}))
        self.assertEqual(equalized.mode, "RGB")
        self.assertEqual(equalized.size, sample.size)
        combined = deterministic_image(sample, augment_settings({"augment": {"mode": ["equalize", "grayscale"]}}))
        self.assertTrue(np.array_equal(np.asarray(combined)[:, :, 0], np.asarray(combined)[:, :, 2]))

    def test_random_modes_are_reproducible_and_do_not_modify_source(self):
        sample = Image.fromarray(np.arange(3 * 20 * 30, dtype=np.uint16).reshape(20, 30, 3).astype(np.uint8))
        original = np.asarray(sample).copy()
        for mode in ("flip", "scale", "color"):
            settings = augment_settings({"augment": {"mode": mode}})
            first = augmented_image(sample, copy_rng(42, "image-1"), settings)
            second = augmented_image(sample, copy_rng(42, "image-1"), settings)
            self.assertTrue(np.array_equal(np.asarray(first), np.asarray(second)))
        self.assertTrue(np.array_equal(np.asarray(sample), original))

    def test_configured_flip_direction_and_combined_copy(self):
        pixels = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
        sample = Image.fromarray(pixels)
        for kind, expected in (("horizontal", pixels[:, ::-1]),
                               ("vertical", pixels[::-1, :]),
                               ("both", pixels[::-1, ::-1])):
            settings = augment_settings({"augment": {"mode": ["flip"],
                                                     "flip_types": [kind]}})
            actual = augmented_image(sample, copy_rng(42, "x"), settings)
            self.assertTrue(np.array_equal(np.asarray(actual), expected))
        settings = augment_settings({"augment": {"mode": ["scale", "flip", "color"],
                                                 "flip_types": ["horizontal"]}})
        larger = Image.fromarray(np.tile(pixels, (10, 10, 1)))
        transformed = augmented_image(larger, copy_rng(42, "x"), settings)
        self.assertLess(transformed.width, larger.width)

    def test_tiles_cover_image_and_only_train_gets_augmented(self):
        boxes = tile_boxes(7, 5, 2)
        coverage = np.zeros((5, 7), dtype=int)
        for left, top, right, bottom in boxes:
            coverage[top:bottom, left:right] += 1
        self.assertEqual(len(boxes), 4)
        self.assertTrue(np.all(coverage == 1))
        with self.assertRaises(ValueError):
            tile_boxes(1, 5, 2)

        class FakeExtractor:
            def augmented_dino_vectors(self, images, angles):
                return np.ones((len(angles), 1), dtype=np.float32)

        with TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as directory:
            paths = [Path(directory) / f"{number}.png" for number in (1, 2)]
            for path in paths:
                Image.new("RGB", (8, 8), (20, 40, 60)).save(path)
            frame = pd.DataFrame({"image_id": ["1", "2"], "file_name": ["1.png", "2.png"],
                                  "image_path": [str(path) for path in paths],
                                  "species_id": ["001", "002"], "species_name": ["A a", "B b"],
                                  "split": ["train", "val"]})
            cfg = {"seed": 42, "classifier": {"rotation_angles": [0, 90]},
                   "augment": {"mode": ["flip"], "flip_types": ["horizontal"]}}
            original_yolo = np.arange(4, dtype=np.float32).reshape(4, 1)
            augmented = augmented_vectors(cfg, FakeExtractor(), frame, original_yolo,
                                          ["yolo_total_count", "dino_000"])
            self.assertEqual(len(augmented), 2)
            self.assertEqual(set(augmented.image_id), {"1"})

    def test_tiled_dino_returns_one_mean_vector_per_image(self):
        import torch

        class MeanModel:
            def __init__(self):
                self.calls = 0

            def __call__(self, batch):
                self.calls += 1
                return batch.mean(dim=(2, 3))

        extractor = Extractor.__new__(Extractor)
        extractor.tiles = 2
        extractor.augment = augment_settings({})
        extractor.cfg = {"dino": {"batch": 2}}
        extractor.device = torch.device("cpu")
        extractor.dino = MeanModel()
        extractor.tile_transform = lambda image: torch.from_numpy(
            np.asarray(image.resize((4, 4))).copy()
        ).permute(2, 0, 1).float()
        pixels = np.zeros((8, 8, 3), dtype=np.uint8)
        pixels[:4, :4] = 10
        pixels[:4, 4:] = 20
        pixels[4:, :4] = 30
        pixels[4:, 4:] = 40
        vectors = extractor.dino_vectors([Image.fromarray(pixels)])
        self.assertEqual(vectors.shape, (1, 3))
        np.testing.assert_allclose(vectors, [[25, 25, 25]])
        self.assertEqual(extractor.dino.calls, 2)


if __name__ == "__main__":
    unittest.main()
