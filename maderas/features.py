"""Vectors per image: anatomy predicted by YOLO + DINOv2 visual embedding."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from .augment import augment_settings, augmented_image, copy_rng, deterministic_image, same_augmentation
from .common import (dataset_metadata, file_hash, fresh_directory, manifest,
                     read_json, run_path, runtime_versions, select_device, validate_prepared_files, write_json)
from .prepare import polygon_area
from .segment import trained_weights

STATS = ("count", "area_sum", "area_mean", "area_std", "area_max", "confidence_mean", "count_fraction")


def tile_boxes(width, height, tiles):
    """Non-overlapping row-major grid covering the complete image."""
    if width < tiles or height < tiles:
        raise ValueError(f"Image {width}x{height} is too small for a {tiles}x{tiles} tile grid.")
    xs = np.linspace(0, width, tiles + 1).round().astype(int)
    ys = np.linspace(0, height, tiles + 1).round().astype(int)
    return [(int(xs[x]), int(ys[y]), int(xs[x + 1]), int(ys[y + 1]))
            for y in range(tiles) for x in range(tiles)]


def anatomy_columns(n_classes):
    return ["yolo_total_count"] + [f"yolo_trait_{c:02d}_{stat}" for c in range(n_classes) for stat in STATS]


def anatomy_vector(result, n_classes, min_area_fraction):
    """Only predictios; doesn't use GT labels or the species."""
    areas, confidences = [[] for _ in range(n_classes)], [[] for _ in range(n_classes)]
    if result.masks is not None and result.boxes is not None:
        classes = result.boxes.cls.detach().cpu().numpy().astype(int)
        scores = result.boxes.conf.detach().cpu().numpy()
        polygons = result.masks.xyn
        if len(classes) != len(polygons):
            raise ValueError("Inconsistent numbers of masks and boxes.")
        for cls, confidence, polygon in zip(classes, scores, polygons):
            if not 0 <= cls < n_classes:
                raise ValueError(f"Unknown predicted class: {cls}")
            area = polygon_area(np.clip(polygon, 0, 1))
            if area > 0 and area >= min_area_fraction:
                areas[cls].append(area)
                confidences[cls].append(float(confidence))
    total = sum(map(len, areas))
    values = [float(total)]
    for cls in range(n_classes):
        a = np.asarray(areas[cls])
        values.extend([len(a), a.sum() if len(a) else 0, a.mean() if len(a) else 0,
                       a.std() if len(a) else 0, a.max() if len(a) else 0,
                       np.mean(confidences[cls]) if len(a) else 0, len(a) / max(total, 1)])
    return np.asarray(values, dtype=np.float32)


def model_hash(model):
    """
    Calculates the hash of all the weights of a Pytorch model.
    DINOv2 uses this.
    """
    digest = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        digest.update(key.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class Extractor:
    """
    Defines a class that groups everything necessary to extract feature vectors from images.
    """
    def __init__(self, cfg):
        import torch
        from torchvision import transforms
        from ultralytics import YOLO
        self.cfg = cfg
        self.augment = augment_settings(cfg)
        self.tiles = cfg["dino"].get("tiles", 1)
        self.class_names = dataset_metadata(cfg)["class_names"]
        self.yolo = YOLO(str(trained_weights(cfg)))
        if self.yolo.task != "segment":
            raise ValueError("The checkpoint is not identified as a model of segmentation")
        actual = [str(self.yolo.names[i]) for i in range(len(self.yolo.names))]
        if actual != self.class_names:
            raise ValueError("The classes of the YOLO checkpoint don't match with the dataset.")
        self.device_arg = select_device(cfg)
        self.device = torch.device("cpu" if str(self.device_arg) == "cpu" else f"cuda:{self.device_arg}".replace("cuda:cuda:", "cuda:"))
        repo = cfg["dino"]["repo"]
        local = Path(repo).is_dir()
        self.dino = torch.hub.load(repo, cfg["dino"]["model"], source="local" if local else "github",
                                   **({} if local else {"trust_repo": True}))
        self.dino.eval().requires_grad_(False).to(self.device)
        size = cfg["dino"]["image_size"]
        # ImageNet transformation evaluation: resize the short side + central crop.
        self.transform = transforms.Compose([
            transforms.Resize(round(size * 256 / 224), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(size), transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        self.tile_transform = transforms.Compose([
            transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(size), transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    def dino_vectors(self, images):
        """One descriptor per image; average tile descriptors when tiling is enabled."""
        import torch
        prepared = [deterministic_image(image, self.augment) for image in images]
        if self.tiles == 1:
            tensors = [self.transform(image) for image in prepared]
            with torch.inference_mode():
                return self.dino(torch.stack(tensors).to(self.device)).float().cpu().numpy()
        result = []
        tile_batch = max(1, int(self.cfg["dino"]["batch"]))
        for image in prepared:
            tensors = [self.tile_transform(image.crop(box))
                       for box in tile_boxes(*image.size, self.tiles)]
            vectors = []
            for start in range(0, len(tensors), tile_batch):
                with torch.inference_mode():
                    vectors.append(self.dino(torch.stack(tensors[start:start + tile_batch]).to(self.device))
                                   .float().cpu().numpy())
            result.append(np.concatenate(vectors, axis=0).mean(axis=0))
        return np.stack(result)

    def batch(self, paths, rotation_angles=(0,)):
        """
        Extract DINOv2 and YOLO11 vectors for every requested view.

        Rows are returned in path-major order: all rotations of the first image,
        followed by all rotations of the second image. Processing one angle at a
        time keeps GPU memory bounded by the configured image batch size.
        """
        settings = self.cfg["yolo"]
        angles = tuple(int(value) % 360 for value in rotation_angles)
        if not paths or not angles:
            raise ValueError("At least one image and rotation are required.")
        yolo_by_angle, dino_by_angle = [], []
        for angle in angles:
            images = []
            for path in paths:
                with Image.open(path) as source:
                    image = ImageOps.exif_transpose(source).convert("RGB")
                    images.append(image.rotate(angle, expand=False))
            results = self.yolo.predict(
                # Ultralytics treats numpy inputs as OpenCV BGR images.
                source=[np.asarray(image)[:, :, ::-1].copy() for image in images], imgsz=settings["imgsz"],
                conf=settings["confidence"], iou=settings["iou"], max_det=settings["max_det"],
                device=self.device_arg, retina_masks=True, verbose=False, save=False,
            )
            yolo_by_angle.append(np.stack([
                anatomy_vector(result, len(self.class_names), self.cfg["filter"]["min_area_fraction"])
                for result in results
            ]))
            dino = self.dino_vectors(images)
            if dino.ndim != 2 or dino.shape[0] != len(paths):
                raise ValueError("DINOv2 has not returned a descriptor per image.")
            dino_by_angle.append(dino)
        # (rotation, image, feature) -> (image, rotation, feature) -> rows
        yolo_vectors = np.stack(yolo_by_angle, axis=0).transpose(1, 0, 2).reshape(len(paths) * len(angles), -1)
        dino_vectors = np.stack(dino_by_angle, axis=0).transpose(1, 0, 2).reshape(len(paths) * len(angles), -1)
        return yolo_vectors, dino_vectors

    def augmented_dino_vectors(self, images, rotation_angles):
        """Encode training copies with the same rotation policy as original images."""
        vectors = []
        for image in images:
            for angle in rotation_angles:
                vectors.append(self.dino_vectors([image.rotate(angle, expand=False)])[0])
        return np.stack(vectors)


def augmented_vectors(cfg, extractor, frame, original_yolo, columns):
    """Training-only DINO copies; original YOLO descriptors are reused."""
    settings = augment_settings(cfg)
    if not {"flip", "scale", "color"}.intersection(settings["mode"]):
        return None
    angles = cfg["classifier"]["rotation_angles"]
    train = frame.loc[frame.split == "train"].reset_index(drop=True)
    rows, values = [], []
    # The image-major order matches vectors.csv: each image has len(angles) rows.
    original = original_yolo.reshape(len(frame), len(angles), -1)
    original_positions = {str(image_id): index for index, image_id in enumerate(frame.image_id)}
    for source in train.itertuples():
        with Image.open(source.image_path) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
        transformed = augmented_image(image, copy_rng(cfg["seed"], source.image_id), settings)
        dino = extractor.augmented_dino_vectors([transformed], angles)
        yolo = original[original_positions[str(source.image_id)]]
        values.append(np.concatenate([yolo, dino], axis=1))
        for angle in angles:
            rows.append({"image_id": source.image_id, "file_name": source.file_name,
                         "species_id": source.species_id, "species_name": source.species_name,
                         "split": "train", "rotation_deg": angle})
    result = pd.concat([pd.DataFrame(rows), pd.DataFrame(np.concatenate(values), columns=columns)], axis=1)
    if not np.isfinite(result[columns].to_numpy()).all():
        raise ValueError("Augmented vectors contain NaN or Inf.")
    return result


def extract(cfg):
    frame = validate_prepared_files(cfg)
    if run_path(cfg, "features").exists():
        raise FileExistsError("run_dir already has vectors; use a new experiment.")
    extractor = Extractor(cfg)
    yolo, dino, metadata = [], [], []
    rotation_angles = cfg["classifier"].get("rotation_angles", [0])
    batch_size = min(int(cfg["dino"]["batch"]), int(cfg["yolo"]["batch"]))
    if batch_size < 1:
        raise ValueError("Batches must be positive.")
    for start in range(0, len(frame), batch_size):
        rows = frame.iloc[start:start + batch_size]
        a, b = extractor.batch(rows.image_path.tolist(), rotation_angles)
        yolo.append(a); dino.append(b)
        repeated = rows[["image_id", "file_name", "species_id", "species_name", "split"]].loc[
            rows.index.repeat(len(rotation_angles))
        ].reset_index(drop=True)
        repeated["rotation_deg"] = np.tile(rotation_angles, len(rows))
        metadata.append(repeated)
        print(f"Vectors: {min(start + batch_size, len(frame))}/{len(frame)}", flush=True)
    yolo, dino = np.concatenate(yolo), np.concatenate(dino)
    columns = anatomy_columns(len(extractor.class_names)) + [f"dino_{i:03d}" for i in range(dino.shape[1])]
    values = np.concatenate([yolo, dino], axis=1)
    if not np.isfinite(values).all():
        raise ValueError("Vectors contain NaN/Inf.")
    augmented = augmented_vectors(cfg, extractor, frame.reset_index(drop=True), yolo, columns)
    out = fresh_directory(run_path(cfg, "features"))
    vectors = pd.concat([pd.concat(metadata, ignore_index=True),
                         pd.DataFrame(values, columns=columns)], axis=1)
    vectors.to_csv(out / "vectors.csv", index=False)
    if augmented is not None:
        augmented.to_csv(out / "augmented.csv", index=False)
    write_json(out / "schema.json", {"columns": columns, "class_names": extractor.class_names,
               "yolo_dimensions": yolo.shape[1], "dino_dimensions": dino.shape[1],
               "fusion_dimensions": values.shape[1], "yolo_stats": list(STATS),
               "rotation_angles": rotation_angles,
               "augment": augment_settings(cfg),
               "augmented_sha256": file_hash(out / "augmented.csv") if augmented is not None else None,
               "augmented_rows": len(augmented) if augmented is not None else 0,
               "rotation_note": "Splits precede rotations; probabilities are pooled per original image.",
               "area_note": "Area fraction per instance; area_sum can exceed 1 if there are overlaps.",
               "dino_preprocess": ("RGB, resize short side, center crop, ImageNet mean/std."
                                   if extractor.tiles == 1 else
                                   f"RGB, {extractor.tiles}x{extractor.tiles} tiles, resize each short side "
                                   "to image_size, center crop, mean tile descriptors, ImageNet mean/std."),
               "manifest_sha256": dataset_metadata(cfg)["manifest_sha256"],
               "yolo_sha256": file_hash(trained_weights(cfg)), "dino_sha256": model_hash(extractor.dino),
               "vectors_sha256": file_hash(out / "vectors.csv"),
               "extraction_config": {key: cfg[key] for key in ("filter", "yolo", "dino")},
               "versions": runtime_versions()})
    print(f"Saved vectors: {out / 'vectors.csv'} ({values.shape[1]} dimensions)")


def load_vectors(cfg):
    """
    Loads created vectors and confirms that they're still valid
    """
    meta = dataset_metadata(cfg)
    schema = read_json(run_path(cfg, "features", "schema.json"))
    if schema["manifest_sha256"] != meta["manifest_sha256"]:
        raise ValueError("The vectors belong to another script.")
    vectors_path = run_path(cfg, "features", "vectors.csv")
    if schema["vectors_sha256"] != file_hash(vectors_path):
        raise ValueError("vectors.csv has been modified after extraction.")
    frame = pd.read_csv(vectors_path, dtype={"species_id": str, "image_id": str})
    angles = schema.get("rotation_angles", [0])
    configured = cfg["classifier"].get("rotation_angles", [0])
    if angles != configured:
        raise ValueError("The configured rotations differ from those used to extract the vectors.")
    if "rotation_deg" not in frame:
        frame["rotation_deg"] = 0
    source = manifest(cfg)[["image_id", "species_id", "split"]]
    expected = source.loc[source.index.repeat(len(angles))].reset_index(drop=True)
    expected["rotation_deg"] = np.tile(angles, len(source))
    if not frame[["image_id", "species_id", "split", "rotation_deg"]].equals(expected):
        raise ValueError("Metadata of vectors.csv doesn't match manifesto.")
    if not np.isfinite(frame[schema["columns"]].to_numpy()).all():
        raise ValueError("Non infinite values in the vector.")
    if not same_augmentation(schema.get("augment"), cfg):
        raise ValueError("The configured augmentation differs from vector extraction.")
    return frame, schema


def load_augmented(cfg, frame, schema):
    """Verify that every augmented row descends from a training image."""
    digest = schema.get("augmented_sha256")
    if digest is None:
        return None
    path = run_path(cfg, "features", "augmented.csv")
    if file_hash(path) != digest:
        raise ValueError("augmented.csv has changed since extraction.")
    rows = pd.read_csv(path, dtype={"image_id": str, "species_id": str})
    train = frame.loc[frame.split == "train", ["image_id", "species_id"]].drop_duplicates().set_index("image_id")
    if (rows.split != "train").any() or not rows.image_id.isin(train.index).all():
        raise ValueError("Augmented rows must come only from training images.")
    if not np.array_equal(rows.species_id.to_numpy(), train.loc[rows.image_id, "species_id"].to_numpy()):
        raise ValueError("Augmented species labels differ from their originals.")
    if len(rows) != schema["augmented_rows"] or set(schema["columns"]) - set(rows):
        raise ValueError("Augmented vector schema does not match.")
    return rows
