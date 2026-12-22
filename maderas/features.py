"""Vectors per image: anatomy predicted by YOLO + DINOv2 visual embedding."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageOps

from .common import (augment_settings, dataset_metadata, dino_signature, file_hash, fresh_directory, magnification_settings, manifest,
                     read_json, run_path, runtime_versions, select_device, validate_prepared_files, write_json)
from .prepare import polygon_area
from .segment import trained_weights

STATS = ("count", "area_sum", "area_mean", "area_std", "area_max", "confidence_mean", "count_fraction")


def straighten_image(image):
    """Align dominant gradient orientation and remove empty corners, without labels."""
    import cv2
    side = min(image.size)
    left, top = (image.width - side) // 2, (image.height - side) // 2
    image = image.crop((left, top, left + side, top + side))
    gray = np.asarray(image.convert("L").resize((512, 512)), dtype=np.float32)
    gray = cv2.GaussianBlur(gray, (0, 0), 1.5)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    magnitude, theta = np.hypot(gx, gy), np.arctan2(gy, gx)
    angle = np.arctan2((magnitude * np.sin(4 * theta)).sum(),
                       (magnitude * np.cos(4 * theta)).sum()) / 4
    rotated = image.rotate(float(np.degrees(angle)), resample=Image.Resampling.BICUBIC)
    keep = max(1, int(side / (abs(np.cos(angle)) + abs(np.sin(angle)))))
    offset = (side - keep) // 2
    return rotated.crop((offset, offset, offset + keep, offset + keep))


def degraded_validation(cfg, extractor, frame, columns):
    """Fixed validation perturbations; these rows are never added to training."""
    import json
    from .wide_augment import wide_settings, wide_copy
    settings = wide_settings(cfg)
    if not settings or not settings['val_zooms'] or not frame.split.eq('val').any():
        return None
    rows, values = [], []
    for position, source in frame.loc[frame.split.eq('val')].iterrows():
        with Image.open(source.image_path) as opened:
            original = ImageOps.exif_transpose(opened).convert('RGB')
        for view, zoom in enumerate(settings['val_zooms']):
            image, plan = wide_copy(original, cfg['seed'], int(position), view + 100000, settings, zoom)
            dino = extractor.dino_vectors([image])[0]
            anatomy = (np.empty(0) if cfg['data'].get('mode') == 'dino'
                       else extractor.yolo_vectors([image])[0])
            values.append(np.concatenate([anatomy, dino]))
            rows.append({**source[['image_id', 'species_id', 'species_name']].to_dict(),
                         'split': 'val', 'source_sha256': source.sha256, 'view': view,
                         'augmentation': json.dumps(plan, sort_keys=True)})
        print(f"Degraded validation: {len(rows)}", flush=True)
    return pd.concat([pd.DataFrame(rows), pd.DataFrame(values, columns=columns)], axis=1)


def augment_image(image, rng, settings):
    """Random view of an already assigned TRAIN source; no validation/test transformations."""
    import cv2
    image = image.convert("RGB")
    fraction = float(rng.uniform(*settings["scale"]))
    width, height = image.size
    w, h = max(1, round(width * fraction)), max(1, round(height * fraction))
    left, top = int(rng.integers(width - w + 1)), int(rng.integers(height - h + 1))
    image = image.crop((left, top, left + w, top + h))
    angle = int(rng.choice(settings["rotation_angles"]))
    if angle:
        image = image.transpose({90: Image.Transpose.ROTATE_90, 180: Image.Transpose.ROTATE_180,
                                 270: Image.Transpose.ROTATE_270}[angle])
    flip = str(rng.choice(settings["flip_types"]))
    if flip in ("horizontal", "both"):
        image = ImageOps.mirror(image)
    if flip in ("vertical", "both"):
        image = ImageOps.flip(image)
    strength = settings["color"]
    factors = {}
    for name, enhancer, extent in (("brightness", ImageEnhance.Brightness, .3),
                                    ("contrast", ImageEnhance.Contrast, .3),
                                    ("saturation", ImageEnhance.Color, .4)):
        factors[name] = float(rng.uniform(1 - extent * strength, 1 + extent * strength))
        image = enhancer(image).enhance(factors[name])
    gains = rng.uniform(1 - .1 * strength, 1 + .1 * strength, size=3)
    image = Image.fromarray(np.clip(np.asarray(image).astype(float) * gains, 0, 255).astype(np.uint8))
    clahe = bool(rng.random() < settings["clahe_probability"])
    if clahe:
        lab = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2LAB)
        grid = settings["clahe_tile_grid"]
        lab[:, :, 0] = cv2.createCLAHE(clipLimit=settings["clahe_clip_limit"],
                                      tileGridSize=(grid, grid)).apply(lab[:, :, 0])
        image = Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))
    return image, {"crop": [left, top, left + w, top + h], "side_fraction": fraction,
                   "rotation": angle, "flip": flip, **factors, "rgb_gains": gains.tolist(), "clahe": clahe}


def augmented_vectors(cfg, extractor, frame, columns):
    """One averaged tile descriptor for each additional train view, with explicit lineage."""
    import json
    settings = augment_settings(cfg)
    from .wide_augment import wide_settings, wide_plan, apply_wide
    wide = wide_settings(cfg)
    if wide:
        settings = {**settings, 'views_per_image': wide['copies']}
    if not settings["views_per_image"]:
        return None
    records, descriptors = [], []
    positions = np.flatnonzero(frame.split.eq("train").to_numpy())
    total = len(positions) * settings["views_per_image"]
    for position in positions:
        source = frame.iloc[position]
        with Image.open(source.image_path) as opened:
            original = ImageOps.exif_transpose(opened).convert("RGB")
        for view in range(settings["views_per_image"]):
            key = f"{cfg['seed']}:{source.sha256}:{view}".encode()
            seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
            rng = np.random.default_rng(seed)
            if wide:
                description = wide_plan(rng, wide)
                image = apply_wide(original, description, rng)
            else:
                image, description = augment_image(original, rng, settings)
            dino = extractor.dino_vectors([image])[0]
            if cfg.get("data", {}).get("mode") == "dino":
                descriptors.append(dino)
            else:
                # Both blocks must describe the same transformed view.
                anatomy = extractor.yolo_vectors([image])[0]
                descriptors.append(np.concatenate([anatomy, dino]))
            records.append({**source[["image_id", "file_name", "species_id", "species_name"]].to_dict(),
                            "split": "train", "view": view, "source_sha256": source.sha256,
                            "augmentation": json.dumps(description, sort_keys=True)})
        print(f"Augmented vectors: {len(records)}/{total}", flush=True)
    if not descriptors:
        raise ValueError("No training images available for augmentation.")
    return pd.concat([pd.DataFrame(records), pd.DataFrame(np.stack(descriptors), columns=columns)], axis=1)


def load_training_views(cfg, frame, schema):
    """Verified training pool shared by classifiers, centroids and zoom references."""
    from .wide_augment import wide_settings
    if schema.get('wide_augment') != wide_settings(cfg):
        raise ValueError('Wide augmentation changed; extract in a new experiment.')
    if "augment" in schema and augment_settings(cfg) != schema["augment"]:
        raise ValueError("Augmentation settings changed; use a new experiment and extract again.")
    if "augment" not in schema and augment_settings(cfg)["views_per_image"]:
        raise ValueError("These legacy vectors have no augmentation; extract in a new experiment first.")
    if not schema.get("augmented_rows", 0):
        return frame.loc[frame.split.eq("train")].copy()
    path = run_path(cfg, "features", "augmented.csv")
    if file_hash(path) != schema.get("augmented_sha256"):
        raise ValueError("Augmented training vectors have changed.")
    augmented = pd.read_csv(path, dtype={"species_id": str, "image_id": str, "source_sha256": str})
    original = frame.loc[frame.split.eq("train")]
    if len(augmented) != schema["augmented_rows"] or not augmented.split.eq("train").all():
        raise ValueError("Invalid augmented rows or split: only train is allowed.")
    sources = manifest(cfg).loc[lambda x: x.split.eq("train")].set_index("image_id")
    if not augmented.image_id.isin(sources.index).all():
        raise ValueError("Augmented source is not in train.")
    for key in ("species_id", "species_name"):
        if not augmented[key].eq(augmented.image_id.map(sources[key])).all():
            raise ValueError(f"Augmented {key} differs from its source.")
    if not augmented.source_sha256.eq(augmented.image_id.map(sources.sha256)).all():
        raise ValueError("Augmented source hash mismatch.")
    if augmented.duplicated(["image_id", "view"]).any() or not np.isfinite(augmented[schema["columns"]]).all().all():
        raise ValueError("Duplicate or nonfinite augmented vectors.")
    return pd.concat([original, augmented], ignore_index=True)


def load_classifier_training_views(cfg, frame, schema):
    """Optionally pool each original photo and its augmented descriptors."""
    pool = load_training_views(cfg, frame, schema)
    if not cfg.get("classifier", {}).get("average_training_views", False) or not schema.get("augmented_rows", 0):
        return pool
    columns = schema["columns"]
    originals = frame.loc[frame.split.eq("train")].copy()
    averages = pool.groupby("image_id", sort=False)[columns].mean()
    originals[columns] = averages.loc[originals.image_id].to_numpy()
    return originals.reset_index(drop=True)


def tile_boxes(width, height, tiles):
    """Non-overlapping grid cells covering the image; never create empty crops."""
    if type(tiles) is not int or not 1 <= tiles <= min(width, height):
        raise ValueError("The tile grid must be a positive integer no larger than either image dimension.")
    xs = np.linspace(0, width, tiles + 1).round().astype(int)
    ys = np.linspace(0, height, tiles + 1).round().astype(int)
    return [(int(xs[j]), int(ys[i]), int(xs[j + 1]), int(ys[i + 1]))
            for i in range(tiles) for j in range(tiles)]


def resolve_magnification(cfg, extractor, paths):
    """Choose a global DINO grid without consulting external species labels or classifier accuracy."""
    settings = magnification_settings(cfg)
    base = int(cfg.get("dino", {}).get("tiles", 1))
    report = {"enabled": settings["enabled"], "mode": settings["mode"],
              "training_grid": base, "grid": base, "effective_zoom": 1.0,
              "note": "Zoom is external/training linear field of view, not a measured microscope magnification. "
                      "Correction changes DINO only; it assumes the folder has a common acquisition scale."}
    if not settings["enabled"]:
        return report, pd.DataFrame()
    if settings["mode"] == "manual":
        grid = max(1, int(round(settings["zoom"] * base)))
        report.update(requested_zoom=float(settings["zoom"]), grid=grid, effective_zoom=grid / base)
        if grid == base and settings["zoom"] != 1:
            report["warning"] = "The requested ratio rounds to the training grid; no scale change is possible."
        return report, pd.DataFrame()
    if not paths:
        raise ValueError("Automatic magnification needs at least one input image.")
    from sklearn.metrics.pairwise import cosine_distances
    from .classify import BlockFeatures
    frame, schema = load_vectors(cfg)
    train = load_training_views(cfg, frame, schema)
    if train.empty:
        raise ValueError("Automatic magnification requires training reference vectors.")
    transform = BlockFeatures("dino").fit(train)
    reference = transform.transform(train)
    columns = transform.blocks_[0][0]
    grids = sorted(set(settings["grids"]) | {base})
    rng = np.random.default_rng(cfg["seed"])
    selected = sorted(rng.choice(len(paths), min(len(paths), settings["sample_size"]), replace=False))
    records = []
    for number, position in enumerate(selected, start=1):
        path = paths[position]
        with Image.open(path) as image:
            rgb = ImageOps.exif_transpose(image).convert("RGB")
        for grid in grids:
            values = extractor.dino_vectors([rgb], tiles=grid)
            vector = transform.transform(pd.DataFrame(values, columns=columns))
            distance = float(cosine_distances(vector, reference).min())
            records.append({"file": str(path), "grid": grid, "zoom": grid / base, "distance": distance})
        print(f"Magnification sample: {number}/{len(selected)}", flush=True)
    table = pd.DataFrame(records)
    medians = table.groupby("grid").distance.median()
    best = int(medians.idxmin())
    baseline = float(medians.loc[base])
    gain = float((baseline - medians.loc[best]) / baseline) if baseline > 0 else 0.0
    chosen = best if best != base and gain >= settings["min_gain"] else base
    report.update(grid=chosen, effective_zoom=chosen / base, best_grid=best, gain=gain,
                  min_gain=settings["min_gain"], sample_size=len(selected),
                  median_distances={str(g): float(d) for g, d in medians.items()},
                  warning="Unsupervised batch adaptation, not physical scale calibration; closeness does not "
                          "guarantee correctness, particularly for species absent from training.")
    return report, table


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
    def __init__(self, cfg, load_yolo=True):
        import torch
        from torchvision import transforms
        self.cfg = cfg
        self.class_names = dataset_metadata(cfg)["class_names"]
        self.yolo = None
        if load_yolo and cfg["data"].get("mode") == "dino":
            raise ValueError("DINO-only experiments have no YOLO checkpoint.")
        if load_yolo:
            from ultralytics import YOLO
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
        self.tiles = int(cfg["dino"].get("tiles", 1))
        self.tile_transform = transforms.Compose([
            transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(size), transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    def views(self, image, tiles=None):
        grid = self.tiles if tiles is None else tiles
        if grid == 1:
            yield self.transform(image)
        else:
            for box in tile_boxes(*image.size, grid):
                yield self.tile_transform(image.crop(box))

    def dino_vectors(self, images, tiles=None):
        """Mean tile embeddings with a bounded tensor batch, retaining one vector per image."""
        import torch
        if not images:
            raise ValueError("DINO extraction needs at least one image.")
        chunk = self.cfg["dino"].get("tile_batch", self.cfg["dino"]["batch"])
        if type(chunk) is not int or chunk < 1:
            raise ValueError("dino.tile_batch must be a positive integer.")
        grid = self.tiles if tiles is None else tiles
        vectors = []
        for image in images:
            if self.cfg['dino'].get('straighten', False):
                image = straighten_image(image)
            tile_boxes(*image.size, grid)
            pending, outputs = [], []
            with torch.inference_mode():
                for tensor in self.views(image, grid):
                    pending.append(tensor)
                    if len(pending) == chunk:
                        outputs.append(self.dino(torch.stack(pending).to(self.device)).float().cpu().numpy())
                        pending = []
                if pending:
                    outputs.append(self.dino(torch.stack(pending).to(self.device)).float().cpu().numpy())
            values = np.concatenate(outputs)
            if values.ndim != 2 or len(values) != grid * grid or not np.isfinite(values).all():
                raise ValueError("DINOv2 has not returned one finite descriptor per tile.")
            vectors.append(values.mean(axis=0))
        return np.stack(vectors)

    def yolo_vectors(self, sources):
        """Ultralytics accepts either file paths or RGB PIL images and handles its internal channel order."""
        if self.yolo is None:
            raise ValueError("YOLO was not loaded; use include_yolo=False for DINO-only extraction.")
        settings = self.cfg["yolo"]
        results = self.yolo.predict(source=sources, imgsz=settings["imgsz"],
                                    conf=settings["confidence"], iou=settings["iou"],
                                    max_det=settings["max_det"], device=self.device_arg,
                                    retina_masks=True, verbose=False, save=False)
        values = np.stack([anatomy_vector(r, len(self.class_names), self.cfg["filter"]["min_area_fraction"])
                           for r in results])
        del results
        return values

    def batch(self, paths, tiles=None, include_yolo=True):
        """Extracts DINOv2 and YOLO11 vectors from original photos."""
        if include_yolo:
            yolo_vectors = self.yolo_vectors([str(p) for p in paths])
        else:
            yolo_vectors = np.zeros((len(paths), len(anatomy_columns(len(self.class_names)))), dtype=np.float32)
        images = []
        for path in paths:
            with Image.open(path) as image:
                images.append(ImageOps.exif_transpose(image).convert("RGB"))
        return yolo_vectors, self.dino_vectors(images, tiles=tiles)

    def batch_rotated(self, paths, angle, tiles=None, include_yolo=True):
        if angle == 0:
            return self.batch(paths, tiles=tiles, include_yolo=include_yolo)
        turns = {90: Image.Transpose.ROTATE_90, 180: Image.Transpose.ROTATE_180,
                 270: Image.Transpose.ROTATE_270}
        if angle not in turns:
            raise ValueError("Rotation must be 0, 90, 180 or 270 degrees.")
        images = []
        for path in paths:
            with Image.open(path) as opened:
                images.append(ImageOps.exif_transpose(opened).convert("RGB").transpose(turns[angle]))
        anatomy = (self.yolo_vectors(images) if include_yolo else
                   np.zeros((len(paths), len(anatomy_columns(len(self.class_names)))), dtype=np.float32))
        return anatomy, self.dino_vectors(images, tiles=tiles)


def extract(cfg):
    frame = validate_prepared_files(cfg)
    if run_path(cfg, "features").exists():
        raise FileExistsError("run_dir already has vectors; use a new experiment.")
    dino_only = cfg["data"].get("mode") == "dino"
    extractor = Extractor(cfg, load_yolo=not dino_only)
    yolo, dino = [], []
    batch_size = int(cfg["dino"]["batch"]) if dino_only else min(int(cfg["dino"]["batch"]), int(cfg["yolo"]["batch"]))
    if batch_size < 1:
        raise ValueError("Batches must be positive.")
    for start in range(0, len(frame), batch_size):
        rows = frame.iloc[start:start + batch_size]
        a, b = extractor.batch(rows.image_path.tolist(), include_yolo=not dino_only)
        if dino_only:
            a = np.empty((len(b), 0), dtype=np.float32)
        yolo.append(a); dino.append(b)
        print(f"Vectors: {min(start + batch_size, len(frame))}/{len(frame)}", flush=True)
    yolo, dino = np.concatenate(yolo), np.concatenate(dino)
    columns = ([] if dino_only else anatomy_columns(len(extractor.class_names))) + [f"dino_{i:03d}" for i in range(dino.shape[1])]
    values = np.concatenate([yolo, dino], axis=1)
    if not np.isfinite(values).all():
        raise ValueError("Vectors contain NaN/Inf.")
    augmented = augmented_vectors(cfg, extractor, frame, columns)
    degraded = degraded_validation(cfg, extractor, frame, columns)
    out = fresh_directory(run_path(cfg, "features"))
    vectors = pd.concat([frame[["image_id", "file_name", "species_id", "species_name", "split"]].reset_index(drop=True),
                         pd.DataFrame(values, columns=columns)], axis=1)
    vectors.to_csv(out / "vectors.csv", index=False)
    if augmented is not None:
        augmented.to_csv(out / "augmented.csv", index=False)
    if degraded is not None:
        degraded.to_csv(out / 'degraded_validation.csv', index=False)
    from .wide_augment import wide_settings
    write_json(out / "schema.json", {"columns": columns, "class_names": extractor.class_names,
               "yolo_dimensions": yolo.shape[1], "dino_dimensions": dino.shape[1],
               "fusion_dimensions": values.shape[1], "yolo_stats": list(STATS),
               "area_note": "Area fraction per instance; area_sum can exceed 1 if there are overlaps.",
               "dino_preprocess": ("RGB, resize the short side to 256/224*size, center crop to size, ImageNet mean/std."
                                   if extractor.tiles == 1 else f"RGB, {extractor.tiles}x{extractor.tiles} tiles; "
                                   "resize short side to size, center crop, ImageNet normalization, mean tile embeddings."),
               "dino_tiles": extractor.tiles,
               "wide_augment": wide_settings(cfg),
               "degraded_sha256": None if degraded is None else file_hash(out / 'degraded_validation.csv'),
               "manifest_sha256": dataset_metadata(cfg)["manifest_sha256"],
               "yolo_sha256": None if dino_only else file_hash(trained_weights(cfg)),
               "dino_sha256": model_hash(extractor.dino),
               "augment": augment_settings(cfg), "augmented_rows": 0 if augmented is None else len(augmented),
               "augmented_sha256": None if augmented is None else file_hash(out / "augmented.csv"),
               "augmentation_note": ("Train only; DINO recomputed from each transformed RGB view." if dino_only else
                                     "Train only; both YOLO and DINO recomputed from each transformed RGB view."),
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
    if "extraction_config" in schema and dino_signature(cfg["dino"]) != dino_signature(schema["extraction_config"]["dino"]):
        raise ValueError("DINO descriptor settings changed (including tiles); extract vectors in a new experiment.")
    if schema["manifest_sha256"] != meta["manifest_sha256"]:
        raise ValueError("The vectors belong to another script.")
    vectors_path = run_path(cfg, "features", "vectors.csv")
    if schema["vectors_sha256"] != file_hash(vectors_path):
        raise ValueError("vectors.csv has been modified after extraction.")
    frame = pd.read_csv(vectors_path, dtype={"species_id": str, "image_id": str})
    expected = manifest(cfg)[["image_id", "species_id", "split"]].reset_index(drop=True)
    if not frame[["image_id", "species_id", "split"]].equals(expected):
        raise ValueError("Metadata of vectors.csv doesn't match manifesto.")
    if not np.isfinite(frame[schema["columns"]].to_numpy()).all():
        raise ValueError("Non infinite values in the vector.")
    return frame, schema
