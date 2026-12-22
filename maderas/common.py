"""Configuration, traceability, and small shared operations."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dino_signature(settings):
    """Compare descriptor settings while allowing runtime-only batch changes and legacy tiles=1."""
    result = {key: value for key, value in settings.items() if key not in ("batch", "tile_batch")}
    result.setdefault("tiles", 1)
    # Compatibility with the retained RGB experiment created during the ablation.
    result.setdefault("color_mode", "color")
    return result


def augment_settings(cfg):
    """Only training views are augmented; missing settings preserve old experiments."""
    settings = {"views_per_image": 0, "rotation_angles": [0, 90, 180, 270],
                "flip_types": ["horizontal", "vertical", "both", "none"],
                "scale": [0.7, 1.0], "color": 0.5, "clahe_probability": 0.5,
                "clahe_clip_limit": 2.0, "clahe_tile_grid": 8, **cfg.get("augment", {})}
    if type(settings["views_per_image"]) is not int or settings["views_per_image"] < 0:
        raise ValueError("augment.views_per_image must be a nonnegative integer.")
    angles = settings["rotation_angles"]
    if not isinstance(angles, list) or not angles or any(type(a) is not int or a not in (0, 90, 180, 270) for a in angles):
        raise ValueError("augment.rotation_angles must contain quarter-turn angles.")
    flips = settings["flip_types"]
    if not isinstance(flips, list) or not flips or any(f not in ("horizontal", "vertical", "both", "none") for f in flips):
        raise ValueError("augment.flip_types contains an unsupported reflection.")
    scale = settings["scale"]
    if not isinstance(scale, list) or len(scale) != 2 or any(type(x) not in (int, float) or not np.isfinite(x) for x in scale) or not 0 < scale[0] <= scale[1] <= 1:
        raise ValueError("augment.scale must contain two side fractions: 0 < min <= max <= 1.")
    for key in ("color", "clahe_probability"):
        if type(settings[key]) not in (int, float) or not np.isfinite(settings[key]) or not 0 <= settings[key] <= 1:
            raise ValueError(f"augment.{key} must be in [0, 1].")
    if type(settings["clahe_tile_grid"]) is not int or settings["clahe_tile_grid"] < 1:
        raise ValueError("augment.clahe_tile_grid must be a positive integer.")
    clip = settings["clahe_clip_limit"]
    if type(clip) not in (int, float) or not np.isfinite(clip) or clip <= 0:
        raise ValueError("augment.clahe_clip_limit must be finite and positive.")
    return settings


def external_preprocess_settings(cfg):
    settings = {"crop_wood": True, "mask_side": 400, "relative_level": 0.5,
                "min_level": 30, "erosion": 0.01, "review_fraction": 0.6,
                **cfg.get("external_preprocess", {})}
    if type(settings["crop_wood"]) is not bool:
        raise ValueError("external_preprocess.crop_wood must be boolean.")
    if type(settings["mask_side"]) is not int or settings["mask_side"] < 16:
        raise ValueError("external_preprocess.mask_side must be an integer >= 16.")
    for key, lower, upper in (("relative_level", 0, 1), ("min_level", 0, 255),
                              ("erosion", 0, 0.1), ("review_fraction", 0, 1)):
        value = settings[key]
        if type(value) not in (int, float) or not np.isfinite(value) or not lower <= value <= upper:
            raise ValueError(f"external_preprocess.{key} must be in [{lower}, {upper}].")
    return settings


def magnification_settings(cfg):
    """External field-of-view correction; defaults preserve the training descriptor."""
    values = cfg.get("magnification", {})
    if not isinstance(values, dict):
        raise ValueError("magnification must be a configuration mapping.")
    settings = {"enabled": False, "mode": "manual", "zoom": 1.0, "sample_size": 30,
                "grids": [1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16], "min_gain": 0.05, **values}
    if not isinstance(settings["enabled"], bool) or settings["mode"] not in ("manual", "auto"):
        raise ValueError("magnification.enabled must be boolean; mode must be manual or auto.")
    zoom = settings["zoom"]
    if isinstance(zoom, bool) or not isinstance(zoom, (int, float)) or not np.isfinite(zoom) or zoom <= 0:
        raise ValueError("magnification.zoom must be a finite positive field-of-view ratio.")
    if type(settings["sample_size"]) is not int or settings["sample_size"] < 1:
        raise ValueError("magnification.sample_size must be a positive integer.")
    grids = settings["grids"]
    if not isinstance(grids, list) or not grids or any(type(g) is not int or g < 1 for g in grids):
        raise ValueError("magnification.grids must be a nonempty list of positive integers.")
    gain = settings["min_gain"]
    if isinstance(gain, bool) or not isinstance(gain, (int, float)) or not np.isfinite(gain) or not 0 <= gain < 1:
        raise ValueError("magnification.min_gain must be in [0, 1).")
    return settings


def load_config(path):
    """
    Makes sure the user is using the correct/valid params in the config. file.
    """
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    for section in ("data", "filter", "split", "yolo", "dino", "classifier", "analysis"):
        if section not in cfg:
            raise ValueError(f"The section: {section} is not available in {path}")
    mode = cfg["data"].get("mode", "coco")
    target = cfg["classifier"].get("target", "species")
    if target not in ("species", "genus"):
        raise ValueError("classifier.target must be species or genus.")
    if type(cfg["classifier"].get("average_training_views", False)) is not bool:
        raise ValueError("classifier.average_training_views must be true or false.")
    if target == "genus":
        if cfg["data"].get("specimen_unit") != "species_id":
            raise ValueError("Genus mode requires data.specimen_unit: species_id (one physical piece per catalog code).")
        representation = cfg["classifier"].get("select_representation")
        if representation not in ("dino", "yolo", "fusion"):
            raise ValueError("Direct genus mode requires classifier.select_representation: dino, yolo or fusion.")
        if mode == "dino" and representation != "dino":
            raise ValueError("YOLO and fusion representations require data.mode: coco and COCO annotations.")
        if cfg.get("genus_distance", {}).get("enabled") or cfg.get("species_rejection", {}).get("enabled"):
            raise ValueError("Disable species_rejection and genus_distance for direct genus classification; old species thresholds are not valid.")
        strategy = cfg["split"].get("genus_strategy", "three_way")
        scope = cfg["split"].get("genus_scope", "min_three")
        if strategy not in ("three_way", "train_test") or scope not in ("min_three", "all"):
            raise ValueError("split.genus_strategy must be three_way/train_test and split.genus_scope must be min_three/all.")
        if scope == "all" and strategy != "train_test":
            raise ValueError("All genera, including singletons, require split.genus_strategy: train_test.")
        allowed_candidates = {f"{representation}_{name}" for name in ("rf", "svm", "knn")}
        cv = cfg["classifier"].get("cv", "none")
        if strategy == "train_test" and cv != "loso" and cfg["classifier"].get("genus_fixed_candidate") not in allowed_candidates:
            raise ValueError(f"Train/test genus mode requires classifier.genus_fixed_candidate in {sorted(allowed_candidates)}.")
    if mode not in ("coco", "dino"):
        raise ValueError("data.mode must be coco or dino.")
    if mode == "dino" and cfg["classifier"].get("select_representation") != "dino":
        raise ValueError("DINO-only data requires classifier.select_representation: dino.")
    cfg["_config_path"] = str(path)
    for block, key in (
        (cfg, "run_dir"),
        (cfg["data"], "raw_dir"),
        (cfg["data"], "species_map"),
        (cfg["data"], "eutr_species_xlsx"),
        (cfg["data"], "reference_manifest"),
    ):
        if block.get(key):
            value = Path(block[key]).expanduser()
            block[key] = str(value.resolve() if value.is_absolute() else (path.parent / value).resolve())
    weight = cfg["yolo"]["weights"]
    if "/" in weight or "\\" in weight:
        cfg["yolo"]["weights"] = str((path.parent / weight).resolve())
    repo = cfg["dino"]["repo"]
    if (path.parent / repo).is_dir():
        cfg["dino"]["repo"] = str((path.parent / repo).resolve())
    fraction = cfg["filter"]["min_area_fraction"]
    if not 0 <= fraction < 1:
        raise ValueError("min_area_fraction must be in between 0 and 1 (excluded).")
    fracs = np.asarray(cfg["split"]["fractions"], dtype=float)
    if fracs.shape != (3,) or np.any(fracs <= 0) or not np.isclose(fracs.sum(), 1):
        raise ValueError("split.fractions must contain three sections that add up to 1.")
    if cfg["data"]["missing_images"] not in ("skip", "error"):
        raise ValueError("missing_images: use skip or error.")
    if cfg["dino"]["image_size"] % 14:
        raise ValueError("dino.image_size must be a multiple of 14.")
    for key in ("tiles", "tile_batch"):
        value = cfg["dino"].get(key, 1 if key == "tiles" else cfg["dino"]["batch"])
        if type(value) is not int or value < 1:
            raise ValueError(f"dino.{key} must be a positive integer.")
    magnification_settings(cfg)
    augment_settings(cfg)
    external_preprocess_settings(cfg)
    if cfg["analysis"]["split"] not in ("train", "val", "test"):
        raise ValueError("analysis.split must be train, val or test.")
    if target == "genus" and cfg["split"].get("genus_strategy") == "train_test" and cfg["analysis"]["split"] == "val":
        raise ValueError("No validation split in genus train_test mode; set analysis.split to train or test.")
    genus = cfg.setdefault("genus_distance", {})
    if not isinstance(genus, dict):
        raise ValueError("genus_distance must be a configuration mapping.")
    genus.setdefault("enabled", False)
    genus.setdefault("metric", "cosine")
    if not isinstance(genus["enabled"], bool):
        raise ValueError("genus_distance.enabled must be true or false.")
    if genus["metric"] not in ("cosine", "euclidean", "mahalanobis"):
        raise ValueError("genus_distance.metric must be cosine, euclidean or mahalanobis.")
    rotation_angles(cfg)
    rejection_settings(cfg)
    genus_rejection_settings(cfg)
    return cfg


def rotation_angles(cfg):
    angles = cfg.get("classifier", {}).get("rotation_angles", [0])
    if not isinstance(angles, list) or not angles or len(set(angles)) != len(angles) or 0 not in angles or any(
        type(angle) is not int or angle not in (0, 90, 180, 270) for angle in angles
    ):
        raise ValueError("classifier.rotation_angles must contain 0 and unique quarter-turn angles.")
    return angles


def rejection_settings(cfg):
    settings = {"enabled": False, "target_known_acceptance": 0.95, **cfg.get("species_rejection", {})}
    if type(settings["enabled"]) is not bool:
        raise ValueError("species_rejection.enabled must be boolean.")
    value = settings["target_known_acceptance"]
    if type(value) not in (int, float) or not np.isfinite(value) or not 0 < value < 1:
        raise ValueError("species_rejection.target_known_acceptance must be between 0 and 1.")
    return settings


def genus_rejection_settings(cfg):
    """Settings for the train-only, specimen-held-out genus novelty threshold."""
    given = cfg.get("genus_rejection", {})
    if not isinstance(given, dict) or set(given) - {"enabled", "min_train_known_coverage", "method", "neighbors", "margin_grid", "scope", "min_correct_retention", "per_genus", "prior_specimens", "combined", "confidence_threshold", "calibrate_confidence"}:
        raise ValueError('Unknown genus_rejection setting.')
    if given.get('method') == 'confidence':
        threshold = given.get('confidence_threshold', 0.5)
        if type(threshold) not in (int, float) or not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError('genus_rejection.confidence_threshold must be in [0, 1].')
        if type(given.get('enabled', False)) is not bool:
            raise ValueError('genus_rejection.enabled must be boolean.')
        if given.get('enabled') and cfg.get('classifier', {}).get('target') != 'genus':
            raise ValueError('Confidence genus rejection requires classifier.target: genus.')
        settings = dict(enabled=given.get('enabled', False), method='confidence', scope='candidate', confidence_threshold=float(threshold))
        if given.get('calibrate_confidence', False):
            retention = given.get('min_correct_retention', 0.95)
            if type(retention) not in (int, float) or not np.isfinite(retention) or not 0 < retention <= 1:
                raise ValueError('Confidence min_correct_retention must be in (0, 1].')
            settings.update(calibrate_confidence=True, min_correct_retention=float(retention))
        if type(given.get('calibrate_confidence', False)) is not bool:
            raise ValueError('calibrate_confidence must be boolean.')
        return settings
    settings = {"enabled": False, "min_train_known_coverage": 0.70, **given}
    if given.get('scope', 'representation') not in ('representation', 'candidate'):
        raise ValueError('genus_rejection.scope must be representation or candidate.')
    if given.get('scope') == 'candidate' and given.get('method') != 'local_support':
        raise ValueError('Candidate rejection requires genus_rejection.method: local_support.')
    if 'min_correct_retention' in given:
        value = given['min_correct_retention']
        if type(value) not in (int, float) or not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError('genus_rejection.min_correct_retention must be in [0,1].')
        if given.get('scope') != 'candidate':
            raise ValueError('Correct-retention constraints require candidate scope.')
    if 'combined' in given and (type(given['combined']) is not bool or (given['combined'] and given.get('scope') != 'candidate')):
        raise ValueError('Combined rejection requires boolean combined and candidate scope.')
    if 'per_genus' in given:
        if type(given['per_genus']) is not bool:
            raise ValueError('genus_rejection.per_genus must be boolean.')
        if given['per_genus'] and given.get('scope') != 'candidate':
            raise ValueError('Per-genus rules require candidate scope.')
    if 'prior_specimens' in given:
        value = given['prior_specimens']
        if type(value) not in (int, float) or not np.isfinite(value) or value <= 0:
            raise ValueError('genus_rejection.prior_specimens must be positive.')
    # Preserve the legacy settings signature for existing saved experiments.
    if given.get('method', 'centroid') != 'centroid':
        settings.update(method=given.get('method'), neighbors=given.get('neighbors', 3),
                        margin_grid=given.get('margin_grid', [-2.0, 0.0, 0.02, 0.05, 0.1]))
        if settings['method'] != 'local_support':
            raise ValueError('genus_rejection.method must be centroid or local_support.')
        if type(settings['neighbors']) is not int or settings['neighbors'] < 1:
            raise ValueError('genus_rejection.neighbors must be a positive integer.')
        margins = settings['margin_grid']
        if not isinstance(margins, list) or not margins or any(type(v) not in (int, float) or not np.isfinite(v) or not -2 <= v <= 2 for v in margins):
            raise ValueError('genus_rejection.margin_grid must contain finite values in [-2, 2].')
    if type(settings["enabled"]) is not bool:
        raise ValueError("genus_rejection.enabled must be boolean.")
    acceptance = settings["min_train_known_coverage"]
    if type(acceptance) not in (int, float) or not np.isfinite(acceptance) or not 0 < acceptance < 1:
        raise ValueError("genus_rejection.min_train_known_coverage must be between 0 and 1.")
    if settings["enabled"] and cfg.get("classifier", {}).get("target", "species") != "genus":
        raise ValueError("genus_rejection requires classifier.target: genus.")
    return settings


def run_path(cfg, *parts):
    return Path(cfg["run_dir"]).joinpath(*parts)


def dataset_signature(cfg):
    """
    This function is used so that the program detects changes in the execution of it and 
    it forces user to change the experiment or produce a new one.
    """
    fields = {key: cfg[key] for key in ("data", "filter", "split", "seed")}
    if cfg.get("classifier", {}).get("target", "species") != "species":
        fields["target"] = cfg["classifier"]["target"]
    eutr_path = cfg["data"].get("eutr_species_xlsx")
    if eutr_path:
        fields["eutr_species_sha256"] = file_hash(eutr_path)
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def dataset_metadata(cfg):
    """
    Reads the metadata created whilst prepare, if created. It makes suer the current config produces
    exactly the same dataset as the one saved, and that manifest.csv is not edited.
    """
    path = run_path(cfg, "dataset", "metadata.json")
    if not path.is_file():
        raise FileNotFoundError("Execute first: python -m maderas prepare --config ...")
    result = read_json(path)
    if result["config_signature"] != dataset_signature(cfg):
        raise ValueError("The data/splits/threshold have changed. Use a new run_dir and prepare again.")
    if file_hash(path.parent / "manifest.csv") != result["manifest_sha256"]:
        raise ValueError("The dataset manifest has been modified after preparation.")
    for name in ("yolo_train.txt", "yolo_val.txt"):
        expected = result.get(name + "_sha256")
        if expected and file_hash(path.parent / name) != expected:
            raise ValueError(f"The internal YOLO {name} list changed after preparation.")
    return result


def manifest(cfg):
    """
    Loads the table corresponding to the experiment and verifies that the dataset and config are still valid.
    """
    dataset_metadata(cfg)
    return pd.read_csv(run_path(cfg, "dataset", "manifest.csv"), dtype={"species_id": str, "image_id": str, "sha256": str, "specimen_id": str})


def validate_prepared_files(cfg):
    """
    Compares hashes to verify nothing has changed whilst executing.
    """
    frame = manifest(cfg)
    if cfg["data"].get("mode", "coco") == "dino":
        for row in frame.itertuples():
            if file_hash(row.image_path) != row.sha256:
                raise ValueError(f"The prepared image has changed: {row.file_name}")
        return frame
    for row in frame.itertuples():
        if file_hash(row.image_path) != row.sha256 or file_hash(row.label_path) != row.label_sha256:
            raise ValueError(f"The prepared images or labels have changed.: {row.file_name}")
    return frame


def fresh_directory(path):
    """
    Creates directory only if its doesn´t exist.
    """
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} already exists. Create a new run_dir to conserve the last experiment.")
    path.mkdir(parents=True)
    return path


def runtime_versions():
    """
    Obtains the versions of important libraries.
    """
    result = {}
    for name in ("torch", "torchvision", "ultralytics", "numpy", "pandas", "scikit-learn", "pycocotools"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = "not installed"
    return result


def select_device(cfg):
    value = cfg["yolo"]["device"]
    if value != "auto":
        return value
    import torch
    return 0 if torch.cuda.is_available() else "cpu"
