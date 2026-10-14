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


def load_config(path):
    """
    Makes sure the user is using the correct/valid params in the config. file.
    """
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    for section in ("data", "filter", "split", "yolo", "dino", "classifier", "analysis"):
        if section not in cfg:
            raise ValueError(f"The section: {section} is not available in {path}")
    cfg["_config_path"] = str(path)
    for block, key in (
        (cfg, "run_dir"),
        (cfg["data"], "raw_dir"),
        (cfg["data"], "species_map"),
        (cfg["data"], "eutr_species_xlsx"),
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
    if cfg["analysis"]["split"] not in ("train", "val", "test"):
        raise ValueError("analysis.split must be train, val or test.")
    genus = cfg.setdefault("genus_distance", {})
    if not isinstance(genus, dict):
        raise ValueError("genus_distance must be a configuration mapping.")
    genus.setdefault("enabled", False)
    genus.setdefault("metric", "cosine")
    if not isinstance(genus["enabled"], bool):
        raise ValueError("genus_distance.enabled must be true or false.")
    if genus["metric"] not in ("cosine", "euclidean", "mahalanobis"):
        raise ValueError("genus_distance.metric must be cosine, euclidean or mahalanobis.")
    return cfg


def run_path(cfg, *parts):
    return Path(cfg["run_dir"]).joinpath(*parts)


def dataset_signature(cfg):
    """
    This function is used so that the program detects changes in the execution of it and 
    it forces user to change the experiment or produce a new one.
    """
    fields = {key: cfg[key] for key in ("data", "filter", "split", "seed")}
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
    return result


def manifest(cfg):
    """
    Loads the table corresponding to the experiment and verifies that the dataset and config are still valid.
    """
    dataset_metadata(cfg)
    return pd.read_csv(run_path(cfg, "dataset", "manifest.csv"), dtype={"species_id": str, "image_id": str, "sha256": str})


def validate_prepared_files(cfg):
    """
    Compares hashes to verify nothing has changed whilst executing.
    """
    frame = manifest(cfg)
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
