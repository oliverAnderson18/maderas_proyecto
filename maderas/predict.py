"""Species inference on a new image with the same extractors."""

import joblib
import numpy as np
import pandas as pd

from .common import dino_signature, read_json, run_path, file_hash
from .features import Extractor, anatomy_columns, model_hash, resolve_magnification
from .segment import trained_weights
from .classify import load_genus_model


class Predictor:
    def __init__(self, cfg):
        self.cfg = cfg
        self.schema = read_json(run_path(cfg, "features", "schema.json"))
        self.genus_model = load_genus_model(cfg, self.schema)
        self.selection = read_json(run_path(cfg, "classifiers", "selection.json"))
        if self.schema["vectors_sha256"] != self.selection["vectors_sha256"]:
            raise ValueError("The classifier was trained with other vectors.")
        self.dino_only = cfg["data"].get("mode") == "dino"
        if not self.dino_only and file_hash(trained_weights(cfg)) != self.schema["yolo_sha256"]:
            raise ValueError("The YOLO weights differ from those used to extract the vectors.")
        for key in ("filter", "yolo", "dino"):
            current, saved = cfg[key], self.schema["extraction_config"][key]
            if key == "dino":
                current, saved = dino_signature(current), dino_signature(saved)
            if current != saved:
                raise ValueError(f"Configuration {key} It differs from the extraction used for training.")
        self.extractor = Extractor(cfg, load_yolo=not self.dino_only)
        if model_hash(self.extractor.dino) != self.schema["dino_sha256"]:
            raise ValueError("The DINOv2 weights have changed: use the same extractor as in training.")
        self.pipeline = joblib.load(run_path(cfg, "classifiers", "best.joblib"))
        self.species_map = read_json(cfg["data"]["species_map"]) if cfg["data"].get("species_map") else {}

    def predict(self, image_path, top_k=5):
        dino_only = getattr(self, "dino_only", False)
        magnification, _ = resolve_magnification(self.cfg, self.extractor, [image_path])
        if dino_only:
            a, b = self.extractor.batch([image_path], tiles=magnification["grid"], include_yolo=False)
        else:
            a, b = self.extractor.batch([image_path], tiles=magnification["grid"])
        columns = ([] if dino_only else anatomy_columns(len(self.extractor.class_names))) + [f"dino_{i:03d}" for i in range(b.shape[1])]
        if columns != self.schema["columns"]:
            raise ValueError("The vector schema does not match the training.")
        frame = pd.DataFrame(b if dino_only else np.concatenate([a, b], axis=1), columns=columns)
        probabilities = self.pipeline.predict_proba(frame)[0]
        ranking = np.argsort(-probabilities, kind="stable")[:top_k]
        result = {"image": str(image_path), "model": self.selection["candidate"],
                "predicted_species": str(self.pipeline.predict(frame)[0]),
                "top_k": [{"species_id": str(self.pipeline.classes_[i]),
                           "species_name": self.species_map.get(str(self.pipeline.classes_[i]), str(self.pipeline.classes_[i])),
                           "probability": float(probabilities[i])} for i in ranking]}
        if self.genus_model is not None:
            result.update(self.genus_model.predict_details(frame).iloc[0].to_dict())
        result["magnification"] = magnification
        return result
