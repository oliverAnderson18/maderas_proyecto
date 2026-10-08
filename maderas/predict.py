"""Species inference on a new image with the same extractors."""

import joblib
import numpy as np
import pandas as pd

from .common import read_json, run_path, file_hash
from .augment import same_augmentation
from .features import Extractor, anatomy_columns, model_hash
from .segment import trained_weights


class Predictor:
    def __init__(self, cfg):
        self.cfg = cfg
        self.schema = read_json(run_path(cfg, "features", "schema.json"))
        self.selection = read_json(run_path(cfg, "classifiers", "selection.json"))
        if self.schema["vectors_sha256"] != self.selection["vectors_sha256"]:
            raise ValueError("The classifier was trained with other vectors.")
        self.rotation_angles = self.schema.get("rotation_angles", [0])
        if cfg["classifier"].get("rotation_angles", [0]) != self.rotation_angles:
            raise ValueError("The configured rotations differ from those used to train the classifier.")
        if not same_augmentation(self.schema.get("augment"), cfg):
            raise ValueError("The configured image transformation differs from training.")
        if file_hash(trained_weights(cfg)) != self.schema["yolo_sha256"]:
            raise ValueError("The YOLO weights differ from those used to extract the vectors.")
        for key in ("filter", "yolo", "dino"):
            saved = dict(self.schema["extraction_config"][key])
            if key == "dino":
                saved.setdefault("tiles", 1)
            if cfg[key] != saved:
                raise ValueError(f"Configuration {key} It differs from the extraction used for training.")
        self.extractor = Extractor(cfg)
        if model_hash(self.extractor.dino) != self.schema["dino_sha256"]:
            raise ValueError("The DINOv2 weights have changed: use the same extractor as in training.")
        self.pipeline = joblib.load(run_path(cfg, "classifiers", "best.joblib"))
        self.species_map = read_json(cfg["data"]["species_map"]) if cfg["data"].get("species_map") else {}

    def predict(self, image_path, top_k=5):
        a, b = self.extractor.batch([image_path], self.rotation_angles)
        columns = anatomy_columns(len(self.extractor.class_names)) + [f"dino_{i:03d}" for i in range(b.shape[1])]
        if columns != self.schema["columns"]:
            raise ValueError("The vector schema does not match the training.")
        frame = pd.DataFrame(np.concatenate([a, b], axis=1), columns=columns)
        probabilities = self.pipeline.predict_proba(frame).mean(axis=0)
        ranking = np.argsort(-probabilities, kind="stable")[:top_k]
        predicted = self.pipeline.classes_[int(np.argmax(probabilities))]
        return {"image": str(image_path), "model": self.selection["candidate"],
                "rotation_angles": self.rotation_angles,
                "rotation_pooling": "mean_class_probability",
                "predicted_species": str(predicted),
                "top_k": [{"species_id": str(self.pipeline.classes_[i]),
                           "species_name": self.species_map.get(str(self.pipeline.classes_[i]), str(self.pipeline.classes_[i])),
                           "probability": float(probabilities[i])} for i in ranking]}
