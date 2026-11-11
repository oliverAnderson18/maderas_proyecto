"""Species inference on a new image with the same extractors."""

import joblib
import numpy as np
import pandas as pd

from .common import dino_signature, read_json, rotation_angles, run_path, file_hash
from .features import Extractor, anatomy_columns, model_hash, resolve_magnification
from .segment import trained_weights
from .classify import load_genus_model, load_genus_rejector, load_species_rejector


class Predictor:
    def __init__(self, cfg):
        self.cfg = cfg
        self.schema = read_json(run_path(cfg, "features", "schema.json"))
        self.genus_model = load_genus_model(cfg, self.schema)
        self.species_rejector = load_species_rejector(cfg, self.schema)
        self.selection = read_json(run_path(cfg, "classifiers", "selection.json"))
        if self.schema["vectors_sha256"] != self.selection["vectors_sha256"]:
            raise ValueError("The classifier was trained with other vectors.")
        self.genus_rejector = (load_genus_rejector(cfg, self.schema, self.selection["candidate"])
                                if self.selection.get("target") == "genus" else None)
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
        angles = rotation_angles(self.cfg)
        frames = []
        for angle in [0] + [value for value in angles if value != 0]:
            if angle == 0:
                a, b = self.extractor.batch([image_path], tiles=magnification["grid"], include_yolo=not dino_only)
            else:
                a, b = self.extractor.batch_rotated([image_path], angle, tiles=magnification["grid"],
                                                     include_yolo=not dino_only)
            columns = ([] if dino_only else anatomy_columns(len(self.extractor.class_names))) + [f"dino_{i:03d}" for i in range(b.shape[1])]
            if columns != self.schema["columns"]:
                raise ValueError("The vector schema does not match the training.")
            frames.append(pd.DataFrame(b if dino_only else np.concatenate([a, b], axis=1), columns=columns))
        frame = frames[0]
        probabilities = np.mean([self.pipeline.predict_proba(view)[0] for view in frames], axis=0)
        ranking = np.argsort(-probabilities, kind="stable")[:top_k]
        predicted = (str(self.pipeline.classes_[np.argmax(probabilities)]) if len(angles) > 1
                     else str(self.pipeline.predict(frame)[0]))
        if self.selection.get("target") == "genus":
            raw_genus = str(self.pipeline.classes_[np.argmax(probabilities)])
            result = {"target": "genus", "image": str(image_path), "model": self.selection["candidate"],
                    "predicted_genus": raw_genus, "final_genus": raw_genus,
                    "confidence": float(probabilities.max()), "rejection_enabled": self.genus_rejector is not None,
                    "rotation_angles": angles, "magnification": magnification,
                    "top_k": [{"genus": str(self.pipeline.classes_[i]), "probability": float(probabilities[i])} for i in ranking]}
            if self.genus_rejector is not None:
                novelty = (self.genus_rejector.predict_details(frame, [raw_genus], probabilities=probabilities)
                           if hasattr(self.genus_rejector, '_compare_combined') else
                           self.genus_rejector.predict_details(frame, [raw_genus])).iloc[0]
                result.update(genus_rejection_distance=float(novelty.genus_rejection_distance),
                              genus_rejection_threshold=float(novelty.genus_rejection_threshold),
                              genus_accepted=bool(novelty.genus_accepted), final_genus=str(novelty.final_genus))
            return result
        result = {"image": str(image_path), "model": self.selection["candidate"],
                "predicted_species": predicted, "rotation_angles": angles,
                "top_k": [{"species_id": str(self.pipeline.classes_[i]),
                           "species_name": self.species_map.get(str(self.pipeline.classes_[i]), str(self.pipeline.classes_[i])),
                           "probability": float(probabilities[i])} for i in ranking]}
        if self.genus_model is not None:
            result.update(self.genus_model.predict_details(frame).iloc[0].to_dict())
        if getattr(self, "species_rejector", None) is not None:
            result.update(self.species_rejector.predict_details(frame).iloc[0].to_dict())
            result["species_rejection_threshold"] = self.species_rejector.threshold_
            result["final_species"] = predicted if result["species_rejection_accepted"] else None
        result["magnification"] = magnification
        return result
