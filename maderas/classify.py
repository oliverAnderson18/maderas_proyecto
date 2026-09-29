"""RF/SVM: preprocessing learned on train, selection on val, and final evaluation on test."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import SVC

from .common import fresh_directory, run_path, write_json
from .features import load_vectors


class BlockFeatures(TransformerMixin, BaseEstimator):
    """
    Standardize each block in the training set and balance its norm before concatenating. This makes 
    DINOv2 and YOLO11 balanced, due to DINOv2 vectors having more dims.
    """
    def __init__(self, representation="fusion"):
        self.representation = representation

    def fit(self, X, y=None):
        if self.representation not in ("yolo", "dino", "fusion"):
            raise ValueError(f"Unknown representation: {self.representation}")
        prefixes = ("yolo_", "dino_") if self.representation == "fusion" else (self.representation + "_",)
        self.blocks_ = []
        for prefix in prefixes:
            columns = [name for name in X.columns if name.startswith(prefix)]
            if not columns:
                raise ValueError(f"Missing columns of the block {prefix}")
            scaler = StandardScaler().fit(X[columns]) # this is so that the dims of vectors don't affect.
            self.blocks_.append((columns, scaler))
        return self

    def transform(self, X):
        parts = [normalize(scaler.transform(X[columns]), norm="l2") for columns, scaler in self.blocks_]
        return np.concatenate(parts, axis=1) / np.sqrt(len(parts)) # If only YOLO or DINOv2, sqrt equals 1.


def metrics(y_true, predictions, probabilities, classes):
    labels = np.asarray(classes)
    result = {
        "n_images": len(y_true), "n_species": len(labels),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "f1_macro": float(f1_score(y_true, predictions, labels=labels, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, predictions, labels=labels, average="weighted", zero_division=0)),
        "precision_macro": float(precision_score(y_true, predictions, labels=labels, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, predictions, labels=labels, average="macro", zero_division=0)),
    }
    ranking = labels[np.argsort(-probabilities, axis=1, kind="stable")]
    for k in (1, 3, 5):
        actual = min(k, len(labels))
        result[f"top_{actual}_accuracy"] = float((ranking[:, :actual] == np.asarray(y_true)[:, None]).any(axis=1).mean())
    # SVC.predict and the argmax of calibrated probabilities can differ.
    return result


def train_classifiers(cfg):
    frame, schema = load_vectors(cfg)
    masks = {split: frame.split == split for split in ("train", "val", "test")}
    if not all(mask.any() for mask in masks.values()):
        raise ValueError("TAll three splits are needed to train/validate")
    train = frame.loc[masks["train"]]
    val = frame.loc[masks["val"]]
    test = frame.loc[masks["test"]]
    species = sorted(train.species_id.unique())
    if len(species) < 2:
        raise ValueError("At least two species are needed.")
    if set(val.species_id) != set(species) or set(test.species_id) != set(species):
        raise ValueError("All species must be properly represented in the splits")
    out = fresh_directory(run_path(cfg, "classifiers"))
    settings = cfg["classifier"]
    results, models = [], {}
    for representation in ("yolo", "dino", "fusion"):
        candidates = {
            "rf": RandomForestClassifier(n_estimators=settings["rf_trees"], class_weight="balanced_subsample",
                                          random_state=cfg["seed"], n_jobs=settings["n_jobs"]),
            "svm": SVC(C=settings["svm_c"], kernel="rbf", gamma="scale", class_weight="balanced",
                       probability=True, random_state=cfg["seed"]),
        }
        for family, estimator in candidates.items():
            name = f"{representation}_{family}"
            pipeline = Pipeline([("features", BlockFeatures(representation)), ("model", estimator)])
            pipeline.fit(train, train.species_id)
            prediction = pipeline.predict(val)
            probabilities = pipeline.predict_proba(val)
            score = metrics(val.species_id, prediction, probabilities, pipeline.classes_)
            results.append({"candidate": name, "representation": representation, "family": family, **score})
            models[name] = pipeline
            joblib.dump(pipeline, out / f"{name}.joblib")
            print(f"VALIDATION {name}: accuracy={score['accuracy']:.3f}, F1 macro={score['f1_macro']:.3f}")
    comparison = pd.DataFrame(results).sort_values(["f1_macro", "accuracy", "candidate"], ascending=[False, False, True])
    comparison.to_csv(out / "validation_comparison.csv", index=False)
    representation = settings.get("select_representation", "fusion")
    if representation not in ("fusion", "yolo", "dino", "auto"):
        raise ValueError("select_representation must be fusion, yolo, dino or auto.")
    eligible = comparison if representation == "auto" else comparison[comparison.representation == representation]
    chosen = str(eligible.iloc[0].candidate)
    best = models[chosen]
    joblib.dump(best, out / "best.joblib")
    # The election is fixed before consulting test.
    prediction = best.predict(test)
    probabilities = best.predict_proba(test)
    final = metrics(test.species_id, prediction, probabilities, best.classes_)
    final.update({"selected_candidate": chosen, "selection_metric": "validation.f1_macro",
                  "fit_split": "train", "evaluation_split": "test", "vectors_sha256": schema["vectors_sha256"],
                  "limitation": "No specimen IDs; independence between photos of the same piece is not guaranteed.",
                  "probability_note": "SVM probabilities are calibrated internally using only train; predict may differ from top-1 by probability."})
    write_json(out / "test_metrics.json", final)
    report = classification_report(test.species_id, prediction, labels=best.classes_, output_dict=True, zero_division=0)
    write_json(out / "per_species_report.json", report)
    pd.DataFrame(report).T.to_csv(out / "per_species_report.csv")
    matrix = confusion_matrix(test.species_id, prediction, labels=best.classes_)
    pd.DataFrame(matrix, index=best.classes_, columns=best.classes_).to_csv(out / "confusion_matrix.csv")
    predictions = test[["image_id", "file_name", "species_id", "species_name"]].copy()
    predictions["predicted_species"] = prediction
    predictions["correct"] = predictions.species_id == prediction
    ranked = np.argsort(-probabilities, axis=1, kind="stable")[:, :min(5, len(best.classes_))]
    for rank in range(ranked.shape[1]):
        predictions[f"top_{rank+1}_species"] = best.classes_[ranked[:, rank]]
        predictions[f"top_{rank+1}_probability"] = probabilities[np.arange(len(test)), ranked[:, rank]]
    predictions.to_csv(out / "test_predictions.csv", index=False)
    write_json(out / "selection.json", {"candidate": chosen, "representation": eligible.iloc[0].representation,
               "vectors_sha256": schema["vectors_sha256"], "classes": best.classes_.tolist(),
               "classifier_config": settings, "seed": cfg["seed"]})
    print(f"TEST ({chosen}): accuracy={final['accuracy']:.3f}, F1 macro={final['f1_macro']:.3f}, recall macro={final['recall_macro']:.3f}")
    return final
