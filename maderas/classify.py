"""RF/SVM: preprocessing learned on train, selection on val, and final evaluation on test."""

from __future__ import annotations

import warnings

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
from .features import load_augmented, load_vectors


def scientific_genus(species_name):
    """Return the first word of a scientific name, used as its genus."""
    text = " ".join(str(species_name or "").replace("\u00a0", " ").split())
    return text.split(" ", 1)[0] if text else ""


def species_name_mapping(frame):
    """Build an unambiguous species ID to scientific-name mapping."""
    pairs = frame[["species_id", "species_name"]].drop_duplicates()
    duplicated = pairs.loc[pairs.species_id.duplicated(keep=False), "species_id"].unique().tolist()
    if duplicated:
        raise ValueError(f"Species IDs have more than one scientific name: {duplicated}")
    return dict(zip(pairs.species_id, pairs.species_name))


def pooled_predictions(pipeline, frame):
    """Average class probabilities across rotations of each original image."""
    view_probabilities = pipeline.predict_proba(frame)
    probability_frame = pd.DataFrame(view_probabilities, columns=pipeline.classes_)
    probability_frame.insert(0, "image_id", frame.image_id.to_numpy())
    probabilities = probability_frame.groupby("image_id", sort=False).mean()
    images = frame.drop_duplicates("image_id", keep="first").copy()
    probabilities = probabilities.loc[images.image_id].to_numpy()
    predictions = np.asarray(pipeline.classes_)[np.argmax(probabilities, axis=1)]
    return images, predictions, probabilities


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


def metrics(y_true, predictions, probabilities, classes, species_names=None):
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
    if species_names is not None:
        true_genera = np.asarray([scientific_genus(species_names[str(value)]) for value in y_true])
        predicted_genera = np.asarray([scientific_genus(species_names[str(value)]) for value in predictions])
        genus_labels = np.asarray(sorted(set(true_genera)))
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="The number of unique classes is greater than 50% of the number of samples.*",
                category=UserWarning,
            )
            result.update({
                "n_genera": len(genus_labels),
                "genus_accuracy": float(accuracy_score(true_genera, predicted_genera)),
                "genus_balanced_accuracy": float(balanced_accuracy_score(true_genera, predicted_genera)),
                "genus_f1_macro": float(f1_score(
                    true_genera, predicted_genera, labels=genus_labels, average="macro", zero_division=0
                )),
            })
        ranking_genera = np.asarray([
            [scientific_genus(species_names[str(species_id)]) for species_id in row]
            for row in ranking
        ])
        for k in (1, 3, 5):
            actual = min(k, len(labels))
            result[f"top_{actual}_genus_accuracy"] = float(
                (ranking_genera[:, :actual] == true_genera[:, None]).any(axis=1).mean()
            )
    # SVC.predict and the argmax of calibrated probabilities can differ.
    return result


def train_classifiers(cfg):
    frame, schema = load_vectors(cfg)
    masks = {split: frame.split == split for split in ("train", "val", "test")}
    if not all(mask.any() for mask in masks.values()):
        raise ValueError("TAll three splits are needed to train/validate")
    train = frame.loc[masks["train"]]
    augmented = load_augmented(cfg, frame, schema)
    fit_train = train if augmented is None else pd.concat(
        [train, augmented[frame.columns]], ignore_index=True
    )
    val = frame.loc[masks["val"]]
    test = frame.loc[masks["test"]]
    species_names = species_name_mapping(frame)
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
            pipeline.fit(fit_train, fit_train.species_id)
            train_images, train_prediction, train_probabilities = pooled_predictions(pipeline, train)
            train_score = metrics(
                train_images.species_id, train_prediction, train_probabilities, pipeline.classes_, species_names
            )
            val_images, prediction, probabilities = pooled_predictions(pipeline, val)
            score = metrics(val_images.species_id, prediction, probabilities, pipeline.classes_, species_names)
            train_diagnostics = {
                "train_accuracy": train_score["accuracy"],
                "train_f1_macro": train_score["f1_macro"],
                "train_genus_accuracy": train_score["genus_accuracy"],
                "train_genus_f1_macro": train_score["genus_f1_macro"],
            }
            results.append({
                "candidate": name, "representation": representation, "family": family,
                **train_diagnostics, **score,
            })
            models[name] = pipeline
            joblib.dump(pipeline, out / f"{name}.joblib")
            print(
                f"TRAIN {name}: species accuracy={train_score['accuracy']:.3f}, "
                f"genus accuracy={train_score['genus_accuracy']:.3f} | "
                f"VALIDATION: species accuracy={score['accuracy']:.3f}, "
                f"genus accuracy={score['genus_accuracy']:.3f}, species F1 macro={score['f1_macro']:.3f}"
            )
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
    test_images, prediction, probabilities = pooled_predictions(best, test)
    final = metrics(test_images.species_id, prediction, probabilities, best.classes_, species_names)
    final.update({"selected_candidate": chosen, "selection_metric": "validation.f1_macro",
                  "fit_split": "train", "evaluation_split": "test", "vectors_sha256": schema["vectors_sha256"],
                  "rotation_angles": settings.get("rotation_angles", [0]),
                  "rotation_pooling": "mean_class_probability_per_original_image",
                  "limitation": "No specimen IDs; independence between photos of the same piece is not guaranteed.",
                  "probability_note": "SVM probabilities are calibrated internally using only train; predict may differ from top-1 by probability."})
    write_json(out / "test_metrics.json", final)
    report = classification_report(
        test_images.species_id, prediction, labels=best.classes_, output_dict=True, zero_division=0
    )
    write_json(out / "per_species_report.json", report)
    pd.DataFrame(report).T.to_csv(out / "per_species_report.csv")
    matrix = confusion_matrix(test_images.species_id, prediction, labels=best.classes_)
    pd.DataFrame(matrix, index=best.classes_, columns=best.classes_).to_csv(out / "confusion_matrix.csv")
    true_genera = np.asarray([scientific_genus(species_names[str(value)]) for value in test_images.species_id])
    predicted_genera = np.asarray([scientific_genus(species_names[str(value)]) for value in prediction])
    genera = sorted(set(true_genera))
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="The number of unique classes is greater than 50% of the number of samples.*",
            category=UserWarning,
        )
        genus_report = classification_report(
            true_genera, predicted_genera, labels=genera, output_dict=True, zero_division=0
        )
        genus_matrix = confusion_matrix(true_genera, predicted_genera, labels=genera)
    write_json(out / "per_genus_report.json", genus_report)
    pd.DataFrame(genus_report).T.to_csv(out / "per_genus_report.csv")
    pd.DataFrame(genus_matrix, index=genera, columns=genera).to_csv(out / "genus_confusion_matrix.csv")
    predictions = test_images[["image_id", "file_name", "species_id", "species_name"]].copy()
    predictions["predicted_species"] = prediction
    predictions["predicted_species_name"] = [species_names[str(value)] for value in prediction]
    predictions["species_correct"] = predictions.species_id == prediction
    predictions["correct"] = predictions["species_correct"]
    predictions["true_genus"] = predictions.species_name.map(scientific_genus)
    predictions["predicted_genus"] = predictions.predicted_species_name.map(scientific_genus)
    predictions["genus_correct"] = (
        predictions.true_genus.str.casefold() == predictions.predicted_genus.str.casefold()
    )
    ranked = np.argsort(-probabilities, axis=1, kind="stable")[:, :min(5, len(best.classes_))]
    for rank in range(ranked.shape[1]):
        predictions[f"top_{rank+1}_species"] = best.classes_[ranked[:, rank]]
        predictions[f"top_{rank+1}_probability"] = probabilities[
            np.arange(len(test_images)), ranked[:, rank]
        ]
    predictions.to_csv(out / "test_predictions.csv", index=False)
    write_json(out / "selection.json", {"candidate": chosen, "representation": eligible.iloc[0].representation,
               "vectors_sha256": schema["vectors_sha256"], "classes": best.classes_.tolist(),
               "classifier_config": settings, "rotation_angles": settings.get("rotation_angles", [0]),
               "rotation_pooling": "mean_class_probability_per_original_image", "seed": cfg["seed"]})
    print(
        f"TEST ({chosen}): species accuracy={final['accuracy']:.3f}, "
        f"genus accuracy={final['genus_accuracy']:.3f}, species F1 macro={final['f1_macro']:.3f}, "
        f"species recall macro={final['recall_macro']:.3f}"
    )
    return final
