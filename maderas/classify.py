"""RF/SVM: preprocessing learned on train, selection on val, and final evaluation on test."""

from __future__ import annotations

import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score)
from sklearn.pipeline import Pipeline
from sklearn.metrics.pairwise import cosine_distances, euclidean_distances
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from .common import file_hash, fresh_directory, manifest, read_json, rejection_settings, run_path, write_json
from .features import load_training_views, load_vectors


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


class GenusDistance(BaseEstimator):
    """DINO species centroids with nearest-centroid genus inference, fitted on train only."""

    def __init__(self, metric="cosine"):
        self.metric = metric

    def fit(self, X, y=None):
        if self.metric not in ("cosine", "euclidean", "mahalanobis"):
            raise ValueError("genus_distance.metric must be cosine, euclidean or mahalanobis.")
        if X.empty or ("split" in X and not X.split.eq("train").all()):
            raise ValueError("Genus centroids must be fitted on nonempty training rows only.")
        names = species_name_mapping(X)
        labels = X.species_id.astype(str).to_numpy()
        self.classes_ = np.asarray(sorted(set(labels)))
        self.species_genera_ = np.asarray([scientific_genus(names[c]) for c in self.classes_])
        if any(not g or g.isdigit() for g in self.species_genera_):
            raise ValueError("Genus inference requires scientific species names, not just species IDs.")
        self.genera_ = np.asarray(sorted(set(self.species_genera_)))
        self.features_ = BlockFeatures("dino").fit(X)
        reference = self.features_.transform(X)
        self.means_ = np.stack([reference[labels == c].mean(axis=0) for c in self.classes_])
        if self.metric == "cosine":
            if np.any(np.linalg.norm(self.means_, axis=1) <= np.finfo(float).eps):
                raise ValueError("Cosine distance is undefined for a zero species centroid.")
        elif self.metric == "mahalanobis":
            residuals = reference - self.means_[np.searchsorted(self.classes_, labels)]
            covariance = LedoitWolf().fit(residuals).covariance_
            # A small diagonal floor also handles identical vectors within every species.
            floor = max(float(np.trace(covariance) / covariance.shape[0]), 1e-12) * 1e-6
            covariance = covariance + np.eye(covariance.shape[0]) * floor
            self.whiten_ = np.linalg.cholesky(np.linalg.inv(covariance))
            self.white_means_ = self.means_ @ self.whiten_
        return self

    def predict_details(self, X):
        vectors = self.features_.transform(X)
        if self.metric == "cosine":
            if np.any(np.linalg.norm(vectors, axis=1) <= np.finfo(float).eps):
                raise ValueError("Cosine distance is undefined for a zero image vector.")
            distances = cosine_distances(vectors, self.means_)
        elif self.metric == "euclidean":
            distances = euclidean_distances(vectors, self.means_)
        else:
            distances = euclidean_distances(vectors @ self.whiten_, self.white_means_)
        per_genus = np.stack([
            distances[:, self.species_genera_ == genus].min(axis=1) for genus in self.genera_
        ], axis=1)
        order = np.argsort(per_genus, axis=1, kind="stable")
        best = per_genus[np.arange(len(X)), order[:, 0]]
        margin = (per_genus[np.arange(len(X)), order[:, 1]] - best
                  if len(self.genera_) > 1 else [None] * len(X))
        result = pd.DataFrame({
            "predicted_genus_distance": self.genera_[order[:, 0]],
            "genus_distance_metric": self.metric,
            "genus_distance_value": best,
            "genus_distance_margin": margin,
            "nearest_species_centroid": self.classes_[distances.argmin(axis=1)],
        }, index=X.index)
        for rank in range(min(3, len(self.genera_))):
            result[f"genus_distance_top_{rank + 1}"] = self.genera_[order[:, rank]]
        return result

    def predict(self, X):
        return self.predict_details(X).predicted_genus_distance.to_numpy()


class SpeciesRejector(BaseEstimator):
    """Train-only distance threshold for a closed-set species prediction."""

    def __init__(self, target_known_acceptance=0.95):
        self.target_known_acceptance = target_known_acceptance

    def fit(self, X, y=None):
        if X.empty or not X.split.eq("train").all():
            raise ValueError("Species rejection must fit on training originals only.")
        self.features_ = BlockFeatures("dino").fit(X)
        vectors = self.features_.transform(X)
        labels = X.species_id.astype(str).to_numpy()
        self.classes_ = np.asarray(sorted(set(labels)))
        self.centroids_ = np.stack([vectors[labels == label].mean(axis=0) for label in self.classes_])
        counts = np.asarray([np.count_nonzero(labels == label) for label in self.classes_])
        indices = np.searchsorted(self.classes_, labels)
        eligible = counts[indices] > 1
        if not eligible.any() or len(self.classes_) < 2:
            raise ValueError("Rejection calibration needs two species and repeated train images.")
        own = (self.centroids_[indices[eligible]] * counts[indices[eligible], None] - vectors[eligible])
        own /= counts[indices[eligible], None] - 1
        known_distances = 1 - np.sum(normalize(vectors[eligible]) * normalize(own), axis=1)
        self.threshold_ = float(np.quantile(known_distances, self.target_known_acceptance, method="higher"))
        all_distances = cosine_distances(vectors, self.centroids_)
        all_distances[np.arange(len(vectors)), indices] = np.inf
        unknown_distances = all_distances.min(axis=1)
        self.calibration_ = {
            "threshold": self.threshold_, "metric": "cosine", "target_known_acceptance": self.target_known_acceptance,
            "known_calibration_images": int(eligible.sum()),
            "species_with_one_train_image": int(np.count_nonzero(counts == 1)),
            "leave_one_image_out_known_acceptance": float(np.mean(known_distances <= self.threshold_)),
            "other_species_proxy_false_acceptance": float(np.mean(unknown_distances <= self.threshold_)),
            "limitation": "Train photographs of one species may be the same physical specimen. Proxy unknowns are not an external calibration set."
        }
        return self

    def predict_details(self, X):
        distances = cosine_distances(self.features_.transform(X), self.centroids_)
        nearest = distances.argmin(axis=1)
        values = distances[np.arange(len(X)), nearest]
        return pd.DataFrame({"species_rejection_distance": values,
                             "species_rejection_accepted": values <= self.threshold_,
                             "species_rejection_nearest_class": self.classes_[nearest]}, index=X.index)


def train_species_rejection(cfg, frame=None, schema=None):
    settings = rejection_settings(cfg)
    if not settings["enabled"]:
        raise ValueError("Set species_rejection.enabled: true before fitting a rejection threshold.")
    if frame is None or schema is None:
        frame, schema = load_vectors(cfg)
    model = SpeciesRejector(settings["target_known_acceptance"]).fit(frame.loc[frame.split == "train"])
    out = fresh_directory(run_path(cfg, "species_rejection"))
    joblib.dump(model, out / "model.joblib")
    write_json(out / "metadata.json", {**model.calibration_, "vectors_sha256": schema["vectors_sha256"],
                                       "model_sha256": file_hash(out / "model.joblib")})
    for split in ("val", "test"):
        rows = frame.loc[frame.split == split]
        detail = model.predict_details(rows)
        write_json(out / f"{split}_coverage.json", {"n_images": len(rows),
                    "known_species_acceptance": float(detail.species_rejection_accepted.mean())})
    return model


def load_species_rejector(cfg, schema):
    if not rejection_settings(cfg)["enabled"]:
        return None
    out = run_path(cfg, "species_rejection")
    metadata = read_json(out / "metadata.json")
    if metadata["vectors_sha256"] != schema["vectors_sha256"] or metadata["model_sha256"] != file_hash(out / "model.joblib"):
        raise ValueError("Species rejection model does not match the saved vectors.")
    if metadata["target_known_acceptance"] != rejection_settings(cfg)["target_known_acceptance"]:
        raise ValueError("Species rejection settings differ from the fitted threshold.")
    return joblib.load(out / "model.joblib")


def genus_distance_metrics(true_genera, detail, genera):
    true = np.asarray([str(g).casefold() for g in true_genera])
    predicted = detail.predicted_genus_distance.str.casefold().to_numpy()
    labels = sorted(set(true) | set(predicted))
    supported = np.isin(true, [str(g).casefold() for g in genera])
    result = {
        "n_images": len(true), "accuracy": float(accuracy_score(true, predicted)),
        "f1_macro": float(f1_score(true, predicted, labels=labels, average="macro", zero_division=0)),
        "supported_images": int(supported.sum()),
        "supported_accuracy": float((true[supported] == predicted[supported]).mean()) if supported.any() else None,
    }
    for k in (1, 3):
        columns = [f"genus_distance_top_{i}" for i in range(1, k + 1) if f"genus_distance_top_{i}" in detail]
        ranking = detail[columns].apply(lambda column: column.str.casefold()).to_numpy()
        result[f"top_{k}_accuracy"] = float((ranking == true[:, None]).any(axis=1).mean())
    return result


def train_genus(cfg):
    """Fit the auxiliary genus model from saved vectors; never retrain neural networks."""
    settings = cfg.get("genus_distance", {})
    if not settings.get("enabled", False):
        raise ValueError("Set genus_distance.enabled: true before running train-genus.")
    frame, schema = load_vectors(cfg)
    train = frame.loc[frame.split == "train"]
    metric = settings.get("metric", "cosine")
    target = run_path(cfg, "genus_distance", metric)
    if target.exists():
        raise FileExistsError(f"{target} already exists; use another metric or experiment.")
    fit_rows = load_training_views(cfg, frame, schema)
    model = GenusDistance(metric).fit(fit_rows)
    tables, scores = {}, {}
    for split in ("train", "val", "test"):
        rows = frame.loc[frame.split == split]
        if rows.empty:
            raise ValueError("All three splits are needed for genus evaluation.")
        detail = model.predict_details(rows)
        detail.insert(0, "true_genus", rows.species_name.map(scientific_genus))
        detail["genus_distance_correct"] = detail.true_genus.str.casefold().eq(
            detail.predicted_genus_distance.str.casefold())
        scores[split] = genus_distance_metrics(detail.true_genus, detail, model.genera_)
        tables[split] = pd.concat([rows[["image_id", "file_name", "species_id", "species_name"]], detail], axis=1)
    out = fresh_directory(target)
    joblib.dump(model, out / "model.joblib")
    for split, table in tables.items():
        table.to_csv(out / f"{split}_predictions.csv", index=False)
    detail = tables["test"]
    labels = sorted(set(detail.true_genus) | set(model.genera_))
    report = classification_report(detail.true_genus, detail.predicted_genus_distance,
                                   labels=labels, output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(out / "per_genus_report.csv")
    matrix = confusion_matrix(detail.true_genus, detail.predicted_genus_distance, labels=labels)
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(out / "confusion_matrix.csv")
    write_json(out / "metrics.json", scores)
    write_json(out / "metadata.json", {
        "metric": metric, "representation": "dino", "centroid_level": "species", "fit_split": "train",
        "n_train_images": len(train), "species": model.classes_.tolist(), "genera": model.genera_.tolist(),
        "n_fit_vectors": len(fit_rows), "augmented_sha256": schema.get("augmented_sha256"),
        "vectors_sha256": schema["vectors_sha256"], "model_sha256": file_hash(out / "model.joblib"),
        "covariance_estimator": "LedoitWolf, shared within-species residuals" if metric == "mahalanobis" else None,
        "margin_note": "Distance gap between the first two distinct genera; not a probability or unknown detector.",
    })
    write_json(out.parent / "config.json", {"enabled": True, "metric": metric})
    print(f"GENUS ({metric}): val accuracy={scores['val']['accuracy']:.3f}, "
          f"test accuracy={scores['test']['accuracy']:.3f} -> {out}")
    return scores


def load_genus_model(cfg, schema):
    settings = cfg.get("genus_distance", {})
    if not settings.get("enabled", False):
        return None
    metric = settings.get("metric", "cosine")
    if metric not in ("cosine", "euclidean", "mahalanobis"):
        raise ValueError("genus_distance.metric must be cosine, euclidean or mahalanobis.")
    directory = run_path(cfg, "genus_distance", metric)
    if not (directory / "metadata.json").is_file():
        raise FileNotFoundError(f"Genus model missing in {directory}; run python -m maderas train-genus --config ...")
    metadata = read_json(directory / "metadata.json")
    if metadata["vectors_sha256"] != schema["vectors_sha256"]:
        raise ValueError("Genus centroids were fitted using different vectors.")
    if metadata.get("augmented_sha256") != schema.get("augmented_sha256"):
        raise ValueError("Genus centroids were fitted using different augmented training views.")
    if metadata["model_sha256"] != file_hash(directory / "model.joblib"):
        raise ValueError("The saved genus model has changed.")
    model = joblib.load(directory / "model.joblib")
    if model.metric != metric:
        raise ValueError("The saved genus model uses a different distance metric.")
    return model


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
    augmented_train = load_training_views(cfg, frame, schema)
    val = frame.loc[masks["val"]]
    degraded = None
    if schema.get('degraded_sha256'):
        path = run_path(cfg, 'features', 'degraded_validation.csv')
        from .common import file_hash
        if file_hash(path) != schema['degraded_sha256']:
            raise ValueError('Degraded validation vectors were modified.')
        degraded = pd.read_csv(path, dtype={'species_id': str, 'image_id': str, 'source_sha256': str})
        sources = manifest(cfg).loc[lambda x: x.split.eq('val')].set_index('image_id')
        if not degraded.split.eq('val').all() or not degraded.image_id.isin(sources.index).all():
            raise ValueError('Degraded validation contains non-validation sources.')
        for key in ('species_id', 'sha256'):
            column = 'source_sha256' if key == 'sha256' else key
            if not degraded[column].eq(degraded.image_id.map(sources[key])).all():
                raise ValueError('Degraded validation lineage mismatch.')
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
    dino_only = cfg["data"].get("mode") == "dino"
    for representation in (("dino",) if dino_only else ("yolo", "dino", "fusion")):
        candidates = {
            "rf": RandomForestClassifier(
                n_estimators=settings["rf_trees"],
                max_depth=settings["rf_max_depth"],
                min_samples_leaf=settings["rf_min_samples_leaf"],
                max_features=settings["rf_max_features"],
                class_weight=settings["rf_class_weight"],
                random_state=cfg["seed"],
                n_jobs=settings["n_jobs"],
            ),
            "svm": SVC(
                C=settings["svm_c"],
                kernel=settings["svm_kernel"],
                gamma=settings["svm_gamma"],
                class_weight=settings["svm_class_weigth"],
                probability=True,
                random_state=cfg["seed"],
            ),
            "knn": KNeighborsClassifier(
                n_neighbors=settings["n_neighbors"],
                weights=settings["knn_weights"],
                metric="cosine",
                algorithm=settings["knn_algorithm"],
                n_jobs=settings["n_jobs"],
            ),
        }
        for family, estimator in candidates.items():
            name = f"{representation}_{family}"
            pipeline = Pipeline([("features", BlockFeatures(representation)), ("model", estimator)])
            fit_rows = augmented_train
            pipeline.fit(fit_rows, fit_rows.species_id)
            train_prediction = pipeline.predict(train)
            train_probabilities = pipeline.predict_proba(train)
            train_score = metrics(
                train.species_id, train_prediction, train_probabilities, pipeline.classes_, species_names
            )
            prediction = pipeline.predict(val)
            probabilities = pipeline.predict_proba(val)
            score = metrics(val.species_id, prediction, probabilities, pipeline.classes_, species_names)
            degraded_f1 = None
            if degraded is not None:
                degraded_score = metrics(degraded.species_id, pipeline.predict(degraded),
                                         pipeline.predict_proba(degraded), pipeline.classes_, species_names)
                degraded_f1 = degraded_score['f1_macro']
            selection_score = score['f1_macro'] if degraded_f1 is None else (score['f1_macro'] + degraded_f1) / 2
            train_diagnostics = {
                "train_accuracy": train_score["accuracy"],
                "train_f1_macro": train_score["f1_macro"],
                "train_genus_accuracy": train_score["genus_accuracy"],
                "train_genus_f1_macro": train_score["genus_f1_macro"],
            }
            results.append({
                "candidate": name, "representation": representation, "family": family,
                "fit_vectors": len(fit_rows), "original_train_images": len(train),
                **train_diagnostics, **score, 'degraded_f1_macro': degraded_f1,
                'selection_score': selection_score,
            })
            models[name] = pipeline
            joblib.dump(pipeline, out / f"{name}.joblib")
            print(
                f"TRAIN {name}: species accuracy={train_score['accuracy']:.3f}, "
                f"genus accuracy={train_score['genus_accuracy']:.3f} | "
                f"VALIDATION: species accuracy={score['accuracy']:.3f}, "
                f"genus accuracy={score['genus_accuracy']:.3f}, species F1 macro={score['f1_macro']:.3f}"
            )
    comparison = pd.DataFrame(results).sort_values(["selection_score", "accuracy", "candidate"], ascending=[False, False, True])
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
    final = metrics(test.species_id, prediction, probabilities, best.classes_, species_names)
    final.update({"selected_candidate": chosen, "selection_metric": "mean(original_val_f1_macro, degraded_val_f1_macro)" if degraded is not None else "validation.f1_macro",
                  "fit_split": "train", "evaluation_split": "test", "vectors_sha256": schema["vectors_sha256"],
                  "augmented_sha256": schema.get("augmented_sha256"),
                  "limitation": "No specimen IDs; independence between photos of the same piece is not guaranteed.",
                  "probability_note": "SVM probabilities are calibrated internally using only train; predict may differ from top-1 by probability."})
    write_json(out / "test_metrics.json", final)
    report = classification_report(test.species_id, prediction, labels=best.classes_, output_dict=True, zero_division=0)
    write_json(out / "per_species_report.json", report)
    pd.DataFrame(report).T.to_csv(out / "per_species_report.csv")
    matrix = confusion_matrix(test.species_id, prediction, labels=best.classes_)
    pd.DataFrame(matrix, index=best.classes_, columns=best.classes_).to_csv(out / "confusion_matrix.csv")
    true_genera = np.asarray([scientific_genus(species_names[str(value)]) for value in test.species_id])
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
    predictions = test[["image_id", "file_name", "species_id", "species_name"]].copy()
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
        predictions[f"top_{rank+1}_probability"] = probabilities[np.arange(len(test)), ranked[:, rank]]
    predictions.to_csv(out / "test_predictions.csv", index=False)
    write_json(out / "selection.json", {"candidate": chosen, "representation": eligible.iloc[0].representation,
               "vectors_sha256": schema["vectors_sha256"], "classes": best.classes_.tolist(),
               "augmented_sha256": schema.get("augmented_sha256"),
               "classifier_config": settings, "seed": cfg["seed"]})
    print(
        f"TEST ({chosen}): species accuracy={final['accuracy']:.3f}, "
        f"genus accuracy={final['genus_accuracy']:.3f}, species F1 macro={final['f1_macro']:.3f}, "
        f"species recall macro={final['recall_macro']:.3f}"
    )
    if cfg.get("genus_distance", {}).get("enabled", False):
        train_genus(cfg)
    if rejection_settings(cfg)["enabled"]:
        train_species_rejection(cfg, frame, schema)
    return final
