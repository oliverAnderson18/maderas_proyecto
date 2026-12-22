"""RF/SVM: preprocessing learned on train, selection on val, and final evaluation on test."""

from __future__ import annotations

import json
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

from .common import (file_hash, fresh_directory, genus_rejection_settings, manifest, read_json,
                     rejection_settings, run_path, write_json)
from .features import load_classifier_training_views, load_vectors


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


def genus_training_weights(frame):
    """Equal genera, equal specimens per genus, equal photos per specimen, equal views per photo."""
    photos = frame[['genus', 'specimen_id', 'image_id']].drop_duplicates()
    specimens = photos[['genus', 'specimen_id']].drop_duplicates().groupby('genus').size()
    photo_counts = photos.groupby('specimen_id').size()
    view_counts = frame.groupby('image_id').size()
    weights = 1.0 / (frame.genus.map(specimens).to_numpy() *
                     frame.specimen_id.map(photo_counts).to_numpy() *
                     frame.image_id.map(view_counts).to_numpy())
    return weights / weights.mean()


class RelativeGammaSVC(SVC):
    """Resolve scale multipliers on this fold's transformed training vectors only."""
    def fit(self, X, y, sample_weight=None):
        configured = self.gamma
        if isinstance(configured, str) and configured.startswith('scale*'):
            factor = float(configured.split('*')[1])
            variance = X.var()
            self.gamma = factor / (X.shape[1] * variance) if variance else factor
        try:
            return super().fit(X, y, sample_weight=sample_weight)
        finally:
            self.gamma = configured


class WeightedGenusKNN(KNeighborsClassifier):
    """KNN with training weights applied to neighbour votes; preserves sklearn's distance policy."""
    def fit(self, X, y, sample_weight=None):
        super().fit(X, y)
        self.vote_weights_ = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        return self

    def predict_proba(self, X):
        distances, indices = self.kneighbors(X)
        votes = self.vote_weights_[indices].copy()
        if self.weights == 'distance':
            zero = distances == 0
            factors = 1 / np.maximum(distances, np.finfo(float).eps)
            factors[zero.any(axis=1)] = zero[zero.any(axis=1)]
            votes *= factors
        labels = self._y[indices]
        probabilities = np.stack([(votes * (labels == i)).sum(axis=1)
                                  for i in range(len(self.classes_))], axis=1)
        return probabilities / probabilities.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def fit_genus_candidate(model, frame, settings):
    balanced = settings.get('balance_specimens', False)
    weights = genus_training_weights(frame) if balanced else None
    params = {} if weights is None else {'features__sample_weight': weights, 'model__sample_weight': weights}
    if balanced and hasattr(model.named_steps['model'], 'class_weight'):
        # Sample weights already balance genera; avoid applying class balancing twice.
        model.set_params(model__class_weight=None)
    return model.fit(frame, frame.genus, **params)


def specimen_validation(detail, labels):
    """One vote per physical specimen, obtained by averaging original-photo probabilities."""
    columns = [f'probability_{i}' for i in range(len(labels))]
    pooled = detail.groupby('specimen_id')[columns].mean()
    truth = detail.groupby('specimen_id').true_genus.first().reindex(pooled.index)
    predicted = np.asarray(labels)[pooled.to_numpy().argmax(axis=1)]
    return float(f1_score(truth, predicted, labels=labels, average='macro', zero_division=0))


class BlockFeatures(TransformerMixin, BaseEstimator):
    """
    Standardize each block in the training set and balance its norm before concatenating. This makes 
    DINOv2 and YOLO11 balanced, due to DINOv2 vectors having more dims.
    """
    def __init__(self, representation="fusion"):
        self.representation = representation

    def fit(self, X, y=None, sample_weight=None):
        if self.representation not in ("yolo", "dino", "fusion"):
            raise ValueError(f"Unknown representation: {self.representation}")
        prefixes = ("yolo_", "dino_") if self.representation == "fusion" else (self.representation + "_",)
        self.blocks_ = []
        for prefix in prefixes:
            columns = [name for name in X.columns if name.startswith(prefix)]
            if not columns:
                raise ValueError(f"Missing columns of the block {prefix}")
            scaler = StandardScaler().fit(X[columns], sample_weight=sample_weight)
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
    fit_rows = load_classifier_training_views(cfg, frame, schema)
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


class GenusRejector(BaseEstimator):
    """Reject distant genus predictions using a threshold fitted on train specimens only."""

    def __init__(self, representation="dino", min_train_known_coverage=0.70):
        self.representation = representation
        self.min_train_known_coverage = min_train_known_coverage

    def fit(self, X, y=None):
        required = {"split", "genus", "specimen_id"}
        if not required.issubset(X) or X.empty or not X.split.eq("train").all():
            raise ValueError("Genus rejection requires labelled original training vectors only.")
        if X[list(required)].isna().any().any():
            raise ValueError("Genus rejection needs a genus and physical specimen for every train image.")
        self.features_ = BlockFeatures(self.representation).fit(X)
        vectors = self.features_.transform(X)
        genera = X.genus.astype(str).to_numpy()
        specimens = X.specimen_id.astype(str).to_numpy()
        self.classes_ = np.asarray(sorted(set(genera)))
        if len(self.classes_) < 2:
            raise ValueError("Genus rejection needs at least two trained genera to simulate unknowns.")
        specimen_means = {}
        for genus in self.classes_:
            for specimen in sorted(set(specimens[genera == genus])):
                specimen_means[(genus, specimen)] = vectors[(genera == genus) & (specimens == specimen)].mean(axis=0)
        self.centroids_ = np.stack([
            np.mean([value for (label, _), value in specimen_means.items() if label == genus], axis=0)
            for genus in self.classes_])

        # Each query is compared with *other physical specimens* of its own genus.
        known_distances, weights = [], []
        calibrated_specimens = set()
        for (genus, specimen), _ in specimen_means.items():
            other = [value for (label, piece), value in specimen_means.items()
                     if label == genus and piece != specimen]
            if not other:
                continue
            mask = (genera == genus) & (specimens == specimen)
            reference = np.mean(other, axis=0, keepdims=True)
            distances = cosine_distances(vectors[mask], reference).ravel()
            known_distances.extend(distances)
            weights.extend([1 / len(distances)] * len(distances))
            calibrated_specimens.add((genus, specimen))
        if len(calibrated_specimens) < 2:
            raise ValueError("Genus rejection needs at least two train specimens of a genus.")
        known_distances = np.asarray(known_distances)
        weights = np.asarray(weights)
        all_distances = cosine_distances(vectors, self.centroids_)
        all_distances[np.arange(len(vectors)), np.searchsorted(self.classes_, genera)] = np.inf
        proxy_unknown = all_distances.min(axis=1)
        # Give each physical specimen equal weight in both calibration groups.
        specimen_sizes = pd.Series(specimens).value_counts()
        proxy_weights = np.asarray([1 / specimen_sizes[specimen] for specimen in specimens])
        thresholds = np.unique(np.concatenate([known_distances, proxy_unknown]))
        known_coverage = np.asarray([weights[known_distances <= threshold].sum() / weights.sum()
                                     for threshold in thresholds])
        unknown_rejection = np.asarray([proxy_weights[proxy_unknown > threshold].sum() / proxy_weights.sum()
                                        for threshold in thresholds])
        balanced = (known_coverage + unknown_rejection) / 2
        balanced[known_coverage < self.min_train_known_coverage] = -np.inf
        chosen = int(np.argmax(balanced))  # Earliest (strictest) threshold wins a tie.
        self.threshold_ = float(thresholds[chosen])
        self.calibration_ = {
            "representation": self.representation, "metric": "cosine", "threshold": self.threshold_,
            "method": "train_leave_one_specimen_out_vs_other_genus_proxy_balanced_accuracy",
            "min_train_known_coverage": self.min_train_known_coverage,
            "calibration_images": len(known_distances), "calibration_specimens": len(calibrated_specimens),
            "leave_one_specimen_out_known_acceptance": float(known_coverage[chosen]),
            "other_genus_proxy_rejection": float(unknown_rejection[chosen]),
            "balanced_proxy_score": float(balanced[chosen]),
            "limitation": "Train-only proxy calibration; acceptance on external cameras and rejection of unseen genera are not guaranteed."
        }
        return self

    def predict_details(self, X, predicted_genera):
        predicted = np.asarray(predicted_genera, dtype=str)
        if len(predicted) != len(X) or not np.isin(predicted, self.classes_).all():
            raise ValueError("A predicted trained genus is required for each image.")
        vectors = self.features_.transform(X)
        indices = np.searchsorted(self.classes_, predicted)
        distance = cosine_distances(vectors, self.centroids_)[np.arange(len(X)), indices]
        accepted = distance <= self.threshold_
        return pd.DataFrame({"genus_rejection_distance": distance,
                             "genus_rejection_threshold": self.threshold_,
                             "genus_accepted": accepted,
                             "final_genus": np.where(accepted, predicted, "No conocido")})


class LocalSupportRejector(BaseEstimator):
    """Local photo neighbours, balanced across specimens; train-only LOSO/LOGO calibration."""
    def __init__(self, representation='dino', min_train_known_coverage=0.70, neighbors=3,
                 margins=(-2.0, 0.0, 0.02, 0.05, 0.1)):
        self.representation = representation
        self.min_train_known_coverage = min_train_known_coverage
        self.neighbors = neighbors
        self.margins = margins

    def _bank(self, reference):
        features = BlockFeatures(self.representation).fit(
            reference, sample_weight=genus_training_weights(reference))
        return features, features.transform(reference), reference.reset_index(drop=True)

    def _distances(self, query, bank):
        features, vectors, reference = bank
        distances = cosine_distances(features.transform(query), vectors)
        labels = np.asarray(sorted(reference.genus.unique()))
        result = np.full((len(query), len(labels)), np.inf)
        for column, genus in enumerate(labels):
            for specimen in reference.loc[reference.genus.eq(genus), 'specimen_id'].unique():
                mask = reference.specimen_id.eq(specimen).to_numpy()
                local = np.sort(distances[:, mask], axis=1)
                k = min(self.neighbors, local.shape[1])
                # Keep separate modes: average nearest photos within one specimen,
                # then retain the best supporting specimen of each genus.
                result[:, column] = np.minimum(result[:, column], local[:, :k].mean(axis=1))
        return labels, result

    def fit(self, X, y=None):
        if X.empty or not X.split.eq('train').all():
            raise ValueError('Local support calibration accepts original train photos only.')
        if X.image_id.duplicated().any():
            raise ValueError('Local support bank must not contain synthetic copies or repeated image IDs.')
        if X.groupby('specimen_id').genus.nunique().max() != 1:
            raise ValueError('Each physical specimen must belong to exactly one genus.')
        if 'species_id' in X and (X.groupby('specimen_id').species_id.nunique().max() != 1 or
                                  X.groupby('species_id').specimen_id.nunique().max() != 1):
            raise ValueError('This collection assumes one distinct physical specimen per species code.')
        if X.groupby('genus').specimen_id.nunique().min() < 2:
            raise ValueError('Local support LOSO requires two train specimens per genus.')
        self.classes_ = np.asarray(sorted(X.genus.unique()))
        if len(self.classes_) < 3:
            raise ValueError('Local support LOGO needs at least three train genera.')
        records = []
        for specimen, query in X.groupby('specimen_id', sort=True):
            reference = X.loc[~X.specimen_id.eq(specimen)]
            labels, distances = self._distances(query, self._bank(reference))
            genus = query.genus.iloc[0]
            own = int(np.flatnonzero(labels == genus)[0])
            d = distances[:, own]
            competitor = np.delete(distances, own, axis=1).min(axis=1)
            for image_id, distance, margin in zip(query.image_id, d, competitor - d):
                records.append(dict(kind='known_loso', image_id=image_id, specimen_id=specimen,
                                    genus=genus, distance=float(distance), margin=float(margin)))
        for genus, query in X.groupby('genus', sort=True):
            reference = X.loc[~X.genus.eq(genus)]
            _, distances = self._distances(query, self._bank(reference))
            ordered = np.sort(distances, axis=1)
            for row, distance, margin in zip(query.itertuples(), ordered[:, 0], ordered[:, 1]-ordered[:, 0]):
                records.append(dict(kind='unknown_logo_proxy', image_id=row.image_id,
                                    specimen_id=row.specimen_id, genus=genus,
                                    distance=float(distance), margin=float(margin)))
        detail = pd.DataFrame(records)
        # Equal genera, then equal specimens, then equal photos in both groups.
        detail['weight'] = genus_training_weights(detail.assign(image_id=detail.image_id.astype(str)))
        known = detail.kind.eq('known_loso').to_numpy()
        def rate(mask, population):
            return float(detail.loc[mask & population, 'weight'].sum() /
                         detail.loc[population, 'weight'].sum())
        thresholds = np.unique(np.quantile(detail.distance, np.linspace(0, 1, 81)))
        best = None
        for threshold in thresholds:
            for margin in self.margins:
                accepted = (detail.distance.to_numpy() <= threshold) & (detail.margin.to_numpy() >= margin)
                coverage = rate(accepted, known)
                rejection = rate(~accepted, ~known)
                if coverage + 1e-12 < self.min_train_known_coverage:
                    continue
                key = ((coverage + rejection)/2, coverage, -float(threshold), float(margin))
                if best is None or key > best[0]:
                    best = (key, float(threshold), float(margin), coverage, rejection)
        if best is None:
            raise ValueError('No local support rule achieves the requested known coverage; review margin_grid.')
        _, self.threshold_, self.margin_threshold_, coverage, rejection = best
        self.bank_ = self._bank(X)
        self.calibration_records_ = detail
        self.calibration_ = dict(representation=self.representation, metric='cosine',
            method='local_photos_specimen_LOSO_and_genus_LOGO_proxy', threshold=self.threshold_,
            margin_threshold=self.margin_threshold_, neighbors=self.neighbors,
            min_train_known_coverage=self.min_train_known_coverage,
            leave_one_specimen_out_known_acceptance=coverage, other_genus_proxy_rejection=rejection,
            balanced_proxy_score=(coverage+rejection)/2, calibration_images=int(known.sum()),
            calibration_specimens=int(X.specimen_id.nunique()), reference_photos=len(X),
            specimens_per_genus=X.groupby('genus').specimen_id.nunique().astype(int).to_dict(),
            limitation='Train-only proxy tuning, not independent unknown validation. Known scores use true-genus support, not classifier correctness. Fold scalers exclude held-out specimens/genera. A margin of -2 disables the competitor constraint.')
        return self

    def _fit_genus_rules(self, detail, retention, prior):
        """Regularized predicted-class thresholds, using train-only OOF records.

        Equalize true genera/specimens via existing weights. The prior penalizes
        departures from the global rule; it is not extra biological evidence.
        Fewer than two correctly predicted specimens: retain the global rule.
        """
        known = detail.kind.eq('known_loso').to_numpy()
        correct = detail.correct.to_numpy(dtype=bool)
        d, m = detail.distance.to_numpy(), detail.margin.to_numpy()
        w = detail.weight.to_numpy()
        rules = {}
        accepted = (d <= self.threshold_) & (m >= self.margin_threshold_)
        for genus in self.classes_:
            group = detail.predicted_genus.eq(genus).to_numpy()
            k, u = group & known, group & ~known
            good = k & correct
            n = int(detail.loc[good, 'specimen_id'].nunique())
            rule = dict(threshold=self.threshold_, margin=self.margin_threshold_,
                        correct_specimens=n, fallback=True)
            if n < 2 or not u.any():
                rules[str(genus)] = rule
                continue
            def rate(mask, population):
                return float(w[mask & population].sum()/w[population].sum())
            # Include boundaries explicitly; no constraint is silently relaxed.
            thresholds = np.unique(np.r_[np.quantile(d[group], np.linspace(0,1,81)),
                                          self.threshold_, 2.0])
            best = None
            strength = prior/(prior+n)
            for t in thresholds:
                for margin in self.margins:
                    a = (d <= t) & (m >= margin)
                    if rate(a, k)+1e-12 < self.min_train_known_coverage:
                        continue
                    if rate(a, good)+1e-12 < retention:
                        continue
                    success, rejection = rate(a & correct,k), rate(~a,u)
                    penalty = .05*strength*((t-self.threshold_)**2 +
                        ((margin-self.margin_threshold_)/4)**2)
                    key = (self.known_weight*success+(1-self.known_weight)*rejection-penalty, rate(a,good), -abs(t-self.threshold_))
                    if best is None or key > best[0]:
                        best=(key,float(t),float(margin),a)
            if best is None:
                raise InfeasibleRejectionRule(f'No per-genus rejection rule for {genus}.')
            _, t, margin, a = best
            rule.update(threshold=t, margin=margin, fallback=False,
                        correct_retention=rate(a,good), predicted_known_coverage=rate(a,k),
                        proxy_unknown_rejection=rate(~a,u))
            rules[str(genus)] = rule
            accepted[group] = a[group]
        return rules, accepted

    def predict_details(self, X, predicted_genera):
        predicted = np.asarray(predicted_genera, dtype=str)
        if len(predicted) != len(X) or not np.isin(predicted, self.classes_).all():
            raise ValueError('A trained predicted genus is required for each query.')
        labels, distances = self._distances(X, self.bank_)
        indices = np.searchsorted(labels, predicted)
        distance = distances[np.arange(len(X)), indices]
        competing = distances.copy()
        competing[np.arange(len(X)), indices] = np.inf
        competitor = competing.min(axis=1)
        margin = competitor - distance
        rules = getattr(self, 'genus_rules_', {})  # Old saved models keep their global rule.
        thresholds = np.asarray([rules.get(g, {}).get('threshold', self.threshold_) for g in predicted])
        margins = np.asarray([rules.get(g, {}).get('margin', self.margin_threshold_) for g in predicted])
        accepted = (distance <= thresholds) & (margin >= margins)
        reason = np.where(distance > thresholds, 'far_from_predicted_genus',
                          np.where(margin < margins, 'ambiguous_local_support', 'accepted'))
        return pd.DataFrame(dict(genus_rejection_distance=distance, genus_rejection_threshold=thresholds,
            genus_rejection_margin=margin, genus_rejection_margin_threshold=margins,
            genus_rejection_competitor=labels[competing.argmin(axis=1)],
            genus_rejection_reason=reason, genus_accepted=accepted,
            final_genus=np.where(accepted, predicted, 'No conocido')))


class InfeasibleRejectionRule(ValueError):
    """Valid classifier configuration for which no admissible rejection rule exists."""


class CandidateLocalSupportRejector(LocalSupportRejector):
    """Calibrate distances to this candidate's OOF predictions, not ground-truth labels."""
    @staticmethod
    def _rank(values, reference, weights):
        order = np.argsort(reference)
        ref = np.asarray(reference)[order]
        cumulative = np.r_[0., np.cumsum(np.asarray(weights)[order])]
        return (cumulative[np.searchsorted(ref, values, side='left')] + cumulative[np.searchsorted(ref, values, side='right')])/(2*cumulative[-1])

    def _combined_score(self, distance, probabilities, alpha):
        p = np.sort(np.atleast_2d(probabilities), axis=1)
        signals = (distance, 1-p[:, -1], 1-(p[:, -1]-p[:, -2]))
        ranks = [self._rank(x, ref, self.score_weights_) for x, ref in zip(signals,self.score_references_)]
        return (1-alpha)*ranks[0] + alpha*(ranks[1]+ranks[2])/2

    def _compare_combined(self, detail, baseline, retention, prior, per_genus):
        """Small train-only search; rank scales are empirical, not conformal p-values."""
        known = detail.kind.eq('known_loso').to_numpy()
        correct = detail.correct.to_numpy(dtype=bool)
        w = detail.weight.to_numpy()
        def rate(a,p): return float(w[a&p].sum()/w[p].sum()) if p.any() else 0.
        def objective(a): return self.known_weight*rate(a&correct,known)+(1-self.known_weight)*rate(~a,~known)
        columns = [f'probability_{i}' for i in range(len(self.classes_))]
        prob = detail[columns].to_numpy()
        ordered = np.sort(prob,axis=1)
        self.score_weights_ = w[known]
        self.score_references_ = [detail.distance.to_numpy()[known],
            (1-ordered[:,-1])[known], (1-(ordered[:,-1]-ordered[:,-2]))[known]]
        saved = self.threshold_, self.margin_threshold_, self.genus_rules_
        best_score, winner, trials = objective(baseline), None, []
        trials.append(dict(rule='distance',score=best_score))
        for alpha in (0.25, 0.5, 0.75):
            values = self._combined_score(detail.distance.to_numpy(),prob,alpha)
            trial = detail.copy(); trial['distance']=values; trial['margin']=2.
            best = None
            for t in np.unique(np.r_[np.quantile(values,np.linspace(0,1,61)),1.]):
                a=values<=t
                if rate(a,known)+1e-12 < self.min_train_known_coverage: continue
                if retention and rate(a,known&correct)+1e-12 < retention: continue
                key=(objective(a),rate(a,known&correct),-float(t))
                if best is None or key>best[0]: best=(key,float(t),a)
            if best is None: continue
            _,self.threshold_,a=best; self.margin_threshold_=-2.
            self.genus_rules_={}
            if per_genus:
                self.genus_rules_,a=self._fit_genus_rules(trial,retention,prior)
            # Check global constraints again after class-specific adjustments.
            feasible=(rate(a,known)+1e-12>=self.min_train_known_coverage and
                      (not retention or rate(a,known&correct)+1e-12>=retention))
            score=objective(a)
            trials.append(dict(rule='combined',alpha=alpha,score=score,feasible=feasible))
            if feasible and score>best_score+1e-12:
                best_score=score
                winner=(alpha,self.threshold_,self.genus_rules_.copy(),a.copy())
        self.threshold_,self.margin_threshold_,self.genus_rules_=saved
        self.calibration_['rejection_rule_comparison']=trials
        self.calibration_['selected_rejection_rule']='distance'
        if winner is None: return baseline
        self.combined_alpha_,self.combined_threshold_,self.combined_rules_,accepted=winner
        self.calibration_.update(selected_rejection_rule='combined',combined_alpha=self.combined_alpha_,
            combined_threshold=self.combined_threshold_,combined_genus_rules=self.combined_rules_,
            score_definition='(1-alpha)*rank(distance) + alpha/2*(rank(1-pmax)+rank(1-probability_gap)); weighted known-LOSO empirical ranks, not conformal')
        return accepted

    def predict_details(self, X, predicted_genera, probabilities=None):
        detail = super().predict_details(X,predicted_genera)
        if not hasattr(self,'combined_alpha_'): return detail
        if probabilities is None:
            raise ValueError('Combined rejection needs classifier probabilities.')
        score=self._combined_score(detail.genus_rejection_distance.to_numpy(),probabilities,self.combined_alpha_)
        thresholds=np.array([self.combined_rules_.get(str(g),{}).get('threshold',self.combined_threshold_)
                             for g in predicted_genera])
        accepted=score<=thresholds
        detail['genus_rejection_score']=score
        detail['genus_rejection_score_threshold']=thresholds
        detail['genus_rejection_rule']='combined'
        detail['genus_rejection_reason']=np.where(accepted,'accepted','combined_nonconformity')
        detail['genus_accepted']=accepted
        detail['final_genus']=np.where(accepted,np.asarray(predicted_genera),'No conocido')
        return detail

    def fit_candidate(self, originals, views, estimator, classifier_settings, candidate, min_correct_retention=0.0, per_genus=False, prior_specimens=4.0, combined=False):
        from sklearn.base import clone
        if originals.empty or not originals.split.eq('train').all() or not views.split.eq('train').all():
            raise ValueError('Candidate rejection calibration uses train only.')
        if originals.image_id.duplicated().any() or originals.groupby('genus').specimen_id.nunique().min() < 2:
            raise ValueError('Unique original photos and at least two train specimens per genus are required.')
        if not views.image_id.isin(originals.image_id).all():
            raise ValueError('Calibration training views contain a source outside train.')
        self.classes_ = np.asarray(sorted(originals.genus.unique()))
        self.known_weight = classifier_settings.get('open_set_known_weight', 0.5)
        if isinstance(self.known_weight, bool) or not isinstance(self.known_weight, (int, float)) or not np.isfinite(self.known_weight) or not 0 <= self.known_weight <= 1:
            raise ValueError('classifier.open_set_known_weight must be a number in [0, 1].')
        if len(self.classes_) < 3:
            raise ValueError('Genus-held-out calibration requires at least three genera.')
        records = []
        for kind, column in [('known_loso', 'specimen_id'), ('unknown_logo_proxy', 'genus')]:
            for held, query in originals.groupby(column, sort=True):
                reference = originals.loc[~originals[column].eq(held)]
                fitting = views.loc[~views[column].eq(held)]
                if set(fitting.specimen_id) & set(query.specimen_id):
                    raise ValueError('Held-out specimen leaked into calibration fitting views.')
                fold = fit_genus_candidate(clone(estimator), fitting, classifier_settings)
                probabilities = fold.predict_proba(query)
                prediction = np.asarray(fold.classes_)[probabilities.argmax(axis=1)]
                labels, distances = self._distances(query, self._bank(reference))
                indices = np.searchsorted(labels, prediction)
                distance = distances[np.arange(len(query)), indices]
                competing = distances.copy()
                competing[np.arange(len(query)), indices] = np.inf
                margin = competing.min(axis=1) - distance
                for position, (row, proposed, value, gap) in enumerate(zip(query.itertuples(), prediction, distance, margin)):
                    records.append(dict(kind=kind, image_id=row.image_id, specimen_id=row.specimen_id,
                        genus=row.genus, predicted_genus=proposed, correct=bool(proposed == row.genus),
                        distance=float(value), margin=float(gap)))
                    for index, label in enumerate(self.classes_):
                        records[-1][f'probability_{index}'] = (float(probabilities[position, list(fold.classes_).index(label)])
                                                              if label in fold.classes_ else 0.0)
                print(f'Rejection {candidate}: {kind} held out {held}', flush=True)
        detail = pd.DataFrame(records)
        detail['weight'] = genus_training_weights(detail)
        known = detail.kind.eq('known_loso').to_numpy()
        correct = detail.correct.to_numpy()
        weights = detail.weight.to_numpy()
        def rate(mask, population):
            return float(weights[mask & population].sum() / weights[population].sum()) if population.any() else None
        best = None
        thresholds = np.unique(np.quantile(detail.distance, np.linspace(0, 1, 81)))
        for threshold in thresholds:
            for minimum_margin in self.margins:
                accepted = (detail.distance.to_numpy() <= threshold) & (detail.margin.to_numpy() >= minimum_margin)
                coverage = rate(accepted, known)
                if coverage + 1e-12 < self.min_train_known_coverage:
                    continue
                retention = rate(accepted, known & correct)
                if min_correct_retention and (retention is None or retention + 1e-12 < min_correct_retention):
                    continue
                # Equal weight to correct accepted knowns and rejected proxy unknowns.
                # Accepting a known error cannot improve this objective.
                known_success = rate(accepted & correct, known)
                unknown_rejection = rate(~accepted, ~known)
                key = (self.known_weight*known_success + (1-self.known_weight)*unknown_rejection, coverage, -float(threshold), float(minimum_margin))
                if best is None or key > best[0]:
                    best = (key, float(threshold), float(minimum_margin), accepted.copy())
        if best is None:
            raise InfeasibleRejectionRule(f'No feasible rejection rule for {candidate}; review margin_grid/coverage/correct retention.')
        _, self.threshold_, self.margin_threshold_, accepted = best
        self.genus_rules_ = {}
        if per_genus:
            self.genus_rules_, accepted = self._fit_genus_rules(
                detail, min_correct_retention, prior_specimens)
        self.bank_ = self._bank(originals)
        self.calibration_records_ = detail
        self.calibration_ = dict(candidate=candidate, representation=self.representation, metric='cosine',
            method='candidate_local_support_LOSO_LOGO', threshold=self.threshold_,
            margin_threshold=self.margin_threshold_, neighbors=self.neighbors,
            min_train_known_coverage=self.min_train_known_coverage,
            min_correct_retention=min_correct_retention, open_set_known_weight=self.known_weight,
            leave_one_specimen_out_known_acceptance=rate(accepted, known),
            known_correct_retention=rate(accepted, known & correct),
            known_error_rejection=rate(~accepted, known & ~correct),
            known_correct_accepted_fraction=rate(accepted & correct, known),
            other_genus_proxy_rejection=rate(~accepted, ~known),
            balanced_proxy_score=self.known_weight*rate(accepted & correct, known)+(1-self.known_weight)*rate(~accepted, ~known),
            genus_rules=self.genus_rules_, per_genus_enabled=per_genus, prior_specimens=prior_specimens,
            calibration_images=int(known.sum()), calibration_specimens=int(originals.specimen_id.nunique()),
            reference_photos=len(originals), specimens_per_genus=originals.groupby('genus').specimen_id.nunique().astype(int).to_dict(),
            limitation='Train-only candidate-specific proxy tuning. OOF threshold tuning and joint configuration ranking reuse development data; this is not nested independent validation. Fold classifiers, views and bank scalers exclude held-out specimens/genera. No test/external data used.')
        if combined:
            accepted = self._compare_combined(detail, accepted, min_correct_retention, prior_specimens, per_genus)
            self.calibration_.update(
                leave_one_specimen_out_known_acceptance=rate(accepted, known),
                known_correct_retention=rate(accepted, known & correct),
                known_error_rejection=rate(~accepted, known & ~correct),
                known_correct_accepted_fraction=rate(accepted & correct, known),
                other_genus_proxy_rejection=rate(~accepted, ~known),
                balanced_proxy_score=self.known_weight*rate(accepted & correct, known)+(1-self.known_weight)*rate(~accepted, ~known))
        detail['calibration_accepted'] = accepted
        self.calibration_['per_genus'] = {}
        for genus in self.classes_:
            population = known & detail.genus.eq(genus).to_numpy()
            self.calibration_['per_genus'][genus] = dict(
                known_coverage=rate(accepted, population), correct_retention=rate(accepted, population & correct),
                correct_accepted_fraction=rate(accepted & correct, population),
                correct_images=int((population & correct).sum()), images=int(population.sum()))
        return self


class ConfidenceGenusRejector(CandidateLocalSupportRejector):
    """Fixed top-class probability threshold; no distance or margin veto."""
    def __init__(self, threshold):
        self.threshold_ = float(threshold)
        self.calibration_ = dict(method='confidence', threshold=self.threshold_,
                                note='Fixed in configuration; not calibrated using test images.')

    def calibrate(self, detail, retention):
        """Equal genus/specimen weights; retain correct known OOF predictions."""
        detail = detail.copy()
        known = detail.kind.eq('known_loso').to_numpy()
        correct = detail.correct.to_numpy(bool)
        if not (known & correct).any() or known.all() or not known.any():
            raise ValueError('Confidence calibration needs correct known predictions and LOGO unknowns.')
        weights = np.zeros(len(detail))
        for population in (known, ~known):
            weights[population] = genus_training_weights(detail.loc[population])
        confidence = detail.confidence.to_numpy(float)
        def rate(mask, population):
            return float(weights[mask & population].sum()/weights[population].sum())
        thresholds = np.unique(np.r_[0., 1., confidence, np.nextafter(confidence, np.inf)])
        records, best = [], None
        for threshold in thresholds[thresholds <= 1]:
            accepted = confidence >= threshold
            kept = rate(accepted, known & correct)
            success, rejection = rate(accepted & correct, known), rate(~accepted, ~known)
            coverage = rate(accepted, known)
            score = (success + rejection)/2
            records.append(dict(threshold=threshold, correct_retention=kept,
                known_correct_accepted=success, unknown_rejection=rejection,
                known_coverage=coverage, selection_score=score, feasible=kept+1e-12 >= retention))
            key = (score, kept, coverage, -float(threshold))
            if kept+1e-12 >= retention and (best is None or key > best[0]):
                best = key, float(threshold), records[-1]
        if best is None:
            raise ValueError('No feasible confidence threshold.')
        _, self.threshold_, result = best
        self.calibration_ = dict(method='confidence_loso_logo', **result,
            min_correct_retention=retention, known_images=int(known.sum()),
            unknown_proxy_images=int((~known).sum()),
            note='Train-only development calibration after hyperparameter selection; not nested validation. The retention target is not an external guarantee.')
        detail['weight'] = weights
        detail['calibration_accepted'] = confidence >= self.threshold_
        self.calibration_records_ = detail
        self.threshold_search_ = pd.DataFrame(records)
        return self

    def predict_details(self, X, predicted_genera, probabilities=None):
        if probabilities is None:
            raise ValueError('Confidence rejection requires classifier probabilities.')
        confidence = np.atleast_2d(probabilities).max(axis=1)
        if len(confidence) != len(X):
            raise ValueError('One probability vector per image is required.')
        accepted = confidence >= self.threshold_
        return pd.DataFrame(dict(genus_rejection_distance=np.full(len(X), np.nan),
            genus_rejection_threshold=self.threshold_, genus_rejection_score=confidence,
            genus_rejection_score_threshold=self.threshold_, genus_rejection_rule='confidence',
            genus_rejection_reason=np.where(accepted, 'accepted', 'low_confidence'),
            genus_accepted=accepted, final_genus=np.where(accepted, predicted_genera, 'No conocido')))


def load_genus_rejector(cfg, schema, candidate):
    if not genus_rejection_settings(cfg)["enabled"]:
        return None
    directory = run_path(cfg, "genus_rejection")
    metadata_path = directory / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError("Genus threshold missing: run calibrate-genus-rejection after train-classifiers.")
    metadata = read_json(metadata_path)
    key = candidate if metadata.get('scope') == 'candidate' else candidate.split('_', 1)[0]
    path = directory / f"{key}.joblib"
    if metadata["vectors_sha256"] != schema["vectors_sha256"] or metadata["settings"] != genus_rejection_settings(cfg):
        raise ValueError("Genus rejection calibration does not match the vectors or configured settings.")
    if key not in metadata["models"] or file_hash(path) != metadata["models"][key]["sha256"]:
        raise ValueError(f"Genus rejection model differs from its saved calibration: {key}.")
    if metadata.get('scope') == 'candidate':
        if file_hash(run_path(cfg, 'classifiers', f'{key}.joblib')) != metadata['models'][key]['classifier_sha256']:
            raise ValueError(f'Classifier changed after rejection calibration: {key}.')
    rejector = joblib.load(path)
    if mode := cfg.get("genus_rejection_mode"):
        from .rejection_modes import mode_rejector

        if not isinstance(rejector, ConfidenceGenusRejector) or not metadata["settings"].get("calibrate_confidence"):
            raise ValueError("This rejection mode requires saved LOSO/LOGO confidence calibration.")
        return mode_rejector(directory, key, mode)
    return rejector


def fit_genus_rejectors(cfg, frame, schema, fitted_models=None, training_views=None, calibrated_models=None):
    """Fit one threshold per saved feature representation; never inspect test or external images."""
    settings = genus_rejection_settings(cfg)
    if not settings["enabled"]:
        return {}
    if settings.get('method') == 'confidence':
        directory = fresh_directory(run_path(cfg, 'genus_rejection'))
        models, metadata = {}, dict(settings=settings, vectors_sha256=schema['vectors_sha256'], scope='candidate', models={})
        if settings.get('calibrate_confidence'):
            from sklearn.base import clone
            source = manifest(cfg).set_index('image_id')
            originals = frame.loc[frame.split.eq('train')].copy()
            views = load_classifier_training_views(cfg, frame, schema) if training_views is None else training_views.copy()
            for rows in (originals, views):
                for key in ('genus', 'specimen_id'):
                    rows[key] = rows.image_id.map(source[key])
            loso = pd.read_csv(run_path(cfg, 'classifiers', 'loso_predictions.csv'), dtype={'specimen_id': str, 'image_id': str})
        for path in sorted(run_path(cfg, 'classifiers').glob('*_*.joblib')):
            model = ConfidenceGenusRejector(settings['confidence_threshold'])
            if settings.get('calibrate_confidence'):
                known = loso.loc[loso.candidate.eq(path.stem)].copy()
                if known.empty or set(known.image_id) != set(originals.image_id):
                    raise ValueError('Matching train-only LOSO predictions required for confidence calibration.')
                known['kind'] = 'known_loso'
                known['genus'] = known.true_genus
                known['correct'] = known.true_genus.eq(known.predicted_genus)
                records = [known]
                estimator = fitted_models[path.stem] if fitted_models is not None else joblib.load(path)
                for genus, query in originals.groupby('genus', sort=True):
                    fitting = views.loc[views.genus.ne(genus)]
                    if set(fitting.specimen_id) & set(query.specimen_id):
                        raise ValueError('LOGO specimen leakage.')
                    fold = fit_genus_candidate(clone(estimator), fitting, cfg['classifier'])
                    probabilities = fold.predict_proba(query)
                    prediction = np.asarray(fold.classes_)[probabilities.argmax(axis=1)]
                    records.append(pd.DataFrame(dict(image_id=query.image_id.to_numpy(),
                        specimen_id=query.specimen_id.astype(str).to_numpy(), genus=genus,
                        true_genus=genus, predicted_genus=prediction, confidence=probabilities.max(axis=1),
                        correct=False, kind='unknown_logo_proxy')))
                    print(f'Confidence {path.stem}: LOGO held out {genus}', flush=True)
                model.calibrate(pd.concat(records, ignore_index=True), settings['min_correct_retention'])
                model.calibration_records_.to_csv(directory / f'{path.stem}_calibration.csv', index=False)
                model.threshold_search_.to_csv(directory / f'{path.stem}_threshold_search.csv', index=False)
                print(f'Confidence {path.stem}: threshold={model.threshold_:.4f}', flush=True)
            output = directory / path.name
            joblib.dump(model, output)
            models[path.stem] = model
            metadata['models'][path.stem] = {**model.calibration_, 'sha256': file_hash(output), 'classifier_sha256': file_hash(path)}
        write_json(directory / 'metadata.json', metadata)
        return models
    source = manifest(cfg).set_index("image_id")
    train = frame.loc[frame.split.eq("train")].copy()
    if not train.image_id.isin(source.index).all():
        raise ValueError("Genus rejection vectors have unknown source images.")
    for key in ("genus", "specimen_id"):
        train[key] = train.image_id.map(source[key])
    names = [path.stem for path in run_path(cfg, "classifiers").glob("*_*.joblib")]
    representations = sorted({name.split("_", 1)[0] for name in names})
    if not representations:
        raise FileNotFoundError("Train the genus classifiers before fitting their rejection thresholds.")
    if settings.get('scope') == 'candidate':
        pool = load_classifier_training_views(cfg, frame, schema) if training_views is None else training_views.copy()
        for key in ('genus', 'specimen_id'):
            pool[key] = pool.image_id.map(source[key])
        if pool[['genus', 'specimen_id']].isna().any().any():
            raise ValueError('Missing lineage for rejection training views.')
        directory = fresh_directory(run_path(cfg, 'genus_rejection'))
        models, metadata = {}, dict(settings=settings, vectors_sha256=schema['vectors_sha256'], scope='candidate', models={})
        for name in sorted(names):
            classifier_path = run_path(cfg, 'classifiers', f'{name}.joblib')
            estimator = fitted_models[name] if fitted_models is not None else joblib.load(classifier_path)
            representation = name.split('_', 1)[0]
            model = (calibrated_models[name] if calibrated_models is not None else
                CandidateLocalSupportRejector(representation, settings['min_train_known_coverage'],
                    settings['neighbors'], settings['margin_grid']).fit_candidate(
                        train, pool, estimator, cfg['classifier'], name, settings.get('min_correct_retention', 0.0), settings.get('per_genus', False), settings.get('prior_specimens', 4.0), settings.get('combined', False)))
            path = directory / f'{name}.joblib'
            joblib.dump(model, path)
            model.calibration_records_.to_csv(directory / f'{name}_calibration.csv', index=False)
            columns = [c for c in ('image_id', 'genus', 'species_id', 'species_name', 'specimen_id', 'image_path') if c in train]
            train[columns].to_csv(directory / f'{name}_references.csv', index=False)
            metadata['models'][name] = {**model.calibration_, 'sha256':file_hash(path),
                                      'classifier_sha256':file_hash(classifier_path)}
            models[name] = model
        write_json(directory / 'metadata.json', metadata)
        return models
    directory = fresh_directory(run_path(cfg, "genus_rejection"))
    models, metadata = {}, {"settings": settings, "vectors_sha256": schema["vectors_sha256"], "models": {}}
    for representation in representations:
        model = (LocalSupportRejector(representation, settings['min_train_known_coverage'],
                                     settings['neighbors'], settings['margin_grid'])
                 if settings.get('method', 'centroid') == 'local_support' else
                 GenusRejector(representation, settings['min_train_known_coverage'])).fit(train)
        path = directory / f"{representation}.joblib"
        joblib.dump(model, path)
        models[representation] = model
        if hasattr(model, 'calibration_records_'):
            model.calibration_records_.to_csv(directory / f'{representation}_calibration.csv', index=False)
            columns = [c for c in ('image_id', 'genus', 'species_id', 'species_name', 'specimen_id', 'image_path') if c in train]
            train[columns].to_csv(directory / f'{representation}_references.csv', index=False)
        metadata["models"][representation] = {**model.calibration_, "sha256": file_hash(path)}
    write_json(directory / "metadata.json", metadata)
    return models


def genus_results(model, frame, probabilities=None, rejector=None):
    """Direct genus predictions; unknown truth is excluded from closed-set metrics."""
    probabilities = model.predict_proba(frame) if probabilities is None else probabilities
    classes = np.asarray(model.classes_, dtype=str)
    ranking = np.argsort(-probabilities, axis=1, kind="stable")
    # Use one decision rule for internal, external and interactive inference.
    prediction = classes[ranking[:, 0]]
    detail = frame[[c for c in ("image_id", "file_name", "image_path", "species_id", "species_name",
                               "specimen_id", "split", "genus") if c in frame]].copy().reset_index(drop=True)
    detail = detail.rename(columns={"genus": "true_genus"})
    truth = detail.true_genus.to_numpy()
    known = np.isin(truth, classes)
    detail["predicted_genus"] = prediction
    detail["genus_supported"] = known
    detail["genus_correct"] = prediction == truth
    detail["confidence"] = probabilities.max(axis=1)
    if rejector is not None:
        novelty = (rejector.predict_details(frame, prediction, probabilities=probabilities)
                   if isinstance(rejector, CandidateLocalSupportRejector) else
                   rejector.predict_details(frame, prediction)).reset_index(drop=True)
        detail = pd.concat([detail, novelty], axis=1)
    for i in range(min(5, len(classes))):
        detail[f"top_{i+1}_genus"] = classes[ranking[:, i]]
        detail[f"top_{i+1}_probability"] = probabilities[np.arange(len(frame)), ranking[:, i]]
    score = {"target": "genus", "images": len(frame), "supported_images": int(known.sum()),
             "unknown_genus_images": int((~known).sum()), "classes": classes.tolist(),
             "accuracy": None, "f1_macro": None, "precision_macro": None, "recall_macro": None,
             "specimen_balanced_accuracy": None, "rejection_enabled": False,
             "note": "Closed-set metrics use known genera only. Confidence is not calibrated external reliability. No unknown-genus rejection is fitted."}
    if rejector is not None:
        accepted = detail.genus_accepted.to_numpy()
        final = detail.final_genus.to_numpy()
        desired = np.where(known, truth, "No conocido")
        score.update(rejection_enabled=True, genus_rejection_threshold=rejector.threshold_,
                     genus_rejection_metric=('confidence' if isinstance(rejector, ConfidenceGenusRejector) else 'cosine'), genus_rejection_calibration=rejector.calibration_,
                     known_coverage=float(accepted[known].mean()) if known.any() else None,
                     unknown_rejection_rate=float((~accepted[~known]).mean()) if (~known).any() else None,
                     accepted_known_accuracy=float(np.mean(prediction[known & accepted] == truth[known & accepted]))
                     if (known & accepted).any() else None,
                     open_set_accuracy=float(np.mean(final == desired)) if len(frame) else None,
                     note=("Closed-set metrics use raw predictions on known genera. Confidence rejection uses the saved threshold; see calibration metadata for fixed versus LOSO/LOGO calibration."
                           if isinstance(rejector, ConfidenceGenusRejector) else
                           "Closed-set metrics use raw predictions on known genera. Open-set accuracy also counts rejected unseen genera; the threshold was fitted on train specimens only."))
        correct_known = known & (prediction == truth)
        known_success = float(np.mean(accepted[known] & (prediction[known] == truth[known]))) if known.any() else None
        unknown_success = score['unknown_rejection_rate']
        score.update(known_correct_retention=float(accepted[correct_known].mean()) if correct_known.any() else None,
                     known_correct_accepted_fraction=known_success,
                     balanced_open_set_score=(known_success + unknown_success)/2
                     if known_success is not None and unknown_success is not None else None)
    if known.any():
        # Macro averages over the known genera present in this evaluation.
        labels = sorted(set(truth[known]))
        score.update(accuracy=float(accuracy_score(truth[known], prediction[known])),
                     f1_macro=float(f1_score(truth[known], prediction[known], labels=labels, average="macro", zero_division=0)),
                     precision_macro=float(precision_score(truth[known], prediction[known], labels=labels, average="macro", zero_division=0)),
                     recall_macro=float(recall_score(truth[known], prediction[known], labels=labels, average="macro", zero_division=0)))
        for k in (1, 3, 5):
            k = min(k, len(classes))
            score[f"top_{k}_accuracy"] = float((classes[ranking[known, :k]] == truth[known, None]).any(axis=1).mean())
        if "specimen_id" in detail:
            score["specimen_balanced_accuracy"] = float(detail.loc[known].groupby("specimen_id").genus_correct.mean().mean())
    return detail, score


def save_confusion_plot(matrix, labels, path, title, normalize=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    values = np.asarray(matrix)
    if normalize:
        values = values / np.maximum(values.sum(axis=1,keepdims=True),1)
    fig,ax=plt.subplots(figsize=(10,9))
    im=ax.imshow(values,cmap='Blues',vmin=0,vmax=1 if normalize else None)
    ax.set(xticks=range(len(labels)),yticks=range(len(labels)),xticklabels=labels,
           yticklabels=labels,xlabel='Predicción',ylabel='Etiqueta real',title=title)
    plt.setp(ax.get_xticklabels(),rotation=45,ha='right')
    limit=values.max()/2 if values.size else 0
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j,i,f'{values[i,j]:.1%}' if normalize else str(int(values[i,j])),
                    ha='center',va='center',fontsize=8,color='white' if values[i,j]>limit else 'black')
    fig.colorbar(im,ax=ax,shrink=.7);fig.tight_layout();fig.savefig(path,dpi=150);plt.close(fig)


def save_genus_results(directory, detail, score):
    """Persist a genus result in the format used by the existing Streamlit app."""
    directory.mkdir(parents=True, exist_ok=True)
    detail.to_csv(directory / "external_predictions.csv", index=False)
    write_json(directory / "summary.json", score)
    known = detail.loc[detail.genus_supported]
    labels = score["classes"]
    matrix = confusion_matrix(known.true_genus, known.predicted_genus, labels=labels) if len(known) else np.zeros((len(labels), len(labels)), dtype=int)
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(directory / "confusion_matrix.csv")
    save_confusion_plot(matrix,labels,directory/'confusion_matrix.png','Géneros conocidos: antes del rechazo')
    save_confusion_plot(matrix,labels,directory/'confusion_matrix_normalized.png','Géneros conocidos: proporción por fila',True)
    if score["rejection_enabled"]:
        open_labels = labels + ["No conocido"]
        actual = np.where(detail.genus_supported, detail.true_genus, "No conocido")
        open_matrix = confusion_matrix(actual, detail.final_genus, labels=open_labels)
        pd.DataFrame(open_matrix, index=open_labels, columns=open_labels).to_csv(directory / "open_set_confusion_matrix.csv")
        save_confusion_plot(open_matrix,open_labels,directory/'open_set_confusion_matrix.png','Resultado final: incluye No conocido')
        save_confusion_plot(open_matrix,open_labels,directory/'open_set_confusion_matrix_normalized.png','Resultado final: proporción por fila',True)
        actual_labels=sorted(detail.true_genus.astype(str).unique())
        by_true=pd.crosstab(detail.true_genus,detail.final_genus).reindex(index=actual_labels,columns=open_labels,fill_value=0)
        by_true.to_csv(directory/'rejection_by_true_genus_matrix.csv')
        rows = []
        for genus, group in known.groupby('true_genus'):
            correct = group.genus_correct.astype(bool)
            accepted = group.genus_accepted.astype(bool)
            rows.append(dict(genus=genus, images=len(group), correct_before=int(correct.sum()),
                correct_accepted=int((correct & accepted).sum()), accepted=int(accepted.sum()),
                correct_retention=float(accepted[correct].mean()) if correct.any() else None))
        pd.DataFrame(rows).to_csv(directory / 'rejection_by_genus.csv', index=False)
    if len(known):
        report = classification_report(known.true_genus, known.predicted_genus, labels=labels, output_dict=True, zero_division=0)
        pd.DataFrame(report).T.to_csv(directory / "per_genus_report.csv")


def tune_genus_loso(cfg, frame, fit, candidates, out):
    """Train-only LOSO validation; held-out original photos never contribute views.

    This is classifier CV with frozen extractors, not end-to-end LOSO.
    The existing independent test remains untouched for final evaluation.
    """
    from sklearn.base import clone
    import time
    originals = frame.loc[frame.split.eq("train")].reset_index(drop=True)
    groups = originals.specimen_id.unique()
    if originals.groupby("specimen_id").genus.nunique().max() != 1:
        raise ValueError("A specimen must have exactly one genus.")
    counts = originals.groupby("genus").specimen_id.nunique()
    if counts.min() < 2:
        raise ValueError("Classifier LOSO needs at least two train specimens per genus.")
    labels = sorted(originals.genus.unique())
    joint = cfg['classifier'].get('selection_objective', 'f1') == 'open_set'
    rejection_settings_ = genus_rejection_settings(cfg)
    if joint and (not rejection_settings_['enabled'] or rejection_settings_.get('scope') != 'candidate' or rejection_settings_.get('method') == 'confidence'):
        raise ValueError('Joint open-set selection requires enabled candidate rejection.')
    defaults = {
        # Refined after the first coarse search: extend a boundary when the
        # previous optimum was the smallest/largest value, otherwise search nearby.
        "yolo_rf": [4, 8, 16], "dino_rf": [1, 2, 4], "fusion_rf": [4, 8, 16],
        "yolo_svm": [0.01, 0.03, 0.1], "dino_svm": [10.0, 30.0, 100.0],
        "fusion_svm": [0.01, 0.03, 0.1],
        "yolo_knn": [3, 5, 7], "dino_knn": [3, 5, 7], "fusion_knn": [5, 7, 9],
    }
    configured = cfg["classifier"].get("loso_grid", {})
    if not isinstance(configured, dict) or set(configured) - set(defaults):
        raise ValueError(f"classifier.loso_grid accepts only: {sorted(defaults)}")
    grids = {**defaults, **configured}
    records, selected, best_predictions, best_scores, best_rejectors = [], {}, [], {}, {}
    for name, estimator in candidates.items():
        kind = name.rsplit("_", 1)[1]
        values = grids[name]
        if not isinstance(values, (list, dict)) or not values:
            raise ValueError(f"classifier.loso_grid.{name} must be a list or a parameter grid.")
        parameter = {"svm": "C", "rf": "min_samples_leaf", "knn": "n_neighbors"}[kind]
        if isinstance(values, list) and any(isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0 for v in values):
            raise ValueError(f"classifier.loso_grid.{name} values must be positive numbers.")
        if isinstance(values, list) and kind in ("rf", "knn") and any(int(v) != v for v in values):
            raise ValueError(f"classifier.loso_grid.{name} values must be positive integers.")
        from sklearn.model_selection import ParameterGrid
        grid = list(ParameterGrid(values if isinstance(values, dict) else {parameter: values}))
        if len(grid) > 24:
            raise ValueError('Use at most 24 configurations per candidate to bound LOSO runtime.')
        best_score, best_params, best_detail, best_rejection, best_f1 = -1.0, None, None, None, None
        for params in grid:
            started = time.perf_counter()
            rejection = None
            if joint:
                pipeline = Pipeline([("features", BlockFeatures(name.split("_", 1)[0])),
                                     ("model", clone(estimator).set_params(**params))])
                try:
                    rejection = CandidateLocalSupportRejector(name.split("_", 1)[0],
                        rejection_settings_['min_train_known_coverage'], rejection_settings_['neighbors'],
                        rejection_settings_['margin_grid']).fit_candidate(originals, fit, pipeline,
                            cfg['classifier'], name, rejection_settings_.get('min_correct_retention', 0.95), rejection_settings_.get('per_genus', False), rejection_settings_.get('prior_specimens', 4.0), rejection_settings_.get('combined', False))
                except InfeasibleRejectionRule as error:
                    records.append(dict(candidate=name, params=json.dumps(params), status='infeasible',
                                        reason=str(error), seconds=time.perf_counter()-started))
                    pd.DataFrame(records).to_csv(out / 'loso_search.csv', index=False)
                    print(f'LOSO {name} {params}: discarded (no feasible rejection rule)', flush=True)
                    continue
                predictions = [rejection.calibration_records_.loc[
                    lambda x: x.kind.eq('known_loso')].rename(
                        columns={'genus':'true_genus', 'correct':'genus_correct'}).copy()]
            else:
                predictions = []
                for group in groups:
                    train = fit.loc[fit.specimen_id.ne(group)]
                    valid = originals.loc[originals.specimen_id.eq(group)]
                    if set(train.specimen_id) & set(valid.specimen_id):
                        raise AssertionError("LOSO specimen leakage")
                    if set(train.genus) != set(labels):
                        raise ValueError("LOSO training lost a genus.")
                    model = Pipeline([("features", BlockFeatures(name.split("_", 1)[0])),
                                      ("model", clone(estimator).set_params(**params))])
                    fit_genus_candidate(model, train, cfg['classifier'])
                    detail, _ = genus_results(model, valid)
                    probabilities = model.predict_proba(valid)
                    for i, label in enumerate(labels):
                        detail[f'probability_{i}'] = probabilities[:, list(model.classes_).index(label)]
                    predictions.append(detail)
            detail = pd.concat(predictions, ignore_index=True)
            # Pool out-of-fold predictions: a single LOSO fold contains only one true genus.
            image_score = float(f1_score(detail.true_genus, detail.predicted_genus,
                                   labels=labels, average="macro", zero_division=0))
            specimen_score = specimen_validation(detail, labels)
            score = specimen_score if cfg['classifier'].get('cv_score') == 'specimen_f1_macro' else image_score
            selection_score = rejection.calibration_['balanced_proxy_score'] if joint else score
            records.append({"candidate": name, "params": json.dumps(params), "status": "ok",
                            "cv_f1_macro": score,
                            "cv_selection_score": selection_score,
                            "known_correct_retention": rejection.calibration_['known_correct_retention'] if joint else None,
                            "unknown_rejection": rejection.calibration_['other_genus_proxy_rejection'] if joint else None,
                            "distance_threshold": rejection.threshold_ if joint else None,
                            "margin_threshold": rejection.margin_threshold_ if joint else None,
                            "cv_image_f1_macro": image_score, "cv_specimen_f1_macro": specimen_score,
                            "cv_accuracy": float(detail.genus_correct.mean()),
                            "cv_specimen_accuracy": float(detail.groupby("specimen_id").genus_correct.mean().mean()),
                            "folds": len(groups), "seconds": time.perf_counter() - started})
            print(f"LOSO {name} {params}: selection score={selection_score:.4f}, image F1={image_score:.4f}, specimen F1={specimen_score:.4f}", flush=True)
            pd.DataFrame(records).to_csv(out / "loso_search.csv", index=False)
            if selection_score > best_score:
                best_score, best_params, best_detail, best_rejection, best_f1 = selection_score, params, detail, rejection, score
        if best_params is None:
            print(f'LOSO {name}: excluded; all configurations are infeasible.', flush=True)
            continue
        selected[name] = clone(estimator).set_params(**best_params)
        best_scores[name] = {"cv_f1_macro": best_f1, "selection_score": best_score, "params": best_params}
        if joint:
            best_rejectors[name] = best_rejection
            best_rejection.calibration_records_.to_csv(out / f'{name}_joint_calibration.csv', index=False)
        best_detail["candidate"] = name
        best_predictions.append(best_detail)
    if not selected:
        raise InfeasibleRejectionRule('All configurations are infeasible; inspect classifiers/loso_search.csv. Constraints were not relaxed.')
    pd.concat(best_predictions, ignore_index=True).to_csv(out / "loso_predictions.csv", index=False)
    write_json(out / "loso_protocol.json", {
        "scope": "train specimens only; independent test excluded",
        "extractors": "frozen; YOLO may have seen CV-held specimens during anatomical training",
        "selection": 'joint_open_set_score' if joint else cfg['classifier'].get('cv_score', 'image_f1_macro'),
        "balance_specimens": cfg['classifier'].get('balance_specimens', False),
        "average_training_views": cfg["classifier"].get("average_training_views", False),
        "rejection": 'Tuned for every configuration; same OOF data tune and rank, so score is optimistic development performance' if joint else "not used in classifier parameter search; calibrated separately on train",
        "folds": len(groups), "configurations_per_candidate": {
            name: len(list(ParameterGrid(grids[name]))) if isinstance(grids[name], dict) else len(grids[name]) for name in candidates},
        "best_parameters": {n: e.get_params() for n, e in selected.items()}})
    return selected, best_scores, best_rejectors


def train_genus_classifiers(cfg):
    """Fit genus labels with specimen-disjoint partitions and compare feature blocks."""
    from .splits import validate_genus_splits
    source = manifest(cfg)
    strategy = cfg.get("split", {}).get("genus_strategy", "three_way")
    scope = cfg.get("split", {}).get("genus_scope", "min_three")
    validate_genus_splits(source, strategy=strategy, scope=scope)
    frame, schema = load_vectors(cfg)
    lookup = source.set_index("image_id")

    def attach(rows):
        rows = rows.copy()
        if not rows.image_id.isin(lookup.index).all():
            raise ValueError("Unknown source image in genus vectors.")
        for key in ("species_id", "split"):
            if not rows[key].eq(rows.image_id.map(lookup[key])).all():
                raise ValueError("Genus vector lineage mismatch.")
        for key in ("genus", "specimen_id", "image_path"):
            rows[key] = rows.image_id.map(lookup[key])
        return rows

    frame = attach(frame)
    fit = attach(load_classifier_training_views(cfg, frame, schema))
    degraded = None
    if strategy == "three_way" and schema.get("degraded_sha256"):
        path = run_path(cfg, "features", "degraded_validation.csv")
        if file_hash(path) != schema["degraded_sha256"]:
            raise ValueError("Degraded validation changed after extraction.")
        degraded = attach(pd.read_csv(path, dtype={"image_id": str, "species_id": str}))
        if not degraded.split.eq("val").all() or not degraded.source_sha256.eq(degraded.image_id.map(lookup.sha256)).all():
            raise ValueError("Degraded validation lineage mismatch.")
    s = cfg["classifier"]
    if type(s.get('balance_specimens', False)) is not bool:
        raise ValueError('classifier.balance_specimens must be boolean.')
    if s.get('cv_score', 'image_f1_macro') not in ('image_f1_macro', 'specimen_f1_macro'):
        raise ValueError('classifier.cv_score must be image_f1_macro or specimen_f1_macro.')
    selected_representation = s.get("select_representation", "dino")
    representations = ("yolo", "dino", "fusion") if selected_representation == "fusion" else (selected_representation,)
    candidates = {}
    for representation in representations:
        candidates[f"{representation}_rf"] = RandomForestClassifier(n_estimators=s["rf_trees"], max_depth=s["rf_max_depth"],
            min_samples_leaf=s["rf_min_samples_leaf"], max_features=s["rf_max_features"],
            class_weight=s["rf_class_weight"], random_state=cfg["seed"], n_jobs=s["n_jobs"])
        candidates[f"{representation}_svm"] = RelativeGammaSVC(C=s["svm_c"], kernel=s["svm_kernel"], gamma=s["svm_gamma"],
            class_weight=s["svm_class_weigth"], probability=True, random_state=cfg["seed"])
        candidates[f"{representation}_knn"] = WeightedGenusKNN(n_neighbors=s["n_neighbors"], weights=s["knn_weights"],
            metric="cosine", algorithm=s["knn_algorithm"], n_jobs=s["n_jobs"])
    out = fresh_directory(run_path(cfg, "classifiers"))
    cv = s.get("cv", "none")
    joint = s.get('selection_objective', 'f1') == 'open_set'
    if s.get('selection_objective', 'f1') not in ('f1', 'open_set'):
        raise ValueError('classifier.selection_objective must be f1 or open_set.')
    if joint and (cv != 'loso' or strategy != 'train_test'):
        raise ValueError('Joint selection requires genus train_test with classifier.cv: loso.')
    if cv not in ("none", "loso"):
        raise ValueError("classifier.cv must be none or loso.")
    loso_scores, joint_rejectors = None, None
    if cv == "loso":
        candidates, loso_scores, joint_rejectors = tune_genus_loso(cfg, frame, fit, candidates, out)
    rows, models = [], {}
    for name, estimator in candidates.items():
        representation = name.split("_", 1)[0]
        model = Pipeline([("features", BlockFeatures(representation)), ("model", estimator)])
        fit_genus_candidate(model, fit, s)
        models[name] = model
        joblib.dump(model, out / f"{name}.joblib")
        row = {"candidate": name, "target": "genus", "representation": representation}
        for split in (("train", "val") if strategy == "three_way" else ("train",)):
            detail, score = genus_results(model, frame.loc[frame.split.eq(split)])
            save_genus_results(out / name / split, detail, score)
            row.update({f"{split}_{key}": score[key] for key in ("accuracy", "f1_macro", "specimen_balanced_accuracy")})
        if strategy == "three_way":
            row["selection_score"] = row["val_f1_macro"]
        if strategy == "three_way" and degraded is not None:
            detail, score = genus_results(model, degraded)
            save_genus_results(out / name / "val_degraded", detail, score)
            row["degraded_f1_macro"] = score["f1_macro"]
            row["selection_score"] = (row["val_f1_macro"] + score["f1_macro"]) / 2
        rows.append(row)
    comparison = pd.DataFrame(rows)
    if strategy == "three_way":
        comparison = comparison.sort_values(["selection_score", "candidate"], ascending=[False, True])
        comparison.to_csv(out / "validation_comparison.csv", index=False)
        chosen = comparison.iloc[0].candidate
    else:
        if cv == "loso":
            # LOSO is the validation stage: each prediction belongs to a physical
            # specimen excluded from that fold. Test is still completely untouched.
            comparison["validation_loso_f1_macro"] = comparison.candidate.map(
                {name: result["cv_f1_macro"] for name, result in loso_scores.items()})
            comparison["validation_loso_params"] = comparison.candidate.map(
                {name: json.dumps(result["params"], sort_keys=True) for name, result in loso_scores.items()})
            comparison['validation_selection_score'] = comparison.candidate.map(
                {name: result['selection_score'] for name, result in loso_scores.items()})
            comparison = comparison.sort_values(
                ["validation_selection_score", "candidate"], ascending=[False, True])
            chosen = comparison.iloc[0].candidate
            comparison["selected_by_loso"] = comparison.candidate.eq(chosen)
            comparison.to_csv(out / "validation_comparison.csv", index=False)
        else:
            # Without validation or CV, the candidate must be fixed before test.
            chosen = s["genus_fixed_candidate"]
            comparison["selected_before_test"] = comparison.candidate.eq(chosen)
            comparison.to_csv(out / "training_comparison.csv", index=False)
    joblib.dump(models[chosen], out / "best.joblib")
    write_json(out / "selection.json", {"target": "genus", "candidate": chosen, "representation": chosen.split("_", 1)[0],
        "classes": models[chosen].classes_.tolist(), "vectors_sha256": schema["vectors_sha256"],
        "classifier_config": s, "seed": cfg["seed"], "specimen_unit": "species_id",
        "genus_strategy": strategy, "genus_scope": scope,
        "selection_method": ("validation_f1_macro" if strategy == "three_way" else
                             'joint_loso_logo_open_set' if joint else
                             "loso_validation_f1_macro" if cv == "loso" else "fixed_before_test")})
    rejectors = fit_genus_rejectors(cfg, frame, schema, fitted_models=models, training_views=fit,
                                  calibrated_models=joint_rejectors if joint else None)
    # Candidate choice is fixed before consulting test; other test scores are diagnostics only.
    for split in (("train", "val", "test") if strategy == "three_way" else ("train", "test")):
        root = fresh_directory(run_path(cfg, f"external_evaluation_internal_{split}"))
        summaries = []
        for name, model in models.items():
            detail, score = genus_results(model, frame.loc[frame.split.eq(split)],
                                          rejector=rejectors.get(name, rejectors.get(name.split("_", 1)[0])))
            score.update(candidate=name, split=split, selected=name == chosen)
            save_genus_results(root / name, detail, score)
            summaries.append(score)
            if split == "test" and name == chosen:
                write_json(out / "test_metrics.json", score)
                detail.to_csv(out / "test_predictions.csv", index=False)
                save_genus_results(out, detail, score)
        pd.DataFrame(summaries).to_csv(root / "model_comparison.csv", index=False)
    selection_source = ("validation" if strategy == "three_way" else
                        "LOSO validation" if cv == "loso" else "classifier.genus_fixed_candidate")
    print(f"GENUS selected by {selection_source}: {chosen}. Test: {read_json(out / 'test_metrics.json')}")
    return read_json(out / "test_metrics.json")


def calibrate_genus_rejection(cfg):
    """Add train-fitted thresholds to an existing genus run without retraining YOLO/DINO/classifiers."""
    if cfg["classifier"].get("target") != "genus" or not genus_rejection_settings(cfg)["enabled"]:
        raise ValueError("Set classifier.target: genus and genus_rejection.enabled: true.")
    frame, schema = load_vectors(cfg)
    directory = run_path(cfg, "classifiers")
    selection = read_json(directory / "selection.json")
    if selection.get("target") != "genus" or selection.get("vectors_sha256") != schema["vectors_sha256"]:
        raise ValueError("Saved genus classifiers do not match this experiment's vectors.")
    if (selection.get("classifier_config", {}).get("average_training_views", False) !=
            cfg["classifier"].get("average_training_views", False)):
        raise ValueError("Use the same classifier.average_training_views setting as in training.")
    rejectors = fit_genus_rejectors(cfg, frame, schema)
    source = manifest(cfg).set_index("image_id")
    frame = frame.copy()
    for key in ("genus", "specimen_id", "image_path"):
        frame[key] = frame.image_id.map(source[key])
    model_paths = sorted(directory.glob("*_*.joblib"))
    splits = ("train", "val", "test") if selection["genus_strategy"] == "three_way" else ("train", "test")
    for split in splits:
        root = run_path(cfg, f"external_evaluation_internal_{split}")
        root.mkdir(parents=True, exist_ok=True)
        summaries = []
        for path in model_paths:
            name = path.stem
            model = joblib.load(path)
            detail, score = genus_results(model, frame.loc[frame.split.eq(split)],
                                          rejector=rejectors.get(name, rejectors.get(name.split("_", 1)[0])))
            score.update(candidate=name, split=split, selected=name == selection["candidate"])
            save_genus_results(root / name, detail, score)
            summaries.append(score)
            if split == "test" and name == selection["candidate"]:
                write_json(directory / "test_metrics.json", score)
                detail.to_csv(directory / "test_predictions.csv", index=False)
                save_genus_results(directory, detail, score)
        pd.DataFrame(summaries).to_csv(root / "model_comparison.csv", index=False)
    print(f"Genus rejection calibrated on train specimens: {run_path(cfg, 'genus_rejection')}")
    return read_json(directory / "test_metrics.json")


def train_classifiers(cfg):
    if cfg["classifier"].get("target", "species") == "genus":
        return train_genus_classifiers(cfg)
    frame, schema = load_vectors(cfg)
    masks = {split: frame.split == split for split in ("train", "val", "test")}
    if not all(mask.any() for mask in masks.values()):
        raise ValueError("TAll three splits are needed to train/validate")
    train = frame.loc[masks["train"]]
    augmented_train = load_classifier_training_views(cfg, frame, schema)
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
