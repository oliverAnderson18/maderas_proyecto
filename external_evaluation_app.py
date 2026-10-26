"""Interactive viewer for per-image external evaluation results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"


def scientific_genus(species_name):
    """Return the first word of a scientific name, used as its genus."""
    text = " ".join(str(species_name or "").replace("\u00a0", " ").split())
    return text.split(" ", 1)[0] if text else ""


def normalize_species_id(value):
    """Represent numeric species identifiers with four characters."""
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return text.zfill(4) if text.isdigit() else text


def command_line_defaults():
    """Read optional defaults passed after Streamlit's double dash."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--experiment")
    parser.add_argument("--model")
    parser.add_argument("--evaluation", default="external_evaluation")
    return parser.parse_known_args()[0]


def available_experiments():
    """Find experiments that contain external evaluation results."""
    if not ARTIFACTS.is_dir():
        return []
    return sorted(
        path.name
        for path in ARTIFACTS.iterdir()
        if path.is_dir() and available_evaluations(path.name)
    )


def available_evaluations(experiment):
    return sorted(path.name for path in (ARTIFACTS / experiment).glob("external_evaluation*")
                  if path.is_dir() and (path / "model_comparison.csv").is_file())


def available_models(experiment, evaluation="external_evaluation"):
    """Find evaluated classifier candidates for one experiment."""
    directory = ARTIFACTS / experiment / evaluation
    comparison = pd.read_csv(directory / "model_comparison.csv")
    evaluated = set(comparison.candidate.astype(str))
    return sorted(
        path.name
        for path in directory.iterdir()
        if path.is_dir()
        and path.name in evaluated
        and (path / "external_predictions.csv").is_file()
        and (path / "summary.json").is_file()
    )


@st.cache_data(show_spinner=False)
def load_evaluation(experiment, candidate, evaluation="external_evaluation", revision=None):
    """Load the per-image table and global metrics saved by evaluation."""
    directory = ARTIFACTS / experiment / evaluation / candidate
    detail = pd.read_csv(
        directory / "external_predictions.csv",
        dtype={
            "true_species_id": str,
            "predicted_species": str,
            "probability_top1_species": str,
        },
    )
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8-sig"))
    for column in ("true_species_id", "predicted_species", "probability_top1_species"):
        detail[column] = detail[column].map(normalize_species_id)
    if "predicted_species_name" not in detail:
        config_path = ARTIFACTS / experiment / "dataset" / "config_snapshot.json"
        config = json.loads(config_path.read_text(encoding="utf-8-sig"))
        names = load_species_map(config)
        detail["predicted_species_name"] = detail["predicted_species"].map(
            lambda species_id: names.get(species_id, species_id)
        )
    if "true_genus" not in detail:
        detail["true_genus"] = detail["true_species_name"].map(scientific_genus)
    if "predicted_genus" not in detail:
        detail["predicted_genus"] = detail["predicted_species_name"].map(scientific_genus)
    if "genus_correct" not in detail:
        detail["genus_correct"] = (
            detail["true_genus"].str.casefold() == detail["predicted_genus"].str.casefold()
        )
    summary.setdefault("direct_genus_accuracy", float(detail["genus_correct"].mean()))
    return detail, summary


@st.cache_resource(show_spinner="Loading classifier and feature extractors...")
def load_runtime(experiment, candidate):
    """Load the trained classifier and the experiment's YOLO/DINO extractors once."""
    from maderas.features import Extractor

    experiment_dir = ARTIFACTS / experiment
    config_path = experiment_dir / "dataset" / "config_snapshot.json"
    schema_path = experiment_dir / "features" / "schema.json"
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    schema = json.loads(schema_path.read_text(encoding="utf-8-sig"))
    config["run_dir"] = str(experiment_dir.resolve())
    for key in ("filter", "yolo", "dino"):
        config[key] = schema["extraction_config"][key]
    classifier = joblib.load(experiment_dir / "classifiers" / f"{candidate}.joblib")
    if hasattr(classifier.steps[-1][1], "n_jobs"):
        classifier.steps[-1][1].n_jobs = 1
    extractor = Extractor(config, load_yolo=config["data"].get("mode") != "dino" and not candidate.startswith("dino_"))
    return classifier, extractor, schema, config


def load_species_map(config):
    """Load human-readable species names when the experiment has a map."""
    path = config.get("data", {}).get("species_map")
    if not path or not Path(path).is_file():
        return {}
    values = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    return {normalize_species_id(key): str(value) for key, value in values.items()}


@st.cache_data(show_spinner="Extracting YOLO and DINO features for this image...")
def extract_vector(experiment, candidate, image_path):
    """Extract one image vector and preserve the training column order."""
    from maderas.features import anatomy_columns

    _, extractor, schema, _ = load_runtime(experiment, candidate)
    dino_only = extractor.cfg["data"].get("mode") == "dino"
    include_yolo = not dino_only and not candidate.startswith("dino_")
    anatomy, dino = extractor.batch([Path(image_path)], include_yolo=include_yolo)
    columns = ([] if dino_only else anatomy_columns(len(extractor.class_names))) + [
        f"dino_{index:03d}" for index in range(dino.shape[1])
    ]
    if columns != schema["columns"]:
        raise ValueError("The current feature columns do not match the experiment schema.")
    return pd.DataFrame(dino if dino_only else np.concatenate([anatomy, dino], axis=1), columns=columns)


def calculate_ranking(experiment, candidate, image_path, top_k=5, evaluation="external_evaluation"):
    """Calculate the direct prediction and probability ranking for one image."""
    directory = ARTIFACTS / experiment / evaluation / candidate
    saved = directory / "rankings.csv"
    if saved.is_file():
        rows = pd.read_csv(saved, dtype={"species_id": str, "predicted_species": str})
        rows = rows.loc[rows.image.eq(str(image_path))].sort_values("rank").head(top_k)
        if rows.empty:
            raise ValueError("The saved ranking does not contain this image; rerun the external evaluation.")
        ranking = rows.rename(columns={"rank": "Rank", "species_id": "Species ID",
                                       "species_name": "Species", "probability": "Confidence"})
        ranking["Species ID"] = ranking["Species ID"].map(normalize_species_id)
        return normalize_species_id(rows.predicted_species.iloc[0]), ranking[["Rank", "Species ID", "Species", "Confidence"]].reset_index(drop=True)
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8-sig"))
    if summary.get("magnification", {}).get("enabled"):
        raise ValueError("Zoom results need saved rankings; rerun evaluate_external.py with the updated code.")
    classifier, _, _, config = load_runtime(experiment, candidate)
    vector = extract_vector(experiment, candidate, str(image_path))
    probabilities = classifier.predict_proba(vector)[0]
    classes = np.asarray([normalize_species_id(value) for value in classifier.classes_])
    indices = np.argsort(-probabilities, kind="stable")[:top_k]
    names = load_species_map(config)
    ranking = pd.DataFrame(
        {
            "Rank": np.arange(1, len(indices) + 1),
            "Species ID": classes[indices],
            "Species": [names.get(classes[index], classes[index]) for index in indices],
            "Confidence": probabilities[indices],
        }
    )
    direct = normalize_species_id(classifier.predict(vector)[0])
    return direct, ranking


def percentage(value):
    """Format a numeric proportion as a percentage."""
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value):.1%}"


def main():
    st.set_page_config(page_title="External model evaluation", page_icon="🌳", layout="wide")
    st.title("External model evaluation")
    st.caption("Inspect species predictions first, with genus agreement as a secondary result.")

    defaults = command_line_defaults()
    experiments = available_experiments()
    if not experiments:
        st.error("No experiment with external_evaluation/model_comparison.csv was found.")
        st.stop()
    experiment_index = experiments.index(defaults.experiment) if defaults.experiment in experiments else 0
    experiment = st.sidebar.selectbox("Experiment", experiments, index=experiment_index)

    evaluations = available_evaluations(experiment)
    evaluation_index = evaluations.index(defaults.evaluation) if defaults.evaluation in evaluations else 0
    evaluation = st.sidebar.selectbox("Evaluation", evaluations, index=evaluation_index)
    models = available_models(experiment, evaluation)
    if not models:
        st.error(f"No evaluated models were found for {experiment}.")
        st.stop()
    model_index = models.index(defaults.model) if defaults.model in models else 0
    candidate = st.sidebar.selectbox("Model", models, index=model_index)
    directory = ARTIFACTS / experiment / evaluation / candidate
    revision = tuple((directory / name).stat().st_mtime_ns for name in ("external_predictions.csv", "summary.json"))
    detail, summary = load_evaluation(experiment, candidate, evaluation, revision)
    magnification = summary.get("magnification", {})
    if magnification.get("enabled"):
        base, grid = magnification["training_grid"], magnification["grid"]
        st.caption(f"DINO grid: {base}x{base} -> {grid}x{grid} | Zoom: {magnification['effective_zoom']:.3f} | "
                   f"Mode: {magnification['mode']}")

    filters = ["All", "Species correct", "Species wrong", "Genus correct, species wrong", "Genus wrong",
               "Inside top-5", "Outside top-5", "Unsupported species"]
    if "genus_distance_correct" in detail:
        filters += ["Centroid genus correct", "Centroid genus wrong"]
    filter_name = st.sidebar.selectbox("Images", filters)
    filtered = detail
    if filter_name == "Species correct":
        filtered = detail[detail["prediction_correct"]]
    elif filter_name == "Species wrong":
        filtered = detail[~detail["prediction_correct"]]
    elif filter_name == "Genus correct, species wrong":
        filtered = detail[detail["genus_correct"] & ~detail["prediction_correct"]]
    elif filter_name == "Genus wrong":
        filtered = detail[~detail["genus_correct"]]
    elif filter_name == "Inside top-5":
        filtered = detail[detail["true_species_in_top_k"]]
    elif filter_name == "Outside top-5":
        filtered = detail[~detail["true_species_in_top_k"]]
    elif filter_name == "Unsupported species":
        filtered = detail[~detail["species_supported"]]
    elif filter_name == "Centroid genus correct":
        filtered = detail[detail["genus_distance_correct"]]
    elif filter_name == "Centroid genus wrong":
        filtered = detail[~detail["genus_distance_correct"]]
    if filtered.empty:
        st.warning("No images match this filter.")
        st.stop()

    labels = {
        index: f"{int(row.number)} — {Path(row.image).name} — {row.true_species_id}"
        for index, row in filtered.iterrows()
    }
    selected_index = st.sidebar.selectbox(
        "Image",
        list(labels),
        format_func=lambda value: labels[value],
    )
    row = detail.loc[selected_index]

    has_centroids = "genus_distance_accuracy" in summary
    metric_columns = st.columns(6 if has_centroids else 5)
    metric_columns[0].metric("Species accuracy", percentage(summary["direct_accuracy"]))
    metric_columns[1].metric("Genus accuracy", percentage(summary["direct_genus_accuracy"]))
    metric_columns[2].metric("Species top-5", percentage(summary["top_k_accuracy"]))
    metric_columns[3].metric("Supported species top-5", percentage(summary["supported_top_k_accuracy"]))
    metric_columns[4].metric("Mean top-1 confidence", percentage(summary["mean_top1_probability"]))
    if has_centroids:
        metric_columns[5].metric("Centroid genus accuracy", percentage(summary["genus_distance_accuracy"]))

    image_path = Path(row.image)
    left, right = st.columns([1, 1.35], gap="large")
    with left:
        st.subheader(f"Image {int(row.number)}")
        if image_path.is_file():
            st.image(str(image_path), use_container_width=True)
        else:
            st.error(f"Image not found: {image_path}")
        st.markdown(f"**Ground truth:** `{row.true_species_id}` — {row.true_species_name}")
        st.markdown(
            f"**Saved direct prediction:** `{row.predicted_species}` — {row.predicted_species_name}"
        )
        if "species_rejection_accepted" in detail and pd.notna(row.species_rejection_accepted):
            if bool(row.species_rejection_accepted):
                st.success("Species decision: accepted")
            else:
                st.warning("Species decision: inconclusive (unknown or unsuitable image)")
            st.markdown(f"**Novelty distance:** {row.species_rejection_distance:.4f} "
                        f"| **Acceptance threshold:** {row.species_rejection_threshold:.4f}")
        if bool(row.prediction_correct):
            st.success("Species: Correct")
        else:
            st.error("Species: Incorrect")
        genus_status = "Correct" if bool(row.genus_correct) else "Incorrect"
        st.markdown(
            f"**Genus:** {genus_status} (`{row.true_genus}` vs. `{row.predicted_genus}`)"
        )
        if "predicted_genus_distance" in detail:
            status = "Correct" if bool(row.genus_distance_correct) else "Incorrect"
            st.markdown(f"**Centroid genus ({row.genus_distance_metric}):** "
                        f"{status} (`{row.true_genus}` vs. `{row.predicted_genus_distance}`)")
            margin = "N/A" if pd.isna(row.genus_distance_margin) else f"{row.genus_distance_margin:.4f}"
            st.markdown(f"**Distance:** {row.genus_distance_value:.4f} | **Distance margin:** {margin}")
            if not bool(row.genus_distance_supported):
                st.warning("The ground-truth genus has no training centroid.")
        st.markdown(f"**Saved top-1 confidence:** {percentage(row.top1_probability)}")
        st.markdown(
            f"**True species in saved top-5:** {'Yes' if bool(row.true_species_in_top_k) else 'No'}"
        )
        if pd.notna(row.true_species_rank):
            st.markdown(f"**True species rank:** {int(row.true_species_rank)}")
        if not bool(row.species_supported):
            st.warning("The ground-truth species was not represented in the classifier training classes.")

    with right:
        st.subheader(f"Top-5 predictions from {candidate}")
        if not image_path.is_file():
            st.stop()
        direct, ranking = calculate_ranking(experiment, candidate, image_path, evaluation=evaluation)
        display = ranking.copy()
        display["Correct species"] = display["Species ID"].eq(row.true_species_id)
        display["Correct genus"] = display["Species"].map(scientific_genus).str.casefold().eq(
            str(row.true_genus).casefold()
        )
        display["Confidence"] = display["Confidence"].map(lambda value: f"{value:.2%}")
        st.dataframe(display, hide_index=True, use_container_width=True)

        chart = ranking.copy()
        chart["Label"] = chart["Species ID"] + " — " + chart["Species"]
        st.bar_chart(chart.set_index("Label")["Confidence"], horizontal=True)
        if direct != ranking.iloc[0]["Species ID"]:
            st.info(
                f"The classifier's direct prediction ({direct}) differs from the class with the "
                f"highest calibrated probability ({ranking.iloc[0]['Species ID']}). This can occur with SVM."
            )

    with st.expander("Per-image evaluation table"):
        columns = [
            "number", "true_species_id", "true_species_name", "predicted_species",
            "predicted_species_name", "prediction_correct", "true_genus", "predicted_genus",
            "genus_correct", "top1_probability", "true_species_in_top_k",
            "true_species_rank", "true_species_probability", "species_supported",
        ]
        columns += [name for name in (
            "species_rejection_accepted", "species_rejection_distance", "species_rejection_threshold", "final_species",
            "predicted_genus_distance", "genus_distance_correct", "genus_distance_supported",
            "genus_distance_metric", "genus_distance_value", "genus_distance_margin",
            "nearest_species_centroid", "genus_distance_top_1", "genus_distance_top_2", "genus_distance_top_3",
        ) if name in detail]
        st.dataframe(detail[columns], hide_index=True, use_container_width=True)


if __name__ == "__main__":
    main()
