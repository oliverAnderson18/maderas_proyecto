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
    if summary.get("target") == "genus":
        return detail, summary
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


def show_genus_evaluation(detail, summary, directory):
    """Use saved predictions only: opening the viewer never runs extraction again."""
    st.subheader("Clasificación directa por género")
    st.caption("Especie y código identifican el origen; las clases del modelo son géneros.")
    cols = st.columns(4)
    if summary.get('evaluation_categories'):
        st.subheader('Tipo de prueba: S / G / N')
        st.caption('S: misma pieza de entrenamiento con otra captura. G: pieza nueva de un género conocido. N: género desconocido. Identidad basada en el código de catálogo.')
        categories = pd.DataFrame(summary['evaluation_categories'])
        st.dataframe(categories.rename(columns={'category': 'Categoría', 'images': 'Imágenes',
                     'pieces': 'Piezas', 'accuracy': 'Acierto bruto',
                     'unknown_rejection_rate': 'Rechazo desconocidos'}), hide_index=True)
        selected_category = st.selectbox('Filtrar fotografías por categoría', ['Todas', 'S', 'G', 'N'])
        if selected_category != 'Todas':
            detail = detail.loc[detail.evaluation_category.eq(selected_category)]
        st.caption('Las métricas generales y matrices siguientes corresponden al conjunto completo; el filtro afecta al visor de fotografías.')
    cols[0].metric("Exactitud (géneros conocidos)", percentage(summary["accuracy"]))
    cols[1].metric("F1 macro", percentage(summary["f1_macro"]))
    cols[2].metric("Imágenes evaluables", summary["supported_images"])
    cols[3].metric("Fuera del catálogo", summary["unknown_genus_images"])
    if summary.get("rejection_enabled"):
        rejection = st.columns(3)
        rejection[0].metric("Acierto con 'No conocido'", percentage(summary.get("open_set_accuracy")))
        rejection[1].metric("Conocidos aceptados", percentage(summary.get("known_coverage")))
        rejection[2].metric("Desconocidos rechazados", percentage(summary.get("unknown_rejection_rate")))
        if 'known_correct_retention' in summary:
            utility = st.columns(3)
            utility[0].metric('Aciertos conocidos conservados', percentage(summary.get('known_correct_retention')))
            utility[1].metric('Conocidos identificados y aceptados', percentage(summary.get('known_correct_accepted_fraction')))
            utility[2].metric('Puntuación abierta equilibrada', percentage(summary.get('balanced_open_set_score')))
            st.caption('La retención usa como denominador los aciertos antes del rechazo. '
                       'La puntuación equilibrada da igual peso a conocidos y desconocidos; '
                       'solo se calcula cuando ambos están presentes.')
        threshold_kind = 'confianza' if summary.get('genus_rejection_metric') == 'confidence' else 'distancia coseno'
        st.caption(f"Umbral de {threshold_kind}: {summary['genus_rejection_threshold']:.4f}. "
                   "Calibrado dejando fuera muestras físicas del entrenamiento; no garantiza detectar todos los géneros nuevos.")
        calibration = summary.get('genus_rejection_calibration', {})
        if calibration.get("method") == "confidence_operating_mode":
            mode = calibration["mode"]
            target = ("90 % de acierto entre todas las imágenes aceptadas" if mode == "accuracy90"
                      else "90 % de rechazo de géneros desconocidos")
            st.caption(f"Objetivo en calibración LOSO/LOGO · {target}")
            st.metric("Acierto entre todas las aceptadas", percentage(summary.get("accepted_accuracy")))
            st.caption(f"{summary['correct_accepted_images']} aciertos de {summary['accepted_images']} imágenes aceptadas.")
            if not calibration["feasible"]:
                st.warning("Ningún umbral con imágenes aceptadas alcanzó el objetivo en calibración. El modo rechaza todas.")
        if calibration.get('method') in ('local_photos_specimen_LOSO_and_genus_LOGO_proxy', 'candidate_local_support_LOSO_LOGO'):
            gap = calibration.get('margin_threshold', -2)
            st.caption(f"Apoyo local: hasta {calibration['neighbors']} fotos por muestra. "
                       + ('Condición de separación desactivada por calibración.' if gap <= -2 else
                          f"Margen mínimo frente al competidor: {gap:.4f}."))
            if calibration.get('candidate'):
                st.caption(f"Rechazo calibrado específicamente para {calibration['candidate']} "
                           "con predicciones de piezas/géneros excluidos del entrenamiento.")
    else:
        st.info("Sin rechazo automático de géneros desconocidos. Una confianza alta no garantiza que el género esté en el catálogo.")
    if summary.get("split"):
        st.caption(f"Partición: {summary['split']}. Muestras completas separadas por código de catálogo.")
    if summary.get("specimen_balanced_accuracy") is not None:
        st.metric("Exactitud media por muestra", percentage(summary["specimen_balanced_accuracy"]))
    filters = ["Todas", "Aciertos", "Errores conocidos", "Género fuera del catálogo"]
    if summary.get("rejection_enabled"):
        filters += ["Rechazadas", "Desconocidas aceptadas"]
    choice = st.sidebar.selectbox("Filtro", filters)
    filtered = detail
    if choice == "Aciertos":
        filtered = detail.loc[detail.genus_correct]
    elif choice == "Errores conocidos":
        filtered = detail.loc[detail.genus_supported & ~detail.genus_correct]
    elif choice == "Género fuera del catálogo":
        filtered = detail.loc[~detail.genus_supported]
    elif choice == "Rechazadas":
        filtered = detail.loc[~detail.genus_accepted]
    elif choice == "Desconocidas aceptadas":
        filtered = detail.loc[~detail.genus_supported & detail.genus_accepted]
    if len(filtered):
        index = st.sidebar.selectbox("Imagen", filtered.index,
            format_func=lambda i: f"{Path(str(detail.loc[i, 'image_path'])).name} | {detail.loc[i, 'true_genus']}")
        row = detail.loc[index]
        left, right = st.columns(2)
        with left:
            path = Path(row.image_path)
            if path.is_file():
                st.image(str(path), use_container_width=True)
            st.write(f"Género real: {row.true_genus} | Predicho sin rechazo: {row.predicted_genus}")
            if summary.get("rejection_enabled"):
                value = row.confidence if summary.get('genus_rejection_metric') == 'confidence' else row.genus_rejection_distance
                st.write(f"**Salida final: {row.final_genus}** | {threshold_kind.capitalize()}: {value:.4f} "
                         f"| Umbral: {row.genus_rejection_threshold:.4f}")
                if 'genus_rejection_margin' in row.index:
                    reasons = {'accepted': 'Aceptada', 'far_from_predicted_genus': 'Lejana al género propuesto',
                               'ambiguous_local_support': 'Apoyo local ambiguo'}
                    st.write(f"Competidor local: {row.genus_rejection_competitor} | "
                             f"Margen: {row.genus_rejection_margin:.4f} | "
                             f"Motivo: {reasons.get(row.genus_rejection_reason, row.genus_rejection_reason)}")
            st.write(f"Especie de origen: {row.species_name}")
            if not row.genus_supported:
                st.warning("El género real no forma parte de las clases entrenadas.")
            elif row.genus_correct:
                st.success("Género correcto")
            else:
                st.error("Género incorrecto")
        with right:
            ranking = pd.DataFrame([{"Género": row[f"top_{k}_genus"], "Confianza": row[f"top_{k}_probability"]}
                for k in range(1, 6) if f"top_{k}_genus" in detail])
            st.bar_chart(ranking.set_index("Género"), horizontal=True)
            st.dataframe(ranking, hide_index=True)
    matrix = pd.read_csv(directory / "confusion_matrix.csv", index_col=0)
    st.subheader("Matriz de confusión: filas reales, columnas predichas")
    st.dataframe(matrix.style.background_gradient(cmap="Blues"), use_container_width=True)
    open_matrix_path = directory / "open_set_confusion_matrix.csv"
    if summary.get("rejection_enabled") and open_matrix_path.is_file():
        st.subheader("Matriz con rechazo: 'No conocido' como clase adicional")
        st.dataframe(pd.read_csv(open_matrix_path, index_col=0), use_container_width=True)
    st.subheader("Resultados individuales")
    st.dataframe(filtered, hide_index=True, use_container_width=True)
    st.download_button("Descargar resultados CSV", detail.to_csv(index=False), file_name="genus_predictions.csv")


def main():
    st.set_page_config(page_title="External model evaluation", page_icon="🌳", layout="wide")
    st.title("External model evaluation")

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
    if summary.get("target") == "genus":
        show_genus_evaluation(detail, summary, directory)
        return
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
