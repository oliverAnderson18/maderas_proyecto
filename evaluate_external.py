"""Evaluate every saved classifier against an external labelled Excel file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from xml.etree import ElementTree
import zipfile

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DEFAULT_EXCEL_NAME = "Listado fotos para prueba.xlsx"
SPREADSHEET_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
OFFICE_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PACKAGE_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"


def normalize_species_id(value):
    """Return species identifiers as four-character strings."""
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return text.zfill(4)


def normalize_number(value):
    """Return an image number without Excel's optional decimal suffix."""
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    if not text.isdigit():
        raise ValueError(f"Invalid image number in Excel: {value!r}")
    return int(text)


def scientific_genus(species_name):
    """Return the first word of a scientific name, used as its genus."""
    text = " ".join(str(species_name or "").replace("\u00a0", " ").split())
    return text.split(" ", 1)[0] if text else ""


def load_species_names(config):
    """Load the experiment's species ID to scientific-name mapping."""
    path = config.get("data", {}).get("species_map")
    if not path or not Path(path).is_file():
        return {}
    values = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    return {normalize_species_id(key): str(value) for key, value in values.items()}


def find_excel(raw_dir, explicit_path=None):
    """Locate the labelled workbook, preferring its standard file name."""
    if explicit_path:
        path = Path(explicit_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Excel file does not exist: {path}")
        return path
    preferred = raw_dir / DEFAULT_EXCEL_NAME
    if preferred.is_file():
        return preferred
    candidates = sorted(raw_dir.glob("*.xlsx"))
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Expected {preferred} or exactly one .xlsx file in {raw_dir}; found {len(candidates)}."
        )
    return candidates[0]


def column_number(reference):
    """Convert an Excel cell reference such as C12 into a zero-based column index."""
    letters = re.match(r"[A-Z]+", reference.upper())
    if not letters:
        raise ValueError(f"Invalid Excel cell reference: {reference}")
    result = 0
    for character in letters.group(0):
        result = result * 26 + ord(character) - ord("A") + 1
    return result - 1


def read_xlsx_sheet(path, sheet_name):
    """Read values from one .xlsx worksheet without an additional Excel dependency."""
    main = {"m": SPREADSHEET_NS, "r": OFFICE_REL_NS}
    relationships_ns = {"p": PACKAGE_REL_NS}
    with zipfile.ZipFile(path) as archive:
        workbook = ElementTree.fromstring(archive.read("xl/workbook.xml"))
        relationships = ElementTree.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        relation_targets = {
            item.attrib["Id"]: item.attrib["Target"]
            for item in relationships.findall("p:Relationship", relationships_ns)
        }
        selected = next(
            (item for item in workbook.findall("m:sheets/m:sheet", main) if item.attrib["name"] == sheet_name),
            None,
        )
        if selected is None:
            available = [item.attrib["name"] for item in workbook.findall("m:sheets/m:sheet", main)]
            raise ValueError(f"Excel sheet {sheet_name!r} does not exist. Available sheets: {available}")
        target = relation_targets[selected.attrib[f"{{{OFFICE_REL_NS}}}id"]].replace("\\", "/")
        worksheet_path = target.lstrip("/") if target.startswith("/xl/") else f"xl/{target.lstrip('/')}"

        shared_strings = []
        if "xl/sharedStrings.xml" in archive.namelist():
            shared = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
            shared_strings = [
                "".join(node.text or "" for node in item.findall(".//m:t", main))
                for item in shared.findall("m:si", main)
            ]
        worksheet = ElementTree.fromstring(archive.read(worksheet_path))

    rows = []
    for row in worksheet.findall("m:sheetData/m:row", main):
        values = {}
        for cell in row.findall("m:c", main):
            index = column_number(cell.attrib["r"])
            cell_type = cell.attrib.get("t")
            if cell_type == "inlineStr":
                value = "".join(node.text or "" for node in cell.findall(".//m:t", main))
            else:
                node = cell.find("m:v", main)
                value = "" if node is None else node.text or ""
                if cell_type == "s" and value:
                    value = shared_strings[int(value)]
            values[index] = value
        if values:
            rows.append(values)
    if not rows:
        return pd.DataFrame()
    width = max(max(row) for row in rows) + 1
    header = [str(rows[0].get(index, "")) for index in range(width)]
    data = [[row.get(index, "") for index in range(width)] for row in rows[1:]]
    return pd.DataFrame(data, columns=header)


def load_truth(excel_path, sheet):
    """Load image numbers and ground-truth species from the workbook."""
    frame = read_xlsx_sheet(excel_path, sheet)
    required = {"Numero", "Codigo Madera", "Especie"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Excel sheet {sheet!r} is missing columns: {sorted(missing)}")
    frame = frame[frame["Numero"].notna() & frame["Numero"].astype(str).str.strip().ne("")].copy()
    frame["number"] = frame["Numero"].map(normalize_number)
    frame["true_species_id"] = frame["Codigo Madera"].map(normalize_species_id)
    frame["true_species_name"] = frame["Especie"].fillna("").astype(str)
    duplicates = frame.loc[frame.number.duplicated(keep=False), "number"].unique().tolist()
    if duplicates:
        raise ValueError(f"Duplicated image numbers in Excel: {duplicates}")
    return frame[["number", "true_species_id", "true_species_name"]].sort_values("number")


def load_external_manifest(path):
    """Load prepared external photos; verify image contents before inference."""
    from maderas.common import file_hash
    path = Path(path).resolve()
    frame = pd.read_csv(path, dtype={"true_species_id": str})
    required = {"number", "true_species_id", "true_species_name", "image_path", "output_sha256"}
    if not required.issubset(frame.columns) or frame.empty:
        raise ValueError("Invalid or empty external manifest.")
    summary_path = path.parent / "summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("manifest_sha256") != file_hash(path):
            raise ValueError("External manifest changed after preparation.")
    frame["number"] = frame.number.map(normalize_number)
    if frame.number.duplicated().any() or frame.true_species_name.isna().any():
        raise ValueError("Duplicate numbers or missing scientific names in external manifest.")
    frame["true_species_id"] = frame.true_species_id.map(normalize_species_id)
    frame = frame.sort_values("number")
    paths = []
    for row in frame.itertuples(index=False):
        image = Path(row.image_path)
        if not image.is_absolute():
            image = path.parent / image
        if file_hash(image) != row.output_sha256:
            raise ValueError(f"External image changed: {image}")
        paths.append(image)
    return frame[["number", "true_species_id", "true_species_name"]], paths


def prediction_number(path, payload):
    """Obtain the image number from the original image path or JSON file name."""
    candidates = [Path(str(payload.get("image", ""))).stem, path.stem]
    for candidate in candidates:
        if candidate.isdigit():
            return int(candidate)
    return None


def load_predictions(predictions_dir):
    """Load individual prediction JSON files indexed by image number."""
    if not predictions_dir.is_dir():
        raise FileNotFoundError(f"Predictions directory does not exist: {predictions_dir}")
    predictions = {}
    ignored = []
    for path in sorted(predictions_dir.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        number = prediction_number(path, payload)
        if number is None:
            ignored.append(path.name)
            continue
        if number in predictions:
            raise ValueError(f"More than one prediction JSON corresponds to image {number}.")
        predictions[number] = (path, payload)
    if not predictions:
        raise ValueError(f"No numbered prediction JSON files were found in {predictions_dir}")
    return predictions, ignored


def load_experiment_config(experiment_dir):
    """Rebuild the extraction configuration saved with an experiment."""
    snapshot_path = experiment_dir / "dataset" / "config_snapshot.json"
    schema_path = experiment_dir / "features" / "schema.json"
    if not snapshot_path.is_file():
        raise FileNotFoundError(f"Dataset configuration does not exist: {snapshot_path}")
    if not schema_path.is_file():
        raise FileNotFoundError(f"Feature schema does not exist: {schema_path}")
    config = json.loads(snapshot_path.read_text(encoding="utf-8-sig"))
    schema = json.loads(schema_path.read_text(encoding="utf-8-sig"))
    config["run_dir"] = str(experiment_dir.resolve())
    for key in ("filter", "yolo", "dino"):
        config[key] = schema["extraction_config"][key]
    if "augment" in schema:
        config["augment"] = schema["augment"]
    genus_config = experiment_dir / "genus_distance" / "config.json"
    if genus_config.is_file():
        config["genus_distance"] = json.loads(genus_config.read_text(encoding="utf-8-sig"))
    genus_rejection = experiment_dir / "genus_rejection" / "metadata.json"
    if genus_rejection.is_file():
        config["genus_rejection"] = json.loads(genus_rejection.read_text(encoding="utf-8-sig"))["settings"]
    return config, schema


def find_numbered_images(images_dir, numbers):
    """Match numeric image file names to the numbers listed in the workbook."""
    allowed = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    if not images_dir.is_dir():
        raise FileNotFoundError(f"External image directory does not exist: {images_dir}")
    indexed = {}
    for path in images_dir.iterdir():
        if path.is_file() and path.suffix.lower() in allowed and path.stem.isdigit():
            number = int(path.stem)
            if number in indexed:
                raise ValueError(f"More than one external image has number {number}.")
            indexed[number] = path
    missing = sorted(set(numbers) - set(indexed))
    if missing:
        raise FileNotFoundError(f"External images are missing for numbers: {missing}")
    return [indexed[number] for number in numbers]


def extract_external_vectors(config, schema, paths, batch_size, tiles=None, include_yolo=True, extractor=None, angle=0):
    """Extract YOLO and DINOv2 vectors once for all classifier candidates."""
    from maderas.features import Extractor, anatomy_columns

    extractor = extractor or Extractor(config, load_yolo=include_yolo)
    yolo_parts, dino_parts = [], []
    for start in range(0, len(paths), batch_size):
        if angle == 0:
            yolo, dino = extractor.batch(paths[start:start + batch_size], tiles=tiles, include_yolo=include_yolo)
        else:
            yolo, dino = extractor.batch_rotated(paths[start:start + batch_size], angle,
                                                tiles=tiles, include_yolo=include_yolo)
        yolo_parts.append(yolo)
        dino_parts.append(dino)
        print(f"External vectors: {min(start + batch_size, len(paths))}/{len(paths)}", flush=True)
    yolo = np.concatenate(yolo_parts)
    dino = np.concatenate(dino_parts)
    dino_only = config.get("data", {}).get("mode") == "dino"
    columns = ([] if dino_only else anatomy_columns(len(extractor.class_names))) + [f"dino_{i:03d}" for i in range(dino.shape[1])]
    if columns != schema["columns"]:
        raise ValueError("External vector columns do not match the experiment feature schema.")
    return pd.DataFrame(dino if dino_only else np.concatenate([yolo, dino], axis=1), columns=columns)


def saved_rankings(predictions):
    """Persist the actual evaluated ranking so the viewer never needs to rerun zoom extraction."""
    rows = []
    for number, (_, payload) in predictions.items():
        for rank, item in enumerate(payload["top_k"], start=1):
            rows.append({"number": number, "image": payload["image"], "rank": rank,
                         "predicted_species": payload["predicted_species"], **item})
    return pd.DataFrame(rows)


def model_predictions(model, candidate, numbers, paths, vectors, top_k, species_names, rotated_vectors=None):
    """Represent one classifier's predictions in the same format as predict JSON files."""
    if hasattr(model.steps[-1][1], "n_jobs"):
        model.steps[-1][1].n_jobs = 1
    classes = np.asarray([normalize_species_id(value) for value in model.classes_])
    if top_k > len(classes):
        raise ValueError(f"Model {candidate} has only {len(classes)} classes; top-{top_k} is unavailable.")
    views = rotated_vectors or [vectors]
    probabilities = np.mean([model.predict_proba(view) for view in views], axis=0)
    direct = ([normalize_species_id(value) for value in model.predict(vectors)] if len(views) == 1 else
              classes[probabilities.argmax(axis=1)].tolist())
    ranking = np.argsort(-probabilities, axis=1, kind="stable")[:, :top_k]
    predictions = {}
    for row, (number, path) in enumerate(zip(numbers, paths)):
        top = [
            {"species_id": classes[index], "species_name": species_names.get(classes[index], classes[index]),
             "probability": float(probabilities[row, index])}
            for index in ranking[row]
        ]
        predictions[number] = (
            Path(f"{number}.json"),
            {"image": str(path), "model": candidate, "predicted_species": direct[row],
             "predicted_species_name": species_names.get(direct[row], direct[row]), "top_k": top},
        )
    return predictions, set(classes)


def probability_for(species_id, ranking):
    """Return a class probability when that class appears in the saved ranking."""
    for item in ranking:
        if normalize_species_id(item["species_id"]) == species_id:
            return float(item["probability"])
    return None


def evaluate(truth, predictions, trained_classes, top_k):
    """Join truth and predictions and calculate per-image and global results."""
    rows = []
    for item in truth.itertuples(index=False):
        if item.number not in predictions:
            continue
        path, payload = predictions[item.number]
        saved_ranking = payload.get("top_k", [])
        if not saved_ranking:
            raise ValueError(f"Prediction {path} does not contain top_k results.")
        if len(saved_ranking) < top_k:
            raise ValueError(
                f"Prediction {path} contains only {len(saved_ranking)} candidates; "
                f"it cannot be evaluated at top-{top_k}."
            )
        ranking = saved_ranking[:top_k]
        ranked_ids = [normalize_species_id(entry["species_id"]) for entry in ranking]
        predicted = normalize_species_id(payload["predicted_species"])
        predicted_name = str(payload.get("predicted_species_name", predicted))
        true_genus = scientific_genus(item.true_species_name)
        predicted_genus = scientific_genus(predicted_name)
        probability_top1 = ranked_ids[0]
        true_rank = ranked_ids.index(item.true_species_id) + 1 if item.true_species_id in ranked_ids else None
        rows.append({
            "number": item.number,
            "image": str(payload.get("image", "")),
            "prediction_json": path.name,
            "model": str(payload.get("model", "")),
            "true_species_id": item.true_species_id,
            "true_species_name": item.true_species_name,
            "true_genus": true_genus,
            "species_supported": item.true_species_id in trained_classes,
            "predicted_species": predicted,
            "predicted_species_name": predicted_name,
            "predicted_genus": predicted_genus,
            "predicted_species_probability": probability_for(predicted, ranking),
            "prediction_correct": predicted == item.true_species_id,
            "genus_correct": bool(true_genus and predicted_genus and
                                  true_genus.casefold() == predicted_genus.casefold()),
            "probability_top1_species": probability_top1,
            "top1_probability": float(ranking[0]["probability"]),
            "probability_top1_correct": probability_top1 == item.true_species_id,
            "true_species_in_top_k": true_rank is not None,
            "true_species_rank": true_rank,
            "true_species_probability": probability_for(item.true_species_id, ranking),
            "predict_probability_mismatch": predicted != probability_top1,
            "evaluated_top_k": len(ranking),
            "species_rejection_accepted": payload.get("species_rejection_accepted"),
            "species_rejection_distance": payload.get("species_rejection_distance"),
            "species_rejection_threshold": payload.get("species_rejection_threshold"),
            "final_species": payload.get("final_species"),
            "final_species_correct": payload.get("species_rejection_accepted") is True and predicted == item.true_species_id
            if payload.get("species_rejection_accepted") is not None else None,
        })
    detail = pd.DataFrame(rows).sort_values("number").reset_index(drop=True)
    if detail.empty:
        raise ValueError("No Excel rows matched the numbered prediction JSON files.")
    return detail


def mean_or_none(series):
    values = pd.to_numeric(series, errors="coerce").dropna()
    return float(values.mean()) if len(values) else None


def build_summary(experiment, excel_path, sheet, truth, predictions, ignored, detail, top_k):
    """Build a JSON-serializable summary of external performance."""
    supported = detail[detail.species_supported]
    unsupported = detail.loc[~detail.species_supported, ["true_species_id", "true_species_name"]]
    unsupported = unsupported.drop_duplicates().to_dict(orient="records")
    missing = sorted(set(truth.number) - set(predictions))
    unmatched = sorted(set(predictions) - set(truth.number))
    summary = {
        "experiment": experiment,
        "ground_truth_excel": str(excel_path),
        "sheet": sheet,
        "requested_top_k": top_k,
        "truth_rows": int(len(truth)),
        "prediction_files": int(len(predictions)),
        "evaluated_images": int(len(detail)),
        "models": sorted(detail.model.unique().tolist()),
        "direct_accuracy": float(detail.prediction_correct.mean()),
        "direct_genus_accuracy": float(detail.genus_correct.mean()),
        "probability_top1_accuracy": float(detail.probability_top1_correct.mean()),
        "top_k_accuracy": float(detail.true_species_in_top_k.mean()),
        "supported_images": int(len(supported)),
        "supported_direct_accuracy": float(supported.prediction_correct.mean()) if len(supported) else None,
        "supported_direct_genus_accuracy": float(supported.genus_correct.mean()) if len(supported) else None,
        "supported_probability_top1_accuracy": float(supported.probability_top1_correct.mean()) if len(supported) else None,
        "supported_top_k_accuracy": float(supported.true_species_in_top_k.mean()) if len(supported) else None,
        "mean_top1_probability": mean_or_none(detail.top1_probability),
        "mean_top1_probability_when_correct": mean_or_none(detail.loc[detail.prediction_correct, "top1_probability"]),
        "mean_top1_probability_when_wrong": mean_or_none(detail.loc[~detail.prediction_correct, "top1_probability"]),
        "predict_probability_mismatches": int(detail.predict_probability_mismatch.sum()),
        "unsupported_species": unsupported,
        "missing_prediction_numbers": missing,
        "prediction_numbers_without_truth": unmatched,
        "ignored_json_files": ignored,
        "note": "A missing true rank means that the true species was not present in the saved top-k list."
    }
    if detail.species_rejection_accepted.notna().any():
        accepted = detail.loc[detail.species_rejection_accepted.eq(True)]
        summary.update({"species_rejection_threshold": float(detail.species_rejection_threshold.iloc[0]),
                        "species_rejection_coverage": float(len(accepted) / len(detail)),
                        "species_rejection_accepted_accuracy": float(accepted.prediction_correct.mean()) if len(accepted) else None,
                        "species_rejection_effective_accuracy": float(detail.final_species_correct.mean()),
                        "species_rejection_unknown_false_acceptance": float(
                            detail.loc[~detail.species_supported, "species_rejection_accepted"].eq(True).mean())
                        if (~detail.species_supported).any() else None,
                        "species_rejection_known_coverage": float(
                            detail.loc[detail.species_supported, "species_rejection_accepted"].eq(True).mean())
                        if detail.species_supported.any() else None})
    if "predicted_genus_distance" in detail:
        from maderas.classify import genus_distance_metrics
        labelled = detail[detail.true_genus.ne("")]
        if not labelled.empty:
            scores = genus_distance_metrics(
                labelled.true_genus, labelled, labelled.loc[labelled.genus_distance_supported, "true_genus"])
            summary.update({
                "genus_distance_metric": str(detail.genus_distance_metric.iloc[0]),
                "genus_distance_accuracy": scores["accuracy"],
                "genus_distance_f1_macro": scores["f1_macro"],
                "genus_distance_top_3_accuracy": scores["top_3_accuracy"],
                "genus_distance_labelled_images": len(labelled),
                "genus_distance_supported_images": scores["supported_images"],
                "genus_distance_supported_accuracy": scores["supported_accuracy"],
            })
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", help="Experiment directory name inside artifacts/")
    parser.add_argument("--xlsx", type=Path, help="Optional labelled Excel path")
    parser.add_argument("--manifest", type=Path, help="Verified manifest.csv created by prepare-external; replaces --xlsx")
    parser.add_argument("--exclude-numbers", nargs="+", type=int, default=[],
                        help="Explicit image numbers to omit from inference and metrics, e.g. 17 23; ground truth is unchanged")
    parser.add_argument("--sheet", default="ordenadas", help="Excel sheet containing the ground truth")
    parser.add_argument("--top-k", type=int, default=5, help="Number of candidates to evaluate")
    parser.add_argument("--images-dir", type=Path, default=ROOT / "test_images",
                        help="Directory containing images named 1.jpg, 2.jpg, and so on")
    parser.add_argument("--batch", type=int, default=4, help="Batch size for YOLO and DINOv2 extraction")
    parser.add_argument("--device", help="Runtime device override: cpu, auto or a GPU index such as 0; saved experiment settings are unchanged")
    parser.add_argument("--config", type=Path, help="Optional YAML for genus_distance, magnification and runtime tile_batch settings")
    parser.add_argument("--zoom", help="External/training linear field-of-view ratio (e.g. 2), or auto; overrides magnification YAML")
    parser.add_argument("--rotation-angles", nargs="+", type=int,
                        help="Inference probability pooling angles; use 0 for baseline or 0 90 180 270 for four views")
    parser.add_argument("--rejection", choices=("on", "off"),
                        help="Enable or disable the fitted unknown-species/genus rejection for this evaluation")
    parser.add_argument("--models", nargs="+", help="Saved candidates to evaluate, e.g. dino_rf dino_svm (DINO-only skips YOLO)")
    parser.add_argument("--output-name", help="Result directory name: external_evaluation or external_evaluation_<name>")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")
    if args.batch < 1:
        parser.error("--batch must be at least 1")
    if any(number < 0 for number in args.exclude_numbers):
        parser.error("--exclude-numbers must contain nonnegative image numbers")
    if args.device is not None and not re.fullmatch(r"cpu|auto|\d+", args.device):
        parser.error("--device must be cpu, auto or a nonnegative GPU index")
    if args.output_name and not re.fullmatch(r"external_evaluation(?:_[A-Za-z0-9][A-Za-z0-9_-]*)?", args.output_name):
        parser.error("--output-name must be external_evaluation or external_evaluation_<name>")

    experiment_dir = ROOT / "artifacts" / args.experiment
    if not experiment_dir.is_dir():
        raise FileNotFoundError(f"Experiment does not exist: {experiment_dir}")
    if args.manifest and args.xlsx:
        parser.error("Use --manifest or --xlsx, not both.")
    excel_path = args.manifest.resolve() if args.manifest else find_excel(ROOT / "data" / "raw_selected", args.xlsx)
    selection_path = experiment_dir / "classifiers" / "selection.json"
    if not selection_path.is_file():
        raise FileNotFoundError(f"Classifier selection does not exist: {selection_path}")
    selection = json.loads(selection_path.read_text(encoding="utf-8-sig"))
    if args.manifest:
        truth, paths = load_external_manifest(excel_path)
    else:
        truth = load_truth(excel_path, args.sheet)
        paths = None
    truth_rows_before_exclusion = len(truth)
    requested_excluded_numbers = sorted(set(args.exclude_numbers))
    keep = ~truth.number.isin(requested_excluded_numbers)
    excluded_numbers = sorted(truth.loc[~keep, "number"].tolist())
    truth = truth.loc[keep].copy()
    if truth.empty:
        parser.error("No labelled images remain after applying exclusions")
    if excluded_numbers:
        print(f"Explicitly excluded from inference and metrics: {excluded_numbers}")
    if paths is not None:
        paths = [path for path, include in zip(paths, keep) if include]
    else:
        paths = find_numbered_images(args.images_dir.resolve(), truth.number.tolist())
    numbers = truth.number.tolist()
    config, schema = load_experiment_config(experiment_dir)
    if args.config:
        from maderas.common import dino_signature, load_config
        current = load_config(args.config)
        if Path(current["run_dir"]).resolve() != experiment_dir.resolve():
            parser.error("--config must point to the same experiment as the positional argument")
        if dino_signature(current["dino"]) != dino_signature(config["dino"]):
            parser.error("DINO settings differ from saved vectors; use --zoom for external correction, or a new experiment for dino.tiles")
        config["genus_distance"] = current["genus_distance"]
        config["classifier"]["rotation_angles"] = current["classifier"].get("rotation_angles", [0])
        config["species_rejection"] = current.get("species_rejection", {})
        config["genus_rejection"] = current.get("genus_rejection", {})
        config["magnification"] = current.get("magnification", {})
        config["dino"] = {**config["dino"], "tile_batch": current["dino"].get("tile_batch", current["dino"]["batch"])}
    if args.zoom is not None:
        settings = {**config.get("magnification", {}), "enabled": True}
        if args.zoom == "auto":
            settings["mode"] = "auto"
        else:
            try:
                settings.update(mode="manual", zoom=float(args.zoom))
            except ValueError:
                parser.error("--zoom must be a positive field-of-view ratio or auto")
        config["magnification"] = settings
    if args.rotation_angles is not None:
        config["classifier"]["rotation_angles"] = args.rotation_angles
    if args.rejection is not None:
        key = "genus_rejection" if selection.get("target") == "genus" else "species_rejection"
        config[key] = {**config.get(key, {}), "enabled": args.rejection == "on"}
    from maderas.common import genus_rejection_settings, magnification_settings, rejection_settings, rotation_angles
    try:
        settings = magnification_settings(config)
        rotation_angles(config)
        rejection_settings(config)
        genus_rejection_settings(config)
    except ValueError as error:
        parser.error(str(error))
    if args.device is not None:
        config["yolo"] = {**config["yolo"], "device": args.device}
        print(f"External extraction device: {args.device} (runtime override; experiment files unchanged)")
    from maderas.classify import load_genus_model, load_species_rejector
    if selection.get("target") == "genus" and (
        config.get("genus_distance", {}).get("enabled") or config.get("species_rejection", {}).get("enabled")
    ):
        parser.error("Direct genus classifiers cannot use species centroids or the old species rejection threshold.")
    genus_model = load_genus_model(config, schema)
    rejector = load_species_rejector(config, schema)
    model_paths = sorted((experiment_dir / "classifiers").glob("*_*.joblib"))
    if args.models:
        available = {path.stem: path for path in model_paths}
        missing = sorted(set(args.models) - set(available))
        if missing:
            parser.error(f"Classifier candidates not found: {missing}")
        model_paths = [available[name] for name in dict.fromkeys(args.models)]
    if not model_paths:
        raise FileNotFoundError(f"No classifier candidate files were found in {experiment_dir / 'classifiers'}")
    include_yolo = any(not path.stem.startswith("dino_") for path in model_paths)
    if config.get("data", {}).get("mode") == "dino" and include_yolo:
        parser.error("DINO-only experiments can evaluate only dino_* classifiers")
    from maderas.features import Extractor, resolve_magnification
    extractor = Extractor(config, load_yolo=include_yolo) if settings["enabled"] or len(rotation_angles(config)) > 1 else None
    magnification, diagnostics = resolve_magnification(config, extractor, paths)
    if settings["enabled"]:
        print(f"DINO magnification: {magnification['training_grid']}x{magnification['training_grid']} "
              f"-> {magnification['grid']}x{magnification['grid']} (effective ratio {magnification['effective_zoom']:.3f})")
        if "warning" in magnification:
            print(f"WARNING: {magnification['warning']}")
        if include_yolo and magnification["grid"] != magnification["training_grid"]:
            print("WARNING: Scale correction changes DINO only, not YOLO anatomy. Consider --models dino_rf dino_svm dino_knn.")
    species_names = load_species_names(config)
    vectors = extract_external_vectors(config, schema, paths, args.batch, tiles=magnification["grid"],
                                       include_yolo=include_yolo, extractor=extractor)
    angles = rotation_angles(config)
    rotated_vectors = [vectors]
    for angle in angles:
        if angle != 0:
            rotated_vectors.append(extract_external_vectors(config, schema, paths, args.batch,
                                   tiles=magnification["grid"], include_yolo=include_yolo,
                                   extractor=extractor, angle=angle))
    rejection_detail = rejector.predict_details(vectors).reset_index(drop=True) if rejector is not None else None
    genus_detail = None
    if genus_model is not None:
        genus_detail = genus_model.predict_details(vectors).reset_index(drop=True)
        genus_detail.insert(0, "number", numbers)

    output_name = args.output_name or ("external_evaluation_zoom" if settings["enabled"] else "external_evaluation")
    output_dir = experiment_dir / output_name
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "magnification.json").write_text(
        json.dumps(magnification, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    diagnostics.reindex(columns=["file", "grid", "zoom", "distance"]).to_csv(
        output_dir / "magnification_search.csv", index=False)

    if selection.get("target") == "genus":
        from maderas.classify import genus_results, load_genus_rejector, save_genus_results
        from maderas.evaluation_categories import add_categories, category_metrics
        training_manifest = pd.read_csv(experiment_dir / 'dataset' / 'manifest.csv', dtype={'species_id': str})
        evaluation_frame = vectors.copy()
        evaluation_frame["image_id"] = [str(n) for n in numbers]
        evaluation_frame["image_path"] = [str(p) for p in paths]
        evaluation_frame["species_id"] = truth.true_species_id.to_numpy()
        evaluation_frame["species_name"] = truth.true_species_name.to_numpy()
        evaluation_frame["genus"] = evaluation_frame.species_name.map(scientific_genus)
        if evaluation_frame.genus.eq("").any():
            raise ValueError("Genus evaluation requires a scientific name for every image.")
        summaries = []
        for model_path in model_paths:
            model = joblib.load(model_path)
            probabilities = np.mean([model.predict_proba(view) for view in rotated_vectors], axis=0)
            rejector = load_genus_rejector(config, schema, model_path.stem)
            detail, summary = genus_results(model, evaluation_frame, probabilities, rejector=rejector)
            detail = add_categories(detail, training_manifest)
            categories = category_metrics(detail)
            summary['evaluation_categories'] = categories
            summary['category_note'] = 'S=same training catalog piece; G=unseen piece of trained genus; N=untrained genus. Assumes identical catalog codes identify identical physical pieces across collections.'
            summary.update(candidate=model_path.stem, magnification=magnification,
                           rotation_angles=angles, source=str(excel_path))
            save_genus_results(output_dir / model_path.stem, detail, summary)
            pd.DataFrame(categories).to_csv(output_dir / model_path.stem / 'category_metrics.csv', index=False)
            summaries.append(summary)
        pd.DataFrame(summaries).to_csv(output_dir / "model_comparison.csv", index=False)
        print(f"Direct genus evaluation saved in {output_dir}")
        return

    summaries, details, comparison = {}, [], []
    for model_path in model_paths:
        candidate = model_path.stem
        model = joblib.load(model_path)
        predictions, trained_classes = model_predictions(
            model, candidate, numbers, paths, vectors, args.top_k, species_names, rotated_vectors
        )
        if rejection_detail is not None:
            for position, number in enumerate(numbers):
                payload = predictions[number][1]
                accepted = bool(rejection_detail.species_rejection_accepted.iloc[position])
                payload.update(species_rejection_accepted=accepted,
                               species_rejection_distance=float(rejection_detail.species_rejection_distance.iloc[position]),
                               species_rejection_threshold=float(rejector.threshold_),
                               final_species=payload["predicted_species"] if accepted else None)
        detail = evaluate(truth, predictions, trained_classes, args.top_k)
        if genus_detail is not None:
            detail = detail.merge(genus_detail, on="number", validate="one_to_one")
            detail["genus_distance_correct"] = detail.true_genus.str.casefold().eq(
                detail.predicted_genus_distance.str.casefold()) & detail.true_genus.ne("")
            detail["genus_distance_supported"] = detail.true_genus.str.casefold().isin(
                [g.casefold() for g in genus_model.genera_])
        summary = build_summary(
            args.experiment, excel_path, args.sheet, truth, predictions, [], detail, args.top_k
        )
        summary["requested_inference_device"] = config["yolo"]["device"]
        summary["magnification"] = magnification
        summary["yolo_extracted"] = include_yolo
        summary["rotation_angles"] = angles
        if rejector is not None:
            summary["species_rejection_calibration"] = rejector.calibration_
        summary["ground_truth_format"] = "prepared_manifest" if args.manifest else "xlsx"
        summary["truth_rows_before_exclusion"] = truth_rows_before_exclusion
        summary["requested_excluded_numbers"] = requested_excluded_numbers
        summary["excluded_numbers"] = excluded_numbers
        if args.manifest:
            summary["ground_truth_manifest"] = str(excel_path)
            summary["ground_truth_excel"] = None
        summaries[candidate] = summary
        detail.insert(0, "candidate", candidate)
        details.append(detail)
        comparison.append({
            "candidate": candidate,
            "selected_model": candidate == selection["candidate"],
            "direct_accuracy": summary["direct_accuracy"],
            "direct_genus_accuracy": summary["direct_genus_accuracy"],
            "probability_top1_accuracy": summary["probability_top1_accuracy"],
            f"top_{args.top_k}_accuracy": summary["top_k_accuracy"],
            "supported_direct_accuracy": summary["supported_direct_accuracy"],
            "supported_direct_genus_accuracy": summary["supported_direct_genus_accuracy"],
            f"supported_top_{args.top_k}_accuracy": summary["supported_top_k_accuracy"],
            "mean_top1_probability": summary["mean_top1_probability"],
            "unsupported_species": len(summary["unsupported_species"]),
        })
        if "genus_distance_accuracy" in summary:
            comparison[-1].update({key: summary[key] for key in (
                "genus_distance_metric", "genus_distance_accuracy", "genus_distance_f1_macro",
                "genus_distance_top_3_accuracy", "genus_distance_supported_accuracy")})
        model_dir = output_dir / candidate
        model_dir.mkdir(parents=True, exist_ok=True)
        detail.to_csv(model_dir / "external_predictions.csv", index=False)
        saved_rankings(predictions).to_csv(model_dir / "rankings.csv", index=False)
        (model_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
        )

    comparison_frame = pd.DataFrame(comparison).sort_values(
        ["direct_accuracy", f"top_{args.top_k}_accuracy"], ascending=False
    )
    comparison_frame.to_csv(output_dir / "model_comparison.csv", index=False)
    pd.concat(details, ignore_index=True).to_csv(output_dir / "external_predictions.csv", index=False)
    overview = {
        "experiment": args.experiment,
        "truth_rows_before_exclusion": truth_rows_before_exclusion,
        "requested_excluded_numbers": requested_excluded_numbers,
        "excluded_numbers": excluded_numbers,
        "requested_inference_device": config["yolo"]["device"],
        "magnification": magnification,
        "yolo_extracted": include_yolo,
        "selected_candidate": selection["candidate"],
        "evaluated_models": comparison_frame.candidate.tolist(),
        "best_external_direct_accuracy": comparison_frame.iloc[0].candidate,
        "models": summaries,
        "note": "External model selection must use validation data, not the final external test set."
    }
    (output_dir / "summary.json").write_text(
        json.dumps(overview, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )

    print(f"Evaluated {len(truth)} external images with {len(model_paths)} classifier candidates.")
    print(comparison_frame.to_string(index=False))
    print(f"Results: {output_dir}")


if __name__ == "__main__":
    main()
