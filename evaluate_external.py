"""Evaluate saved classifiers against an Excel file or species-coded filenames."""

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
from PIL import Image, ImageOps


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


def load_truth_from_filenames(images_dir, species_names):
    """Use the leading four-digit species ID in names such as 0005-1.jpg."""
    allowed = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    if not images_dir.is_dir():
        raise FileNotFoundError(f"External image directory does not exist: {images_dir}")
    paths = sorted(
        (path for path in images_dir.iterdir() if path.is_file() and path.suffix.lower() in allowed),
        key=lambda path: path.name.casefold(),
    )
    rows, selected_paths = [], []
    invalid, unknown = [], []
    for path in paths:
        match = re.match(r"^(\d{4})[-_]", path.stem)
        if match is None:
            invalid.append(path.name)
            continue
        species_id = normalize_species_id(match.group(1))
        if species_id not in species_names:
            unknown.append(f"{path.name} ({species_id})")
            continue
        number = len(rows) + 1
        rows.append({"number": number, "true_species_id": species_id,
                     "true_species_name": species_names[species_id]})
        selected_paths.append(path)
    if invalid:
        raise ValueError(
            "Image names must start with a four-digit species ID followed by '-' or '_': "
            f"{invalid[:10]}"
        )
    if unknown:
        raise ValueError(f"Species IDs are absent from especies.json: {unknown[:10]}")
    if not rows:
        raise ValueError(f"No labelled images were found in {images_dir}")
    return pd.DataFrame(rows), selected_paths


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


def extract_external_vectors(config, schema, paths, numbers, batch_size, include_yolo=True):
    """Extract every configured rotation once for all classifier candidates."""
    from maderas.features import Extractor, anatomy_columns

    extractor = Extractor(config)
    rotation_angles = schema.get("rotation_angles", [0])
    yolo_parts, dino_parts, metadata = [], [], []
    for start in range(0, len(paths), batch_size):
        batch_paths = paths[start:start + batch_size]
        batch_numbers = numbers[start:start + batch_size]
        if include_yolo:
            yolo, dino = extractor.batch(batch_paths, rotation_angles)
            yolo_parts.append(yolo)
        else:
            dino_by_angle = []
            for angle in rotation_angles:
                images = []
                for path in batch_paths:
                    with Image.open(path) as source:
                        image = ImageOps.exif_transpose(source).convert("RGB")
                        images.append(image.rotate(angle, expand=False))
                dino_by_angle.append(extractor.dino_vectors(images))
            dino = np.stack(dino_by_angle, axis=0).transpose(1, 0, 2).reshape(
                len(batch_paths) * len(rotation_angles), -1
            )
        dino_parts.append(dino)
        metadata.append(pd.DataFrame({
            "external_number": np.repeat(batch_numbers, len(rotation_angles)),
            "rotation_deg": np.tile(rotation_angles, len(batch_paths)),
        }))
        print(f"External vectors: {min(start + batch_size, len(paths))}/{len(paths)}", flush=True)
    dino = np.concatenate(dino_parts)
    dino_columns = [f"dino_{i:03d}" for i in range(dino.shape[1])]
    if include_yolo:
        yolo = np.concatenate(yolo_parts)
        columns = anatomy_columns(len(extractor.class_names)) + dino_columns
        values = np.concatenate([yolo, dino], axis=1)
    else:
        columns = dino_columns
        values = dino
    expected = schema["columns"] if include_yolo else [name for name in schema["columns"] if name.startswith("dino_")]
    if columns != expected:
        raise ValueError("External vector columns do not match the experiment feature schema.")
    return pd.concat([
        pd.concat(metadata, ignore_index=True),
        pd.DataFrame(values, columns=columns),
    ], axis=1)


def model_predictions(model, candidate, numbers, paths, vectors, top_k, species_names):
    """Represent one classifier's predictions in the same format as predict JSON files."""
    if hasattr(model.steps[-1][1], "n_jobs"):
        model.steps[-1][1].n_jobs = 1
    classes = np.asarray([normalize_species_id(value) for value in model.classes_])
    if top_k > len(classes):
        raise ValueError(f"Model {candidate} has only {len(classes)} classes; top-{top_k} is unavailable.")
    view_probabilities = model.predict_proba(vectors)
    predictions = {}
    for row, (number, path) in enumerate(zip(numbers, paths)):
        mask = vectors.external_number.to_numpy() == number
        probabilities = view_probabilities[mask].mean(axis=0)
        ranking = np.argsort(-probabilities, kind="stable")[:top_k]
        direct = classes[int(np.argmax(probabilities))]
        top = [
            {"species_id": classes[index], "species_name": species_names.get(classes[index], classes[index]),
             "probability": float(probabilities[index])}
            for index in ranking
        ]
        predictions[number] = (
            Path(f"{number}.json"),
            {"image": str(path), "model": candidate, "predicted_species": direct,
             "predicted_species_name": species_names.get(direct, direct),
             "rotation_angles": sorted(vectors.loc[mask, "rotation_deg"].astype(int).tolist()),
             "rotation_pooling": "mean_class_probability", "top_k": top},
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
    return {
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", help="Experiment directory name inside artifacts/")
    parser.add_argument("--xlsx", type=Path, help="Optional labelled Excel path")
    parser.add_argument("--labels-from-filenames", action="store_true",
                        help="Read the four-digit species ID at the start of each image filename")
    parser.add_argument("--sheet", default="ordenadas", help="Excel sheet containing the ground truth")
    parser.add_argument("--top-k", type=int, default=5, help="Number of candidates to evaluate")
    parser.add_argument("--images-dir", type=Path, default=ROOT / "test_images",
                        help="Directory containing images named 1.jpg, 2.jpg, and so on")
    parser.add_argument("--batch", type=int, default=4, help="Batch size for YOLO and DINOv2 extraction")
    parser.add_argument("--models", nargs="+", help="Classifier candidates to evaluate, e.g. dino_rf dino_svm")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")
    if args.batch < 1:
        parser.error("--batch must be at least 1")
    if args.labels_from_filenames and args.xlsx:
        parser.error("--labels-from-filenames cannot be combined with --xlsx")

    experiment_dir = ROOT / "artifacts" / args.experiment
    if not experiment_dir.is_dir():
        raise FileNotFoundError(f"Experiment does not exist: {experiment_dir}")
    selection_path = experiment_dir / "classifiers" / "selection.json"
    if not selection_path.is_file():
        raise FileNotFoundError(f"Classifier selection does not exist: {selection_path}")
    selection = json.loads(selection_path.read_text(encoding="utf-8-sig"))
    available_paths = {
        path.stem: path for path in sorted((experiment_dir / "classifiers").glob("*_*.joblib"))
        if path.name != "best.joblib"
    }
    requested_models = args.models or sorted(available_paths)
    missing_models = sorted(set(requested_models) - set(available_paths))
    if missing_models:
        raise FileNotFoundError(f"Classifier candidates do not exist: {missing_models}")
    model_paths = [available_paths[name] for name in requested_models]
    if not model_paths:
        raise FileNotFoundError(f"No classifier candidate files were found in {experiment_dir / 'classifiers'}")
    config, schema = load_experiment_config(experiment_dir)
    species_names = load_species_names(config)
    images_dir = args.images_dir.resolve()
    if args.labels_from_filenames:
        if not species_names:
            raise FileNotFoundError("The experiment does not provide a usable especies.json mapping.")
        truth, paths = load_truth_from_filenames(images_dir, species_names)
        excel_path = "filename prefix validated with especies.json"
        sheet = None
    else:
        excel_path = find_excel(ROOT / "data" / "raw_selected", args.xlsx)
        truth = load_truth(excel_path, args.sheet)
        paths = find_numbered_images(images_dir, truth.number.tolist())
        sheet = args.sheet
    numbers = truth.number.tolist()
    include_yolo = any(not name.startswith("dino_") for name in requested_models)
    vectors = extract_external_vectors(config, schema, paths, numbers, args.batch, include_yolo=include_yolo)

    output_dir = experiment_dir / "external_evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries, details, comparison = {}, [], []
    for model_path in model_paths:
        candidate = model_path.stem
        model = joblib.load(model_path)
        predictions, trained_classes = model_predictions(
            model, candidate, numbers, paths, vectors, args.top_k, species_names
        )
        detail = evaluate(truth, predictions, trained_classes, args.top_k)
        summary = build_summary(
            args.experiment, excel_path, sheet, truth, predictions, [], detail, args.top_k
        )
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
        model_dir = output_dir / candidate
        model_dir.mkdir(parents=True, exist_ok=True)
        detail.to_csv(model_dir / "external_predictions.csv", index=False)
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
