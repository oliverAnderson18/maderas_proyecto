"""COCO -> filtered polygons -> splits -> self-contained YOLO dataset."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import os
import re
import shutil

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import yaml

from .common import (dataset_signature, file_hash, fresh_directory, read_json,
                     run_path, runtime_versions, write_json)
from .splits import SPLITS, balanced_splits
from .xlsx import load_species_ids


def polygon_area(points):
    """
    Calculates the area of a polygon, transforming the coords. in a numeric matrix, verifies
    that is has at least 3 vertixes and has no NaN or infinite values, and applies the 
    shoelace formula to calculate the area.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(points) < 3 or not np.isfinite(points).all():
        return 0.0
    x, y = points.T
    return float(abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2)


def annotation_polygons(annotation, height, width):
    """Returns independent parts. RLE is converted to external contours without holes."""
    segmentation = annotation.get("segmentation", [])
    if isinstance(segmentation, list):
        return [np.asarray(part, dtype=float).reshape(-1, 2) for part in segmentation
                if len(part) >= 6 and len(part) % 2 == 0], 0
    if not isinstance(segmentation, dict):
        raise ValueError(f"Segmentation not supported in annotation: {annotation.get('id')}")
    from pycocotools import mask as coco_mask
    rle = dict(segmentation)
    rle.setdefault("size", [height, width])
    if rle["size"] != [height, width]:
        raise ValueError(f"RLE with an inconsistent size: {annotation.get('id')}")
    if isinstance(rle["counts"], list):
        rle = coco_mask.frPyObjects(rle, height, width)
    elif isinstance(rle["counts"], str):
        rle["counts"] = rle["counts"].encode("ascii")
    mask = coco_mask.decode(rle).astype(np.uint8)
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    holes = 0 if hierarchy is None else int((hierarchy[0, :, 3] >= 0).sum())
    parts = []
    for i, contour in enumerate(contours):
        if hierarchy[0, i, 3] < 0:
            simplified = cv2.approxPolyDP(contour, 1.0, True).reshape(-1, 2)
            if len(simplified) >= 3:
                parts.append(simplified.astype(float))
    return parts, holes


def filtered_labels(annotations, height, width, category_index, threshold):
    """
    Creates the .txt file YOLO requires. It also deletes small structures, detects duplicates
    and counts the stats.
    """
    lines, seen, counts = [], set(), Counter()
    before, after = Counter(), Counter()
    for annotation in annotations:
        cat = annotation["category_id"]
        if cat not in category_index:
            raise ValueError(f"unknown category_id: {cat}")
        index = category_index[cat]
        if isinstance(annotation.get("segmentation"), dict):
            counts["rle_annotations"] += 1
        polygons, holes = annotation_polygons(annotation, height, width)
        counts["rle_holes_filled"] += holes
        if not polygons:
            counts["annotations_without_valid_polygon"] += 1
        for polygon in polygons:
            before[index] += 1
            normalized = np.clip(polygon / [width, height], 0, 1)
            area = polygon_area(normalized)
            if area <= 0 or area < threshold:
                counts["removed_small_or_invalid_parts"] += 1
                continue
            line = f"{index} " + " ".join(f"{value:.6f}" for value in normalized.ravel())
            if line in seen:
                counts["removed_duplicate_parts"] += 1
                continue
            seen.add(line)
            lines.append(line)
            after[index] += 1
    return lines, counts, before, after


def prepare(cfg, audit_only=False):
    """
    Executes the whole preparation of the dataset.
    """
    raw = Path(cfg["data"]["raw_dir"])
    images_root = (raw / cfg["data"]["images_dir"]).resolve()
    coco_path = raw / cfg["data"]["coco_file"]
    coco = read_json(coco_path)
    categories = sorted(coco["categories"], key=lambda item: item["id"])
    cat_index = {cat["id"]: index for index, cat in enumerate(categories)}
    names = [str(cat["name"]) for cat in categories]
    if len(cat_index) != len(categories) or len(set(names)) != len(names):
        raise ValueError("COCO categories must have unique identifiers and names.")
    annotations = defaultdict(list)
    image_ids = [image["id"] for image in coco["images"]]
    if len(set(image_ids)) != len(image_ids):
        raise ValueError("Theres duplicated image_id in the COCO.")
    for item in coco["annotations"]:
        annotations[item["image_id"]].append(item)
    unknown = set(annotations) - set(image_ids)
    if unknown:
        raise ValueError(f"Annotations with unknown image_id: {sorted(unknown)[:10]}")
    species_map = read_json(cfg["data"]["species_map"]) if cfg["data"].get("species_map") else {}
    species_map = {str(k).zfill(4): str(v) for k, v in species_map.items()}
    eutr_path = cfg["data"].get("eutr_species_xlsx")
    eutr_sheet = cfg["data"].get("eutr_species_sheet", "NOMBRE CIENTÍFICO SOLO CON FOTO")
    allowed_species = load_species_ids(eutr_path, eutr_sheet) if eutr_path else None
    rows, labels, presence, missing = [], [], [], []
    totals, before, after = Counter(), Counter(), Counter()
    excluded_non_eutr = Counter()
    pattern = re.compile(cfg["data"]["species_pattern"])
    for image in sorted(coco["images"], key=lambda item: item["id"]):
        relative = Path(str(image["file_name"]).replace("\\", "/"))
        source = (images_root / relative).resolve()
        if not source.is_relative_to(images_root):
            raise ValueError(f"Path outside of images/: {relative}")
        match = pattern.match(relative.stem)
        if not match:
            raise ValueError(f"Cannot obtain {relative} species; revise species_pattern.")
        species_id = match.group(1).zfill(4)
        if allowed_species is not None and species_id not in allowed_species:
            excluded_non_eutr[species_id] += 1
            continue
        if not source.is_file():
            missing.append(str(relative))
            continue
        with Image.open(source) as pil:
            if pil.size != (image["width"], image["height"]):
                raise ValueError(f"COCO dimensions different from the image: {source}")
        lines, stats, previous, retained = filtered_labels(
            annotations[image["id"]], image["height"], image["width"], cat_index,
            cfg["filter"]["min_area_fraction"])
        totals.update(stats); before.update(previous); after.update(retained)
        presence.append([int(retained[i] > 0) for i in range(len(names))])
        labels.append(lines)
        rows.append({"image_id": str(image["id"]), "file_name": str(relative),
                     "source_path": str(source), "species_id": species_id,
                     "species_name": species_map.get(species_id, species_id),
                     "sha256": file_hash(source), "instances": len(lines)})
    if missing and cfg["data"]["missing_images"] == "error":
        raise FileNotFoundError(f"Miising {len(missing)} images, first: {missing[:10]}")
    if not rows or not after:
        raise ValueError("No usable images/annotations remaining. Check source and threshold.")
    frame = pd.DataFrame(rows)
    presence = np.asarray(presence, dtype=int)
    frame["split"], score = balanced_splits(frame, presence, cfg["split"]["fractions"],
                                             cfg["seed"], cfg["split"]["balance_attempts"])
    # Outputs are only created once data, labels, and splits have been validated.
    out = fresh_directory(run_path(cfg, "data_audit" if audit_only else "dataset"))
    counts = frame.groupby(["species_id", "species_name", "split"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=SPLITS, fill_value=0)
    counts.to_csv(out / "species_by_split.csv")
    trait_rows = []
    for i, name in enumerate(names):
        entry = {"class_id": i, "name": name, "parts_before": before[i], "parts_after": after[i]}
        entry.update({split: int(presence[frame.split == split, i].sum()) for split in SPLITS})
        trait_rows.append(entry)
    pd.DataFrame(trait_rows).to_csv(out / "traits_by_split.csv", index=False)
    transfer = Counter()
    staged, staged_labels, label_hashes = [], [], []
    for index, row in frame.iterrows():
        source = Path(row.source_path)
        if audit_only:
            staged.append(str(source))
            continue
        name = f"image_{index:06d}{source.suffix.lower()}"
        destination = out / "images" / row.split / name
        label_path = out / "labels" / row.split / Path(name).with_suffix(".txt")
        destination.parent.mkdir(parents=True, exist_ok=True)
        label_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(source, destination)
            transfer["hardlinks"] += 1
        except OSError:
            shutil.copy2(source, destination)
            transfer["copies"] += 1
        label_path.write_text("\n".join(labels[index]) + ("\n" if labels[index] else ""), encoding="utf-8")
        staged.append(str(destination.resolve()))
        staged_labels.append(str(label_path.resolve()))
        label_hashes.append(file_hash(label_path))
    frame["image_path"] = staged
    if not audit_only:
        frame["label_path"] = staged_labels
        frame["label_sha256"] = label_hashes
    frame.to_csv(out / "manifest.csv", index=False)
    data_yaml = {"path": str(out.resolve()), "train": "images/train", "val": "images/val",
                 "test": "images/test", "names": dict(enumerate(names))}
    (out / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8")
    absent = {split: [row["name"] for row in trait_rows if row[split] == 0] for split in SPLITS}
    report = {"coco_images": len(coco["images"]), "available_images": len(frame),
              "species": int(frame.species_id.nunique()), "missing_images": missing,
              "eutr_filter_enabled": allowed_species is not None,
              "eutr_source": str(eutr_path) if eutr_path else None,
              "eutr_source_sha256": file_hash(eutr_path) if eutr_path else None,
              "eutr_catalog_species": len(allowed_species) if allowed_species is not None else None,
              "excluded_non_eutr_images": int(sum(excluded_non_eutr.values())),
              "excluded_non_eutr_species": dict(sorted(excluded_non_eutr.items())),
              "images_without_instances": int((frame.instances == 0).sum()),
              "duplicate_images": int(len(frame) - frame.sha256.nunique()),
              "split_counts": {str(k): int(v) for k, v in frame.split.value_counts().items()},
              "requested_fractions": cfg["split"]["fractions"], "audit_only": audit_only,
              "min_area_fraction": cfg["filter"]["min_area_fraction"],
              "parts_before": sum(before.values()), "parts_after": sum(after.values()),
              "filter_details": dict(totals), "absent_traits": absent, "balance_score": score,
              "image_storage": dict(transfer),
              "limitation": "Split by image and species; no physical specimen identifier.",
              "rle_conversion": "Independent external parts; holes are filled, without exact representation in YOLO."}
    write_json(out / "preparation_report.json", report)
    write_json(out / "metadata.json", {"class_names": names, "coco_category_ids": [c["id"] for c in categories],
               "config_signature": dataset_signature(cfg), "coco_sha256": file_hash(coco_path),
               "eutr_source_sha256": file_hash(eutr_path) if eutr_path else None,
               "manifest_sha256": file_hash(out / "manifest.csv"), "versions": runtime_versions()})
    write_json(out / "config_snapshot.json", cfg)
    # Keep verification reports inside the current experiment.
    verification = run_path(cfg, "verification")
    verification.mkdir(parents=True, exist_ok=True)
    for filename in ("preparation_report.json", "species_by_split.csv", "traits_by_split.csv"):
        shutil.copy2(out / filename, verification / filename)
    print(f"Verification reports saved in {verification}")
    print(f"Prepared {len(frame)} images, {frame.species_id.nunique()} species. Report: {out / 'preparation_report.json'}")
    if missing:
        print(f"WARNING: {len(missing)} missing COCO images; check missing_images in the report.")
    if any(absent.values()):
        print(f"WARNING: Incomplete anatomical coverage: {absent}")
    return report
