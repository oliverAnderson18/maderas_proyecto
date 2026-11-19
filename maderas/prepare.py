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
from PIL import Image, ImageDraw, ImageOps
import yaml

from .common import (dataset_signature, external_preprocess_settings, file_hash, fresh_directory, manifest, read_json,
                     run_path, runtime_versions, write_json)
from .splits import SPLITS, balanced_splits
from .xlsx import load_species_ids


def wood_crop_box(image, settings):
    """Largest square in an estimated bright region, not an anatomical segmentation."""
    if not settings["crop_wood"]:
        return (0, 0, image.width, image.height), None
    small = image.copy()
    small.thumbnail((settings["mask_side"], settings["mask_side"]))
    gray = np.asarray(small.convert("L"))
    blurred = cv2.GaussianBlur(gray, (0, 0), max(gray.shape) / 150)
    h, w = gray.shape
    central = blurred[h // 3:max(h // 3 + 1, 2 * h // 3), w // 3:max(w // 3 + 1, 2 * w // 3)]
    level = max(settings["min_level"], settings["relative_level"] * float(np.median(central)))
    mask = (blurred > level).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        raise ValueError("No bright wood region found; inspect the original image.")
    mask = (labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(1 - mask, connectivity=4)
    for i in range(1, count):
        x, y, ww, hh, _ = stats[i]
        if x > 0 and y > 0 and x + ww < w and y + hh < h:
            mask[labels == i] = 1
    if settings["erosion"]:
        size = max(3, round(max(h, w) * settings["erosion"]))
        mask = cv2.erode(mask, np.ones((size, size), np.uint8))
    table = np.zeros((h + 1, w + 1), dtype=np.int32)
    for i in range(h):
        for j in range(w):
            if mask[i, j]:
                table[i + 1, j + 1] = 1 + min(table[i, j + 1], table[i + 1, j], table[i, j])
    side = int(table.max())
    if not side:
        raise ValueError("No valid square after erosion; inspect the image/crop parameters.")
    rows, cols = np.nonzero(table == side)
    distance = (cols - side / 2 - w / 2) ** 2 + (rows - side / 2 - h / 2) ** 2
    k = int(np.argmin(distance))
    # Separate x/y scales avoid rounding errors after thumbnail's aspect-ratio approximation.
    x0 = int(np.ceil((cols[k] - side) * image.width / w))
    y0 = int(np.ceil((rows[k] - side) * image.height / h))
    length = int(np.floor(min(side * image.width / w, side * image.height / h)))
    length = min(length, image.width - x0, image.height - y0)
    return (x0, y0, x0 + length, y0 + length), float(level)


def prepare_external(cfg, source, output):
    """Read flat species-coded photos, preserve originals, export crops and verified test labels."""
    source, output = Path(source).resolve(), Path(output).resolve()
    if not source.is_dir() or output == source or source in output.parents:
        raise ValueError("Use an existing input folder and a new output folder outside it.")
    if output.exists():
        raise FileExistsError(f"External output already exists: {output}")
    settings = external_preprocess_settings(cfg)
    names = {str(k).zfill(4): str(v) for k, v in read_json(cfg["data"]["species_map"]).items()}
    internal = manifest(cfg)
    training = internal.loc[internal.split.eq("train")]
    known_species = set(training.species_id)
    known_genera = {name.split()[0].casefold() for name in training.species_name}
    internal_hashes = set(internal.sha256)
    allowed = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".tif", ".tiff", ".bmp"}
    paths = sorted(p for p in source.iterdir() if p.is_file() and not p.name.startswith("._") and p.suffix.lower() in allowed)
    if not paths:
        raise ValueError("No external photos found in the input folder.")
    if any(p.suffix.lower() in (".heic", ".heif") for p in paths):
        try:
            import pillow_heif
        except ImportError as error:
            raise RuntimeError("HEIC input needs: python -m pip install pillow-heif") from error
        pillow_heif.register_heif_opener()
    # Validate all identities before producing any output; no guessed species labels.
    identities = []
    for path in paths:
        match = re.match(r"^(\d{4})[-_]", path.name)
        if not match or match[1] not in names:
            raise ValueError(f"Unknown species prefix in external image: {path.name}")
        identities.append(match[1])
    (output / "images").mkdir(parents=True)
    (output / "review").mkdir()
    records, skipped, page = [], [], []
    def save_review():
        if page:
            sheet = Image.new("RGB", (1000, 240 * ((len(page) + 3) // 4)), "white")
            for i, (thumb, caption) in enumerate(page):
                x, y = (i % 4) * 250, (i // 4) * 240
                sheet.paste(thumb, (x, y + 22))
                ImageDraw.Draw(sheet).text((x + 4, y + 4), caption, fill="black")
            sheet.save(output / "review" / f"crops_{(len(records) - 1) // 20 + 1:02d}.jpg", quality=90)
    for path, species in zip(paths, identities):
        digest = file_hash(path)
        if digest in internal_hashes:
            skipped.append({"file": str(path), "reason": "exact internal dataset duplicate"})
            continue
        with Image.open(path) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
        box, level = wood_crop_box(image, settings)
        number = len(records) + 1
        target = output / "images" / f"{number}.jpg"
        image.crop(box).save(target, quality=95)
        fraction = min(box[2] - box[0], box[3] - box[1]) / min(image.size)
        name = names[species]
        records.append({"number": number, "image_path": str(target), "true_species_id": species,
                        "true_species_name": name, "source_file": str(path), "source_sha256": digest,
                        "source_format": path.suffix.lower(), "output_sha256": file_hash(target),
                        "source_width": image.width, "source_height": image.height,
                        **dict(zip(("crop_x0", "crop_y0", "crop_x1", "crop_y1"), box)),
                        "crop_fraction": fraction, "threshold": level,
                        "review_flag": fraction < settings["review_fraction"],
                        "species_in_training": species in known_species,
                        "genus_in_training": name.split()[0].casefold() in known_genera})
        thumb = image.copy()
        thumb.thumbnail((248, 210))
        sx, sy = thumb.width / image.width, thumb.height / image.height
        ImageDraw.Draw(thumb).rectangle((box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy), outline="red", width=2)
        page.append((thumb, f"{number}: {species}" + (" REVIEW" if records[-1]["review_flag"] else "")))
        if len(page) == 20:
            save_review()
            page = []
        print(f"External preparation: {number}/{len(paths)}", flush=True)
    save_review()
    if not records:
        raise ValueError("All input images were exact training duplicates.")
    table = pd.DataFrame(records)
    table.to_csv(output / "manifest.csv", index=False)
    pd.DataFrame(skipped, columns=["file", "reason"]).to_csv(output / "skipped.csv", index=False)
    write_json(output / "summary.json", {"source": str(source), "images": len(records),
        "species": int(table.true_species_id.nunique()), "formats": table.source_format.value_counts().to_dict(),
        "review_flags": table.loc[table.review_flag, "number"].tolist(), "skipped": skipped,
        "crop_settings": settings, "manifest_sha256": file_hash(output / "manifest.csv"),
        "use": "External evaluation only. No external image enters the training set."})
    print(f"External labels and crops: {output / 'manifest.csv'}")
    return table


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


def prepare_dino(cfg, audit_only=False):
    """Prepare a flat, species-labelled photo folder without COCO annotations."""
    raw = Path(cfg["data"]["raw_dir"])
    if not raw.is_dir():
        raise FileNotFoundError(f"DINO image folder does not exist: {raw}")
    species_map = {str(k).zfill(4): str(v) for k, v in read_json(cfg["data"]["species_map"]).items()}
    eutr_path = cfg["data"].get("eutr_species_xlsx")
    allowed_species = load_species_ids(eutr_path, cfg["data"].get("eutr_species_sheet")) if eutr_path else None
    allowed_extensions = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".heic", ".heif"}
    paths = sorted(path for path in raw.iterdir() if path.is_file() and
                   not path.name.startswith("._") and path.suffix.lower() in allowed_extensions)
    if not paths:
        raise ValueError(f"No labelled images found directly in {raw}")
    if any(path.suffix.lower() in (".heic", ".heif") for path in paths):
        try:
            import pillow_heif
        except ImportError as error:
            raise RuntimeError("HEIC input needs: python -m pip install pillow-heif") from error
        pillow_heif.register_heif_opener()
    pattern = re.compile(cfg["data"]["species_pattern"])
    rows, excluded = [], Counter()
    for path in paths:
        match = pattern.match(path.stem)
        if not match:
            raise ValueError(f"Cannot obtain a species ID from {path.name}")
        species_id = match.group(1).zfill(4)
        if species_id not in species_map:
            raise ValueError(f"Unknown species ID {species_id} in {path.name}")
        if allowed_species is not None and species_id not in allowed_species:
            excluded[species_id] += 1
            continue
        with Image.open(path) as image:
            image.verify()
        rows.append({"image_id": str(len(rows) + 1), "file_name": path.name,
                     "source_path": str(path), "image_path": str(path),
                     "species_id": species_id, "species_name": species_map[species_id],
                     "sha256": file_hash(path)})
    if not rows:
        raise ValueError("No images remain after species filtering.")
    frame = pd.DataFrame(rows)
    reference = None
    if cfg['data'].get('reference_manifest'):
        if cfg["split"].get("genus_test_specimens") is not None:
            raise ValueError("Use either data.reference_manifest or split.genus_test_specimens.")
        reference = pd.read_csv(cfg['data']['reference_manifest'], dtype={'species_id': str})
        if reference.file_name.duplicated().any() or frame.file_name.duplicated().any():
            raise ValueError('Reference comparison requires unique file names.')
        missing = set(reference.file_name) - set(frame.file_name)
        if missing:
            raise ValueError(f'Reference images missing: {sorted(missing)}')
        frame = frame.set_index('file_name').loc[reference.file_name].reset_index()
        if frame.sha256.tolist() != reference.sha256.tolist():
            raise ValueError('Reference image bytes differ; cannot compare experiments.')
    # There are no anatomical labels; constant presence keeps the existing
    # duplicate-aware species split objective well-defined.
    genus_mode = cfg["classifier"].get("target", "species") == "genus"
    if genus_mode:
        from .splits import genus_splits
        frame, excluded_genera = genus_splits(
            frame, cfg["split"]["fractions"], cfg["seed"],
            strategy=cfg["split"].get("genus_strategy", "three_way"),
            scope=cfg["split"].get("genus_scope", "min_three"),
            test_specimens=cfg["split"].get("genus_test_specimens"))
        score = None
        if reference is not None:
            if set(frame.file_name) != set(reference.file_name):
                raise ValueError('Genus scope differs from reference experiment.')
            reference_splits = reference.set_index('file_name')['split']
            frame['split'] = frame.file_name.map(reference_splits)
    else:
        presence = np.ones((len(frame), 1), dtype=int)
        frame["split"], score = balanced_splits(frame, presence, cfg["split"]["fractions"],
                                              cfg["seed"], cfg["split"]["balance_attempts"])
    out = fresh_directory(run_path(cfg, "data_audit" if audit_only else "dataset"))
    counts = frame.groupby(["species_id", "species_name", "split"]).size().unstack(fill_value=0)
    counts.reindex(columns=SPLITS, fill_value=0).to_csv(out / "species_by_split.csv")
    frame.to_csv(out / "manifest.csv", index=False)
    if genus_mode:
        excluded_genera.to_csv(out / "excluded_insufficient_specimens.csv", index=False)
        frame.groupby(["genus", "split"]).size().unstack(fill_value=0).reindex(
            columns=SPLITS, fill_value=0).to_csv(out / "genus_by_split.csv")
        frame.groupby(["genus", "split"]).specimen_id.nunique().unstack(fill_value=0).reindex(
            columns=SPLITS, fill_value=0).to_csv(out / "specimens_by_split.csv")
    report = {"mode": "dino", "source": str(raw), "available_images": len(frame),
              "species": int(frame.species_id.nunique()), "excluded_non_eutr_images": sum(excluded.values()),
              "excluded_non_eutr_species": dict(sorted(excluded.items())),
              "duplicate_images": int(len(frame) - frame.sha256.nunique()),
              "split_counts": {split: int((frame.split == split).sum()) for split in SPLITS},
              "requested_fractions": cfg["split"]["fractions"], "audit_only": audit_only,
              "balance_score": score, "anatomical_annotations": False,
              "limitation": "Exact duplicates share a split; distinct photos of one specimen may not."}
    if genus_mode:
        report.update(target="genus", genera=int(frame.genus.nunique()),
                      specimens=int(frame.specimen_id.nunique()),
                      excluded_insufficient_specimens_images=len(excluded_genera),
                      specimen_unit="species_id", balance_score=None,
                      genus_strategy=cfg["split"].get("genus_strategy", "three_way"),
                      genus_scope=cfg["split"].get("genus_scope", "min_three"),
                      train_only_genera=sorted(set(frame.loc[frame.split.eq("train"), "genus"]) -
                                                set(frame.loc[frame.split.eq("test"), "genus"])),
                      limitation="Specimen identity assumes one distinct physical piece per catalog code; confirm with collection owners.")
    write_json(out / "preparation_report.json", report)
    write_json(out / "config_snapshot.json", cfg)
    if not audit_only:
        write_json(out / "metadata.json", {"mode": "dino", "class_names": [],
                   "config_signature": dataset_signature(cfg),
                   "manifest_sha256": file_hash(out / "manifest.csv"),
                   "versions": runtime_versions()})
    print(f"DINO {'audit' if audit_only else 'dataset'}: {len(frame)} images, "
          f"{frame.species_id.nunique()} classes -> {out}")
    return report


def prepare(cfg, audit_only=False):
    """
    Executes the whole preparation of the dataset.
    """
    if cfg["data"].get("mode") == "dino":
        return prepare_dino(cfg, audit_only)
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
    genus_mode = cfg["classifier"].get("target", "species") == "genus"
    if genus_mode:
        from .splits import genus_splits
        frame["_source_index"] = np.arange(len(frame))
        frame, excluded_genera = genus_splits(
            frame, cfg["split"]["fractions"], cfg["seed"],
            strategy=cfg["split"].get("genus_strategy", "three_way"),
            scope=cfg["split"].get("genus_scope", "min_three"),
            test_specimens=cfg["split"].get("genus_test_specimens"))
        original_indices = frame.pop("_source_index").to_numpy(dtype=int)
        labels = [labels[i] for i in original_indices]
        presence = presence[original_indices]
        after = Counter(int(line.split(" ", 1)[0]) for group in labels for line in group)
        score = None
    else:
        frame["split"], score = balanced_splits(frame, presence, cfg["split"]["fractions"],
                                                 cfg["seed"], cfg["split"]["balance_attempts"])
    # Outputs are only created once data, labels, and splits have been validated.
    out = fresh_directory(run_path(cfg, "data_audit" if audit_only else "dataset"))
    counts = frame.groupby(["species_id", "species_name", "split"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=SPLITS, fill_value=0)
    counts.to_csv(out / "species_by_split.csv")
    if genus_mode:
        excluded_genera.drop(columns="_source_index", errors="ignore").to_csv(
            out / "excluded_insufficient_specimens.csv", index=False)
        frame.groupby(["genus", "split"]).size().unstack(fill_value=0).reindex(
            columns=SPLITS, fill_value=0).to_csv(out / "genus_by_split.csv")
        frame.groupby(["genus", "split"]).specimen_id.nunique().unstack(fill_value=0).reindex(
            columns=SPLITS, fill_value=0).to_csv(out / "specimens_by_split.csv")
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
    yolo_lists = {}
    if genus_mode and cfg["split"].get("genus_strategy", "three_way") == "train_test":
        # YOLO checkpoint validation uses only outer-train specimens. No outer
        # test image or specimen participates in training or checkpoint choice.
        frame["yolo_split"] = np.where(frame.split.eq("test"), "held_out_test", "train")
        rng = np.random.default_rng(cfg["seed"] + 1)
        for genus, group in frame.loc[frame.split.eq("train")].groupby("genus", sort=True):
            specimens = sorted(group.specimen_id.unique())
            if len(specimens) >= 2:
                validation_specimen = rng.choice(specimens)
                frame.loc[frame.specimen_id.eq(validation_specimen), "yolo_split"] = "val"
        if not frame.yolo_split.eq("val").any():
            raise ValueError("YOLO needs at least one validation specimen inside the classifier training split.")
        for split in ("train", "val"):
            path = out / f"yolo_{split}.txt"
            path.write_text("\n".join(frame.loc[frame.yolo_split.eq(split), "image_path"]) + "\n",
                            encoding="utf-8")
            yolo_lists[split] = path.name
    frame.to_csv(out / "manifest.csv", index=False)
    data_yaml = {"path": str(out.resolve()), "train": yolo_lists.get("train", "images/train"),
                 "val": yolo_lists.get("val", "images/val"),
                 "test": "images/test", "names": dict(enumerate(names))}
    (out / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8")
    absent = {split: [row["name"] for row in trait_rows if row[split] == 0]
              for split in SPLITS if frame.split.eq(split).any()}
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
    if genus_mode:
        report.update(target="genus", genera=int(frame.genus.nunique()),
                      specimens=int(frame.specimen_id.nunique()),
                      excluded_insufficient_specimens_images=len(excluded_genera),
                      specimen_unit="species_id",
                      genus_strategy=cfg["split"].get("genus_strategy", "three_way"),
                      genus_scope=cfg["split"].get("genus_scope", "min_three"),
                      yolo_internal_validation_specimens=(int(frame.loc[frame.yolo_split.eq("val"), "specimen_id"].nunique())
                          if yolo_lists else None),
                      limitation="Each catalog code is assumed to identify a distinct physical specimen; confirm with collection owners.")
    write_json(out / "preparation_report.json", report)
    write_json(out / "metadata.json", {"class_names": names, "coco_category_ids": [c["id"] for c in categories],
               "config_signature": dataset_signature(cfg), "coco_sha256": file_hash(coco_path),
               "eutr_source_sha256": file_hash(eutr_path) if eutr_path else None,
               "manifest_sha256": file_hash(out / "manifest.csv"), "versions": runtime_versions(),
               **{f"yolo_{split}.txt_sha256": file_hash(out / filename) for split, filename in yolo_lists.items()}})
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
