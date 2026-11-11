"""Species-independent YOLO11-seg training."""

from pathlib import Path

from .common import dataset_metadata, file_hash, read_json, run_path, select_device, validate_prepared_files, write_json


def train_yolo(cfg, resume=False):
    """
    Trains or resumes YOLO11-seg.
    """
    from ultralytics import YOLO
    data_meta = dataset_metadata(cfg)
    validate_prepared_files(cfg)
    out = run_path(cfg, "yolo")
    settings = cfg["yolo"]
    snapshot = {"settings": settings, "seed": cfg["seed"], "manifest_sha256": data_meta["manifest_sha256"]}
    snapshot_path = run_path(cfg, "yolo_training_config.json")
    if resume:
        if not snapshot_path.is_file() or read_json(snapshot_path) != snapshot:
            raise ValueError("The resume configuration must match that of the original training.")
        last = out / "weights" / "last.pt"
        if not last.is_file():
            raise FileNotFoundError(f"No checkpoint found to resume: {last}")
        model = YOLO(str(last))
        model.train(resume=True)
    else:
        if out.exists():
            raise FileExistsError(f"{out} already exists. Use --resume or a new run_dir.")
        model = YOLO(settings["weights"])
        if model.task != "segment":
            raise ValueError("yolo.weights must correspond to segmentation (e.g., yolo11n-seg.pt).")
        write_json(snapshot_path, snapshot)
        model.train(data=str(run_path(cfg, "dataset", "data.yaml")),
                    project=str(Path(cfg["run_dir"])), name="yolo", exist_ok=False,
                    epochs=settings["epochs"], patience=settings["patience"],
                    imgsz=settings["imgsz"], batch=settings["batch"], workers=settings["workers"],
                    device=select_device(cfg), seed=cfg["seed"], amp=settings["amp"],
                    max_det=settings["max_det"], plots=True, save=True)
    best = out / "weights" / "best.pt"
    if not best.is_file():
        raise FileNotFoundError(f"Training did not produce {best}")
    internal_val = bool(data_meta.get("yolo_val.txt_sha256"))
    write_json(out / "provenance.json", {"best_weights": str(best), "sha256": file_hash(best),
               "manifest_sha256": data_meta["manifest_sha256"], "settings": settings,
               "selection": ("Checkpoint chosen on specimen-separated YOLO validation within the outer training split; test does not intervene."
                             if internal_val else "Checkpoint chosen by Ultralytics validation; test does not intervene.")})
    print(f"Segmentation model: {best}")


def trained_weights(cfg):
    """
    Verifies that the YOLO checkpoint belongs to the current experiment and returns the path to its validated best model.
    """
    data_meta = dataset_metadata(cfg)
    provenance_path = run_path(cfg, "yolo", "provenance.json")
    if not provenance_path.is_file():
        raise FileNotFoundError("Missing custom YOLO training for these splits: run train-yolo.")
    provenance = read_json(provenance_path)
    best = run_path(cfg, "yolo", "weights", "best.pt")
    if provenance["manifest_sha256"] != data_meta["manifest_sha256"] or file_hash(best) != provenance["sha256"]:
        raise ValueError("The checkpoint or splits do not correspond to this experiment.")
    return best
