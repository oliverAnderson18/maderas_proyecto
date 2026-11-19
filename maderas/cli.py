"""One entry for all stages; heavy imports are done in demand."""

import argparse
import json
from pathlib import Path

from .common import load_config, run_path, runtime_versions, write_json


def main():
    """
    This function controls all the comands that are passed in the cli and calls the adequate module.
    1. Define the comands and options allowed
    2. Read whats written in the terminal
    3. Load config.yaml or config.local.yaml
    4. Executes the corresponding stage
    """
    parser = argparse.ArgumentParser(description="Clean pipeline YOLO11 + DINOv2 -> RF/SVM")
    parser.add_argument("command", choices=["doctor", "audit-data", "prepare", "prepare-external", "train-yolo", "extract", "train-classifiers", "calibrate-genus-rejection", "train-genus", "train-species-rejection", "analyze", "predict"])
    parser.add_argument("--input", type=Path, help="Flat folder of species-coded external photos (prepare-external)")
    parser.add_argument("--config", default="config.yaml", help="All paths are resolved relative to this YAML file.")
    parser.add_argument("--resume", action="store_true", help="Resumes exclusively train-yolo")
    parser.add_argument("--image", type=Path, help="New image for prediction")
    parser.add_argument("--rejection-mode", choices=("accuracy90", "reject90"),
                        help="Use a training-calibrated genus confidence mode for predict.")
    parser.add_argument("--output", type=Path, help="Ouput JSON for prediction")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.rejection_mode:
        if args.command != "predict" or cfg["classifier"].get("target") != "genus" or not cfg.get("genus_rejection", {}).get("enabled"):
            parser.error("--rejection-mode requires predict with genus rejection enabled.")
        cfg["genus_rejection_mode"] = args.rejection_mode
    if cfg["classifier"].get("target") == "genus" and args.command in ("train-genus", "train-species-rejection"):
        parser.error("Direct genus training uses train-classifiers; legacy species-centroid/rejection commands are disabled.")
    if args.resume and args.command != "train-yolo":
        parser.error("--resume only applies to train-yolo")
    if args.command == "doctor":
        import torch
        raw = Path(cfg["data"]["raw_dir"])
        required = (raw, cfg["data"]["species_map"]) if cfg["data"].get("mode") == "dino" else (
            raw, raw / cfg["data"]["images_dir"], raw / cfg["data"]["coco_file"])
        for path in map(Path, required):
            if not path.exists():
                raise FileNotFoundError(f"{path} does not exist")
        print(json.dumps({"raw_dir": str(raw), "run_dir": cfg["run_dir"], "cuda": torch.cuda.is_available(),
                          "versions": runtime_versions()}, indent=2, ensure_ascii=False))
    elif args.command in ("prepare", "audit-data"):
        """
        audit-data is an optional inspection step. It applies the same filtering
        and split assignment as prepare, but does not create the dataset images
        or YOLO label files. It saves reports so that excluded species, missing
        images, annotation filtering, and split distributions can be reviewed
        before building the dataset. Running prepare directly is sufficient
        to continue the pipeline.
        """
        from .prepare import prepare
        prepare(cfg, audit_only=args.command == "audit-data")
    elif args.command == "prepare-external":
        if not args.input or not args.output:
            parser.error("prepare-external requires --input and --output")
        from .prepare import prepare_external
        prepare_external(cfg, args.input, args.output)
    elif args.command == "train-yolo":
        if cfg["data"].get("mode") == "dino":
            parser.error("train-yolo is unavailable for data.mode: dino; run extract directly after prepare")
        from .segment import train_yolo
        train_yolo(cfg, args.resume)
    elif args.command == "extract":
        from .features import extract
        extract(cfg)
    elif args.command == "train-classifiers":
        from .classify import train_classifiers
        train_classifiers(cfg)
    elif args.command == "calibrate-genus-rejection":
        from .classify import calibrate_genus_rejection
        calibrate_genus_rejection(cfg)
    elif args.command == "train-genus":
        from .classify import train_genus
        train_genus(cfg)
    elif args.command == "train-species-rejection":
        from .classify import train_species_rejection
        train_species_rejection(cfg)
    elif args.command == "analyze":
        from .analyze import analyze
        analyze(cfg)
    elif args.command == "predict":
        if not args.image or not args.image.is_file():
            parser.error("predict requires --image with an existing image")
        from .predict import Predictor
        result = Predictor(cfg).predict(args.image)
        path = args.output or run_path(cfg, "predictions", args.image.stem + ".json")
        write_json(path, result)
        print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
