"""
Real integration test, on CPU and a single process, with synthetic images. 
Trains a few native PyTorch updates (does not exercise the full Ultralytics Trainer), 
saves/reloads YOLO, runs real DINOv2, and walks through the tabular stages.
Not a scientific accuracy measurement.
"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from test_pipeline import fixture


def main():
    import numpy as np
    import torch
    from PIL import Image
    from ultralytics import YOLO
    from ultralytics.nn.tasks import SegmentationModel
    from ultralytics.cfg import get_cfg
    from maderas.common import dataset_metadata, file_hash, manifest, write_json
    from maderas.prepare import prepare
    from maderas.features import extract
    from maderas.classify import train_classifiers
    from maderas.analyze import analyze
    from maderas.predict import Predictor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, default=ROOT / "artifacts/smoke_models")
    parser.add_argument("--dino-repo", default="facebookresearch/dinov2:main")
    args = parser.parse_args()
    if args.workdir.exists():
        raise FileExistsError("The test directory must be brand new.")
    cfg = fixture(args.workdir.resolve())
    cfg["yolo"]["weights"] = "yolo11n-seg.yaml"
    cfg["dino"]["repo"] = args.dino_repo
    torch.set_num_threads(2)
    torch.manual_seed(cfg["seed"])
    prepare(cfg)
    frame = manifest(cfg)
    meta = dataset_metadata(cfg)
    net = SegmentationModel("yolo11n-seg.yaml", nc=len(meta["class_names"]), verbose=False)
    net.names = dict(enumerate(meta["class_names"]))
    net.args = get_cfg()
    net.args.task = "segment"
    net.task = "segment"
    net.train()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001)
    train = frame[frame.split == "train"]
    losses = []
    for start in range(0, len(train), 2):
        rows = train.iloc[start:start+2]
        images = [np.asarray(Image.open(row.image_path).convert("RGB")).copy() for row in rows.itertuples()]
        classes = [int(Path(row.label_path).read_text().split()[0]) for row in rows.itertuples()]
        batch_size = len(images)
        masks = torch.zeros(batch_size, 16, 16)
        masks[:, 4:12, 4:12] = 1
        batch = {"img": torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float()/255,
                 "batch_idx": torch.arange(batch_size).float(),
                 "cls": torch.tensor(classes).float()[:, None],
                 "bboxes": torch.tensor([[.5, .5, .5, .5]]*batch_size), "masks": masks}
        optimizer.zero_grad()
        loss, _ = net(batch)
        loss = loss.sum()
        assert torch.isfinite(loss), "Non-finite loss"
        loss.backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters())
        optimizer.step()
        losses.append(float(loss.detach()))
    wrapper = YOLO("yolo11n-seg.yaml")
    wrapper.model = net.eval()
    wrapper.ckpt = {"train_args": vars(net.args)}
    weights = Path(cfg["run_dir"]) / "yolo/weights/best.pt"
    weights.parent.mkdir(parents=True)
    wrapper.save(str(weights))
    write_json(weights.parent.parent / "provenance.json", {
        "manifest_sha256": meta["manifest_sha256"], "sha256": file_hash(weights),
        "training": "Synthetic test: manual PyTorch updates, no Ultralytics Trainer."})
    extract(cfg)
    result = train_classifiers(cfg)
    analyze(cfg)
    prediction = Predictor(cfg).predict(train.iloc[0].image_path)
    write_json(Path(cfg["run_dir"]) / "smoke_result.json", {
        "yolo_losses": losses, "test_metrics_synthetic": result, "prediction": prediction,
        "scope": "Real component integration; does not measure actual quality nor test the full Trainer."})
    print("OK: YOLO forward/backward, checkpoint, DINOv2, RF/SVM, analysis and inference.")


if __name__ == "__main__":
    main()
