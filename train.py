"""Fine-tune a COCO-pretrained YOLOv8s on TraCon and evaluate the test split."""
import argparse
import json
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default="yolov8s.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--freeze", type=int, default=10)
    parser.add_argument("--optimizer", default="auto")
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--name", default="train")
    parser.add_argument("--val-only-selection", action="store_true",
                        help="Train and select weights on validation without evaluating the test set")
    parser.add_argument("--device", default=None, help="cpu, mps or CUDA device index")
    args = parser.parse_args()
    device = args.device
    if device is None:
        device = "0" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    config = yaml.safe_load((ROOT / "data.yaml").read_text())
    for split in ("train", "val", "test"):
        config[split] = str(ROOT / config[split])
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    data = runs / "resolved_data.yaml"
    data.write_text(yaml.safe_dump(config))

    model = YOLO(args.weights)
    model.train(data=str(data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                device=device, workers=0, seed=42, project=str(runs), name=args.name,
                freeze=args.freeze, optimizer=args.optimizer, lr0=args.lr0,
                close_mosaic=5, plots=False, amp=False)
    weights = Path(model.trainer.best)
    if args.val_only_selection:
        print(f"Selected weights: {weights}")
        return
    metrics = YOLO(str(weights)).val(data=str(data), split="test", imgsz=args.imgsz,
                                    batch=args.batch, device=device, workers=0,
                                    project=str(runs), name="test", plots=False)
    report = {
        "mAP@50": float(metrics.box.map50),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "mAP@50:95": float(metrics.box.map),
        "weights": str(weights.relative_to(ROOT)),
    }
    (weights.parent.parent / "test_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
