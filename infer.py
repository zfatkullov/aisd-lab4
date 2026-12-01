"""Run cone detection on an image, image directory, or video."""
import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("--weights", type=Path, default=ROOT / "best.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.457)
    parser.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", type=Path, default=ROOT / "predictions")
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error(f"Weights not found: {args.weights}")
    output = args.output.resolve()
    model = YOLO(str(args.weights))
    for _ in model.predict(source=args.source, imgsz=args.imgsz, conf=args.conf,
                           device=args.device, augment=args.augment, save=True, stream=True,
                           project=str(output.parent), name=output.name, exist_ok=True):
        pass
    print(f"Predictions saved to {output}")


if __name__ == "__main__":
    main()
