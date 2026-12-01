"""Select 150 unique annotated images from the original TraCon splits."""
import argparse
import hashlib
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
SPLIT_SIZES = {"test": 20, "val": 20, "train": 110}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Path to TraCon_dataset")
    args = parser.parse_args()
    destination = ROOT / "dataset"
    if destination.exists():
        parser.error(f"{destination} already exists")

    with TemporaryDirectory(prefix=".prepare-", dir=ROOT) as temp:
        staging = Path(temp) / "dataset"
        build_dataset(args.source, staging)
        staging.rename(destination)


def build_dataset(source, destination):
    rng = random.Random(42)
    seen = set()
    earlier_splits = []
    for split, count in SPLIT_SIZES.items():
        images = sorted((source / "images" / split).iterdir())
        rng.shuffle(images)
        current = []
        current_hashes = []
        for image in images:
            label = source / "labels" / split / f"{image.stem}.txt"
            if image.suffix.lower() not in {".jpg", ".jpeg", ".png"} or not label.is_file():
                continue
            rows = [line.split() for line in label.read_text().splitlines() if line.strip()]
            if not rows or any(len(row) != 5 or row[0] != "0" for row in rows):
                continue
            coordinates = [tuple(map(float, row[1:])) for row in rows]
            if any(not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1)
                   for x, y, w, h in coordinates):
                continue
            contents = image.read_bytes()
            if image.suffix.lower() in {".jpg", ".jpeg"} and not contents.endswith(b"\xff\xd9"):
                continue
            digest = hashlib.sha256(contents).digest()
            if digest in seen:
                continue
            with Image.open(image) as original:
                pixels = ImageOps.exif_transpose(original).convert("L").resize((9, 8))
                values = list(pixels.get_flattened_data())
            visual_hash = sum(
                (values[9 * y + x] > values[9 * y + x + 1]) << (8 * y + x)
                for y in range(8) for x in range(8)
            )
            if any((visual_hash ^ other).bit_count() <= 5 for other in earlier_splits):
                continue
            current.append((image, label))
            current_hashes.append(visual_hash)
            seen.add(digest)
            if len(current) == count:
                break
        if len(current) != count:
            raise ValueError(f"{split}: only {len(current)} usable images")
        for kind in ("images", "labels"):
            (destination / kind / split).mkdir(parents=True)
        for image, label in current:
            shutil.copyfile(image, destination / "images" / split / image.name)
            shutil.copyfile(label, destination / "labels" / split / label.name)
        earlier_splits.extend(current_hashes)
        print(f"{split}: {count} images")


if __name__ == "__main__":
    main()
