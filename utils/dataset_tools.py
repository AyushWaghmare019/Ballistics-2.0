"""Dataset preparation utilities.

The raw Roboflow export contains 5 class ids that all represent the same
physical object (a football).  Every label file is rewritten so that the
class id of every annotation becomes 0, and a fresh single-class data.yaml
is generated.  Fully automatic — no manual work.
"""
from pathlib import Path

import yaml
from tqdm import tqdm

from .logger import get_logger

log = get_logger("dataset")

SPLITS = ("train", "valid", "test")
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _label_dirs(root: Path, split: str) -> list[Path]:
    """Support both  split/labels/  (Roboflow) and flat  split/  layouts."""
    cands = [root / split / "labels", root / split]
    return [d for d in cands if d.is_dir()]


def merge_labels_to_single_class(dataset_root: str) -> dict:
    """Rewrite every YOLO txt annotation so class id == 0.

    Returns per-split statistics.  Idempotent: safe to run repeatedly.
    """
    root = Path(dataset_root)
    stats = {}
    for split in SPLITS:
        files, boxes, remapped = 0, 0, 0
        seen = set()
        for ldir in _label_dirs(root, split):
            txts = [p for p in ldir.rglob("*.txt")
                    if p.name != "classes.txt" and p not in seen]
            seen.update(txts)
            for txt in tqdm(txts, desc=f"merge {split}", leave=False):
                lines_out = []
                changed = False
                for line in txt.read_text(encoding="utf-8").splitlines():
                    parts = line.split()
                    if len(parts) < 5:            # skip malformed lines
                        continue
                    boxes += 1
                    if parts[0] != "0":
                        parts[0] = "0"
                        remapped += 1
                        changed = True
                    lines_out.append(" ".join(parts))
                if changed:
                    txt.write_text("\n".join(lines_out) + "\n", encoding="utf-8")
                files += 1
        stats[split] = {"label_files": files, "boxes": boxes, "remapped": remapped}
        log.info("%s: %d label files, %d boxes, %d ids remapped -> 0",
                 split, files, boxes, remapped)
    return stats


def generate_data_yaml(dataset_root: str, out_path: str,
                       class_name: str = "football") -> str:
    """Write a single-class data.yaml pointing at train/valid/test."""
    root = Path(dataset_root)

    def img_dir(split: str) -> str:
        d = root / split / "images"
        return str(d if d.is_dir() else root / split)

    data = {
        "path": str(root),
        "train": img_dir("train"),
        "val": img_dir("valid"),
        "test": img_dir("test"),
        "nc": 1,
        "names": [class_name],
    }
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)
    log.info("data.yaml written -> %s", out_path)
    return out_path


def validate_dataset(dataset_root: str) -> bool:
    """Check that images exist and every box is normalized & class 0."""
    root = Path(dataset_root)
    ok = True
    for split in SPLITS:
        sdir = root / split
        imgs = [p for p in sdir.rglob("*") if p.suffix.lower() in IMG_EXT]
        if not imgs:
            log.warning("%s: no images found (place dataset before training)", split)
            ok = split == "test" and ok  # test may legitimately be added later
            continue
        bad = 0
        for txt in sdir.rglob("*.txt"):
            if txt.name == "classes.txt":
                continue
            for line in txt.read_text(encoding="utf-8").splitlines():
                p = line.split()
                if len(p) < 5:
                    continue
                if p[0] != "0" or not all(0.0 <= float(v) <= 1.0 for v in p[1:5]):
                    bad += 1
        log.info("%s: %d images, %d invalid annotations", split, len(imgs), bad)
        ok = ok and bad == 0
    return ok
