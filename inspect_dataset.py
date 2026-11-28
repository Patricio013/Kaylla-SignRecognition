from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import median

PATTERN = re.compile(r"^(\d{3})_(\d{3})_(\d{3})\.mp4$", re.IGNORECASE)
FIELDS = ["path", "class_id", "signer_id", "repetition", "split", "frames", "fps", "width", "height", "duration_seconds"]


def inspect_dataset(dataset: Path, output: Path) -> dict:
    import cv2

    if not dataset.is_dir():
        raise ValueError(f"Dataset directory does not exist: {dataset}")
    rows, issues = [], []
    seen = set()
    videos = sorted(dataset.glob("*.mp4"))
    if not videos:
        raise ValueError("No MP4 videos found")
    for index, path in enumerate(videos, 1):
        match = PATTERN.fullmatch(path.name)
        if not match:
            issues.append({"file": path.name, "error": "Unexpected filename"})
            continue
        cls, signer, rep = map(int, match.groups())
        key = cls, signer, rep
        if key in seen or not (1 <= cls <= 64 and 1 <= signer <= 10 and 1 <= rep <= 5):
            issues.append({"file": path.name, "error": "Duplicate or invalid identifier"})
            continue
        seen.add(key)
        split = "train" if signer <= 7 else "validation" if signer == 8 else "test"
        cap = cv2.VideoCapture(str(path))
        try:
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if not cap.isOpened() or frames <= 0 or not math.isfinite(fps) or fps <= 0 or width <= 0 or height <= 0:
                raise ValueError("Invalid video metadata")
            if rep == 1:
                for frame in [0, frames // 2, max(0, frames - 2)]:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
                    ok, image = cap.read()
                    if not ok or image is None:
                        raise ValueError(f"Cannot decode sampled frame {frame}")
            rows.append(dict(zip(FIELDS, [path.relative_to(dataset).as_posix(), cls, signer, rep, split, frames, fps, width, height, frames / fps])))
        except ValueError as exc:
            issues.append({"file": path.name, "error": str(exc)})
        finally:
            cap.release()
        if index % 400 == 0:
            print(f"Inspected {index}/{len(videos)}", flush=True)
    expected = {(c, s, r) for c in range(1, 65) for s in range(1, 11) for r in range(1, 6)}
    missing = sorted(expected - seen)
    groups = {split: {r["signer_id"] for r in rows if r["split"] == split} for split in ["train", "validation", "test"]}
    assert not groups["train"] & groups["test"]
    assert not groups["train"] & groups["validation"]
    assert not groups["validation"] & groups["test"]
    output.mkdir(parents=True, exist_ok=True)
    for split in ["all", "train", "validation", "test"]:
        with (output / f"{split}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(r for r in rows if split == "all" or r["split"] == split)
    durations = [r["duration_seconds"] for r in rows]
    report = {
        "dataset_root": str(dataset.resolve()), "files_found": len(videos), "valid_metadata": len(rows),
        "classes": len({r["class_id"] for r in rows}),
        "split_counts": dict(Counter(r["split"] for r in rows)),
        "split_signer_ids": {k: sorted(v) for k, v in groups.items()},
        "per_class_split_counts": {split: dict(Counter(r["class_id"] for r in rows if r["split"] == split)) for split in groups},
        "resolutions": dict(Counter(f'{r["width"]}x{r["height"]}' for r in rows)),
        "fps": dict(Counter(str(round(r["fps"], 3)) for r in rows)),
        "duration_seconds": {"min": min(durations), "median": median(durations), "max": max(durations)} if durations else None,
        "missing_identifiers": missing, "issues": issues,
        "decode_check": "First, middle and near-final frames of repetition 1 for each signer and class; other videos checked for metadata only.",
        "source": "https://facundoq.github.io/datasets/lsa64/",
        "limitations": ["Fixed holdout by signer; not cross-validation.", "Signer 10 represents different people between the original recording sessions.", "Colored gloves differ from bare-hand app use; extraction and generalization must be measured.", "Test split must not be used to select model settings or confidence threshold."],
    }
    (output / "inspection.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ["files_found", "valid_metadata", "classes", "split_counts", "resolutions", "fps", "duration_seconds"]}, indent=2))
    if issues or missing:
        raise ValueError(f"Review inspection.json: {len(issues)} issues, {len(missing)} missing identifiers")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "data" / "manifests")
    args = parser.parse_args()
    inspect_dataset(args.dataset, args.output)
