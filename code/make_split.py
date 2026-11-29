"""Write the one train/test split shared by the model and behavioral notebooks.

Run this file once from the project root. Both notebooks only read
``results/model/split.csv``. They must not call ``write_split`` again.

The 1,200 images are split 600/600. Each of the eight class-by-category
folders has 150 images, and each folder contributes 75 training images and
75 test images. The permutation uses a fixed NumPy seed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
TRAIN_PER_FOLDER = 75

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_ROOT = PROJECT_ROOT / "data" / "images"
SPLIT_PATH = PROJECT_ROOT / "results" / "model" / "split.csv"

# Dataset folder names mapped to the labels used in the report.
FOLDERS = {
    ("Targets", "Heads"): ("Animal", "Head"),
    ("Targets", "CloseBody"): ("Animal", "Near-Body"),
    ("Targets", "MediumBody"): ("Animal", "Middle-Body"),
    ("Targets", "FarBody"): ("Animal", "Far-Body"),
    ("Distractors", "Heads"): ("Non-Animal", "Head"),
    ("Distractors", "CloseBody"): ("Non-Animal", "Near-Body"),
    ("Distractors", "MediumBody"): ("Non-Animal", "Middle-Body"),
    ("Distractors", "FarBody"): ("Non-Animal", "Far-Body"),
}


def image_inventory(image_root: Path = IMAGE_ROOT) -> pd.DataFrame:
    """List every stimulus with its report class and category."""
    rows: list[dict[str, str]] = []
    for (group, folder), (label, category) in sorted(FOLDERS.items()):
        folder_path = image_root / group / folder
        files = sorted(
            path
            for path in folder_path.iterdir()
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"}
        )
        if len(files) != 150:
            raise RuntimeError(f"{folder_path} has {len(files)} images; expected 150")
        for path in files:
            rows.append(
                {
                    "filename": path.relative_to(image_root).as_posix(),
                    "class": label,
                    "category": category,
                }
            )
    inventory = pd.DataFrame(rows)
    if inventory["filename"].duplicated().any():
        raise RuntimeError("image filenames are not unique")
    return inventory


def write_split(inventory: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Assign each image to train or test without putting any image in both."""
    rng = np.random.default_rng(seed)
    parts: list[pd.DataFrame] = []
    for (_, _), group in inventory.groupby(["class", "category"], sort=True):
        group = group.sort_values("filename").reset_index(drop=True)
        if len(group) != 150:
            raise RuntimeError(
                f"{group['class'].iloc[0]} / {group['category'].iloc[0]} "
                f"has {len(group)} images; expected 150"
            )
        order = rng.permutation(len(group))
        assigned = group.iloc[order].copy()
        subset = np.array(["test"] * len(assigned), dtype=object)
        subset[:TRAIN_PER_FOLDER] = "train"
        assigned["subset"] = subset
        parts.append(assigned)
    split = pd.concat(parts, ignore_index=True)
    split = split.sort_values(
        ["subset", "class", "category", "filename"]
    ).reset_index(drop=True)
    return split[["filename", "class", "category", "subset"]]


def main() -> None:
    split = write_split(image_inventory())
    if set(split["subset"]) != {"train", "test"}:
        raise RuntimeError("split is missing a subset")
    if split["filename"].duplicated().any():
        raise RuntimeError("a filename was assigned twice")
    train = set(split.loc[split["subset"].eq("train"), "filename"])
    test = set(split.loc[split["subset"].eq("test"), "filename"])
    if train & test:
        raise RuntimeError("train and test filenames overlap")
    if len(train) != 600 or len(test) != 600:
        raise RuntimeError(f"expected 600/600, got {len(train)}/{len(test)}")
    SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    split.to_csv(SPLIT_PATH, index=False)
    print(f"wrote {len(split)} rows to {SPLIT_PATH}")


if __name__ == "__main__":
    main()
