"""Copy the train set chosen by clean_dataset.ipynb to dataset_processed/train/.

Input:  dataset_processed/labels.csv (notebook, section 12): id, label of every image to train on
        images from dataset_original/train/ (never modified)
Output: dataset_processed/train/, emptied first so it always matches labels.csv
The training reads dataset_processed/labels.csv + train/.

Run:  python scripts/copy_clean.py
"""
import os
import shutil

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root (scripts/ is one level down)
ORIG_DIR = os.path.join(ROOT, "dataset_original")
OUT_DIR = os.path.join(ROOT, "dataset_processed")
IMG_DIR = f"{OUT_DIR}/train"
LABELS_CSV = f"{OUT_DIR}/labels.csv"


def main():
    labels = pd.read_csv(LABELS_CSV)
    assert labels["id"].is_unique, "an id appears twice in labels.csv: re-run the notebook export"
    assert (labels["label"] >= 0).all(), "a 'drop' label (-1) in labels.csv: re-run the notebook export"

    shutil.rmtree(IMG_DIR, ignore_errors=True)
    os.makedirs(IMG_DIR)
    for img_id in labels["id"]:
        shutil.copyfile(f"{ORIG_DIR}/train/{img_id}.png", f"{IMG_DIR}/{img_id}.png")

    print(f"copied {len(labels)} images -> {IMG_DIR}")
    print("class counts:", labels["label"].value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
