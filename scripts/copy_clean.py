"""Copy the clean train images to dataset_processed/train/ and write dataset_processed/train.csv.

Input:
- dataset_processed/cleaning.csv (written by clean_dataset.ipynb): id + flag columns;
  an image passes when every column after the id is 0
- dataset_original/train.csv: the labels
- dataset_processed/label_review.csv (optional, label chooser of the notebook): id -> chosen label,
  overrides the original one (-1 = drop, already flagged as anomaly in cleaning.csv)
Images are copied from dataset_original/train/ (never modified). train/ is emptied first, so the
folder always matches cleaning.csv.

Run:  python scripts/copy_clean.py
"""
import os
import shutil

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root (scripts/ is one level down)
ORIG_DIR = os.path.join(ROOT, "dataset_original")
OUT_DIR = os.path.join(ROOT, "dataset_processed")
IMG_DIR = f"{OUT_DIR}/train"
LABEL_CSV = f"{OUT_DIR}/label_review.csv"


def main():
    flags = pd.read_csv(f"{OUT_DIR}/cleaning.csv")
    labels = pd.read_csv(f"{ORIG_DIR}/train.csv")
    if os.path.exists(LABEL_CSV):
        fixes = pd.read_csv(LABEL_CSV)
        fixes = dict(zip(fixes["id"], fixes["label"].astype(int)))
        labels["label"] = labels["id"].map(fixes).fillna(labels["label"]).astype(int)

    passing = flags[(flags.drop(columns="id") == 0).all(axis=1)]
    train = labels[labels["id"].isin(passing["id"])]
    assert len(train) == len(passing), "some passing ids have no label"
    assert (train["label"] >= 0).all(), "a passing image has the 'drop' label (-1): re-run the notebook export"

    shutil.rmtree(IMG_DIR, ignore_errors=True)
    os.makedirs(IMG_DIR)
    for img_id in passing["id"]:
        shutil.copyfile(f"{ORIG_DIR}/train/{img_id}.png", f"{IMG_DIR}/{img_id}.png")
    train.to_csv(f"{OUT_DIR}/train.csv", index=False)

    print(f"copied {len(passing)} / {len(flags)} images -> {IMG_DIR}")
    print("dropped per column (an image can be in several):",
          (flags.drop(columns="id") > 0).sum().to_dict())
    print("class counts:", train["label"].value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
