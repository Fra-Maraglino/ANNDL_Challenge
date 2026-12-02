# Alien finder: a small CNN trained on the hand-checked rows scores every image; the top unchecked ones
# are shown for review and written back to find_aliens.csv. Same settings as clean_dataset.ipynb.

import os
import random
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import v2 as transforms
import torch.nn.functional as F


SEED = 72
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

BATCH_SIZE = 64
SIZE = 128
JOBS = 4  # parallel processes for processing images
LR = 1e-3  # learning rate
WD = 1e-2  # weight decay
EPOCHS = 50  # epochs
THRESHOLD = 0.75  # score above this = alien
FLAG_COLS = ["is_alien", "anomaly"]  # hand flags used by the notebook export
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root (scripts/ is one level down)
CSV_PATH = os.path.join(ROOT, "dataset_processed", "find_aliens.csv")

N_LABELED = 600  # rows 0..N_LABELED-1 were checked by hand (aliens AND non-aliens)
WRITE_BACK = False  # True only after filling not_alien / flags below by hand from the top-40 grid:
                    # the write-back marks every shown image not in not_alien as an alien in find_aliens.csv

# helper classes and functions

to_image = transforms.ToImage()


class AlienDataset(Dataset):
    # class to read the i-th image from the dataset, IDs is a list

    def __init__(self, ids, img_dir):
        self.ids, self.img_dir = list(ids), img_dir

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        img = Image.open(f"{self.img_dir}/{self.ids[i]}.png").convert("RGB")
        return to_image(img)


def load_images(ids, img_dir):
    # stack them as (N, 3, 256, 256)
    loader = DataLoader(  # feed the Dataset class
        AlienDataset(ids, img_dir), batch_size=BATCH_SIZE, num_workers=JOBS
    )
    return torch.cat(list(loader))


class AugmentedAlienDataset(Dataset):
    # random 90-degree rotation and flip per image

    def __init__(self, images, labels, augment=False):
        self.images, self.labels, self.augment = images, labels, augment

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        img = self.images[i]
        if self.augment:
            k = int(torch.randint(0, 4, (1,)))
            img = torch.rot90(img, k, dims=(1, 2))
            if torch.rand(1) < 0.5:
                img = torch.flip(img, dims=(2,))
        return img, self.labels[i]


class AlienFinder(nn.Module):
    def __init__(self):
        super().__init__()

        def block(c_in, c_out):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, kernel_size=5, padding=2),
                nn.BatchNorm2d(c_out),
                nn.ReLU(),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(
            block(3, 8), block(8, 16), block(16, 32), block(32, 32)
        )
        self.head = nn.Linear(32, 1)

    def forward(self, x):
        x = self.features(x)
        x = x.mean(dim=(2, 3))
        return self.head(x)


# load the dataset

train_df = pd.read_csv(CSV_PATH)
for col in FLAG_COLS:
    if col not in train_df.columns:
        train_df[col] = 0
print(train_df.head(10))

alien = train_df["is_alien"]
labels, counts = np.unique(alien, return_counts=True)
for label, count in zip(labels, counts):
    print(f"alien class {label}: {count} samples")


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"device: {device}")

X_raw = load_images(train_df["id"], os.path.join(ROOT, "dataset_original", "train"))
# labelled = checked by hand (first N_LABELED rows) + every alien found so far
train_mask = (train_df.index < N_LABELED) | (train_df["is_alien"] == 1)
train_mask = torch.from_numpy(train_mask.to_numpy().copy())
Y = torch.tensor(train_df["is_alien"].to_numpy(), dtype=torch.float32)

X = F.interpolate(X_raw.float() / 255, size=SIZE, mode="area")
ch_mean = X[train_mask].mean(dim=(0, 2, 3), keepdim=True)
ch_std = X[train_mask].std(dim=(0, 2, 3), keepdim=True)
X = (X - ch_mean) / ch_std

X_train, Y_train = X[train_mask], Y[train_mask]

train_loader = DataLoader(
    AugmentedAlienDataset(X_train, Y_train, augment=True),
    batch_size=BATCH_SIZE,
    shuffle=True,
)

model = AlienFinder().to(device)
print(model(torch.zeros(2, 3, SIZE, SIZE, device=device)).shape)  # sanity check: (2, 1)
print(sum(p.numel() for p in model.parameters()), "parameters")

pos_class_weight = (Y_train == 0).sum() / (
    Y_train == 1
).sum()  # needed for balancing the model
loss_fun = torch.nn.BCEWithLogitsLoss(pos_weight=pos_class_weight.to(device))
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)

for epoch in range(EPOCHS):
    model.train()
    total = 0.0

    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        loss = loss_fun(model(x).squeeze(1), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * len(x)
    if epoch % 5 == 0:
        print(f"epoch {epoch}: loss = {total / len(X_train):.4f}")

model.eval()
logits = []
with torch.no_grad():
    for start in range(0, len(X), BATCH_SIZE):
        logits.append(model(X[start : start + BATCH_SIZE].to(device)).squeeze(1).cpu())
train_df["score"] = torch.sigmoid(torch.cat(logits)).numpy()

already_done = (train_df.index < N_LABELED) | (train_df["is_alien"] == 1)
todo = train_df[~already_done].sort_values("score", ascending=False)

auto = todo[todo["score"] > THRESHOLD]
print(len(auto), "images above threshold")

edge = pd.concat(
    [
        todo[todo["score"] > THRESHOLD].nsmallest(16, "score"),  # weakest "aliens"
        todo[todo["score"] <= THRESHOLD].nlargest(
            16, "score"
        ),  # strongest "non-aliens"
    ]
)

fig, axes = plt.subplots(4, 8, figsize=(16, 8))
for ax, (pos, row) in zip(axes.flat, edge.iterrows()):
    ax.imshow(X_raw[pos].permute(1, 2, 0))
    ax.set_title(f"{row['id'][-5:]}  {row['score']:.2f}", fontsize=8)
for ax in axes.flat:
    ax.axis("off")
plt.tight_layout()
plt.show()

plt.hist(train_df["score"], bins=100, log=True)
plt.axvline(THRESHOLD, color="r")
plt.title("score of all images")
plt.show()

top = todo.head(40)
fig, axes = plt.subplots(5, 8, figsize=(16, 10))
for ax, (pos, row) in zip(axes.flat, top.iterrows()):
    ax.imshow(X_raw[pos].permute(1, 2, 0))
    ax.set_title(f"{row['id'][-5:]}  {row['score']:.2f}", fontsize=8)
for ax in axes.flat:
    ax.axis("off")
plt.tight_layout()
plt.show()

shown = top["id"]
not_alien = []  # ids in the grid that are NOT aliens
flags = {"anomaly": []}

train_df.loc[
    train_df["id"].isin(shown) & ~train_df["id"].isin(not_alien), "is_alien"
] = 1
for col, ids in flags.items():
    train_df.loc[train_df["id"].isin(ids), col] = 1
if WRITE_BACK:
    train_df.drop(columns="score").to_csv(CSV_PATH, index=False)
else:
    print(f"not written ({CSV_PATH} unchanged): set WRITE_BACK = True after reviewing the grid")
