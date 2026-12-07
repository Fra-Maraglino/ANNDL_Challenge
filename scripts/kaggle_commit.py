import argparse
import json
import subprocess
from pathlib import Path
import datetime
import pytz
import torch

parser = argparse.ArgumentParser(description="Submit a prediction CSV to Kaggle.")
parser.add_argument("submission", type=Path, help="path to submission.csv")
args = parser.parse_args()

submission = args.submission.expanduser().resolve()
if not submission.is_file():
    parser.error(f"Submission file not found: {submission}")

config_path = next(
    (parent / "config.json" for parent in submission.parents if (parent / "config.json").is_file()),
    None,
)
if config_path is None:
    parser.error(f"Could not find config.json in the submission folder or its parent folders: {submission}")
with config_path.open(encoding="utf-8") as f:
    run_info = json.load(f)
config = run_info.get("config", run_info)
if not isinstance(config, dict):
    parser.error(f"Invalid experiment config in {config_path}")

local_tz = pytz.timezone('Europe/Rome')
now_local = datetime.datetime.now(local_tz)
timestamp = now_local.strftime("%H:%M:%S %d-%m-%Y")


device_type = 'cuda' if torch.cuda.is_available() else 'cpu'

model_name = config.get("backbone")
if model_name is None:
    channels = config.get("channels")
    model_name = "GalaxyCNN" if channels is None else f"GalaxyCNN {channels}"
    weights_name = "from scratch"
else:
    model_name, _, weights_name = str(model_name).partition(".")
    weights_name = weights_name or "-"

rows = [
    ("Device", device_type),
    ("Model", model_name),
    ("Weights", weights_name),
    ("Pretrained", config.get("pretrained", "-")),
    ("Epochs", config.get("epochs", "-")),
    ("Batch size", config.get("batch_size", "-")),
    ("Learning rate", config.get("lr", "-")),
    ("Scheduler", config.get("scheduler", "-")),
    ("TTA", config.get("tta", "-")),
]
rows = [(label, str(value)[:23]) for label, value in rows]
table = (
    f"+---------------------+-------------------------+\n"
    f"|           EXPERIMENT INFORMATION              |\n"
    f"+---------------------+-------------------------+\n"
    + "\n".join(f"| {label:<19} | {value:<23} |" for label, value in rows)
    + "\n+---------------------+-------------------------+"
)

message = f"Auto submission at {timestamp} | " + "; ".join(
    f"{label}: {value}" for label, value in rows
)
print(f"Started submission to Kaggle at: {timestamp}")
print(f"Experiment config: {config_path}")
print(f"\n{table}\n")
print(f"Kaggle message:\n{message}\n")

# Exec submission command
# (Make sure to be logged in kaggle with [kaggle auth login] CLI command) 
subprocess.run(
    [
        "kaggle",
        "competitions",
        "submit",
        "-c",
        "an2dl2627",
        "-f",
        str(submission),
        "-m",
        message,
    ],
    check=True,
)
