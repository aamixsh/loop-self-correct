"""Summarize the paired, greedy continuations from scripts/loop_edit_rollout.py.

Run with the study environment from the research checkout. The download contains
one row per comparison. mean_prefix includes every prompt, up to its observed
length. mean_first_change counts from one and includes only pairs that diverged.
An earlier stop after an otherwise identical prefix counts as a difference.
"""

import csv
from pathlib import Path

import pandas as pd

from loop_steer.paths import run_dir


OUTPUT = Path(__file__).resolve().parents[1] / "artifacts/downloads/rollout-prefixes.csv"
MODELS = [
    ("Ouro", "Ouro-1.4B-Thinking", (4,)),
    ("Nanbeige", "Nanbeige4.2-3B", (2,)),
    ("Dory", "NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16", (2, 4)),
    ("Inkling", "TML-d24-varloop-research", (3, 5)),
    ("Qwen", "Qwen3-8B", (4,)),
]


def conditions(task, units):
    yield "none_repeat", "repeat", ""
    sizes = ("",) if task == "refusal" else ("0.7", "1")
    for size in sizes:
        intervention = "ablate" if task == "refusal" else f"kick{size}"
        for unit in range(1, units + 1):
            yield f"{intervention}_u{unit}", str(unit), size
        yield f"{intervention}_all", "all", size


def summarize(model, directory, units, task):
    path = run_dir(directory) / "analysis/loop_rollout" / f"{task}_loops{units}.parquet"
    data = pd.read_parquet(path, columns=["cond", "prompt", "gen_ids", "n_gen", "same_prefix", "first_diff"])
    comparisons = list(conditions(task, units))
    expected = {"none", *(name for name, _, _ in comparisons)}
    if set(data.cond) != expected or data.duplicated(["cond", "prompt"]).any():
        raise ValueError(f"Missing, duplicate or unexpected conditions in {path}")
    clean = data[data.cond == "none"].set_index("prompt").gen_ids
    n = 487 if task == "refusal" else 100
    if set(clean.index) != set(range(n)):
        raise ValueError(f"Incomplete reference sample in {path}")

    for name, edit, size in comparisons:
        group = data[data.cond == name]
        if set(group.prompt) != set(clean.index):
            raise ValueError(f"Unpaired prompts for {name} in {path}")
        prefixes = []
        changes = []
        for row in group.itertuples():
            reference = clean.at[row.prompt]
            edited = row.gen_ids
            shorter = min(len(reference), len(edited))
            prefix = next((i for i, (a, b) in enumerate(zip(reference, edited)) if a != b), shorter)
            changed = prefix < shorter or len(edited) != len(reference)
            if not (0 < len(reference) <= 100 and 0 < len(edited) <= 100
                    and row.n_gen == len(edited) and row.same_prefix == prefix
                    and (row.first_diff == prefix if changed else pd.isna(row.first_diff))):
                raise ValueError(f"Token IDs disagree with saved metrics for {name}, prompt {row.prompt} in {path}")
            prefixes.append(prefix)
            if changed:
                changes.append(prefix + 1)

        yield dict(model=model, units=units, task=task, kick_size=size, edit=edit,
                   n=n, changed=len(changes), mean_prefix=f"{sum(prefixes) / n:.6f}",
                   mean_first_change=f"{sum(changes) / len(changes):.6f}" if changes else "",
                   changed_by_10=sum(p <= 10 for p in changes),
                   changed_by_25=sum(p <= 25 for p in changes),
                   changed_by_50=sum(p <= 50 for p in changes))


if __name__ == "__main__":
    rows = [row for model, directory, depths in MODELS for units in depths
            for task in ("refusal", "math") for row in summarize(model, directory, units, task)]
    with OUTPUT.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
