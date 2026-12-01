"""Build the two copy-ablation figures from saved fixed-trace measurements.

Dory uses adjacent attention and MLP input pairs, relative to the clean mean over
loops three and four. Inkling uses each shared layer's input, relative to the
clean value at the sixth shared layer of its final loop (zero-based layer 11).
Each token window has its own denominator.
"""
import json
from pathlib import Path

import pandas as pd


SITE = Path(__file__).resolve().parents[1]
RUNS = (SITE / "data/runs").resolve()  # data/ may be a symlink to bulk storage
OUT = SITE / "artifacts/data/input-copy-profiles.json"


def get_profile(frame, loss, name, reference, read_sites):
    y = frame.query("condition == @name").sort_values(["loop", "layer"])
    assert len(y) == len(reference)
    separation = y.sep.to_numpy()
    return {
        "condition": name,
        "separation": [round(float(v), 9) for v in separation],
        "signal_pct": round(100 * separation[read_sites].mean() / reference[read_sites].mean(), 3),
        "next_token_loss": round(float(loss.loc[name]), 4),
    }


def next_token_loss(frame):
    return frame.set_index("condition")[["mean_ref", "mean_com"]].mean(axis=1)


def dory():
    folder = RUNS / "NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16/analysis"
    sources = [folder / f"dory_reinject{s}.csv" for s in ("", "_u", "_standard_zero")]
    raw = pd.concat([pd.read_csv(path) for path in sources]).drop_duplicates(
        ["condition", "kind", "window", "dir", "loop", "layer", "what"]
    )
    selected = {
        "clean": "clean", "usual": "abl12",
        "zeroCore": "abl12+uproj34", "zeroPrelude": "abl12+proj34", "zeroRandom": "abl12+rand34",
        "meanPrelude": "abl12+mean34", "direction": "abl12+umean34",
        "random": "abl12+rmean34", "whole": "abl12+drop34",
    }
    layers = raw.query("kind == 'layer' and window == 'cot' and dir == 'u' and 16 <= layer < 56").copy()
    layers = layers[layers.condition.isin(selected.values())]
    assert len(layers) == len(selected) * 4 * 40
    layers["layer"] = (layers.layer - 16) // 2 + 1
    pairs = layers.groupby(["condition", "loop", "layer"], as_index=False).sep.mean()
    clean = pairs.query("condition == 'clean'").sort_values(["loop", "layer"])
    reference = clean.sep.to_numpy()
    read_sites = clean.loop.to_numpy() >= 3
    loss = next_token_loss(raw.query("kind == 'nll'"))
    profiles = {key: get_profile(pairs, loss, condition, reference, read_sites)
                for key, condition in selected.items()}
    return {"source_files": [str(p.relative_to(RUNS)) for p in sources],
            "normalizer": "mean clean separation in loops 3 and 4",
            "unit": "attention/MLP input pair", "windows": {"reasoning": {
                "reference_separation": float(reference[read_sites].mean()), "runs": profiles}}}


def inkling(depth):
    filename, early, late = {
        3: ("inkling_rebuild_reinject.csv", "abl12", "3"),
        5: ("inkling_rebuild_reinject_loops5.csv", "abl123", "45"),
    }[depth]
    path = RUNS / "TML-d24-varloop-research/analysis" / filename
    sources = [path]
    selected = {"clean": "clean", "usual": early, "direction": f"{early}+umean{late}",
                "random": f"{early}+rmean{late}", "whole": f"{early}+flat{late}"}
    if depth == 5:
        sources.append(path.with_name("inkling_rebuild_standard_zero_loops5.csv"))
        selected.update(zeroCore=f"{early}+uproj{late}", zeroRandom=f"{early}+rand{late}")
    raw = pd.concat([pd.read_csv(source) for source in sources], ignore_index=True)
    loss = next_token_loss(raw.query("window == 'nll'"))
    windows = {}
    for label, window in [("instruction", "eoi"), ("reasoning", "cot")]:
        layers = raw.query("window == @window and dir == 'u' and 6 <= layer < 18")
        layers = layers[layers.condition.isin(selected.values())]
        assert len(layers) == len(selected) * depth * 12
        clean = layers.query("condition == 'clean'").sort_values(["loop", "layer"])
        reference = clean.sep.to_numpy()
        read_sites = (clean.loop.to_numpy() == depth - 1) & (clean.layer.to_numpy() == 11)
        assert read_sites.sum() == 1
        profiles = {key: get_profile(layers, loss, condition, reference, read_sites)
                    for key, condition in selected.items()}
        windows[label] = {"reference_separation": float(reference[read_sites][0]), "runs": profiles}
    return {"source_files": [str(source.relative_to(RUNS)) for source in sources],
            "normalizer": f"clean separation at the input to the sixth shared layer of loop {depth}",
            "unit": "shared layer input", "windows": windows}


if __name__ == "__main__":
    data = {"dory": dory(), "inkling": inkling(3), "inkling5": inkling(5)}
    OUT.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    download = {key: {k: v for k, v in profile.items() if k != "source_files"} for key, profile in data.items()}
    (SITE / "artifacts/downloads" / OUT.name).write_text(json.dumps(download, separators=(",", ":")) + "\n")
