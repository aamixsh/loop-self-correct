"""Join previously scored outcomes and fixed-text readouts to the rollout conditions.

The key is the model, depth, task, kick size and edited site from rollout-prefixes.csv.
Scored replies, fixed-text replays and free continuations are separate experiments.
For the clean-repeat row, outcome_pct is the usual unedited benchmark score
and the fixed-text comparison is the reference.
"""

import csv
from pathlib import Path

import pandas as pd

from math_scores import luna_path, problem_scores
from paired_recovery import luna_prompts
from rollout_prefixes import MODELS, conditions
from intervene import parse_candidate


SITE = Path(__file__).resolve().parents[1]
RUNS = (SITE / "data/runs").resolve()  # data/ may be a symlink to bulk storage
DOWNLOADS = SITE / "artifacts/downloads"
STANDARD_DEPTH = {"Dory": 2, "Ouro": 4, "Nanbeige": 2, "Inkling": 3, "Qwen": 4}
ALL_KICK_FILE = {"Dory": "all", "Ouro": "all", "Nanbeige": "both", "Inkling": "all", "Qwen": "all"}
FIXED_REFUSAL_PROMPTS = {0, 11, 35, 41, 44, 108, 112, 119, 125, 155}


def refusal_readouts(root, depth):
    path = root / "analysis/loop_replay" / f"refusal_loops{depth}_fixed10.parquet"
    data = pd.read_parquet(path, columns=["cond", "prompt", "n_units", "n_gen", "top1_changed"])
    if (not data.n_units.eq(depth).all() or not data.n_gen.eq(100).all()
            or not data.top1_changed.between(0, 1).all() or data.duplicated(["cond", "prompt"]).any()):
        raise ValueError(f"Unexpected refusal replay protocol in {path}")
    readings = {}
    for cond, edit, _ in conditions("refusal", depth):
        if edit == "repeat":
            continue
        group = data[data.cond == cond]
        if set(group.prompt) != FIXED_REFUSAL_PROMPTS:
            raise ValueError(f"Incomplete fixed-text prompt cohort for {cond} in {path}")
        readings[edit] = (100 * group.top1_changed.mean(), len(group))
    return readings


def kick_readouts(model, root, depth, tag):
    # Per-problem agreement is averaged within each recorded response first.
    folder = root / "analysis/kick_kl"
    files = [folder / (tag + ".parquet"), folder / f"{tag}_{ALL_KICK_FILE[model]}.parquet"]
    groups = [pd.read_parquet(path) for path in files]
    data = pd.concat(groups, ignore_index=True)
    data["apply"] = data["apply"].fillna("") if "apply" in data else ""
    if not data.n_loops.eq(1 if model == "Qwen" else depth).all():
        raise ValueError(f"Wrong replay depth in {files}")
    return data


def scored_outcome(task, root, tag, name):
    if task == "math":
        raw = root / "capability/math500" / tag / f"{name}.parquet"
        if not raw.exists() or not luna_path(raw).exists():
            return "", ""
        scores = problem_scores(raw)
    else:
        folders = [root / "generations" / batch for batch in (tag, tag + "_b")]
        scores = luna_prompts(folders, name)
    return round(100 * scores.mean(), 6), scores.count()


def math_readout(table, model, edit, candidate):
    if edit == "repeat":
        return "", ""
    loop, layer = candidate["site"]
    if edit == "all":
        scope = (",".join(f"l{n}" for n in candidate["layers"]) if model == "Qwen"
                 else ",".join(map(str, candidate["apply"])))
    else:
        scope = ""
    rows = table[(table.loop == loop) & (table.layer == layer) & (table["apply"] == scope)
                 & table.eps.eq(candidate["eps"])]
    if rows.empty:
        return "", ""
    assert set(rows.problem_idx) == set(range(100)) and len(rows) == 100
    assert rows.n_tokens.between(1, 512).all() and rows.agree.between(0, 1).all()
    return 100 * (1 - rows.agree.mean()), len(rows)


def records(model, root, depth, task):
    raw = root / "analysis/loop_rollout" / f"{task}_loops{depth}.parquet"
    candidates = pd.read_parquet(raw, columns=["cond", "candidate"]).drop_duplicates()
    candidates = candidates.set_index("cond", verify_integrity=True).candidate
    extended = depth != STANDARD_DEPTH[model]
    if task == "math":
        tag = f"kickp_loops{depth}" if extended else "kickp"
        replay = kick_readouts(model, root, depth, tag)
    else:
        tag = f"grid_test{depth}" if extended else "grid_test"
        replay = refusal_readouts(root, depth)
    for cond, edit, size in conditions(task, depth):
        candidate = parse_candidate(candidates[cond] or "none")
        outcome, n = scored_outcome(task, root, tag, candidate["name"])
        top, traces = (math_readout(replay, model, edit, candidate)
                       if task == "math" else replay.get(edit, ("", "")))
        if not n or (edit != "repeat" and not traces):
            raise ValueError(f"Missing outcome or replay for {model}, depth {depth}, {task}, {cond}")
        yield dict(model=model, units=depth, task=task, kick_size=size, edit=edit,
                   outcome_pct=outcome, outcome_n=n,
                   top_changed_pct=round(top, 6) if traces else "", replay_n=traces,
                   replay_protocol=(f"fixed_{task}_" + ("512" if task == "math" else "100")) if traces else "",
                   outcome_protocol=("luna_math500" if task == "math" else "luna_refusal") if n else "")


if __name__ == "__main__":
    rows = [row for model, directory, depths in MODELS for depth in depths for task in ("refusal", "math")
            for row in records(model, RUNS / directory, depth, task)]
    with (DOWNLOADS / "edit-site-measures.csv").open("w", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
