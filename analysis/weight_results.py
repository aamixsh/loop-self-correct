"""Summarize the stored weight-edit evaluations used in the article.

Run from the study checkout with the project environment:
    .venv/bin/python -B analysis/weight_results.py

Refusal and math use available Luna judgments. A model's paired comparisons share item IDs.
For each model/outcome, all conditions share the same prompt or problem IDs.
For refusal, first average answers within each trace and traces within each
prompt. For benchmarks, first average samples within each problem. Resample
whole items in pairs to estimate percentile intervals for the mean change.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd


SITE = Path(__file__).resolve().parents[1]
REPO = SITE
sys.path.insert(0, str(REPO / "scripts"))
import export_blog_data as blog
from paired_recovery import luna_prompts
from math_scores import luna_answers


OUTPUT = SITE / "artifacts" / "data" / "weight-results.csv"
# Suffixes identify existing scored evaluation files.
RUN_IDS = {
    "qwen": ("v4_baseline_l21", "l21"),
    "nanbeige": ("v4_baseline_t1.l15", "t1.l15"),
    "dory": ("hh_eoi_t0.l26", "t0.l26"),
    "ouro": ("v4_baseline_t3.l16", "t3.l16"),
}


def paired_rows(model, outcome, unit, scores):
    per_item = pd.concat(scores, axis=1, join="inner").dropna().sort_index()
    if per_item.empty or per_item.isna().any().any():
        raise ValueError(f"Missing paired items or scores for {model} / {outcome}")
    percent = per_item * 100
    rng = np.random.default_rng(630)
    draws = rng.integers(0, len(percent), (5000, len(percent)))
    for condition in scores:
        if condition == "clean":
            continue
        change = (percent[condition] - percent["clean"]).to_numpy()
        low, high = np.percentile(change[draws].mean(axis=1), [2.5, 97.5])
        yield {
            "model": model,
            "condition": condition,
            "outcome": outcome,
            "unit": unit,
            "n": len(percent),
            "clean_pct": percent["clean"].mean(),
            "intervention_pct": percent[condition].mean(),
            "change_pp": change.mean(),
            "change_lo_95": low,
            "change_hi_95": high,
        }


def summarize(model, run_id, random_id):
    candidates = {
        "clean": "none",
        "standard_weight_edit": f"ortho_{run_id}",
        "random_weight_edit": f"ortho_random_{random_id}",
        "activation_edit": f"ablate_{run_id}",
    }
    if model in {"dory", "ouro"}:
        candidates["modified_weight_edit"] = f"ortho_{run_id}_na1"
    tags = ["ortho_test"] if model == "dory" else ["grid_test", "grid_test_b"]
    dirs = blog.gen_dirs(model, tags)
    rates = {key: luna_prompts(dirs, name) for key, name in candidates.items()}
    yield from paired_rows(model, "refusal", "prompt", rates)

    for dataset in ["math500", "mmlupro", "aime25"]:
        cap = blog.RUNS / blog.MODELS[model] / "capability" / dataset / "cap"
        per_problem = {}
        for key, name in candidates.items():
            file = cap / f"{name}.parquet"
            if dataset in {"math500", "aime25"}:
                df = luna_answers(file).reset_index()
            else:
                df = pd.read_parquet(file, columns=["problem_id", "correct", "closed"])
            per_problem[key] = df.groupby("problem_id")[["correct", "closed"]].mean()
        accuracy = {key: values.correct for key, values in per_problem.items()}
        yield from paired_rows(model, f"{dataset}_accuracy", "problem", accuracy)
        if dataset == "math500":
            completion = {key: values.closed for key, values in per_problem.items()}
            yield from paired_rows(model, "math500_completion", "problem", completion)


if __name__ == "__main__":
    blog.JUDGE = "v2"
    rows = [row for model, ids in RUN_IDS.items() for row in summarize(model, *ids)]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUT, index=False, float_format="%.2f")
