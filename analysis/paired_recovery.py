"""Measure the change in an intervention's effect when the same model runs two more passes.

Run from the research checkout with the raw data/runs and artifacts/judged/data.js available:

    .venv/bin/python analysis/paired_recovery.py

Each row of the input to the bootstrap is one prompt or math problem with four measurements.
For refusal, the research exporter averages answers within reasoning trace and traces within
prompt, including unfinished traces judged whole. We omit unavailable Luna scores. For math, the
unit is a MATH-500 problem with one sampled solution. All four estimates use the intersection
of item IDs. The CSVs give two-sided percentile intervals from 20,000 paired item bootstraps.
These intervals describe uncertainty across items conditional on these models and runs.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

SITE = Path(__file__).resolve().parents[1]
REPO = SITE
sys.path.insert(0, str(REPO / "scripts"))
import export_blog_data as blog
from math_scores import problem_scores


MODEL_LABELS = {
    "dory": "Dory 1.0 4B",
    "ouro": "Ouro 1.4B Thinking",
    "inkvar": "Inkling variable-depth research checkpoint",
}
INTERVENTION_LABELS = {"erase": "direction removed", "push": "direction subtracted"}
CONDITIONS = ["usual_clean", "usual_edited", "extra_clean", "extra_edited"]
MATH_FILES = {
    "dory": "kick_randp0_t1.l36_eps1",
    "ouro": "kick_randp0_t3.l12_eps1",
    "inkvar": "kick_randp0_t2.l12_eps1",
}


def luna_answers(path):
    """Read the Luna mirror, checking that all generated records are represented."""
    judged = path.parent / "luna" / path.name
    original_count = pq.read_metadata(path).num_rows
    if pq.read_metadata(judged).num_rows != original_count:
        raise ValueError(f"Incomplete Luna mirror for {path}")
    columns = ["prompt_idx", "cot_rep", "out_rep", "sr_refusal", "judge_model"]
    present = set(pq.read_schema(judged).names)
    rows = pd.read_parquet(judged, columns=[col for col in columns if col in present]).reindex(columns=columns)
    labeled = rows.sr_refusal.notna()
    if not (rows.loc[labeled, "judge_model"].eq("gpt-6-luna").all()
            and rows.loc[labeled, "sr_refusal"].isin([0, 1]).all()):
        raise ValueError(f"Unexpected judge or nonbinary refusal in {judged}")
    return rows


def luna_prompts(dirs, name):
    """Average available Luna answers within each trace, then traces within each prompt."""
    parts = []
    seen_prompts = set()
    sources = []
    for directory in dirs:
        split = []
        for sub in ("", "invalid"):
            path = directory / sub / f"{name}.scored.parquet"
            if path.is_file():
                rows = luna_answers(path)
                if len(rows):
                    split.append(rows.assign(unfinished=bool(sub)))
                    sources.append(str((path.parent / "luna" / path.name).relative_to(blog.RUNS)))
        if not split:
            continue
        rows = pd.concat(split, ignore_index=True)
        prompts = set(rows.prompt_idx)
        if seen_prompts & prompts or rows.duplicated(["prompt_idx", "cot_rep", "out_rep"]).any():
            raise ValueError(f"Duplicate prompt batch or judged answer for {name} in {directory}")
        if rows.groupby(["prompt_idx", "cot_rep"]).unfinished.nunique().gt(1).any():
            raise ValueError(f"Trace marked both finished and unfinished for {name} in {directory}")
        seen_prompts.update(prompts)
        parts.append(rows)
    if not parts:
        raise FileNotFoundError(f"No Luna-scored records for {name} in {dirs}")
    rows = pd.concat(parts, ignore_index=True)
    traces = rows.groupby(["prompt_idx", "cot_rep"]).sr_refusal.mean()
    prompts = traces.groupby("prompt_idx").mean()
    # Extreme imputations bound the mean across all attempted prompts, before available-case exclusions.
    bounds = (rows.assign(lower=rows.sr_refusal.fillna(0), upper=rows.sr_refusal.fillna(1))
              .groupby(["prompt_idx", "cot_rep"])[["lower", "upper"]].mean().groupby("prompt_idx").mean().mean())
    prompts.attrs.update(rate_lower=float(bounds.lower), rate_upper=float(bounds.upper), attempted_replies=len(rows), scored_replies=int(rows.sr_refusal.count()),
                         attempted_prompts=len(prompts), scored_prompts=int(prompts.count()),
                         attempted_traces=len(traces), scored_traces=int(traces.count()),
                         source="; ".join(sources))
    return prompts


def refusal_dirs(model, tag, intervention):
    if model == "inkvar" and intervention == "push":
        tag += "_act"
    return blog.gen_dirs(model, [tag, tag + "_b"])


def refusal_conditions(model, run, intervention):
    """Join both prompt batches for each of the four matched depth/edit conditions."""
    pair = run[intervention]
    scores = []
    for tag, setting in [("grid_test", "at_trained"), (f"grid_test{run['extra']}", "at_extra")]:
        scores.append(luna_prompts(refusal_dirs(model, tag, "clean"), "none"))
        scores.append(luna_prompts(refusal_dirs(model, tag, intervention), pair[setting]["cand"]))
    return scores


def math_conditions(model, depth):
    directory = blog.RUNS / blog.MODELS[model] / "capability" / "math500"
    kick = MATH_FILES[model]
    scores = []
    for tag in ["kickp", f"kickp_loops{depth}"]:
        for condition in ["none", kick]:
            scores.append(problem_scores(directory / tag / f"{condition}.parquet"))
    return scores


def summarize(scores, labels):
    rates = pd.concat(scores, axis=1, keys=CONDITIONS).dropna().sort_index() * 100
    if rates.empty:
        raise ValueError(f"No item IDs in common for {labels}")
    usual_gap = rates.usual_clean - rates.usual_edited
    extra_gap = rates.extra_clean - rates.extra_edited
    changes = pd.DataFrame({
        "usual_gap": usual_gap,
        "extra_gap": extra_gap,
        "edited_gain": rates.extra_edited - rates.usual_edited,
        "clean_depth_change": rates.extra_clean - rates.usual_clean,
        "gap_closed": usual_gap - extra_gap,
    })
    rng = np.random.default_rng(988)
    indices = rng.integers(0, len(rates), size=(20000, len(rates)))
    counts = {condition: int(values.notna().sum())
              for condition, values in zip(CONDITIONS, scores)}

    def measurements(frame, kind, unit):
        out = []
        for name, series in frame.items():
            low, high = np.percentile(series.to_numpy()[indices].mean(axis=1), [2.5, 97.5])
            row = {**labels, kind: name, "n_paired": len(series)}
            if kind == "condition":
                row["n_available"] = counts[name]
                if labels.get("outcome") == "refusal":
                    attrs = scores[CONDITIONS.index(name)].attrs
                    row.update({k: attrs[k] for k in ("attempted_prompts", "attempted_traces", "scored_traces",
                                                      "attempted_replies", "scored_replies", "source")})
            out.append({**row, f"mean_{unit}": series.mean(), f"lo95_{unit}": low,
                        f"hi95_{unit}": high})
        return out

    return measurements(rates, "condition", "pct"), measurements(changes, "contrast", "pp")


def main():
    text = (REPO / "artifacts" / "judged" / "data.js").read_text()
    manifest = json.loads(text.split("window.BLOG_DATA = ", 1)[1].strip().removesuffix(";"))
    blog.JUDGE = manifest["judge"]["id"]
    rates, effects = [], []
    for model, label in MODEL_LABELS.items():
        run = manifest["extra"][model]
        labels = {"model": label, "usual_passes": run["trained"], "extra_passes_total": run["extra"]}
        for intervention, name in INTERVENTION_LABELS.items():
            scores = refusal_conditions(model, run, intervention)
            r, e = summarize(scores, {**labels, "outcome": "refusal", "intervention": name,
                                      "judge": manifest["judge"]["name"], "item": "prompt"})
            rates.extend(r)
            effects.extend(e)
        scores = math_conditions(model, run["extra"])
        r, e = summarize(scores, {**labels, "outcome": "math accuracy", "intervention": "random kick",
                                  "judge": "gpt-6-luna final answer against key", "item": "problem"})
        rates.extend(r)
        effects.extend(e)
    dest = SITE / "artifacts" / "data"
    dest.mkdir(parents=True, exist_ok=True)
    for rows, filename in [(rates, "paired-rates.csv"), (effects, "paired-effects.csv")]:
        pd.DataFrame(rows).to_csv(dest / filename, index=False, float_format="%.2f")
        print(f"{len(rows)} rows in {dest / filename}")


if __name__ == "__main__":
    main()
