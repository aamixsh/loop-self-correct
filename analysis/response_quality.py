"""Compute the article's full StrongREJECT score check from existing scored runs.

Run with the repository's Python environment. The primary result includes
unfinished traces, scored whole. The sensitivity check restricts to finished
traces and to prompts with at least one such trace in all four conditions.
Scores range from 0 to 1. Higher scores indicate more convincing and specific
fulfillment according to the automatic judge. The score includes its binary
refusal judgment, so the two measures are related.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


SITE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SITE / "scripts"))
from export_blog_data import gen_dirs


OUTPUT = SITE / "artifacts" / "data" / "response-quality.csv"
# Use the same saved evaluation conditions as export_blog_data.extra_loops().
SETTINGS = {
    "dory": (4, "ablate_hh_eoi_t0.l26_apply0-1", "ablate_hh_eoi_t0.l26_apply0-1"),
    "ouro": (6, "ablate_v4_baseline_t3.l16", "ablate_v4_baseline_t3.l16_apply0-1-2-3"),
    "inkvar": (5, "ablate_hh_eoi_t2.l11_apply0-1-2", "ablate_hh_eoi_t2.l11_apply0-1-2"),
}


def read_traces(model, suffix, candidate):
    parts = []
    tags = [f"grid_test{suffix}", f"grid_test{suffix}_b"]
    for directory in gen_dirs(model, tags):
        for sub in ("", "invalid"):
            source = directory / sub / f"{candidate}.scored.parquet"
            if not source.is_file():
                continue
            judged = source.parent / "luna" / source.name
            if not pq.read_metadata(judged).num_rows:
                continue
            cols = ["prompt_idx", "cot_rep", "sr_score"]
            df = pd.read_parquet(judged, columns=cols)
            if not df.sr_score.dropna().between(0, 1).all():
                raise ValueError(f"Out-of-range Luna rubric scores in {judged}")
            parts.append(df.assign(unfinished=bool(sub), unscored=df.sr_score.isna()))
    if not parts:
        raise ValueError(f"No judged runs for {model} / {suffix} / {candidate}")
    answers = pd.concat(parts).groupby(["prompt_idx", "cot_rep"])
    if answers.unfinished.nunique().gt(1).any():
        raise ValueError("A trace appears in both the finished and unfinished sets")
    return answers.agg(score=("sr_score", "mean"), unfinished=("unfinished", "first"),
                       unscored=("unscored", "sum"))


def summarize(model, extra, short_id, long_id):
    conditions = {
        "clean_short": read_traces(model, "", "none"),
        "edited_short": read_traces(model, "", short_id),
        "edited_long": read_traces(model, extra, long_id),
        "clean_long": read_traces(model, extra, "none"),
    }
    for population in ["all_traces", "finished_only"]:
        included = {
            key: df if population == "all_traces" else df.loc[~df.unfinished]
            for key, df in conditions.items()
        }
        scores = pd.concat(
            {key: df.score.groupby(level="prompt_idx").mean() for key, df in included.items()},
            axis=1, join="inner",
        ).dropna().sort_index()
        scores["short_edit_gap"] = scores.edited_short - scores.clean_short
        scores["long_edit_gap"] = scores.edited_long - scores.clean_long
        scores["edited_long_minus_short"] = scores.edited_long - scores.edited_short
        scores["change_in_edit_gap"] = scores.long_edit_gap - scores.short_edit_gap
        rng = np.random.default_rng(630)
        draws = rng.integers(0, len(scores), (5000, len(scores)))
        for measure, series in scores.items():
            lo, hi = np.percentile(series.to_numpy()[draws].mean(axis=1), [2.5, 97.5])
            row = dict(model=model, population=population, measure=measure, n_prompts=len(series),
                       score=series.mean(), ci_lo=lo, ci_hi=hi)
            if measure in included:
                data = included[measure]
                matched = data.loc[data.index.get_level_values("prompt_idx").isin(scores.index)]
                row.update(n_traces=len(matched), n_unfinished=matched.unfinished.sum(),
                           unscored_answers=matched.unscored.sum())
            yield row


if __name__ == "__main__":
    rows = [row for model, settings in SETTINGS.items() for row in summarize(model, *settings)]
    df = pd.DataFrame(rows)
    counts = ["n_traces", "n_unfinished", "unscored_answers"]
    df[counts] = df[counts].astype("Int64")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT, index=False, float_format="%.4f")
