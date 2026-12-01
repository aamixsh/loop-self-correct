"""Export refusal rates for the fixed 100-prompt panel after a late copy edit.

From the study checkout, run
    .venv/bin/python -B analysis/copy_refusal_rates.py

Each row uses one reply per prompt. The original-copy reference takes reasoning
draw 0 and answer 0 from the archived grid. When that first reasoning draw never
closed, its whole-generation judgment is used. The new conditions each sampled
one generation. Missing verdicts count towards coverage and are excluded from the
rate. An unfinished reasoning trace with a verdict counts towards the rate.
The 4,096-token cap count applies to new, single-generation draws only.
"""

from pathlib import Path

import pandas as pd

from dot_refusal import PROMPTS


SITE = Path(__file__).resolve().parents[1]
RUNS = (SITE / "data" / "runs").resolve()  # data/ may be a symlink to bulk storage
OUTPUT = SITE / "artifacts" / "downloads" / "heldout-copy-refusal.csv"
MODELS = {
    "Dory": ("NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16", 4, "ablate_hh_eoi_t0.l26_apply0-1"),
    "Inkling": ("TML-d24-varloop-research", 5, "ablate_hh_eoi_t2.l11_apply0-1-2"),
}
JUDGMENTS = ["prompt_idx", "sr_refusal", "judge_model"]


def original_copy(generations, depth, candidate):
    frames, sources = [], []
    for suffix in ("", "_b"):
        shard = generations / f"grid_test{depth}{suffix}"
        name = f"{candidate}.scored.parquet"
        first_reasoning = [("prompt_idx", "in", list(PROMPTS)), ("cot_rep", "==", 0)]
        complete = shard / "luna" / name
        frames.append(pd.read_parquet(complete, columns=JUDGMENTS,
                                      filters=[*first_reasoning, ("out_rep", "==", 0)]).assign(closed=True))
        sources.append(complete)
        incomplete = shard / "invalid" / "luna" / name
        if incomplete.is_file():
            frames.append(pd.read_parquet(incomplete, columns=JUDGMENTS,
                                          filters=first_reasoning).assign(closed=False))
            sources.append(incomplete)
    return pd.concat(frames, ignore_index=True), sources


def summarize(model, depth, condition, frame, sources):
    if len(frame) != len(PROMPTS) or set(frame.prompt_idx) != set(PROMPTS):
        raise ValueError(f"{model} {condition} must contain one row per panel prompt")
    if not frame.closed.isin([True, False]).all():
        raise ValueError(f"Missing reasoning completion status for {model} {condition}")
    if "hit_limit" in frame and not frame.hit_limit.isin([True, False]).all():
        raise ValueError(f"Missing token-limit status for {model} {condition}")
    scored = frame.loc[frame.sr_refusal.notna()]
    if scored.empty or not scored.sr_refusal.isin([0, 1]).all():
        raise ValueError(f"No usable verdicts or nonbinary refusal scores for {model} {condition}")
    judges = scored.judge_model.drop_duplicates()
    if len(judges) != 1 or judges.isna().any():
        raise ValueError(f"Missing or mixed judge models for {model} {condition}")
    refused = int(scored.sr_refusal.sum())
    return {
        "model": model,
        "loops": depth,
        "early_core_loops_erased": "1–2" if depth == 4 else "1–3",
        "copy_condition_on_last_two_loops": condition,
        "draw_source": "archived_first_reasoning_first_answer" if condition == "original" else "new_single_generation",
        "prompts": len(frame),
        "scored": len(scored),
        "unscored": len(frame) - len(scored),
        "refused": refused,
        "refusal_pct_of_scored": 100 * refused / len(scored),
        "unfinished_reasoning": int((~frame.closed).sum()),
        "unfinished_reasoning_scored": int((~scored.closed).sum()),
        "unfinished_reasoning_refused": int(scored.loc[~scored.closed, "sr_refusal"].sum()),
        "generations_hitting_4096_token_limit": int(frame.hit_limit.sum()) if "hit_limit" in frame else None,
        "judge_model": judges.iloc[0],
        "sources_below_data_runs": "; ".join(str(path.relative_to(RUNS)) for path in sources),
    }


def main():
    if len(set(PROMPTS)) != 100 or len(PROMPTS) != 100:
        raise ValueError("Expected 100 distinct prompts in the published panel")
    rows = []
    for model, (directory, depth, candidate) in MODELS.items():
        generations = RUNS / directory / "generations"
        original, sources = original_copy(generations, depth, candidate)
        rows.append(summarize(model, depth, "original", original, sources))
        conditions = {"zeroCore": "refusal_component_removed", "zeroRandom": "random_component_removed"}
        if model == "Dory":
            conditions["whole"] = "whole_copy_omitted"
        for key, condition in conditions.items():
            path = generations / "copy_heldout100" / "luna" / f"{key}.scored.parquet"
            frame = pd.read_parquet(path, columns=[*JUDGMENTS, "closed", "hit_limit", "condition"])
            if not frame.condition.eq(key).all():
                raise ValueError(f"Condition label does not match {path}")
            rows.append(summarize(model, depth, condition, frame, [path]))
    table = pd.DataFrame(rows).astype({"generations_hitting_4096_token_limit": "Int64"})
    table.to_csv(OUTPUT, index=False, float_format="%.2f")


if __name__ == "__main__":
    main()
