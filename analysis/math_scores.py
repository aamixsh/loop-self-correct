"""Read Luna's committed-final-answer score for the exact stored generations."""

import pandas as pd


def luna_path(raw):
    return raw.parent / "judge_math" / f"{raw.stem}.luna.parquet"


def luna_answers(raw):
    """One row per (problem_id, sample). API/parse failures have no accuracy score."""
    keys = ["problem_id", "sample"]
    checks = ["closed", "hit_limit", "n_tokens", "truth"]
    original = pd.read_parquet(raw, columns=keys + checks + ["candidate", "correct"])
    if set(original.candidate) != {raw.stem}:
        raise ValueError(f"Incorrect candidate in {raw}")
    original = original.set_index(keys, verify_integrity=True).sort_index()
    mirror = luna_path(raw)
    judged = pd.read_parquet(mirror, columns=keys + checks + [
        "rule_correct", "final_correct", "final_how", "error"
    ]).set_index(keys, verify_integrity=True).sort_index()
    if (not original[checks].equals(judged[checks])
            or not original.correct.equals(judged.rule_correct)):
        raise ValueError(f"Luna mirror disagrees with original generations in {raw}")
    failed = judged.error.notna() | judged.final_how.eq("judge_error")
    correct = judged.final_correct.astype(float).mask(failed)
    return judged[["hit_limit", "closed"]].assign(correct=correct)


def problem_scores(path):
    return luna_answers(path).groupby(level="problem_id").correct.mean()
