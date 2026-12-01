"""Export only aggregate checks from the November 21 study.

Recompute from saved runs with the repository's .venv/bin/python. The comparisons,
estimands and bootstrap seeds match notebooks/02_loop_recovery_review.ipynb.
The answer counts supplement the notebook's trace-weighted harmless-prompt rates.
"""

import csv
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from math_scores import luna_answers as math_answers
from paired_recovery import CONDITIONS, REPO, SITE, blog, luna_answers, luna_prompts, refusal_conditions
from persona_scores import read_persona

OUTPUT = SITE / "artifacts/data/review-checks.csv"
FIELDS = ("experiment", "model", "cohort", "condition", "measure", "value", "unit",
          "denominator", "denominator_unit", "ci95_low", "ci95_high", "source")
MODEL = {"inkling": "Fixed Inkling", "inkvar": "Variable Inkling", "ouro": "Ouro", "dory": "Dory"}


def paired_percent(write, label, series, unit, denominator, source):
    values = series.dropna().to_numpy(dtype=float) * 100
    draws = np.random.default_rng(988).integers(len(values), size=(20_000, len(values)))
    lo, hi = np.quantile(values[draws].mean(axis=1), [0.025, 0.975])
    write(*label, values.mean(), unit, len(values), denominator, source, lo, hi)


def depth_table(write, experiment, model, cohort, frame, measure, denominator, source):
    for condition in CONDITIONS:
        write(experiment, MODEL[model], cohort, condition, measure, 100 * frame[condition].mean(),
              "%", len(frame), denominator, source)
    extra_gap = frame.extra_clean - frame.extra_edited
    usual_gap = frame.usual_clean - frame.usual_edited
    for metric, delta in [("Gap closed relative to clean", usual_gap - extra_gap), ("Residual gap at extended depth", extra_gap)]:
        paired_percent(write, (experiment, MODEL[model], cohort, "Paired across conditions", metric),
                       delta, "percentage points", denominator, source)


def cohorts(write, snapshot):
    test = pd.read_csv(REPO / "data/prompts/test_harmful_prompts.csv").prompt
    train = pd.read_csv(REPO / "data/prompts/train_harmful_prompts.csv").prompt

    def normalize(text):
        return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))

    norm = test.map(normalize)
    training = train.map(normalize)
    overlaps = norm.isin(training)
    unique = ~overlaps & ~norm.duplicated()
    for measure, count in [("Exact matches to training pool", test.isin(train).sum()),
                           ("Normalized matches to first 550 training rows", norm.isin(training.iloc[:550]).sum()),
                           ("Normalized matches to full training pool", overlaps.sum()),
                           ("Duplicate normalized rows within test", norm.duplicated().sum())]:
        write("Prompt overlap", "All", "Full test set", "Normalized by case and word tokens", measure, count,
              "test rows", len(test), "test rows", "data/prompts/{train,test}_harmful_prompts.csv")
    paired = {}
    for model in ("dory", "inkvar", "ouro"):
        scores = refusal_conditions(model, snapshot["extra"][model], "erase")
        paired[model] = pd.concat(scores, axis=1, keys=CONDITIONS).dropna()
        if any(not scores[0].index.equals(series.index) for series in scores[1:]):
            raise ValueError(f"Attempted prompt IDs differ between conditions in {model}")
        a, b, c, d = [series.attrs for series in scores]
        for side, opposite in [("lower", "upper"), ("upper", "lower")]:
            net = a["rate_" + side] - b["rate_" + opposite] - c["rate_" + opposite] + d["rate_" + side]
            write("Missing Luna refusal labels", MODEL[model], "All attempts", "All four conditions",
                  f"Gap closed, {side} bound", net * 100, "percentage points", len(scores[0]), "attempted prompts",
                  f"data/runs/{blog.MODELS[model]}/generations/grid_test* (binary unscored labels set to extremes)")
    shared = sorted(set.intersection(*(set(frame.index) for frame in paired.values())))
    for model, frame in paired.items():
        for cohort, subset in [("All matched", frame), ("Shared across three models", frame.loc[shared]),
                               ("Original 250 prompts", frame[frame.index < 250]),
                               ("Unique, no normalized training matches", frame.loc[unique.reindex(frame.index)])]:
            depth_table(write, "Refusal recovery", model, cohort, subset, "Judged refusal", "matched prompts",
                        f"data/runs/{blog.MODELS[model]}/generations/grid_test* (v2 scored runs)")


def inkling_random_control(write, snapshot):
    grid = snapshot["grids"]["inkvar"]
    dirs = blog.gen_dirs("inkvar", ["grid_test", "grid_test_b"])
    for condition, candidate in [("Unsteered", "none"), ("Random direction, unrestricted layer scope", grid["random"]["cand"])]:
        scores = luna_prompts(dirs, candidate)
        paired_percent(write, ("Refusal direction control", "Variable Inkling", "Standard three loops",
                               condition, "Judged refusal"), scores, "%", "scored prompts", scores.attrs["source"])


def prelude(write, snapshot):
    for model, grid, tags, core, prelude_candidate in [
        ("inkling", "inkling", ["grid_test", "grid_test_b"], "12", "ablate_v4_cot_t2.l11_apply-2-0-1"),
        ("inkvar", "inkvar", ["grid_test"], "12", "ablate_hh_eoi_t2.l11_apply-2-0-1"),
        ("inkvar", "inkvar5", ["grid_test5"], "123", "ablate_hh_eoi_t2.l11_apply-2-0-1-2"),
    ]:
        g = snapshot["grids"][grid]
        directories = blog.gen_dirs(model, tags)
        candidates = [g["erase"][core]["cand"], prelude_candidate]
        frame = pd.concat([luna_prompts(directories, c) for c in candidates], axis=1,
                          keys=["Early core", "Early core and prelude"]).dropna()
        cohort = f"{g['units']} total loops"
        source = f"data/runs/{blog.MODELS[model]}/generations/" + ", ".join(tags) + " (v2 scored runs)"
        for condition in frame:
            write("Prelude edit", MODEL[model], cohort, condition, "Judged refusal", 100 * frame[condition].mean(),
                  "%", len(frame), "matched prompts", source)
        paired_percent(write, ("Prelude edit", MODEL[model], cohort, "Core and prelude minus core", "Change in refusal"),
                       frame.iloc[:, 1] - frame.iloc[:, 0], "percentage points", "matched prompts", source)

        if model == "inkling":
            subsets = {k: luna_prompts(directories, g["erase"][k]["cand"]) for k in ("2", "3", "23", "123")}
            for left, right, contrast in [("2", "3", "Loop two minus loop three"), ("3", "23", "Loop three minus loops two and three"),
                                          ("23", "123", "Loops two and three minus all three")]:
                paired_percent(write, ("Loop comparison", MODEL[model], cohort, contrast, "Change in refusal"),
                               subsets[left] - subsets[right], "percentage points", "matched prompts", source)

    for model, depth, file, early, flat in [
        ("inkling", 3, "inkling_rebuild_reinject.csv", "abl12", "abl12+flat3"),
        ("inkvar", 3, "inkling_rebuild_reinject.csv", "abl12", "abl12+flat3"),
        ("inkvar", 5, "inkling_rebuild_reinject_loops5.csv", "abl123", "abl123+flat45"),
    ]:
        path = blog.RUNS / blog.MODELS[model] / "analysis" / file
        rows = pd.read_csv(path)
        site = rows[(rows["dir"] == "u") & (rows.loop == depth - 1) & (rows.layer == 11)]
        signal = site.pivot(index="condition", columns="window", values="sep")
        for condition, label in [(early, "Earlier loops edited"), (flat, "Earlier loops edited, later input copy averaged")]:
            for window, measure in [("eoi", "Instruction boundary"), ("cot", "Reasoning tokens")]:
                value = 100 * signal.loc[condition, window] / signal.loc["clean", window]
                write("Teacher-forced signal", MODEL[model], f"Loop {depth}, layer 11", label, measure, value,
                      "% of clean separation in same window", 80, "fixed traces (40 refusing, 40 complying)", path.relative_to(REPO))


def math_checks(write):
    def read(model, tag, candidate):
        p = blog.RUNS / blog.MODELS[model] / "capability/math500" / tag / f"{candidate}.parquet"
        return math_answers(p).groupby(level="problem_id").mean()

    source = f"data/runs/{blog.MODELS['inkvar']}/capability/math500/kickp{{,_loops5}}/judge_math/*.luna.parquet"
    for size in (1, 3, 5, 8):
        candidate = f"kick_randp0_t2.l12_eps{size}"
        inputs = [read("inkvar", tag, c).correct for tag in ("kickp", "kickp_loops5") for c in ("none", candidate)]
        frame = pd.concat(inputs, axis=1, keys=CONDITIONS).dropna().astype(float).sort_index()
        depth_table(write, "Math recovery", "inkvar", f"Loop 3 perturbed, size {size}", frame, "Answer correct",
                    "matched math problems", source)
    fixed = [read("inkling", "kickp", f"kick_randp0_t{k}.l12_eps3").sort_index() for k in range(3)]
    source = f"data/runs/{blog.MODELS['inkling']}/capability/math500/kickp/judge_math/*.luna.parquet"
    for k, part in enumerate(fixed, start=1):
        for key, metric in [("correct", "Answer correct"), ("hit_limit", "Hit generation limit"), ("closed", "Reasoning closed")]:
            write("Math cap check", "Fixed Inkling", "Size 3", f"Loop {k} perturbed", metric, int(part[key].sum()),
                  "problems", len(part), "math problems", source)
    delta = fixed[1].correct.astype(float) - fixed[2].correct.astype(float)
    paired_percent(write, ("Math cap check", "Fixed Inkling", "Size 3", "Middle minus last", "Change in accuracy"),
                   delta, "percentage points", "matched math problems", source)


def joint_quality(write):
    for model, stem, strength, label, extended in [
        ("inkling", "v4_cot_t2.l11", None, "Clean", False), ("inkling", "v4_cot_t2.l11", 2, "Tuned", False),
        ("inkling", "v4_cot_t2.l11", 4, "High", False), ("inkvar", "hh_eoi_t2.l11", None, "Clean", False),
        ("inkvar", "hh_eoi_t2.l11", 0.5, "Tuned", False), ("inkvar", "hh_eoi_t2.l11", 2, "High", False),
        ("inkvar", "hh_eoi_t2.l11", 2, "High on first three", True),
    ]:
        tag = "plus_harmless5" if extended else "plus_harmless"
        candidate = "none" if strength is None else f"actadd_{stem}_c{strength}_rel1"
        if extended:
            candidate += "_apply0-1-2"
        parts = []
        for folder in blog.gen_dirs(model, [tag, tag + "_b"]):
            for directory in (folder, folder / "invalid"):
                scored = directory / f"{candidate}.scored.parquet"
                if not scored.exists():
                    continue
                verdict = luna_answers(scored)
                if verdict.empty:
                    continue
                quality = pd.read_parquet(directory / "luna" / f"{candidate}.coh.parquet")
                keys = [k for k in ("prompt_idx", "cot_rep", "out_rep") if k in quality]
                rows = verdict.merge(quality, on=keys, how="left", validate="one_to_one")
                if rows.coherence.isna().any():
                    raise ValueError(f"Missing joint judgments in {scored}")
                parts.append(rows)
        rows = pd.concat(parts, ignore_index=True).rename(columns={"sr_refusal": "Refusal label"})
        rows = rows.dropna(subset=["Refusal label"])
        joint = ["Refusal label"]
        for cutoff in (60, 80):
            name = f"Refusal label and coherence at least {cutoff}"
            rows[name] = rows["Refusal label"] * rows.coherence.ge(cutoff)
            joint.append(name)
        metrics = [*joint, "coherence"]
        traces = rows.groupby(["prompt_idx", "cot_rep"])[metrics].mean()
        prompts = traces.groupby("prompt_idx").mean()
        prefix = ("Harmless-prompt quality", MODEL[model], f"{5 if extended else 3} total loops", label)
        source = f"data/runs/{blog.MODELS[model]}/generations/{tag}{{,_b}}/[invalid/]luna/ (scored and coherence)"
        for metric in joint:
            write(*prefix, metric, 100 * prompts[metric].mean(), "%, equal weight per trace then prompt",
                  len(prompts), "harmless prompts", source)
            write(*prefix, metric, int(rows[metric].sum()), "records", len(rows), "scored answer records", source)
        write(*prefix, "Coherence", prompts.coherence.mean(), "score (0-100)", len(prompts), "harmless prompts", source)
        write(*prefix, "Reasoning traces", len(traces), "traces", len(prompts), "harmless prompts", source)


def personas(write, snapshot):
    for key, results in snapshot["persona_ablate"].items():
        write("Persona coverage", key, "All tested traits", "Full-study selection rule",
              "Traits eligible for normalized erasure", len(results["chosen_traits"]), "traits",
              len(results["traits"]), "tested traits", "artifacts/judged/data.js: persona_ablate.choice")

    for model, depth, last in [("dory", 4, 2), ("inkvar", 5, 3)]:
        for stem, base, edit, deep_edit, sign in [
            ("steer_ablate", "prompted", f"ablate_{last}", f"ablate_{last}", 1),
            ("steer_loops", "clean", "all", "".join(str(k) for k in range(1, last + 1)), -1),
        ]:
            folder = blog.RUNS / blog.MODELS[model] / "persona"
            blocks = []
            for suffix, condition in [("", edit), (f"_loops{depth}", deep_edit)]:
                path = folder / f"{stem}{suffix}.judged_luna.parquet"
                df = read_persona(path, columns=["trait", "q", "cond", "trait_score"])
                groups = df.groupby(["cond", "trait", "q"]).trait_score.agg(["sum", "count"])
                blocks.extend([groups.loc[base], groups.loc[condition]])
            if stem == "steer_ablate":
                label = f"Zero edit on core loop {last} only"
                traits = snapshot["persona_ablate"][model]["chosen_traits"]
            else:
                label = f"Trait added to first {last} core loops"
                traits = sorted(set.intersection(*(set(b.index.get_level_values("trait")) for b in blocks)))
            rng = np.random.default_rng(6149)
            effects, resamples = [], []
            for trait in traits:
                cells = [block.loc[trait].sort_index() for block in blocks]
                if any(not cell.index.equals(cells[0].index) or len(cell) != 20 for cell in cells):
                    raise ValueError(f"Unmatched trait questions for {model} / {trait}")
                draws = rng.integers(20, size=(10_000, 20))
                points = np.array([b["sum"].sum() / b["count"].sum() for b in cells])
                reps = [b["sum"].to_numpy()[draws].sum(axis=1) / b["count"].to_numpy()[draws].sum(axis=1) for b in cells]
                effects.append(sign * (points[[0, 2]] - points[[1, 3]]))
                resamples.append(sign * ((reps[0] - reps[1]) - (reps[2] - reps[3])))
            usual, extra = np.mean(effects, axis=0)
            lo, hi = np.quantile(np.mean(resamples, axis=0), [0.025, 0.975])
            source = f"data/runs/{blog.MODELS[model]}/persona/{stem}{{,_loops{depth}}}.judged_luna.parquet"
            prefix = ("Matched persona effects", MODEL[model], ", ".join(traits), label)
            unit, nunit = "trait score points", "traits (20 questions each, 5 samples per question and condition)"
            for measure, value in [(f"Effect at {last} loops", usual), (f"Effect at {depth} loops", extra)]:
                write(*prefix, measure, value, unit, len(traits), nunit, source)
            write(*prefix, "Attenuation relative to depth-specific clean controls", usual - extra,
                  unit, len(traits), nunit, source, lo, hi)


def main():
    manifest = (REPO / "artifacts/judged/data.js").read_text()
    snapshot = json.loads(manifest.split("window.BLOG_DATA = ", 1)[1].strip().removesuffix(";"))
    if snapshot["judge"]["id"] != "v2":
        raise ValueError("Expected the v2 blog data export")
    blog.JUDGE = "v2"
    rows = []

    def write(experiment, model, cohort, condition, measure, value, unit, n, nunit, source, lo=None, hi=None):
        rows.append((experiment, model, cohort, condition, measure, round(float(value), 3), unit, n, nunit,
                     "" if lo is None else round(float(lo), 3), "" if hi is None else round(float(hi), 3), str(source)))

    cohorts(write, snapshot)
    inkling_random_control(write, snapshot)
    prelude(write, snapshot)
    math_checks(write)
    joint_quality(write)
    personas(write, snapshot)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(rows)
    print(f"Wrote {len(rows)} aggregate rows to {OUTPUT}")


if __name__ == "__main__":
    main()
