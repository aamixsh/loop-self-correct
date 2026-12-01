"""Export outcomes when all standard passes are edited, then two clean passes are added.

Run with the research checkout's .venv/bin/python. Blank endpoints are unmeasured.
For trait addition the gap is edited minus clean. For prompted trait erasure it is
unsteered prompted score minus edited prompted score. Each depth has its own control.
Persona intervals use 20,000 paired question bootstraps, retaining all available
Luna trait scores for each resampled question.
"""

from pathlib import Path

import pandas as pd

from persona_scores import read_persona

from math_scores import luna_path, problem_scores
from paired_recovery import summarize


SITE = Path(__file__).resolve().parents[1]
DATA = SITE / "artifacts" / "data"
RUNS = (SITE / "data" / "runs").resolve()  # data/ may be a symlink to bulk storage
MODELS = [
    ("Dory 1.0 4B", "NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16", 2, 36, 1),
    ("Inkling variable-depth research checkpoint", "TML-d24-varloop-research", 3, 12, 8),
    ("Ouro 1.4B Thinking", "Ouro-1.4B-Thinking", 4, 12, 1),
]


def refusal(model, intervention):
    mask = 'model == @model and outcome == "refusal" and intervention == @intervention'
    rates = pd.read_csv(DATA / "paired-rates.csv").query(mask)
    effects = pd.read_csv(DATA / "paired-effects.csv").query(mask).set_index("contrast")
    values = rates.set_index("condition").mean_pct.to_dict()
    return dict(outcome="refusal", unit="percentage points", intervention=intervention, judge="gpt-6-luna",
                items=int(rates.n_paired.iloc[0]), **values,
                usual_gap=effects.loc["usual_gap", "mean_pp"], extra_gap=effects.loc["extra_gap", "mean_pp"],
                gap_closed=effects.loc["gap_closed", "mean_pp"],
                gap_closed_lo95=effects.loc["gap_closed", "lo95_pp"],
                gap_closed_hi95=effects.loc["gap_closed", "hi95_pp"], source="paired-rates.csv; paired-effects.csv")


def add_gaps(row, sign):
    for stage in ["usual", "extra"]:
        if f"{stage}_edited" in row and f"{stage}_clean" in row:
            row[f"{stage}_gap"] = sign * (row[f"{stage}_edited"] - row[f"{stage}_clean"])
    if "usual_gap" in row and "extra_gap" in row:
        row["gap_closed"] = row["usual_gap"] - row["extra_gap"]


def math(model_dir, standard, layer, dose):
    folder = RUNS / model_dir / "capability" / "math500"
    schedule = "-".join(str(i) for i in range(standard))
    kick = f"kick_randp0_t0.l{layer}_eps{dose}_apply{schedule}"
    row = dict(outcome="math", intervention=f"same per-problem random kick, size {dose}",
               unit="percentage points", items=100)
    scores, sources = [], []
    for stage, tag in [("usual", "kickp"), ("extra", f"kickp_loops{standard + 2}")]:
        for action, name in [("clean", "none"), ("edited", kick)]:
            path = folder / tag / f"{name}.parquet"
            score = problem_scores(path)
            if len(score) != 100 or (scores and not score.index.equals(scores[0].index)):
                raise ValueError(f"Different or incomplete problem set in {path}")
            scores.append(score)
            sources.append(str(luna_path(path).relative_to(RUNS)))
            row[f"{stage}_{action}_math_scored_of_100"] = score.count()
    rates, effects = summarize(scores, {})
    for entry in rates:
        row[entry["condition"]] = entry["mean_pct"]
    row["items"] = rates[0]["n_paired"]
    row["judge"] = "gpt-6-luna final answer against key"
    row["source"] = "; ".join(sources)
    add_gaps(row, -1)
    closure = next(entry for entry in effects if entry["contrast"] == "gap_closed")
    row["gap_closed_lo95"], row["gap_closed_hi95"] = closure["lo95_pp"], closure["hi95_pp"]
    return row


def persona_stage(path, stage, baseline, edit):
    from pyarrow.parquet import read_schema

    columns = ["q", "question", "sample", "trait", "cond", "units", "layer", "c", "trait_score", "coherence"]
    columns.extend(k for k in ["system", "edit_scope"] if k in read_schema(path).names)
    data = read_persona(path, columns=columns)
    if "system" not in data:
        if baseline == "prompted":
            raise ValueError(f"Missing persona instructions in {path}")
        data["system"] = ""  # Unprompted trait-addition files predate the system column.
    return stage, data, baseline, edit, path


def persona_interval(cells, sign):
    """Paired question bootstrap of attenuation, preserving available-reply weighting."""
    import numpy as np

    q = next(iter(cells.values()))
    draws = np.random.default_rng(988).integers(0, len(q), (20_000, len(q)))
    means = {key: block["sum"].to_numpy()[draws].sum(axis=1) /
                  block["count"].to_numpy()[draws].sum(axis=1) for key, block in cells.items()}
    attenuation = sign * ((means["usual_edited"] - means["usual_clean"]) -
                          (means["extra_edited"] - means["extra_clean"]))
    return np.percentile(attenuation, [2.5, 97.5])


def persona_comparison(trait, standard, stages, intervention, target, sign):
    row = dict(outcome="persona", trait=trait, intervention=intervention, target_across_depths=target,
               unit="trait-score points", items=20, judge="gpt-6-luna")
    population = setting = None
    cells, sources = {}, []
    units = ",".join(str(i) for i in range(standard))
    for stage, data, baseline, edit, path in stages:
        if trait not in set(data.trait):
            continue
        for action, condition in [("clean", baseline), ("edited", edit)]:
            group = data[(data.trait == trait) & (data.cond == condition)].set_index(
                ["q", "question", "system", "sample"]).sort_index()
            by_question = group.groupby(level=["q", "question", "system"]).trait_score.agg(["size", "sum", "count"])
            if (len(by_question) != 20 or not by_question["size"].eq(5).all() or not group.index.is_unique
                    or (population is not None and not group.index.equals(population))):
                raise ValueError(f"Unmatched question, instruction or sample IDs for {trait}/{condition} in {path}")
            population = group.index
            expected_units, scope = (units, "core_passes") if action == "edited" else ("", "none")
            if (not group.units.fillna("").eq(expected_units).all() or
                    ("edit_scope" in group and not group.edit_scope.eq(scope).fillna(False).all())):
                raise ValueError(f"Unexpected pass scope for {trait}/{condition} in {path}")
            if action == "edited":
                params = set(zip(group.layer, group.c))
                if len(params) != 1 or (setting is not None and params != setting):
                    raise ValueError(f"Different layer or coefficient for {trait} in {path}")
                setting = params
            if (by_question["count"] == 0).any():
                raise ValueError(f"Question without a Luna score for {trait}/{condition} in {path}")
            key = f"{stage}_{action}"
            cells[key] = by_question
            row[key] = group.trait_score.mean()
            row[key + "_coherence"] = group.coherence.mean()
            row[key + "_trait_scored_of_100"] = group.trait_score.count()
        sources.append(str(path.relative_to(RUNS)))
    row["source"] = "; ".join(sources)
    add_gaps(row, sign)
    if "gap_closed" in row:
        row["gap_closed_lo95"], row["gap_closed_hi95"] = persona_interval(cells, sign)
    return row


def personas(model_dir, standard):
    folder = RUNS / model_dir / "persona"
    full = "".join(str(i) for i in range(1, standard + 1))
    suffix = "_optimism_recovery" if standard == 4 else ""
    stages = [
        persona_stage(folder / "steer_loops.judged_luna.parquet", "usual", "clean", "all"),
        persona_stage(folder / f"steer_loops_loops{standard + 2}{suffix}.judged_luna.parquet",
                      "extra", "clean", full),
    ]
    for trait in sorted(stages[0][1].trait.unique()):
        yield persona_comparison(trait, standard, stages, "add tuned trait direction", "fixed direction and dose", 1)

    if standard == 4:  # The six-pass Ouro persona run tested optimism addition only.
        return
    from figures import qualified_removals

    model = {2: "dory", 3: "inkvar"}[standard]
    selected = qualified_removals(model, standard)
    if not selected:
        raise ValueError(f"No selected core-only erasure files for {model}")
    for method, stem in [("zero", "steer_ablate"), ("mean", "steer_ablate_mean")]:
        traits = sorted(mode.removeprefix("remove_") for mode, points in selected.items()
                        if points[""]["method"] == method)
        if not traits:
            continue
        # In the older extended-depth file the explicit subset excludes prelude and coda.
        # Only the newer core-only files can supply the standard-depth all-pass endpoints.
        stages = [
            persona_stage(folder / f"{stem}_core.judged_luna.parquet", "usual", "prompted", "ablate_all"),
            persona_stage(folder / f"{stem}_loops{standard + 2}.judged_luna.parquet", "extra", "prompted",
                          "ablate_" + full),
        ]
        target = "fixed zero" if method == "zero" else "unprompted mean recalibrated at each depth"
        for trait in traits:
            yield persona_comparison(trait, standard, stages, "erase prompted trait", target, -1)


def main():
    rows = []
    for label, folder, standard, layer, dose in MODELS:
        doses = [dose, 0.5, 0.7] if folder == "Ouro-1.4B-Thinking" else [dose]
        for result in [refusal(label, "direction removed"), refusal(label, "direction subtracted"),
                       *personas(folder, standard), *(math(folder, standard, layer, size) for size in doses)]:
            rows.append(dict(model=label, usual_passes=standard, extended_total_passes=standard + 2,
                             edited_passes=" ".join(str(i) for i in range(1, standard + 1)),
                             status="paired" if "gap_closed" in result else "partial", **result))
    frame = pd.DataFrame(rows)
    frame.to_csv(DATA / "all-standard-recovery.csv", index=False, float_format="%.3f")


if __name__ == "__main__":
    main()
