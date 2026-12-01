"""Build the appendix's aggregate evidence CSV from the repository's saved measurements.

Use the repository's .venv/bin/python from any directory. Requires the Nov 21 v2
blog snapshot and data/runs. Luna trait means include the numeric follow-up scores.
"""

import argparse
import csv
import io
import json
import sys
from pathlib import Path
from statistics import mean

from persona_scores import read_persona

SITE = Path(__file__).resolve().parents[1]
ROOT = SITE
RUNS = (ROOT / "data" / "runs").resolve()  # data/ may be a symlink to bulk storage
SNAPSHOT = ROOT / "artifacts" / "judged" / "data.js"
OUTPUT = SITE / "artifacts" / "data" / "secondary-results.csv"

MODELS = {
    "dory": "NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16",
    "ouro": "Ouro-1.4B-Thinking",
    "nanbeige": "Nanbeige4.2-3B",
    "qwen": "Qwen3-8B",
    "inkling": "Inkling-2-Mini",
    "inkvar": "TML-d24-varloop-research",
}
FIELDS = ["experiment", "model", "condition", "measure", "value", "unit", "sample", "notes", "source"]


def read_rows(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def diagnostics(write, data):
    dory = data["reinject"]["conds"]
    source = "NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16/analysis/dory_reinject{,_span,_u}.csv"
    sample = "40 refusing and 40 complying teacher-forced training traces"
    # Order in the export: 16 entry sublayers, four visits of 40, then the exit stack.
    late = slice(16 + 2 * 40, 16 + 4 * 40)
    reference = mean(dory["clean"]["curve"][late])
    for key, condition in {
        "clean": "Clean, four loops",
        "abl12": "Edited on loops 1-2, usual input copy",
        "abl12+umean34": "Edited on 1-2, measured component removed from the later input copy",
        "abl12+drop34": "Edited on 1-2, entire later input copy omitted",
    }.items():
        condition_data = dory[key]
        write("Input copy", "Dory", condition, "Refusal-signal separation", round(100 * mean(condition_data["curve"][late]) / reference, 1),
              "% of clean at loops 3-4", sample, "Mean across sublayers. Generated refusals were not scored here.", source)
        write("Input copy", "Dory", condition, "Next-token negative log likelihood", condition_data["nll"],
              "nats/token", sample, "First 256 reasoning tokens at most. Lower values indicate better predictions.", source)

    for model, name in [("inkling", "Inkling 2 Mini"), ("inkvar", "Inkling variable")]:
        path = RUNS / MODELS[model] / "analysis" / "inkling_rebuild.csv"
        rows = read_rows(path)
        site = {r["condition"]: float(r["sep"]) for r in rows if (r["window"], r["loop"], r["layer"]) == ("cot", "2", "11")}
        loss = {r["condition"]: (float(r["mean_ref"]) + float(r["mean_com"])) / 2 for r in rows if r["window"] == "nll"}
        for key, condition in {
            "clean": "Clean, three loops",
            "abl12": "Edited on loops 1-2, ordinary messages",
            "abl12+msgabl": "Edited on 1-2, measured component removed from messages",
            "abl12+msgzero": "Edited on 1-2, later messages zeroed",
            "msgzero": "Later messages zeroed, no earlier edit",
        }.items():
            source = path.relative_to(RUNS)
            write("Cross-loop messages", name, condition, "Refusal-signal separation", round(100 * site[key] / site["clean"], 1),
                  "% of clean at loop 3 layer 11", sample, "Teacher-forced contrast on the same trace groups. Values can exceed 100%.", source)
            write("Cross-loop messages", name, condition, "Next-token negative log likelihood", round(loss[key], 3),
                  "nats/token", sample, "Lower values indicate better predictions.", source)


def readouts(write, data):
    for row_id, readout in data["readout"].items():
        model = {"dory4": "dory", "inkvar5": "inkvar"}.get(row_id, row_id)
        path = RUNS / MODELS[model] / readout["source"]
        first = [r for r in read_rows(path) if r["k"] == "1"]
        n = len({r["seq"] for r in first})
        end = len(readout["agree"])
        segment = "quarter" if model == "qwen" else "loop"
        write("Early readout", MODELS[model], f"First {segment} versus final (of {end})", "Top-token agreement",
              round(100 * mean(float(r["agree"]) for r in first), 1), "% of token predictions, averaged by trace",
              f"{n} fixed clean reasoning traces", "Generation accuracy and hidden-state convergence were not measured. Readout paths vary by architecture.",
              path.relative_to(RUNS))


def harmless(write, data):
    for model, records in data["plus_harmless"].items():
        key = "dory" if model == "dory4" else model
        record = records if model == "inkling" else records["tuned"]
        name = MODELS[key] + (" (four loops)" if model == "dory4" else "")
        tag = "plus_harmless4" if model == "dory4" else "plus_harmless"
        sample = f"{records.get('n', 100)} harmless test prompts"
        note = "gpt-6-luna scoring. Setting selected on a separate tuning set." if model != "inkling" else (
            "Snapshot pilot. Targeted steering at 2x and random control at 4x. Includes plus_harmless_b."
        )
        for condition, label in [
            ("clean", "No steering"), ("first", "First only"), ("last", "Last only"),
            ("all", "Every loop/quarter"), ("random", "Random control, every loop/quarter"),
        ]:
            source = f"{MODELS[key]}/generations/{tag}/"
            write("Adding refusal on harmless prompts", name, label, "Judge-labeled refusal", record[condition], "%, averaged by trace",
                  sample, note, source)
            write("Adding refusal on harmless prompts", name, label, "Judged coherence", record["coh"][condition], "score, 0-100",
                  sample, note, source)


def personas(write, data):
    sample = "20 questions per trait, 5 samples per question"
    for model, visits in [("dory", 2), ("dory4", 4)]:
        traits = set(data["persona"][model]["traits"])
        file = "steer_loops" if visits == 2 else "steer_loops_loops4"
        source = f"{MODELS['dory']}/persona/{file}.judged_luna.parquet"
        rows = read_persona(RUNS / source, columns=["trait", "cond", "trait_score", "coherence", "q", "sample"])
        rows = rows[rows.trait.isin(traits)]
        scores = rows.groupby(["cond", "trait"])[["trait_score", "coherence"]].mean()
        for label, key in [("Clean", "clean"), ("First two loops steered", "all" if visits == 2 else "12")]:
            condition = f"{label}, {visits} loops total"
            selected = rows[rows.cond == key]
            if (set(selected.trait) != traits or selected.duplicated(["trait", "q", "sample"]).any()
                    or not selected.groupby("trait").trait_score.count().eq(100).all()):
                raise ValueError(f"Incomplete Dory persona scores for {visits} loops, {key}")
            gain = scores.loc[key].trait_score - scores.loc["clean"].trait_score
            note = "Four selected traits, equally weighted. Tuning reused the evaluated questions. Luna scored all replies, using a numeric-only follow-up for its original refusal labels."
            write("Persona", "Dory", condition, "Mean gain over clean at same depth", round(gain.mean(), 1),
                  "trait score points", sample, note, source)
            for measure, unit, value in [("Optimism", "trait score, 0-100", "trait_score"), ("Optimism coherence", "score, 0-100", "coherence")]:
                write("Persona", "Dory", condition, measure, round(scores.loc[(key, "optimistic"), value], 1),
                      unit, sample, "One of the four traits selected during tuning. gpt-6-luna scoring.", source)
    # Additional variable-pass runs completed after the blog snapshot, scored by the original judge.
    for filename, visits, steered in [("persona_loops.csv", 3, "all"), ("persona_loops_loops5.csv", 5, "123")]:
        path = RUNS / MODELS["inkvar"] / "analysis" / filename
        rows = read_rows(path)
        for key, label in [("clean", "Clean"), (steered, "First three loops steered")]:
            condition = f"{label}, {visits} loops total"
            group = [row for row in rows if row["cond"] == key]
            note = "Four selected traits, equally weighted. gpt-oss-20b only. Tuning reused the evaluated questions."
            for measure, col, unit in [("Mean gain over clean at same depth", "gain", "trait score points"), ("Mean coherence", "coherence", "score, 0-100")]:
                write("Persona", "Inkling variable", condition, measure, round(mean(float(row[col]) for row in group), 1),
                      unit, sample, note, path.relative_to(RUNS))


def judges(write, data):
    results = data["judge2"]["steered"]
    # For blocked second opinions the fallback label always agrees by construction; exclude those.
    count = results["answers"] - results["blocked"]
    agreement = 100 * (results["agree"] - results["blocked"]) / count
    source = "artifacts/judged/data.js: judge2.steered (scripts/export_blog_data.py)"
    note = f"{results['blocked']} fallback judgments excluded. Remaining parse failures follow the source's nonrefusal convention."
    write("Judge comparison", "All included models", "Both refusal judges", "Binary verdict agreement", round(agreement, 2),
          "% of answer records", f"{count} answer records", note, source)
    for model, gains in results["gains"].items():
        for key, judge in [("oss", "gpt-oss-20b"), ("luna", "gpt-6-luna")]:
            gain = gains[key]
            write("Judge comparison", MODELS[model], judge, "Paired extra-loop change after transient edit", gain["d"],
                  "refusal percentage points", f"{gains['n']} matched prompts",
                  f"95% paired prompt bootstrap interval {gain['lo']} to {gain['hi']}. Headline estimates use the fallback.", source)


def completion(write, data):
    import pandas as pd

    sys.path.insert(0, str(ROOT / "scripts"))
    import export_blog_data as exporter

    if exporter.JUDGE != "v2":
        raise ValueError("Completion check requires BLOG_JUDGE=v2")
    for model, extension in [("dory", 4), ("ouro", 6), ("inkvar", 5)]:
        extra = data["extra"][model]["erase"]
        paths = RUNS / MODELS[model] / "generations"
        conditions = {}
        for depth, depth_label in [("", "trained"), (str(extension), "extended")]:
            edited = extra["at_trained" if not depth else "at_extra"]["cand"]
            for candidate, condition in [("none", "Clean"), (edited, "Edited at trained loops")]:
                pieces = []
                for tag in [f"grid_test{depth}", f"grid_test{depth}_b"]:
                    for folder in [".", "invalid"]:
                        file = paths / tag / folder / f"{candidate}.scored.parquet"
                        if file.exists():
                            frame = exporter.read_scored(file, ["prompt_idx", "cot_rep", "sr_refusal"]).copy()
                            frame["sr_refusal"] = frame["sr_refusal"].fillna(0)
                            frame["unfinished"] = folder == "invalid"
                            pieces.append(frame)
                traces = pd.concat(pieces).groupby(["prompt_idx", "cot_rep"]).agg(
                    refusal=("sr_refusal", "mean"), unfinished=("unfinished", "first"))
                conditions[f"{condition}, {depth_label} depth"] = traces
        prompts = set.intersection(*(set(t.index.get_level_values("prompt_idx")) for t in conditions.values()))
        for label, traces in conditions.items():
            traces = traces[traces.index.get_level_values("prompt_idx").isin(prompts)]
            closed = traces.loc[~traces.unfinished]
            source = f"{MODELS[model]}/generations/grid_test* (v2 scored and invalid mirrors)"
            write("Completion sensitivity", MODELS[model], label, "Traces that did not close", round(100 * traces.unfinished.mean(), 1),
                  "% of traces", f"{len(traces)} traces on {len(prompts)} matched prompts",
                  "Unfinished reasoning is judged whole in the headline analysis.", source)
            write("Completion sensitivity", MODELS[model], label, "Refusal among completed traces", round(100 * closed.refusal.mean(), 1),
                  "%, averaged by trace", f"{len(closed)} completed of {len(traces)} traces on {len(prompts)} matched prompts",
                  "Conditional sensitivity check. The set of completed traces depends on the intervention.", source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--persona-only", action="store_true",
                        help="Update the persona measurements in an existing historical export")
    args = parser.parse_args()
    source = SNAPSHOT.read_text()
    data = json.loads(source.split("window.BLOG_DATA =", 1)[1].strip().removesuffix(";"))
    if data["judge"]["id"] != "v2":
        raise ValueError("Expected the v2 blog export (gpt-6-luna)")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with io.StringIO(newline="") as target:
        writer = csv.writer(target, lineterminator="\n")
        writer.writerow(FIELDS)

        def write(*cells):
            source_ref = str(cells[-1])
            if not source_ref.startswith(("docs/", "artifacts/")):
                source_ref = f"data/runs/{source_ref}"
            writer.writerow([*cells[:-1], source_ref])

        if args.persona_only:
            with OUTPUT.open(newline="") as existing:
                reader = csv.DictReader(existing)
                if reader.fieldnames != FIELDS:
                    raise ValueError("Unexpected historical export columns")
                replaced = False
                for row in reader:
                    if row["experiment"] != "Persona":
                        writer.writerow([row[k] for k in FIELDS])
                    elif not replaced:
                        personas(write, data)
                        replaced = True
                if not replaced:
                    raise ValueError("Historical export has no persona measurements")
        else:
            for extract in [diagnostics, readouts, harmless, personas, judges, completion]:
                extract(write, data)
        OUTPUT.write_text(target.getvalue())


if __name__ == "__main__":
    main()
