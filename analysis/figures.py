"""Build the explorer and paired math results from the blog snapshot and its recorded runs.

Archive aggregates only. Persona means include Luna’s numeric follow-up on declined replies. The number of scored replies
is recorded separately from the number of questions and attempted replies. The prompted
erasure control explicitly uses the zero variant for every recorded trait.
"""
import csv
import io
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from persona_scores import read_persona
import pyarrow.parquet as pq

from math_scores import luna_path, problem_scores
from paired_recovery import luna_prompts, refusal_dirs
from paired_recovery import CONDITIONS, MATH_FILES, MODEL_LABELS, blog, summarize as paired_summary


SITE = Path(__file__).resolve().parents[1]
SOURCE = SITE / "artifacts" / "judged"
DIST = SITE / "artifacts"
MODELS = ("dory", "dory4", "ouro", "inkling", "inkvar", "inkvar5", "nanbeige", "qwen")
SEPARATE_STACKS = {"dory", "dory4", "inkling", "inkvar", "inkvar5"}


def refusal_grid(model, grid):
    family = blog.RUN_MODEL.get(model, model)
    tag = "grid_test" + (str(grid["units"]) if model != family else "")
    def point(name, intervention):
        values = luna_prompts(refusal_dirs(family, tag, intervention), name)
        source = values.attrs["source"]
        scores = values.dropna().to_numpy()
        draws = np.random.default_rng(988).choice(scores, size=(1000, len(scores))).mean(axis=1)
        lo, hi = np.percentile(draws, [2.5, 97.5])
        return {"n": len(scores), "r": round(float(100 * scores.mean()), 1),
                "lo": round(float(100 * lo), 1), "hi": round(float(100 * hi), 1), "source": source}

    clean = point("none", "clean")
    return tuple({"": clean, **{k: point(v["cand"], method) for k, v in grid[method].items() if v}}
                 for method in ("erase", "push"))


def persona_measurement(rows):
    scored = rows[rows.trait_score.notna()]
    coh_scored = int(rows.coherence.count())
    result = {
        "r": round(float(scored.trait_score.mean()), 1) if len(scored) else None,
        "coh": round(float(rows.coherence.mean()), 1) if coh_scored else None,
        "n": rows.q.nunique(), "questionsScored": scored.q.nunique(),
        "scored": len(scored), "replies": len(rows), "cohScored": coh_scored,
    }
    if result["questionsScored"] >= 2:
        # Sample whole questions, keeping their draws together and the original per-reply weighting.
        questions = rows.groupby("q").trait_score.agg(["sum", "count"])
        draws = np.random.default_rng(988).integers(len(questions), size=(2000, len(questions)))
        totals = questions["sum"].to_numpy()[draws].sum(axis=1)
        counts = questions["count"].to_numpy()[draws].sum(axis=1)
        means = totals[counts > 0] / counts[counts > 0]
        result["traitInterval"] = np.percentile(means, [2.5, 97.5]).round(1).tolist()
    return result


def persona_population(rows):
    """Question IDs alone can coincide between different prompts or incomplete reply sets."""
    if rows.empty or rows.duplicated(["q", "sample"]).any():
        return None
    return rows.set_index(["q", "sample"])[["question", "system"]].sort_index()


def core_all_measurements(path, archive, n):
    """Accept a scored core-only run with the same trait, target, site and inputs."""
    if not path.exists():
        return {}
    identifiers = ["trait", "cond", "units", "layer", "c", "q", "sample", "question", "system"]
    columns = identifiers + ["edit_scope", "trait_score", "coherence"]
    if not set(columns).issubset(pq.read_schema(path).names):
        warnings.warn(f"Skipping All file without complete scope/score metadata: {path}", stacklevel=2)
        return {}
    old = pd.read_parquet(archive, columns=identifiers)
    new = read_persona(path, columns=columns)
    units = ",".join(map(str, range(n)))
    result = {}
    for trait, rows in new.groupby("trait"):
        edited = rows[rows.cond == "ablate_all"]
        if edited.empty:
            continue
        clean = rows[rows.cond == "prompted"]
        reference = old[old.trait == trait]
        old_edit = reference[reference.cond == "ablate_all"]
        old_clean = reference[reference.cond == "prompted"]
        population = persona_population(old_clean)
        matches = (population is not None and
                   all(population.equals(persona_population(group)) for group in (old_edit, clean, edited)))
        if not (matches and edited.units.eq(units).fillna(False).all() and clean.units.fillna("").eq("").all()
                and edited.edit_scope.eq("core_passes").fillna(False).all() and clean.edit_scope.eq("none").fillna(False).all()
                and old_edit.units.eq(units).fillna(False).all()
                and set(zip(edited.layer, edited.c)) == set(zip(old_edit.layer, old_edit.c))):
            warnings.warn(f"Skipping incompatible core-only All or control for {trait} in {path}", stacklevel=2)
            continue
        control = persona_measurement(clean)
        if control["r"] is None:
            warnings.warn(f"Skipping All without scored prompted control for {trait} in {path}", stacklevel=2)
            continue
        result["remove_" + trait] = {**persona_measurement(edited), "matchedControl": control,
                                     "source": str(path.relative_to(blog.RUNS))}
    return result


def qualified_removals(model, n):
    """Select the target on GPT-OSS scores, then publish Luna scores from that same run."""
    family, suffix = blog.PERSONA_ABLATE[model]
    directory = blog.RUNS / blog.MODELS[family] / "persona"
    paths = {method: directory / f"{stem}_core{suffix}.judged_luna.parquet"
             for method, stem in blog.ERASE_METHODS.items()}
    if not all(path.exists() for path in paths.values()):
        return None

    candidates = {}
    for method, path in paths.items():
        archive = path.with_name(path.name.replace("_core", "", 1))
        validated = core_all_measurements(path, archive, n)
        runs = read_persona(path, columns=["trait", "cond", "q", "question", "system", "sample",
                                             "units", "edit_scope", "trait_score", "coherence",
                                             "gptoss_trait_score", "gptoss_coherence"])
        for trait, data in runs.groupby("trait"):
            mode = "remove_" + trait
            if mode not in validated:
                continue
            grouped = data.groupby("cond")
            scores = grouped[["gptoss_trait_score", "gptoss_coherence"]].mean()
            clean, edited, unprompted = (scores.loc[key] for key in ("prompted", "ablate_all", "noprompt"))
            effect = clean.gptoss_trait_score - edited.gptoss_trait_score
            span = clean.gptoss_trait_score - unprompted.gptoss_trait_score
            if effect < 15 or not edited.gptoss_coherence >= clean.gptoss_coherence - 10 or not span > 0:
                continue
            fraction = effect / span
            if mode in candidates and candidates[mode][0] >= fraction:
                continue
            base = grouped.get_group("prompted")
            source = str(path.relative_to(blog.RUNS))
            rows = {"": {**persona_measurement(base), "method": method, "source": source}}
            for key, passes in [(str(i + 1), str(i)) for i in range(n)] + [
                    ("".join(str(i + 1) for i in range(n)), ",".join(str(i) for i in range(n)))]:
                condition = "ablate_all" if len(key) == n else "ablate_" + key
                group = grouped.get_group(condition)
                if (not persona_population(base).equals(persona_population(group))
                        or not group.units.eq(passes).fillna(False).all()
                        or not group.edit_scope.eq("core_passes").fillna(False).all()):
                    raise ValueError(f"Incompatible single/core run for {trait}/{condition} in {path}")
                rows[key] = {**persona_measurement(group), "method": method, "source": source}
            candidates[mode] = (fraction, rows)
    return {mode: rows for mode, (_, rows) in candidates.items()}


def persona_modes(model, data, n):
    """Keep currently comparable pass settings separate from unrestricted historical removals."""
    family, suffix = blog.PERSONA_ABLATE[model]
    directory = blog.RUNS / blog.MODELS[family] / "persona"
    addition_file = f"steer_loops{suffix}.judged.parquet"
    zero_file = f"{blog.ERASE_METHODS['zero']}{suffix}.judged.parquet"
    modes, historical = {}, {}
    full = "".join(str(i + 1) for i in range(n))
    sources = {}
    for removing, filename in [(False, addition_file), (True, zero_file)]:
        if data["judge"]["id"] == "v2":
            filename = filename.replace(".judged.parquet", ".judged_luna.parquet")
        runs = read_persona(directory / filename,
                               columns=["trait", "cond", "units", "q", "trait_score", "coherence"])
        if removing:
            runs = runs[(runs.cond == "prompted") | runs.cond.str.startswith("ablate_")]
        for (trait, condition, units), rows in runs.groupby(["trait", "cond", "units"], dropna=False):
            name = "remove_" + trait if removing else trait
            sources[name] = str((directory / filename).relative_to(blog.RUNS))
            key = "" if pd.isna(units) or not units else "".join(
                str(int(part) + 1) for part in units.split(","))
            scores = modes.setdefault(name, {})
            if key in scores:
                raise ValueError(f"Multiple recorded settings for {model}, {name}, passes {key}")
            if removing and key == full and model in SEPARATE_STACKS:
                historical[name] = persona_measurement(rows)
            else:
                scores[key] = persona_measurement(rows)
        if removing and model in SEPARATE_STACKS:
            # The original ablate_all used loops=None, which included the nonrecurrent stacks.
            # The new runner records explicitly selected core passes in a distinct file.
            archive = directory / filename
            core = directory / filename.replace("steer_ablate", "steer_ablate_core", 1)
            for name, row in core_all_measurements(core, archive, n).items():
                modes[name][full] = row
    return modes, historical, sources


def math_recovery(depths):
    """Compare the same kick at the last usual pass, with and without two later clean passes."""
    result = {}
    csv_rows = []
    field_names = dict(zip(CONDITIONS, ["usualClean", "usualEdited", "extraClean", "extraEdited"]))
    for model, size_one in MATH_FILES.items():
        usual, extra = depths[model]["trained"], depths[model]["extra"]
        directory = blog.RUNS / blog.MODELS[model] / "capability" / "math500"
        sizes = {"inkvar": [1, 3, 5, 8], "ouro": [0.5, 0.7, 1, 1.5]}.get(model, [1])
        result[model] = {}
        for size in sizes:
            kick = size_one.removesuffix("eps1") + f"eps{size}"
            scores = []
            for tag in ["kickp", f"kickp_loops{extra}"]:
                for condition in ["none", kick]:
                    path = directory / tag / f"{condition}.parquet"
                    scores.append(problem_scores(path))
            rates, effects = paired_summary(scores, {})
            closure = next(e for e in effects if e["contrast"] == "gap_closed")
            summary = {field_names[r["condition"]]: round(r["mean_pct"], 2) for r in rates}
            summary.update(gain=round(closure["mean_pp"], 2), lo=round(closure["lo95_pp"], 2),
                           hi=round(closure["hi95_pp"], 2), n=closure["n_paired"])
            result[model][str(size)] = summary
            csv_rows.append({
                "model": MODEL_LABELS[model], "judge": "gpt-6-luna final answer against key", "kick_size": size, "kicked_pass_1_based": usual,
                "usual_passes": usual, "extra_passes_total": extra, "n_paired_problems": summary["n"],
                **{r["condition"] + "_accuracy_pct": round(r["mean_pct"], 2) for r in rates},
                "gap_closed_pp": summary["gain"], "gap_closed_lo95_pp": summary["lo"],
                "gap_closed_hi95_pp": summary["hi"],
            })
    return result, csv_rows


def math_modes(model, data):
    """Read actual pass IDs and check each dose against its own depth's unkicked problems."""
    family = blog.RUN_MODEL.get(model, model)
    folder = blog.RUNS / blog.MODELS[family] / "capability" / "math500" / blog.KICKS[model][0]
    sizes = (1, 8) if model in {"inkvar", "inkvar5"} else (1,)
    series, sources = {size: {} for size in sizes}, {}
    baseline_ids = problem_scores(folder / "none.parquet").index

    def add_point(name, key, applicable):
        path = folder / (name + ".parquet")
        scores = problem_scores(path)
        if not scores.index.equals(baseline_ids):
            raise ValueError(f"Problem cohort disagrees with its clean run for {path}")
        values = scores.dropna().to_numpy()
        if not len(values):
            raise ValueError(f"No Luna judgments in {path}")
        draws = np.random.default_rng(988).choice(values, size=(2000, len(values))).mean(axis=1)
        lo, hi = np.percentile(draws, [2.5, 97.5])
        point = {"r": round(100 * values.mean(), 1), "n": len(values),
                 "attempted": len(scores), "lo": round(100 * lo, 1), "hi": round(100 * hi, 1)}
        for size in applicable:
            if key in series[size]:
                raise ValueError(f"Multiple recorded settings for {model}, kick size {size}, passes {key}")
            series[size][key] = point
            sources[size, key] = str(luna_path(path).relative_to(blog.RUNS))

    for row in data["kicks"][model]["rows"]:
        name, site = row["cand"], row["site"]
        if name == "none":
            key, applicable = "", sizes
        elif site and site["eps"] in sizes and not row["indep"]:
            # Multi-pass shots record their actual pass list (or dense layer list) in the candidate.
            selection = re.search(r"_(?:apply|layers)([0-9-]+)$", name)
            units = [int(t) for t in selection[1].split("-")] if selection else [
                site["layer"] if model == "qwen" else site["loop"]]
            if model == "qwen":
                units = [[4, 13, 22, 31].index(layer) for layer in units]
            key, applicable = "".join(str(u + 1) for u in units), (int(site["eps"]),)
        else:
            continue
        add_point(name, key, applicable)
    if model == "inkvar" and "123" not in series[8]:
        add_point("kick_randp0_t0.l12_eps8_apply0-1-2", "123", [8])
    return series, sources


def explorer_row(model, mode, passes, row, scope, size=None, source=""):
    return [model, mode, " ".join(passes) or "none", row["n"], row["r"],
            row.get("lo"), row.get("hi"), row.get("coh"), row.get("replies"), row.get("scored"),
            row.get("questionsScored"), row.get("cohScored"), scope, size, source,
            *row.get("traitInterval", (None, None))]


def extract():
    data = json.loads((SOURCE / "data.js").read_text().split(" = ", 1)[1].rstrip(";\n"))
    result = {"source_manifest_generated": data["generated"], "judge": data["judge"], "models": {}, "extra": {}}
    csv_rows = []
    for model in MODELS:
        grid = data["grids"][model]
        n = grid["units"]
        ref, added = refusal_grid(model, grid)
        traits, historical, persona_sources = persona_modes(model, data, n)
        math, math_sources = math_modes(model, data)
        modes = {"erase": ref, "shift": added, "math": math[1], **traits}
        result["models"][model] = {"units": n, "modes": modes}
        scope = "dense_quarters" if model == "qwen" else "core_passes"
        if model in {"inkvar", "dory"}:
            qualified = qualified_removals(model, n)
            if qualified is not None:
                result["models"][model]["mainRemoval"] = qualified
                for mode, rows in qualified.items():
                    for passes, row in rows.items():
                        csv_rows.append(explorer_row(model, f"{mode}_{row['method']}_qualified", passes, row,
                                                     scope if passes else "none", source=row["source"]))
        if historical:
            result["models"][model]["historicalRemoval"] = historical
            full = "".join(str(i + 1) for i in range(n))
            for mode, row in historical.items():
                csv_rows.append(explorer_row(model, mode + "_unrestricted", full, row,
                                             "core_and_nonrepeated_stacks", source=persona_sources[mode]))
        if 8 in math:
            result["models"][model]["mathBySize"] = {"8": math[8]}
        for mode, rows in modes.items():
            if mode == "math":
                for size, points in math.items():
                    for passes, row in points.items():
                        csv_rows.append(explorer_row(model, mode, passes, row, scope if passes else "none",
                                                     size, math_sources[size, passes]))
                continue
            for passes, row in rows.items():
                source = row.get("source", persona_sources.get(mode, ""))
                csv_rows.append(explorer_row(model, mode, passes, row, scope if passes else "none", source=source))
                if "matchedControl" in row:
                    csv_rows.append(explorer_row(model, mode + "_core_all_control", "", row["matchedControl"],
                                                 "none", source=source))
    with (DIST / "data/paired-rates.csv").open() as handle:
        paired = {(r["model"], r["intervention"], r["condition"]): r for r in csv.DictReader(handle)}
    with (DIST / "data/paired-effects.csv").open() as handle:
        gains = {(r["model"], r["intervention"]): r for r in csv.DictReader(handle) if r["contrast"] == "edited_gain"}
    family_names = {"dory": "Dory 1.0 4B", "ouro": "Ouro 1.4B Thinking",
                    "inkvar": "Inkling variable-depth research checkpoint"}
    for model, run in data["extra"].items():
        out = {"trained": run["trained"], "extra": run["extra"]}
        for mode in ("erase", "push"):
            out[mode] = {}
            intervention = "direction removed" if mode == "erase" else "direction subtracted"
            for key, condition in (("at_trained","usual_edited"), ("at_extra","extra_edited"),
                                   ("usual_clean","usual_clean"), ("clean","extra_clean")):
                row = paired[family_names[model], intervention, condition]
                out[mode][key] = {"r": float(row["mean_pct"]),
                                  "n": int(row["n_paired"]), "lo": float(row["lo95_pct"]), "hi": float(row["hi95_pct"])}
            gain = gains[family_names[model], intervention]
            out[mode]["gain"] = {"d": float(gain["mean_pp"]), "lo": float(gain["lo95_pp"]),
                                 "hi": float(gain["hi95_pp"]), "n": int(gain["n_paired"])}
        result["extra"][model] = out
    result["mathRecovery"], recovery_rows = math_recovery(data["extra"])
    (DIST / "data").mkdir(exist_ok=True)
    (DIST / "figures.js").write_text("window.FIGURES = " + json.dumps(result, separators=(",", ":"), allow_nan=False) + ";\n")
    with (DIST / "data" / "explorer.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "measure", "edited_passes_1_based", "prompts_or_problems", "rate_pct_or_trait_points",
                         "ci_low_pct", "ci_high_pct", "coherence_0_100", "attempted_replies",
                         "trait_scored_replies", "questions_with_trait_score", "coherence_scored_replies",
                         "intervention_scope", "math_series_kick_size", "source_below_data_runs",
                         "ci_low_trait_points", "ci_high_trait_points"])
        writer.writerows(csv_rows)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=recovery_rows[0].keys())
    writer.writeheader()
    writer.writerows(recovery_rows)
    recovery_csv = DIST / "data" / "math-recovery.csv"
    content = buffer.getvalue().encode("utf-8")
    if not recovery_csv.exists() or recovery_csv.read_bytes() != content:
        recovery_csv.write_bytes(content)


if __name__ == "__main__":
    extract()
