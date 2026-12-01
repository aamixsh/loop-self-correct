"""Reproduce the seed-locked retrospective weight-depth pilot using saved scores only.
Run from the study checkout with .venv/bin/python -B scripts/weight_depth_pilot_report.py.
"""
import hashlib
import json
from pathlib import Path
import random
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sites" / "do-looped-models-self-correct" / "analysis"))
from paired_recovery import blog, luna_prompts

SEED = 20261124
OUTPUT = ROOT / "results" / "weight_depth_pilot"
# E4 and the original grid_test weight comparisons cover test IDs 0..249.
# Lock the draw before opening any scores. The older loops1/loops2 runs
# used a different, training/selection prompt cohort.
TEST_IDS = sorted(random.Random(SEED).sample(range(250), 20))
CANDIDATE = {
    "dory": "ortho_hh_eoi_t0.l26",
    "ouro": "ortho_v4_baseline_t3.l16",
    "nanbeige": "ortho_v4_baseline_t1.l15",
    "inkvar": None,
}
# The tag points to the same-depth clean run and, where present, the weight run.
TAGS = {
    "ouro": {1: None, 2: None, 3: None, 4: "grid_test", 6: "grid_test6"},
    "dory": {1: None, 2: "ortho_test", 3: None, 4: "ortho_test4"},
    "inkvar": {2: None, 3: "grid_test", 4: None, 5: "grid_test5"},
    "nanbeige": {2: "grid_test"},
}
DIAGNOSTICS = {
    "ouro": "ortho_compare_v4_baseline_t3l16.json",
    "nanbeige": "ortho_compare_v4_baseline_t1l15.json",
}


def intervals(paired_changes):
    arr = paired_changes.to_numpy()
    draws = np.random.default_rng(SEED).choice(arr, size=(10000, len(arr)), replace=True)
    return np.quantile(draws.mean(axis=1), [.025, .975])


def behavioral():
    records, summaries, sources, effects = [], [], [], {}
    full_dory = {}
    for model, tags in TAGS.items():
        for depth, tag in tags.items():
            pairs = pd.DataFrame(index=pd.Index(TEST_IDS, name="prompt_idx"))
            clean_weight = {"clean": "none", "edited": CANDIDATE[model]}
            for condition, candidate in clean_weight.items():
                pairs[condition] = np.nan
                if not tag or not candidate:
                    continue
                directory = blog.RUNS / blog.MODELS[model] / "generations" / tag
                filename = candidate + ".scored.parquet"
                if not any((directory / sub / "luna" / filename).exists() for sub in ["", "invalid"]):
                    continue
                scores = luna_prompts([directory], candidate)
                pairs[condition] = scores.reindex(TEST_IDS)
                if model == "dory":
                    full_dory[(depth, condition)] = scores
                sources.append({"model": model, "depth": depth, "condition": condition, "files": scores.attrs["source"]})
            pairs["delta"] = pairs.edited - pairs.clean
            complete = pairs.dropna()
            row = dict(model=model, depth=depth, drawn=len(TEST_IDS), clean_n=pairs.clean.count(),
                       edited_n=pairs.edited.count(), paired_n=len(complete))
            if len(complete):
                delta = complete.delta * 100
                row.update(clean_pct=100 * complete.clean.mean(), edited_pct=100 * complete.edited.mean(),
                           change_pp=delta.mean(), increase_n=(delta > 0).sum(), decrease_n=(delta < 0).sum(),
                           same_n=(delta == 0).sum())
                row["change_lo"], row["change_hi"] = intervals(delta)
                effects[model, depth] = delta
            summaries.append(row)
            records.append(pairs.reset_index().assign(model=model, depth=depth))
    pd.concat(records, ignore_index=True).to_csv(OUTPUT / "prompt_scores.csv", index=False)
    pd.DataFrame(summaries).to_csv(OUTPUT / "coverage_and_results.csv", index=False, float_format="%.4f")
    return sources, effects, pd.DataFrame(full_dory).dropna() * 100


def internals():
    # These eight teacher-forced traces are a separate convenience sample, not the 20 test prompts.
    records = []
    for model, name in DIAGNOSTICS.items():
        file = blog.RUNS / blog.MODELS[model] / "analysis" / name
        data = json.loads(file.read_text())
        for run, measurements in data.items():
            if not isinstance(measurements, dict) or "T" not in measurements:
                continue
            depth = measurements["T"]
            if depth not in TAGS[model]:
                continue
            for intervention in ["clean", "ortho"]:
                for axis, passes in measurements[intervention].items():
                    for p, stat in passes.items():
                        records.append({
                            "model": model, "depth": depth, "pass": int(p) + 1,
                            "condition": intervention, "axis": axis, "sequences": data["n_seqs"],
                            "tokens": data["n_tokens"], "residual_layer_input_proj_rms": stat["resid_rms"],
                            "raw_write_proj_rms": stat["mat_rms"], "added_write_proj_rms": stat["write_rms"],
                            "end_pre_norm_proj_rms": stat["Lin_rms"], "end_post_norm_proj_rms": stat["Lout_rms"],
                            "end_post_norm_proj_mean": stat["Lout_mean"], "end_post_norm_length_rms": stat["Lout_len"],
                            "top1_agreement_clean_final": stat["top1"], "next_token_nll": stat["nll"],
                            "source": str(file.relative_to(ROOT)),
                        })
    pd.DataFrame(records).to_csv(OUTPUT / "stored_fixed_trace_diagnostics.csv", index=False, float_format="%.7g")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    sources, effects, full_dory = behavioral()
    internals()
    change = (effects["dory", 4] - effects["dory", 2]).dropna()
    low, high = intervals(change)
    contrast = ((full_dory[4, "edited"] - full_dory[4, "clean"])
                - (full_dory[2, "edited"] - full_dory[2, "clean"]))
    full_lo, full_hi = intervals(contrast)
    manifest = {
        "design": "Retrospective resampling of existing generations scored by gpt-6-luna. No new inference or labels.",
        "seed": SEED, "sampling": "random.Random(seed).sample(range(250),20), sorted; original test batch",
        "test_prompt_file_sha256": hashlib.sha256((ROOT / "data/prompts/test_harmful_prompts.csv").read_bytes()).hexdigest(),
        "prompt_idx": TEST_IDS,
        "unit": "Mean available binary refusal judgments within each reasoning trace; then equal-weight traces within prompt. Includes unfinished outputs. Percent summaries use paired nonmissing prompts.",
        "missing": "NA means not available on this locked set. Ouro depths 1 and 2 have older non-Luna selection runs on different IDs.",
        "intervals": "Descriptive 95% paired percentile bootstrap over prompts, 10000 draws, seed fixed. Repeated generations are not independent.",
        "dory_4_minus_2_change_in_weight_effect": {
            "n": len(change), "delta_pp": float(change.mean()), "lo": float(low), "hi": float(high),
            "definition": "[(edited4-clean4)-(edited2-clean2)] per prompt, then average; positive is attenuation of a refusal-lowering edit.",
        },
        "dory_existing_full_joint_cohort": {
            "n": len(full_dory), "clean_2_pct": full_dory[2, "clean"].mean(),
            "edited_2_pct": full_dory[2, "edited"].mean(), "clean_4_pct": full_dory[4, "clean"].mean(),
            "edited_4_pct": full_dory[4, "edited"].mean(), "depth_by_edit_pp": contrast.mean(),
            "lo": full_lo, "hi": full_hi,
        },
        "fixed_trace_diagnostics": "Separate historical teacher-forced traces and token-weighted averages. RMS is unsigned magnitude, not refusal probability. top1 compares with the final clean argmax at that depth. Pooled summaries cannot yield between-prompt uncertainty.",
        "sources_relative_to_data_runs": sources,
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
