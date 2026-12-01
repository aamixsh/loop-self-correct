"""Export the measured quantities used in the mechanism figures from existing runs.

Run with the study's Python environment from any directory. Input files contain
aggregate measurements; nothing here runs inference or modifies a checkpoint.
"""
import json
import sys
from pathlib import Path

import pandas as pd


SITE = Path(__file__).resolve().parents[1]
RUNS = (SITE / "data/runs").resolve()  # data/ may be a symlink to bulk storage
DATA = SITE / "artifacts/data"
DORY = "NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"
OURO = "Ouro-1.4B-Thinking"
NANBEIGE = "Nanbeige4.2-3B"


def reinjection_summary():
    inputs = [RUNS / DORY / "analysis" / f"dory_reinject{suffix}.csv"
              for suffix in ("", "_span", "_u")]
    frame = pd.concat([pd.read_csv(path) for path in inputs]).drop_duplicates(
        ["condition", "kind", "loop", "layer", "what", "window", "dir"]
    )
    selected = {
        "clean": "Unedited", "abl12": "Usual copy",
        "abl12+umean34": "Refusal component held constant",
        "abl12+rmean34": "Random component held constant", "abl12+drop34": "Copy omitted",
    }
    cells = frame.query("kind == 'layer' and dir == 'u' and window == 'cot' "
                        "and loop in [3, 4] and 16 <= layer < 56")
    means = cells.groupby("condition").sep.mean()
    loss = frame.query("kind == 'nll'").set_index("condition")[["mean_ref", "mean_com"]]
    rows = []
    for condition, label in selected.items():
        assert len(cells[cells.condition == condition]) == 80
        rows.append(dict(condition=label, signal_pct=100 * means[condition] / means["clean"],
                         next_token_nll=loss.loc[condition].mean()))
    return pd.DataFrame(rows)


def inkling_input_summary():
    sys.path.insert(0, str(SITE / "scripts"))
    import export_blog_data as blog

    rows = []
    for model, run in blog.inkling_rebuild().items():
        for condition, values in run["conds"].items():
            rows.append(dict(checkpoint=model, run_files=run["source"], condition=values["cond"],
                             instruction_signal_pct=values["sep_eoi"], reasoning_signal_pct=values["sep_cot"],
                             next_token_nll=values.get("nll")))
    return pd.DataFrame(rows)


def readout_summary():
    specs = [(DORY, "loops2"), (DORY, "loops4"), (OURO, "loops4"),
             (NANBEIGE, "loops2"), ("Qwen3-8B", "blocks4"),
             ("TML-d24-varloop-research", "loops5"), ("Inkling-2-Mini", "loops3")]
    rows = []
    for model, tag in specs:
        name = f"loop_readout_{tag}.csv"
        data = pd.read_csv(RUNS / model / "analysis" / name)
        assert not data.duplicated(["seq", "k"]).any()
        for k, group in data.groupby("k"):
            rows.append(dict(model=model, source=name, final_depth=int(group["T"].iloc[0]),
                             pass_or_quarter=k, n_traces=len(group),
                             top_token_agreement_pct=100 * group.agree.mean()))
    return pd.DataFrame(rows)


def state_summary():
    rows = []
    for model, directory in [(DORY, "contr_nosink_loops6"), (OURO, "contr_nosink")]:
        folder = RUNS / model / "analysis/perturb" / directory
        config = json.loads((folder / "args.json").read_text())
        drift = pd.read_csv(folder / "drift.csv")
        gain = pd.read_csv(folder / "contraction.csv").query("iter == 0")
        # The final boundary can be an output head; keep only consecutive core entries.
        for entry in drift.iloc[:-1].itertuples():
            draws = gain.loc[gain.unit == entry.unit, "gain"]
            assert len(draws) == 4
            rows.append(dict(model=model, source=directory, entry_from=entry.unit,
                             entry_to=entry.unit + 1, clean_relative_movement_pct=100 * entry.rel_change,
                             relative_input_kick=config["power_eps"], random_starts=len(draws),
                             relative_gain_mean=draws.mean()))
    return pd.DataFrame(rows)


def weight_summary():
    rows = []
    for model, site in [(OURO, "t3l16"), (NANBEIGE, "t1l15")]:
        file = RUNS / model / "analysis" / f"ortho_compare_v4_baseline_{site}.json"
        raw = json.loads(file.read_text())
        run = raw["full"]
        conditions = {key: run[key] for key in ("clean", "ortho")}
        for key, condition in conditions.items():
            for k in range(run["T"]):
                stats = condition["refusal"][str(k)]
                rows.append(dict(model=model, condition=key, completed_passes=k + 1,
                                 total_passes=run["T"], traces=raw["n_seqs"], tokens=raw["n_tokens"],
                                 raw_write_rms=stats["mat_rms"], added_write_rms=stats["write_rms"],
                                 before_boundary_norm_rms=stats["Lin_rms"],
                                 after_boundary_norm_rms=stats["Lout_rms"],
                                 after_boundary_norm_signed_mean=stats["Lout_mean"],
                                 agreement_with_clean_final_top_token_pct=100 * stats["top1"]))
    # The adapted run is distributed as aggregate measurements.
    archived = pd.read_csv(SITE / "artifacts/downloads/weight-projection-traces.csv")
    archived = archived.rename(columns={"completed_loops": "completed_passes", "total_loops": "total_passes"})
    adapted = archived[(archived.model == OURO) & (archived.condition == "adapted")]
    if sorted(adapted.completed_passes) != [1, 2, 3, 4]:
        raise ValueError("Missing archived Ouro measurements")
    return pd.concat([pd.DataFrame(rows), adapted], ignore_index=True)


if __name__ == "__main__":
    for name, summary in [("dory-input-copy", reinjection_summary),
                          ("inkling-input-copy", inkling_input_summary),
                          ("next-token-agreement", readout_summary),
                          ("fixed-prefix-dynamics", state_summary),
                          ("weight-projection-traces", weight_summary)]:
        summary().to_csv(DATA / f"{name}.csv", index=False, float_format="%.6f")
