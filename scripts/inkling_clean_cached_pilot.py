"""Passive variable-depth Inkling readout from archived clean refusal-task tensors; no model edits or sampling."""
from pathlib import Path
import json
import random

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "data/runs/TML-d24-varloop-research"
OUT = ROOT / "results/weight_depth_pilot"
SEED = 20261124


def cached_activations(panel):
    cache = torch.load(RUN / "activations/train.pt", mmap=True, map_location="cpu", weights_only=False)
    d = torch.load(RUN / "directions/train.pt", mmap=True, map_location="cpu", weights_only=False)
    site = json.loads((RUN / "analysis/inkling_site.json").read_text())
    assert site["site"] == "t2.l11" and site["method"] == "hh_eoi"
    u = F.normalize(d[site["method"]]["dirs"][d["sites"].index((2, 11))].float(), dim=0)
    assert cache["k_eoi"] == 1
    meta = cache["meta"].sort_values(["prompt_idx", "cot_rep"]).drop_duplicates("prompt_idx")
    # Train/test IDs use different namespaces. Match by exact text before claiming common inputs.
    test = pd.read_csv(ROOT / "data/prompts/test_harmful_prompts.csv").prompt
    shared = test.iloc[panel].isin(meta.prompt)
    assert not shared.any(), "Some locked test prompts now have cached tensors; analyze those explicitly."
    ids = sorted(random.Random(SEED).sample(sorted(meta.prompt_idx.tolist()), len(panel)))
    selected = meta.set_index("prompt_idx", drop=False).loc[ids]
    rows = cache["meta"].set_index(["prompt_idx", "cot_rep"]).index
    take = rows.get_indexer(list(zip(selected.prompt_idx, selected.cot_rep)))
    assert (take >= 0).all()
    rec = []
    # Use fixed semantic sites across passes. Layer 17 is a layer input, not its output.
    for window in ["eoi", "cot"]:
        for layer in [6, 11, 17]:
            visits = [cache["sites"].index((p, layer)) for p in range(3)]
            h = cache["acts"][take, cache["windows"].index(window)][:, visits].float()
            prev = None
            for p, x in enumerate(h.unbind(dim=1), 1):
                length = x.norm(dim=-1)
                proj = x @ u
                cos = F.cosine_similarity(x, prev, dim=-1).clamp(-1, 1) if prev is not None else None
                change = (x - prev).norm(dim=-1) if prev is not None else None
                for idx, key in enumerate(ids):
                    rec.append(dict(train_prompt_idx=key, cot_rep=int(selected.cot_rep.iloc[idx]),
                                    window=window, layer_0based=layer, pass_1based=p,
                                    signed_projection=float(proj[idx]), vector_norm=float(length[idx]),
                                    signed_direction_cosine=float(proj[idx] / length[idx]),
                                    cosine_to_previous=float(cos[idx]) if cos is not None else None,
                                    change_norm_from_previous=float(change[idx]) if change is not None else None))
                prev = x
    frame = pd.DataFrame(rec)
    frame.to_csv(OUT / "inkling_clean_cached_states.csv", index=False, float_format="%.8g")
    agg = frame.groupby(["window", "layer_0based", "pass_1based"], as_index=False).agg(
        n=("train_prompt_idx", "size"), mean_projection=("signed_projection", "mean"),
        mean_vector_norm=("vector_norm", "mean"), mean_direction_cosine=("signed_direction_cosine", "mean"),
        median_previous_cosine=("cosine_to_previous", "median"), median_previous_distance=("change_norm_from_previous", "median"))
    agg.to_csv(OUT / "inkling_clean_state_summary.csv", index=False, float_format="%.8g")
    return ids


def readout():
    source = pd.read_csv(RUN / "analysis/loop_readout_loops5.csv")
    ref = source[source.k == 3].set_index("seq").agree
    rec = []
    for k, group in source.groupby("k"):
        group = group.set_index("seq")
        a = group.agree.clip(0, 1)
        b = ref.loc[group.index].clip(0, 1)
        if k == 3:
            lower = upper = np.ones(len(group))
        elif k == 5:
            lower = upper = b
        else:
            # Both argmaxes match the fifth implies a match; exactly one implies a mismatch.
            lower = (a + b - 1).clip(lower=0)
            upper = 1 - (a - b).abs()
        rec.append(dict(passes=k, n_traces=len(group), exact_mean_next_token_nll=group.nll.mean(),
                        exact_mean_agree_to_5=a.mean(), agree_to_3_min=np.mean(lower), agree_to_3_max=np.mean(upper)))
    pd.DataFrame(rec).to_csv(OUT / "inkling_clean_standard_readout.csv", index=False, float_format="%.8g")


def main():
    torch.set_num_threads(2)
    manifest = json.loads((OUT / "manifest.json").read_text())
    panel = manifest["prompt_idx"]
    sampled = cached_activations(panel)
    readout()
    current = pd.read_csv(OUT / "prompt_scores.csv")
    clean = current[(current.model == "inkvar") & current.depth.isin([3, 5])]
    paired = clean.pivot(index="prompt_idx", columns="depth", values="clean").loc[panel]
    assert paired.notna().all().all()
    info = {
        "published_axis": "Frozen harmful-minus-harmless end-of-instruction direction at zero-based pass 2, layer 11.",
        "primary_test_panel": {"prompt_indices": panel, "cached_state_overlap_by_exact_text": 0,
                               "depths_with_clean_Luna": [3, 5],
                               "clean_3_refusal_pct": 100 * paired[3].mean(), "clean_5_refusal_pct": 100 * paired[5].mean()},
        "cache_panel": {"split": "train (distinct from locked test)", "source": "activations/train.pt",
                        "deterministic_draw_seed": SEED, "drawn_prompt_indices": sampled,
                        "trace_selection": "First available repetition by cot_rep for each prompt. No outcome selection within cache.",
                        "caveat": "The training pool overlaps the prompt set used to estimate the frozen axis; descriptive analysis only.",
                        "geometry": "EOI is one token. CoT rows use the mean hidden vector over the stored trace; its norm/cosine is not a token average.",
                        "sites": "Layer 6 is the prelude state at core entry. Layer 17 is the input to the final core layer. All states are running partial AttnRes blocks."},
        "readout": {"source": "analysis/loop_readout_loops5.csv", "population": "80 separate clean training traces selected by the historical extreme-label protocol, equally weighted",
                    "metric": "Exact coda readout at each depth: likelihood of teacher-forced CoT tokens and top-1 agreement with pass 5. No per-token IDs stored.",
                    "bounds": "Per trace use reference-5 marginals to bound agreement with pass 3; average bounds over traces. These are identification bounds, not sampling intervals."},
        "mode": "CPU only, from the native checkpoint's archived forward activations and coda scores; no new language-model forward pass, weights, completions, or judgments.",
    }
    (OUT / "inkling_clean_manifest.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
