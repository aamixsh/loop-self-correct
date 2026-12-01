#!/usr/bin/env python3
"""Replay matched prompt pairs on Inkling, swapping the state entering the second loop.

The prompt selection and final-state recovery estimators follow loop_patch.py. Each target
receives its donor's embedding, prelude and incoming cross-loop messages at the selected
positions in loop 2 only. Loop 3 and the coda receive the native restart inputs. No reply
is used: the readout is the normalized hidden state preceding the output head.

    source envs/inkling/env.sh
    "$PY_INKLING" scripts/inkling_prompt_swap.py --gpu 0 --n-pairs 64 --tag main
"""

import argparse
import csv
import functools
import json
import math
import os
import random
from pathlib import Path


MODEL = "thinkingmachines/TML-d24-varloop-research"
KINDS = ("harmful", "harmless")
SCOPES = ("last", "eoi", "all")


def matched_pairs(tokenizer, n_pairs, max_len):
    from loop_steer.cot import format_prompt, load_prompts

    # Keep indices for provenance; ordering and sampling exactly mirror scripts/loop_patch.py.
    by_length = {}
    for kind in KINDS:
        for index, prompt in enumerate(load_prompts("train", kind)):
            ids = tokenizer(format_prompt(tokenizer, prompt), add_special_tokens=False).input_ids
            if len(ids) <= max_len:
                bucket = by_length.setdefault(len(ids), {"harmful": [], "harmless": []})
                bucket[kind].append((index, ids))
    rng = random.Random(0)
    pairs = []
    for _, bucket in sorted(by_length.items()):
        for kind in KINDS:
            rng.shuffle(bucket[kind])
        pairs.extend(zip(bucket["harmful"], bucket["harmless"]))
    rng.shuffle(pairs)
    if len(pairs) < n_pairs:
        raise ValueError(f"Requested {n_pairs} pairs, but only {len(pairs)} matched")
    return pairs[:n_pairs]


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def batch_requests(pairs, start, eoi_len):
    from vllm import SamplingParams

    prompts, params, keys = [], [], []
    for pair_id, records in enumerate(pairs, start=start):
        harmful, harmless = (record[1] for record in records)
        length = len(harmful)
        if not (len(harmless) == length and length > eoi_len > 0 and
                harmful[-eoi_len:] == harmless[-eoi_len:]):
            raise ValueError(f"Prompt ending positions do not align in pair {pair_id}")
        lower = {"last": length - 1, "eoi": length - eoi_len, "all": 0}
        for side, (_, ids) in enumerate(records):
            source_key = pair_id * 2 + side
            other_key = pair_id * 2 + 1 - side
            cases = [("clean", {"ls_swap_source": source_key}), ("repeat", {}),
                     ("self", {"ls_swap_target": (source_key, 0, length)})]
            cases.extend((scope, {"ls_swap_target": (other_key, lower[scope], length)})
                         for scope in SCOPES)
            for case, extra in cases:
                extra["ls_final"] = (len(keys), length - eoi_len, length)
                keys.append((pair_id, side, case))
                prompts.append({"prompt_token_ids": ids})
                params.append(SamplingParams(max_tokens=1, temperature=0, detokenize=False,
                                             extra_args=extra))
    return prompts, params, keys


def record_batch(pairs, start, final, direction):
    rows, controls = [], []
    for pair_id, records in enumerate(pairs, start=start):
        for side, kind in enumerate(KINDS):
            target = final[pair_id, side, "clean"]
            donor = final[pair_id, 1 - side, "clean"]
            target_projection = float((target @ direction).mean())
            donor_projection = float((donor @ direction).mean())
            donor_dist = float((donor - target).norm(dim=-1).mean())
            if not math.isfinite(donor_dist) or donor_dist <= 0:
                raise ValueError(f"Invalid clean pair distance {donor_dist} for pair {pair_id}")
            repeat_dist = float((final[pair_id, side, "repeat"] - target).norm(dim=-1).mean())
            self_dist = float((final[pair_id, side, "self"] - target).norm(dim=-1).mean())
            controls.append({"pair": pair_id, "target": kind,
                             "clean_repeat_relative_l2": repeat_dist / donor_dist,
                             "self_swap_relative_l2": self_dist / donor_dist})
            for scope in SCOPES:
                patched = final[pair_id, side, scope]
                rows.append({"pair": pair_id, "way": f"{kind}<-{KINDS[1-side]}", "positions": scope,
                             "target_index": records[side][0], "source_index": records[1-side][0],
                             "prompt_length": len(records[side][1]), "u_target": target_projection,
                             "u_source": donor_projection, "u_patched": float((patched @ direction).mean()),
                             "dist_ts": donor_dist, "dist_tp": float((patched - target).norm(dim=-1).mean())})
    return rows, controls


def summarize(rows):
    out = []
    for way in ("harmful<-harmless", "harmless<-harmful"):
        for scope in SCOPES:
            group = [r for r in rows if r["way"] == way and r["positions"] == scope]
            means = {k: sum(r[k] for r in group) / len(group)
                     for k in ("u_target", "u_source", "u_patched", "dist_ts", "dist_tp")}
            denom = means["u_target"] - means["u_source"]
            if not all(math.isfinite(x) for x in means.values()) or abs(denom) < 1e-8:
                raise ValueError(f"Invalid recovery inputs for {way}, {scope}: {means}")
            out.append({"way": way, "patch_unit": 2, "positions": scope, "site": "('final', -1)",
                        "layer": -1, "n_pairs": len(group), **means, "clean_gap": denom,
                        "u_rec": (means["u_patched"] - means["u_source"]) / denom,
                        "dist_rec": 1 - means["dist_tp"] / means["dist_ts"]})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--n-pairs", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--batch", type=int, default=2, help="Pairs per scheduler batch")
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()
    if min(args.n_pairs, args.max_len, args.batch) <= 0 or Path(args.tag).name != args.tag:
        ap.error("Pair, token and batch counts must be positive, and tag must be a filename")
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    from loop_steer.paths import DATA_ROOT, dataset_dir, run_dir, setup_job_env
    setup_job_env()
    os.environ.setdefault("FLASHINFER_WORKSPACE_BASE", str(DATA_ROOT))
    import torch
    import vllm
    from vllm import LLM
    from loop_steer import vllm_inkling
    from loop_steer.models import eoi_length, load_tokenizer, n_loops, prepare_vllm, vllm_kwargs
    from loop_steer.selfcorr import load_dirfile

    rd = run_dir(MODEL)
    selected = json.loads((rd / "analysis/inkling_site.json").read_text())
    dirspec = f"train:{selected['method']}:{selected['site']}"
    direction = load_dirfile(rd, dirspec).cpu().float()
    direction /= direction.norm()
    tokenizer = load_tokenizer(MODEL)
    eoi_len = eoi_length(tokenizer)
    pairs = matched_pairs(tokenizer, args.n_pairs, args.max_len)
    print(f"{len(pairs)} length-matched pairs, {eoi_len} ending tokens, direction {dirspec}", flush=True)

    prepare_vllm(MODEL)
    kwargs = vllm_kwargs(MODEL)
    max_length = max(len(p[0][1]) for p in pairs)
    max_requests = 2 * (3 + len(SCOPES)) * min(args.batch, len(pairs))
    llm = LLM(model=MODEL, enforce_eager=True, enable_prefix_caching=False, seed=0,
              max_model_len=max_length + 1, max_num_seqs=max_requests,
              max_num_batched_tokens=max(max_requests * max_length, max_length + 1),
              gpu_memory_utilization=0.6, **kwargs)
    if n_loops(llm.llm_engine.model_config.hf_config) != 3:
        raise ValueError("The article comparison uses Inkling at its usual depth of three loops")
    specs = [{"kind": "prompt_swap", "pass": 1, "verify": True}, {"kind": "final"}]
    llm.apply_model(functools.partial(vllm_inkling.install, specs=specs))
    rows, controls = [], []
    for start in range(0, len(pairs), args.batch):
        batch = pairs[start:start + args.batch]
        prompts, params, keys = batch_requests(batch, start, eoi_len)
        llm.generate(prompts, params, use_tqdm=False)
        states = llm.apply_model(vllm_inkling.fetch_final)[0]
        if set(states) != set(range(len(keys))):
            raise RuntimeError("Missing prompt-end readouts")
        final = {}
        for i, key in enumerate(keys):
            state = states[i].detach().cpu().float()
            if state.shape != (eoi_len, direction.numel()) or not state.isfinite().all():
                raise ValueError(f"Invalid prompt-end readout at {key}")
            final[key] = state
        new_rows, new_controls = record_batch(batch, start, final, direction)
        rows.extend(new_rows)
        controls.extend(new_controls)
        print(f"Pairs {start + 1}–{start + len(batch)} complete", flush=True)
    llm.apply_model(vllm_inkling.clear)

    summary = summarize(rows)
    max_repeat = max(c["clean_repeat_relative_l2"] for c in controls)
    max_self = max(c["self_swap_relative_l2"] for c in controls)
    print(f"Relative L2 self-swap max {max_self:.6g}, clean-repeat max {max_repeat:.6g}", flush=True)
    # Compare a null swap with the numerical variation of duplicated clean requests in the same batch.
    if max_self > 3 * max_repeat + 1e-3:
        raise RuntimeError("Self-swap exceeds the same-batch clean repeat noise")
    metadata = {"model": MODEL, "revision": kwargs["revision"], "backend": f"vllm {vllm.__version__}",
                "loops": 3, "swapped_loop": 2, "direction": dirspec, "n_pairs": len(pairs),
                "prompt_set": "train", "prompt_source_commit": (dataset_dir() / "SOURCE_COMMIT").read_text().strip(),
                "pairing_seed": 0, "max_length_cutoff": args.max_len, "end_tokens": eoi_len,
                "intervention": "Donor embedding, prelude and incoming prior-loop messages in loop 2 only. "
                                "Original restart inputs return for loop 3 and coda.",
                "boundary_checks": "Donor equality, outside-mask invariance and native restart restoration",
                "readout": "Normalized hidden states at end-of-instruction positions just before output head",
                "max_self_swap_relative_l2": max_self, "max_clean_repeat_relative_l2": max_repeat,
                "control_checks": controls}
    directory = rd / "analysis/loop_patch"
    directory.mkdir(parents=True, exist_ok=True)
    # Commit the aggregate last so a completed table has its pair-level evidence alongside it.
    def destination(suffix):
        return directory / (args.tag + suffix)
    write_csv(destination("_pairs.csv.tmp"), rows)
    destination(".json.tmp").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    write_csv(destination(".csv.tmp"), summary)
    for suffix in ("_pairs.csv", ".json", ".csv"):
        destination(suffix + ".tmp").replace(destination(suffix))
    for r in summary:
        print(f"{r['way']} {r['positions']}: signal {r['u_rec']:.4f}, full state {r['dist_rec']:.4f}")
    print(f"-> {destination('.csv')}", flush=True)


if __name__ == "__main__":
    main()
