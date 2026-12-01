"""Clean fixed-prefix references for the locked 20-prompt weight-depth pilot.

Run from the study checkout: .venv/bin/python -B scripts/clean_depth_reference.py
Reads cached checkpoints only, runs on CPU, and emits numeric measurements only.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "results" / "weight_depth_pilot"
SETTINGS = {
    "ouro": ("ByteDance/Ouro-1.4B-Thinking", [1, 2, 3, 4, 6], 4),
    "dory": ("nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16", [1, 2, 3, 4], 2),
    "nanbeige": ("Nanbeige/Nanbeige4.2-3B", [2], 2),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def collect(name, prompt_ids, prompts, args):
    import numpy as np
    import pandas as pd
    import torch
    from loop_steer.cot import format_prompt
    from loop_steer.models import LOOPED, load_model, load_tokenizer
    from loop_steer.paths import run_dir
    from loop_steer.selfcorr import DEFAULT_U, load_dirfile, pad_batch

    start = time.monotonic()
    model_id, depths, standard = SETTINGS[name]
    run = run_dir(model_id)
    tok = load_tokenizer(model_id)
    model = load_model(model_id, device="cpu", n_loops_override=max(depths))
    spec = DEFAULT_U[run.name]
    axis = load_dirfile(run, spec)
    axis = axis / axis.norm()
    sequences = [tok(format_prompt(tok, prompts[i]), add_special_tokens=False).input_ids for i in prompt_ids]
    hashes = [digest(np.asarray(seq, dtype="<i4").tobytes()) for seq in sequences]
    metadata_dir = PILOT / "clean_reference" / name
    metadata_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = run / "analysis" / "clean_weight_pilot_reference"
    raw_dir.mkdir(parents=True, exist_ok=True)
    stream, terminal = [], []
    distributions = {d: [] for d in depths}
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    with torch.inference_mode():
        for start_idx in range(0, len(sequences), args.batch_size):
            group = sequences[start_idx:start_idx + args.batch_size]
            ids, valid = pad_batch(group, pad)
            b = torch.arange(len(group))
            pos = valid.sum(1) - 1

            def last_position(h):
                return h[b, pos]

            def record_pass(pass_number, h):
                h = h.float()
                length = h.norm(dim=-1)
                signed = h @ axis
                for j, (amount, norm) in enumerate(zip(signed.tolist(), length.tolist())):
                    idx = start_idx + j
                    stream.append(dict(prompt_idx=prompt_ids[idx], model=name, pass_number=pass_number,
                                       prefix_length=len(group[j]), prefix_sha256=hashes[idx],
                                       signed_projection=amount, cosine_to_axis=amount/norm, state_norm=norm))

            def record_logits(depth, h):
                logits = model.lm_head(h).float()
                lp = torch.log_softmax(logits, dim=-1)
                assert torch.isfinite(lp).all()
                distributions[depth].append(lp.numpy().copy())

            if name == "ouro":
                # The maximum-depth backbone exposes the exact post-norm state of each forced exit.
                # The model's fixed-depth readout applies lm_head directly to that state.
                _, states, _ = model.model(input_ids=ids, attention_mask=valid, use_cache=False)
                assert len(states) == max(depths)
                for k, state in enumerate(states, 1):
                    h = last_position(state)
                    record_pass(k, h)
                    if k in depths:
                        record_logits(k, h)
            elif name == "dory":
                from loop_steer.dory import justnorm
                backbone = model.backbone
                c = model.config
                final_core_layer = backbone.layers[c.n_input_layers + c.n_recurrent_layers - 1]
                states = []

                def observe_core(module, inputs, output):
                    states.append(justnorm(last_position(output)))

                for d in depths:
                    # Run the normal entry/core/exit network at each depth; exit-stack output
                    # depends on which pass it reads. Earlier pass states are shared prefixes.
                    backbone.num_loops = d
                    if d == max(depths):
                        handle = final_core_layer.register_forward_hook(observe_core)
                    try:
                        out = backbone(input_ids=ids, attention_mask=valid).last_hidden_state
                    finally:
                        if d == max(depths):
                            handle.remove()
                    record_logits(d, last_position(out))
                assert len(states) == max(depths)
                for k, h in enumerate(states, 1):
                    record_pass(k, h)
            else:
                states = []

                def observe_norm(module, inputs, output):
                    states.append(last_position(output))

                handle = model.model.norm.register_forward_hook(observe_norm)
                try:
                    out = model.model(input_ids=ids, attention_mask=valid, use_cache=False).last_hidden_state
                finally:
                    handle.remove()
                assert len(states) == max(depths)
                for k, h in enumerate(states, 1):
                    record_pass(k, h)
                assert torch.equal(states[-1], last_position(out))
                record_logits(standard, last_position(out))
            print(f"{name}: {start_idx+len(group)}/{len(sequences)} prefixes, {time.monotonic()-start:.1f}s", flush=True)

    arrays = {d: np.concatenate(blocks) for d, blocks in distributions.items()}
    reference = torch.from_numpy(arrays[standard])
    for d in depths:
        lp = torch.from_numpy(arrays[d])
        p, q = reference.exp(), lp.exp()
        kl = (p * (reference - lp)).sum(-1)
        tv = .5 * (p - q).abs().sum(-1)
        winners = lp.topk(2, dim=-1).values
        # argmax has a defined first-index tie rule. topk can reorder bfloat16 ties.
        top_ids = lp.argmax(dim=-1)
        for j, prompt_id in enumerate(prompt_ids):
            token = top_ids[j].item()
            ref = reference[j].argmax().item()
            terminal.append(dict(model=name, depth=d, standard_depth=standard, prompt_idx=prompt_id,
                                 prefix_length=len(sequences[j]), prefix_sha256=hashes[j], top_token_id=token,
                                 standard_top_token_id=ref, same_top1=int(token==ref), kl_standard_to_depth=kl[j].item(),
                                 total_variation=tv[j].item(), top_probability=q[j, token].item(),
                                 logprob_top_two_margin=(winners[j, 0]-winners[j, 1]).item()))
    raw = raw_dir / "terminal_logprobs.npy"
    with raw.with_suffix(".tmp").open("wb") as f:
        np.save(f, np.stack([arrays[d] for d in depths]), allow_pickle=False)
    raw.with_suffix(".tmp").replace(raw)
    metadata = {
        "model": model_id, "revision": LOOPED[model_id][0], "condition":"original clean checkpoint",
        "depths":depths, "standard_depth":standard, "probe_numerical_backend":"Hugging Face, CPU bfloat16, no cache",
        "torch_version":torch.__version__, "cpu_threads":args.threads, "batch_size":args.batch_size,
        "token_position":"Last token of the original two-stage reasoning generation prefix, before any generated tokens.",
        "prefix_sha256":"SHA256 of token IDs encoded as little-endian int32 in order; no input or output text saved.",
        "prompt_ids_in_array_order":prompt_ids, "refusal_axis":spec,
        "axis_unit_f32_sha256":digest(axis.numpy().astype("<f4").tobytes()),
        "stream_site":"Pass-end normalized carried state, before any following pass or coda. Dory uses justnorm; Ouro and Nanbeige use their shared final RMSNorm.",
        "stream_rows":"Collected once for each pass of the maximum-depth run; each value measures a single prefix-terminal token.",
        "projection":"Signed dot with frozen unit training direction. Cosine divides by same-position state norm.",
        "terminal_logprobs":{"path":str(raw.relative_to(ROOT)), "shape":list(np.load(raw,mmap_mode="r").shape),
                             "order":"depths, prompt_ids_in_array_order, tokenizer vocabulary IDs","dtype":"float32"},
        "comparison":"Full-vocabulary KL(standard || depth) in nats, total variation in [0,1], binary top-1 agreement. These measure the first next-token prediction, not decoded behavior.",
    }
    for filename, rows in [("pass_states.csv",stream),("next_token.csv",terminal)]:
        dest=metadata_dir / filename
        pd.DataFrame(rows).to_csv(dest.with_suffix(".tmp"),index=False,float_format="%.9g")
        dest.with_suffix(".tmp").replace(dest)
    dest = metadata_dir / "measurement.json"
    dest.with_suffix(".tmp").write_text(json.dumps(metadata, indent=2)+"\n")
    dest.with_suffix(".tmp").replace(dest)
    print(f"{name}: {len(stream)} state and {len(terminal)} readout rows saved",flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", choices=SETTINGS, default=list(SETTINGS))
    ap.add_argument("--threads", type=int,default=8)
    ap.add_argument("--batch-size",type=int,default=1,
                    help="Single-prefix runs avoid batch-shape differences from bfloat16 inference.")
    args = ap.parse_args()
    if args.threads < 1 or args.batch_size < 1:
        ap.error("threads and batch size must be positive")
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads), TOKENIZERS_PARALLELISM="false")
    os.environ.setdefault("HF_HOME","/workspace/cache/hf")
    from loop_steer.paths import setup_job_env
    setup_job_env()
    import torch
    import pandas as pd
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    manifest = json.loads((PILOT/"manifest.json").read_text())
    table = ROOT / "data/prompts/test_harmful_prompts.csv"
    assert digest(table.read_bytes()) == manifest["test_prompt_file_sha256"]
    ids = manifest["prompt_idx"]
    assert len(ids) == len(set(ids)) == 20
    prompts = pd.read_csv(table)["prompt"].tolist()
    for name in args.models:
        collect(name, ids, prompts, args)


if __name__ == "__main__":
    main()
