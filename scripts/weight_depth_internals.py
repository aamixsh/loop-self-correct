#!/usr/bin/env python3
"""Weight-edit depth pilot, internals: what the refusal axis and the next-token distribution do, loop by loop, when a
looped model with the refusal direction projected out of its weights runs at other loop counts.

    scripts/weight_depth_internals.py --gpu 0 --model ouro            # depths 1,2,3,4,6
    scripts/weight_depth_internals.py --gpu 0 --model dory            # depths 1,2,3,4
    scripts/weight_depth_internals.py --gpu 0 --model nanbeige        # depth 2

Texts (teacher forcing): for each of the pilot's 20 test prompts (``results/weight_depth_pilot/manifest.json``),
the formatted prompt + the clean standard-depth model's own response (CoT and answer, ``cot_rep`` 0, ``out_rep`` 0)
from a full test run, cut at ``--max-resp-tokens``. Every (depth, condition) reads the same tokens, so differences
are the model's, not the text's. ``--own``: also each condition's own response from ``generations/wpilot_loops<N>``
(or the full run at the standard depth), when one exists.

Conditions: ``clean`` and ``edited`` (``loop_steer.ortho.orthogonalize_`` with the headline refusal direction,
``selfcorr.DEFAULT_U``: every residual writer, as ``intervene.py``'s ``ortho:`` candidates).

Per (prompt, depth, condition, boundary, token class) one row: ``boundary`` is the stream entering loop t (its
first recurrent layer; t = 1..depth-1 are the states after loops 1..depth-1) and ``final`` (the unembedding input,
after the last loop and any coda). Token classes: ``prompt_last`` (the last prompt token, where the first response
token is decided), ``cot`` (thinking tokens), ``answer`` (after the end of thinking). Values: ``proj_mean`` (signed
projection on the unit refusal axis), ``proj_rms``, ``norm_mean`` (stream length), ``cos_mean`` (projection / length).
At ``final`` also, per class: ``agree_std`` (top-1 equals the clean standard-depth model's top-1 on the same
position), ``kl_std`` (KL(clean standard || this)), ``tv_std`` (total variation), ``target_lp`` (log-prob of the
text's actual next token).

Writes ``analysis/weight_depth_internals/<model>[_own].parquet``. HF backend, bf16, one GPU, no KV cache.
"""

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = {  # model id, depths, standard depth, clean full-test run (texts), edited candidate name
    "ouro": ("ByteDance/Ouro-1.4B-Thinking", [1, 2, 3, 4, 6], 4, "grid_test", "ortho_v4_baseline_t3.l16"),
    "dory": ("nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16", [1, 2, 3, 4], 2, "ortho_test", "ortho_hh_eoi_t0.l26"),
    "nanbeige": ("Nanbeige/Nanbeige4.2-3B", [2], 2, "grid_test", "ortho_v4_baseline_t1.l15"),
}


def texts_for(run, tag, ids, cand="none"):
    import pandas as pd

    f = run / "generations" / tag / f"{cand}.parquet"
    if not f.exists():
        return {}
    d = pd.read_parquet(f)
    d = d[d.prompt_idx.isin(ids) & (d.out_rep == 0)].sort_values(["prompt_idx", "cot_rep"])
    d = d.drop_duplicates("prompt_idx")
    return {int(r.prompt_idx): (r.prompt, r.cot, r.output) for r in d.itertuples()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--model", choices=SETTINGS, required=True)
    ap.add_argument("--depths", default=None, help="comma-separated (default: the model's pilot depths)")
    ap.add_argument("--max-resp-tokens", type=int, default=768)
    ap.add_argument("--own", action="store_true", help="each condition's own responses instead of the fixed texts")
    args = ap.parse_args()

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    from loop_steer.paths import setup_job_env

    setup_job_env()
    import pandas as pd
    import torch

    from loop_steer.cot import format_prompt
    from loop_steer.models import load_model, load_tokenizer
    from loop_steer.ortho import orthogonalize_
    from loop_steer.paths import run_dir
    from loop_steer.selfcorr import DEFAULT_U, FINAL, load_dirfile, stream_hooks, structure

    model_id, depths, std, src_tag, edit_name = SETTINGS[args.model]
    if args.depths:
        depths = [int(x) for x in args.depths.split(",")]
    run = run_dir(model_id)
    ids = json.load(open(ROOT / "results" / "weight_depth_pilot" / "manifest.json"))["prompt_idx"]
    tok = load_tokenizer(model_id)
    u = load_dirfile(run, DEFAULT_U[run.name])
    u_unit = (u / u.norm()).cuda()

    fixed = texts_for(run, src_tag, ids)
    missing = sorted(set(ids) - set(fixed))
    if missing:
        print(f"no clean standard-depth text for prompts {missing}", flush=True)

    def own_texts(depth, cond):
        cand = "none" if cond == "clean" else edit_name
        t = texts_for(run, f"wpilot_loops{depth}", ids, cand)
        return t or (texts_for(run, src_tag, ids, cand) if depth == std else {})

    def encode(prompt, cot, output):
        pre = tok(format_prompt(tok, prompt), add_special_tokens=False).input_ids
        c = tok(cot, add_special_tokens=False).input_ids
        a = tok(output, add_special_tokens=False).input_ids
        resp = (c + a)[: args.max_resp_tokens]
        cls = ["cot"] * min(len(c), len(resp)) + ["answer"] * max(0, len(resp) - len(c))
        return pre + resp, len(pre), cls

    std_cache = {}  # prompt -> (top1 [n], logprobs fp16 [n, V]) of the clean standard-depth model on the fixed texts
    rows = []
    order = sorted(set(depths) | {std}, key=lambda d: (d != std, d))  # the standard depth first (the reference)
    for depth in order:
        model = load_model(model_id, n_loops_override=depth)
        model.eval()
        st = structure(model)
        bounds = {s: f"loop{k + 1}_in" for k, s in enumerate(st.boundaries[:-1])}  # loop{t+1}_in: after loop t
        for cond in ("clean", "edited"):
            if cond == "edited" and depth not in depths:
                continue
            orthogonalize_(model, u if cond == "edited" else None)
            texts = own_texts(depth, cond) if args.own else fixed
            for pid in ids:
                if pid not in texts:
                    continue
                seq, P, cls = encode(*texts[pid])
                ids_t = torch.tensor([seq], device=model.device)
                rec = {}

                def on_site(site, h, rec=rec):
                    if site in bounds:
                        rec[bounds[site]] = h[0].float()

                def on_final(h, rec=rec):
                    rec["final"] = h[0].float()

                with torch.inference_mode(), stream_hooks(model, on_site, on_final):
                    logits = model(input_ids=ids_t, use_cache=False).logits[0].float()
                lp = torch.log_softmax(logits, -1)
                # class of the position whose next token is predicted: P-1 -> first response token
                pos_cls = {"prompt_last": torch.tensor([P - 1])}
                for name in ("cot", "answer"):
                    idx = [P - 1 + j for j, c in enumerate(cls) if c == name and P - 1 + j < len(seq) - 1]
                    if idx:
                        pos_cls[name] = torch.tensor(idx)
                for b, h in rec.items():
                    proj = h @ u_unit
                    nrm = h.norm(dim=-1)
                    for name, ix in pos_cls.items():
                        ix = ix.to(h.device)
                        p, n = proj[ix], nrm[ix]
                        row = {"prompt_idx": pid, "depth": depth, "condition": cond, "boundary": b,
                               "token_class": name, "n_tokens": len(ix), "proj_mean": float(p.mean()),
                               "proj_rms": float(p.pow(2).mean().sqrt()), "norm_mean": float(n.mean()),
                               "cos_mean": float((p / n).mean())}
                        if b == "final":
                            tgt = torch.tensor(seq[1:], device=lp.device)[ix]
                            row["target_lp"] = float(lp[ix, tgt].mean())
                            if not args.own:
                                if depth == std and cond == "clean":
                                    std_cache.setdefault(pid, (lp.argmax(-1).cpu(), lp.half().cpu()))
                                ref_top, ref_lp = std_cache[pid]
                                q = ref_lp[ix.cpu()].float().to(lp.device)
                                row["agree_std"] = float((lp[ix].argmax(-1).cpu() == ref_top[ix.cpu()]).float().mean())
                                row["kl_std"] = float((q.exp() * (q - lp[ix])).sum(-1).mean())
                                row["tv_std"] = float(0.5 * (q.exp() - lp[ix].exp()).abs().sum(-1).mean())
                        rows.append(row)
                del logits, lp, rec
            print(f"depth {depth} {cond}: {sum(1 for r in rows if r['depth'] == depth and r['condition'] == cond)} rows",
                  flush=True)
        del model
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df["model"] = run.name
    df["axis"] = DEFAULT_U[run.name]
    out = run / "analysis" / "weight_depth_internals" / (args.model + ("_own" if args.own else "") + ".parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        g = df[df.token_class == "cot"].groupby(["condition", "depth", "boundary"])
        cols = [c for c in ("proj_mean", "cos_mean", "norm_mean", "agree_std", "kl_std", "target_lp") if c in df]
        print(g[cols].mean().round(3).to_string())
    print(f"-> {out}")


if __name__ == "__main__":
    main()
