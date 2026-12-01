#!/usr/bin/env python3
"""How far does a random kick move the model's next-token distribution? Teacher-forced KL from the unkicked model.

    scripts/kick_kl.py --gpu 0 --model nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 --n-loops 4 --tag kickp_loops4 \\
        --sites t0.l36,t1.l36,t2.l36,t3.l36 --eps 0.5,0.7,1,1.5
    scripts/kick_kl.py --gpu 0 --model Qwen/Qwen3-8B --tag kickp --sites l4,l13,l22,l31
    scripts/kick_kl.py ... --sites all --limit 30        # every site (pilot)

The teacher-forced counterpart of ``capability.py`` runs with ``kick:randp<seed>:<site>:eps=<e>``: the unkicked
model's own MATH-500 responses (``capability/<dataset>/<resp-tag>/none.parquet``; prompt + the first
``--max-resp-tokens`` response tokens) are run through the model once clean and once per (site, eps) with problem i's
random direction (``loop_steer.kicks.problem_directions(seed, --limit, D)[i]``, the same one the generation run gives
problem i) added as ``eps * |h| * v`` to the stream entering the site's layer, on every token except position 0 and
attention sinks (``|h| > --sink-ratio`` x the sequence median), as the vLLM kick does.

Per problem, site and eps: ``kl`` = mean over response tokens of KL(clean || kicked) next-token distributions,
``agree`` = share of response tokens whose top-1 token is unchanged, ``kl_last`` = KL at the last response token.
Writes ``analysis/kick_kl/<tag>.parquet``. Sites: ``t<loop>.l<layer>`` / ``l<layer>`` (comma-separated), ``all``
(every site of the run) or ``mid`` (each loop's, or each of 4 dense blocks', middle layer). A site group joined by
``+`` (``t0.l11+t1.l11``) kicks every site of the group in one pass with the same direction and size, as
``kick:randp0:t0.l11:eps=1:apply=0,1`` (dense: ``l4+l13`` as ``layers=4+13``); its rows carry the first site's loop /
layer and ``apply`` = its loops (``"0,1"``; dense: its layers, ``"l4,l13"``; empty for a single site). ``--indep``: the
j-th site of a group gets its own direction, that of seed + j (as ``kick:...:indep=1``); ``apply`` then ends in
``/indep``. HF backend, one GPU.

Inkling (``loop_steer.models.is_inkling``) runs through vLLM as served (NVFP4 experts; ``loop_steer.vllm_inkling``):
the clean and kicked final hidden states at the response positions go through the model's own ``compute_logits``
(LM head and logit soft-cap; the padded vocabulary rows are dropped). Sites: prelude and coda layers are loop 0 (unit
-1 and T), core layers loop = pass; ``mid`` is layer 12 (the core's middle) in every pass. One difference from the HF
path: attention sinks are tokens above ``--sink-ratio`` x the site's median stream norm over clean traces
(``directions/stream_norms.pt``) instead of the sequence's own median.
"""

import argparse
import os
import re


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--model", required=True)
    ap.add_argument("--n-loops", type=int, default=None)
    ap.add_argument("--dataset", default="math500")
    ap.add_argument("--tag", required=True, help="output name; also the capability tag of the responses by default")
    ap.add_argument("--resp-tag", default=None, help="capability tag whose none.parquet holds the clean responses")
    ap.add_argument("--sites", default="mid")
    ap.add_argument("--eps", default="0.5,0.7,1,1.5")
    ap.add_argument("--seed", type=int, default=0, help="randp seed (as kick:randp<seed>)")
    ap.add_argument("--indep", action="store_true",
                    help="the j-th site of a '+' group gets the directions of seed + j (kick option indep=1)")
    ap.add_argument("--limit", type=int, default=100, help="the --limit of the generation run (fixes the directions)")
    ap.add_argument("--max-resp-tokens", type=int, default=512)
    ap.add_argument("--sink-ratio", type=float, default=10.0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.6, help="Inkling (vLLM) only")
    args = ap.parse_args()

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    from loop_steer.paths import run_dir, setup_job_env
    setup_job_env()
    import pandas as pd
    import torch

    from capability import SUFFIX, load_problems
    from loop_steer.cot import format_prompt
    from loop_steer.kicks import problem_directions
    from loop_steer.models import load_model, load_tokenizer
    from loop_steer.selfcorr import pad_batch, stream_hooks, structure

    rd = run_dir(args.model)
    out = rd / "analysis" / "kick_kl" / f"{args.tag}.parquet"
    if args.skip_existing and out.exists():
        print(f"{out} exists; skipping")
        return
    resp = pd.read_parquet(rd / "capability" / args.dataset / (args.resp_tag or args.tag) / "none.parquet")
    resp = resp[resp["sample"] == 0].set_index("problem_id")
    problems = load_problems(args.dataset)[: args.limit]
    tok = load_tokenizer(args.model)
    items = []  # (problem index, ids, first response position, n response tokens)
    for i, p in enumerate(problems):
        if p["id"] not in resp.index:
            continue
        prompt = tok(format_prompt(tok, p["question"] + SUFFIX), add_special_tokens=False).input_ids
        r = tok.encode(resp.loc[p["id"], "response"], add_special_tokens=False)[: args.max_resp_tokens]
        if len(r) >= 2:
            items.append((i, prompt + r, len(prompt), len(r)))

    from loop_steer.models import is_inkling
    if is_inkling(args.model):
        return kick_kl_inkling(args, items, rd, out)
    model = load_model(args.model, n_loops_override=args.n_loops)
    st = structure(model)
    dev = model.device
    D = model.config.hidden_size
    V = problem_directions(args.seed, args.limit, D).to(dev)
    if args.sites == "all":
        groups = [(s,) for s in st.sites]
    elif args.sites == "mid":
        groups = [(st.site_at(k, 0.5),) for k in range(st.T)]
    else:
        groups = []
        for g in args.sites.split(","):
            grp = []
            for s in g.split("+"):
                m = re.fullmatch(r"(?:t(\d+)\.)?l(\d+)", s.strip())
                grp.append((int(m.group(1) or 0), int(m.group(2))))
            groups.append(tuple(grp))
        bad = [s for g in groups for s in g if s not in st.order]
        if bad:
            raise ValueError(f"sites {bad} are not sites of this run (Dory input/output sublayers are loop 0)")
    eps_list = [float(e) for e in args.eps.split(",")]
    Vs = ([problem_directions(args.seed + j, args.limit, D).to(dev) for j in range(max(map(len, groups)))]
          if args.indep else [])
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    print(f"{len(items)} responses, {len(groups)} sites x {len(eps_list)} eps", flush=True)

    rows = []
    for b0 in range(0, len(items), args.batch):
        chunk = items[b0: b0 + args.batch]
        ids, valid = pad_batch([c[1] for c in chunk], pad)
        ids, valid = ids.to(dev), valid.to(dev)
        v = V[[c[0] for c in chunk]][:, None, :]  # [B, 1, D]
        vj = [Vj[[c[0] for c in chunk]][:, None, :] for Vj in Vs]  # --indep: the j-th site's directions
        sel = torch.zeros_like(valid)  # positions whose next-token prediction is a response token
        for j, (_, _, a0, n) in enumerate(chunk):
            sel[j, a0 - 1: a0 - 1 + n] = True

        def logprobs(hook=None):
            with torch.inference_mode(), stream_hooks(model, hook):
                lg = model(input_ids=ids, use_cache=False).logits  # right padding: valid positions are exact
            return torch.log_softmax(lg.float(), -1)

        lp0 = logprobs()
        p0 = lp0.exp()
        for grp in groups:
            site = grp[0]
            for eps in eps_list:
                def inject(s, h, grp=grp, eps=eps):
                    if s not in grp:
                        return None
                    v_s = vj[grp.index(s)] if args.indep else v
                    n = h.float().norm(dim=-1)  # [B, S]
                    med = torch.stack([n[k][valid[k]].median() for k in range(n.shape[0])])[:, None]
                    keep = (n <= args.sink_ratio * med) & valid
                    keep[:, 0] = False
                    return h + (eps * n.unsqueeze(-1) * v_s * keep.unsqueeze(-1)).to(h.dtype)

                lp = logprobs(inject)
                kl = (p0 * (lp0 - lp)).sum(-1)  # [B, S]
                agree = lp.argmax(-1) == lp0.argmax(-1)
                for j, (i, _, a0, n) in enumerate(chunk):
                    m = sel[j]
                    rows.append({"problem_idx": i, "loop": site[0], "layer": site[1], "unit": st.unit[site],
                                 "apply": (",".join(str(x[0]) if st.looped else f"l{x[1]}" for x in grp)
                                           + ("/indep" if args.indep else "")) if len(grp) > 1 else "",
                                 "order": st.order[site], "eps": eps, "kl": float(kl[j][m].mean()),
                                 "agree": float(agree[j][m].float().mean()), "kl_last": float(kl[j, a0 - 2 + n]),
                                 "n_tokens": n})
                del lp
        print(f"  {min(b0 + args.batch, len(items))}/{len(items)} responses", flush=True)
    df = pd.DataFrame(rows)
    df["model"] = rd.name
    df["n_loops"] = st.T if st.looped else 1
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    summ = df.groupby(["unit", "loop", "layer", "apply", "eps"])[["kl", "agree"]].mean().unstack("eps").round(3)
    with pd.option_context("display.width", 200, "display.max_rows", 400):
        print(summ.to_string())
    print(f"-> {out}")


def _logit_stats(model, h0, h, vocab):
    """{k: (mean KL(clean || kicked), top-1 agreement, KL at the last position)} from final hidden states."""
    import torch

    out = {}
    with torch.inference_mode():
        for k in h0:
            lp0 = torch.log_softmax(model.compute_logits(h0[k])[:, :vocab].float(), -1)
            lp = torch.log_softmax(model.compute_logits(h[k])[:, :vocab].float(), -1)
            kl = (lp0.exp() * (lp0 - lp)).sum(-1)
            agree = (lp.argmax(-1) == lp0.argmax(-1)).float()
            out[k] = (float(kl.mean()), float(agree.mean()), float(kl[-1]))
    return out


def kick_kl_inkling(args, items, rd, out):
    import functools

    import pandas as pd
    from vllm import LLM, SamplingParams

    from loop_steer import vllm_inkling
    from loop_steer.kicks import problem_directions
    from loop_steer.models import loop_overrides, model_sites, prepare_vllm, vllm_kwargs, vllm_model

    prepare_vllm(args.model)  # in-process engine with the instrumented layer visits
    llm = LLM(model=vllm_model(args.model), enforce_eager=True, enable_prefix_caching=False, seed=0,
              max_model_len=max(len(it[1]) for it in items) + 8, gpu_memory_utilization=args.gpu_memory_utilization,
              hf_overrides=loop_overrides(args.model, args.n_loops), **vllm_kwargs(args.model))
    cfg = llm.llm_engine.model_config.hf_config
    text = cfg.text_config
    lc = text.loop_config
    core = range(lc["core_start"], lc["core_end"])
    sites = model_sites(cfg)
    T = max(t for t, _ in sites) + 1
    unit = {s: (s[0] if s[1] in core else (-1 if s[1] < core.start else T)) for s in sites}
    order = {s: i for i, s in enumerate(sites)}
    if args.sites == "all":
        groups = [(s,) for s in sites]
    elif args.sites == "mid":
        groups = [((t, core.start + len(core) // 2),) for t in range(T)]
    else:
        groups = []
        for g in args.sites.split(","):
            grp = []
            for s in g.split("+"):
                m = re.fullmatch(r"(?:t(\d+)\.)?l(\d+)", s.strip())
                grp.append((int(m.group(1) or 0), int(m.group(2))))
            groups.append(tuple(grp))
        bad = [s for g in groups for s in g if s not in order]
        if bad:
            raise ValueError(f"sites {bad} are not sites of this run (prelude / coda layers are loop 0)")
    eps_list = [float(e) for e in args.eps.split(",")]
    D = text.hidden_size
    V = problem_directions(args.seed, args.limit, D)
    Vs = [problem_directions(args.seed + j, args.limit, D) for j in range(max(map(len, groups)))] if args.indep else []
    vocab = getattr(text, "unpadded_vocab_size", None) or text.vocab_size
    print(f"{len(items)} responses, {len(groups)} site groups x {len(eps_list)} eps (vLLM)", flush=True)

    prompts = [{"prompt_token_ids": it[1]} for it in items]
    params = [SamplingParams(max_tokens=1, temperature=0.0,
                             extra_args={"ls_final": (k, a0 - 1, a0 - 1 + n), "ls_vec": i})
              for k, (i, _, a0, n) in enumerate(items)]

    def final_states(specs):
        llm.apply_model(functools.partial(vllm_inkling.install, specs=specs + [{"kind": "final"}]))
        llm.generate(prompts, params, use_tqdm=False)
        h = llm.apply_model(vllm_inkling.fetch_final)[0]
        bad = [k for k, (_, _, _, n) in enumerate(items) if k not in h or h[k].shape[0] != n]
        if bad:
            raise RuntimeError(f"final states missing or short for requests {bad[:5]}")
        return h

    h0 = final_states([])
    rows = []
    for grp in groups:
        site = grp[0]
        for eps in eps_list:
            specs = [{"kind": "kick", "vecs": Vs[j] if args.indep else V, "layer": l, "eps": eps,
                      "loops": [t] if l in core else None, "sink_ratio": args.sink_ratio}
                     for j, (t, l) in enumerate(grp)]
            if not args.indep:  # one spec per layer listing its passes, as the generation run's apply= (kick slots are few)
                merged = {}
                for s in specs:
                    m = merged.setdefault(s["layer"], dict(s))
                    if m is not s and m["loops"] is not None and s["loops"] is not None:
                        m["loops"] = m["loops"] + s["loops"]
                specs = list(merged.values())
            stats = llm.apply_model(functools.partial(_logit_stats, h0=h0, h=final_states(specs), vocab=vocab))[0]
            for k, (i, _, a0, n) in enumerate(items):
                kl, agree, kl_last = stats[k]
                rows.append({"problem_idx": i, "loop": site[0], "layer": site[1], "unit": unit[site],
                             "apply": (",".join(str(x[0]) for x in grp) + ("/indep" if args.indep else ""))
                             if len(grp) > 1 else "",
                             "order": order[site], "eps": eps, "kl": kl, "agree": agree, "kl_last": kl_last,
                             "n_tokens": n})
            print(f"  {grp} eps {eps}: KL {sum(r['kl'] for r in rows[-len(items):]) / len(items):.3f}", flush=True)
    df = pd.DataFrame(rows)
    df["model"] = rd.name
    df["n_loops"] = T
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    summ = df.groupby(["unit", "loop", "layer", "apply", "eps"])[["kl", "agree"]].mean().unstack("eps").round(3)
    with pd.option_context("display.width", 200, "display.max_rows", 400):
        print(summ.to_string())
    print(f"-> {out}")


if __name__ == "__main__":
    main()
