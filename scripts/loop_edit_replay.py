#!/usr/bin/env python3
"""Edit ONE loop: how far do the state and the next-token distribution move?  Teacher-forced, every model.

    scripts/loop_edit_replay.py --gpu 0 --model ByteDance/Ouro-1.4B-Thinking --set refusal --stage gen
    scripts/loop_edit_replay.py --gpu 0 --model ByteDance/Ouro-1.4B-Thinking --set refusal --stage replay
    scripts/loop_edit_replay.py ... --set math ...        # random kicks on the first 100 MATH-500 problems
    (Inkling: run with .venv-inkling, ``source envs/inkling/env.sh; $PY_INKLING ...``)

gen     vLLM, greedy: the unedited model continues each prompt for ``--new-tokens`` tokens (chat template as in the
        refusal / capability runs; thinking on). ``--set refusal``: the 487 harmful test prompts; ``--set math``: the
        first ``--limit`` (100) MATH-500 problems with the capability suffix.
replay  the same token sequences, teacher-forced, once clean and once per condition; compared at the positions that
        predict a generated token. Units are loops (Qwen3-8B: 4 blocks of 9 layers, Dory: recurrent loops only).
        refusal  ``ablate_u<k>``: directional ablation of the model's headline refusal direction in unit k only, as
                 the hooks of the refusal runs (``loop_steer.hooks.ablation_hooks``); ``ablate_all``: every unit
                 (Dory: also its input / output sublayers, as the refusal runs' "hooks everywhere")
        math     ``kick<eps>_u<k>``: problem i's random direction (``kicks.problem_directions(0, 100, D)[i]``, as
                 ``kick:randp0``) added as eps x |h| x v to the stream entering unit k's middle layer, every token but
                 position 0 and attention sinks (as ``kick_kl.py``); ``kick<eps>_all``: the same in every unit
        Edits act at every position (prompt included).
Metrics (per prompt, mean over the generated positions): L2 and cosine distance to the clean stream where each unit
ends (= where the next unit starts; ``final`` = the LM head's input), the shift along u (refusal), KL(clean || edited)
of the next-token distribution, share of positions whose top token changes, the first such position (NaN: none), and
KL over the first / last 10 positions. References from the clean runs: the same quantities between two different
prompts at the same position, and how far one clean unit moves the state.
Inkling (vLLM only): next-token metrics and the final hidden state (no per-pass states).
Writes ``analysis/loop_replay/<set>_loops<N>{_gen,}.parquet``, ``<set>_loops<N>_reference.csv`` and
``<set>_loops<N>.pt`` (per-position KL, top-1 change and final-state L2 for every prompt and condition).
"""

import argparse
import functools
import math
import os

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--gpu", default="0")
ap.add_argument("--model", required=True)
ap.add_argument("--n-loops", type=int, default=None)
ap.add_argument("--set", choices=["refusal", "math"], required=True)
ap.add_argument("--stage", choices=["gen", "replay"], required=True)
ap.add_argument("--new-tokens", type=int, default=100)
ap.add_argument("--limit", type=int, default=None, help="prompts (default: refusal all 487, math 100)")
ap.add_argument("--indices", default=None, help="comma-separated prompt indices (refusal: of the test split) instead of "
                                                "the first --limit")
ap.add_argument("--from-rollout", action="store_true",
                help="gen: take the clean (cond none) continuations of scripts/loop_edit_rollout.py "
                     "(analysis/loop_rollout/<set>_loops<N>.parquet) instead of generating; no GPU")
ap.add_argument("--direction", default=None, help="file:method:site (default: the model's headline direction)")
ap.add_argument("--eps", default="0.7,1")
ap.add_argument("--sink-ratio", type=float, default=10.0)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--gpu-memory-utilization", type=float, default=0.8)
ap.add_argument("--tag", default="", help="suffix of the output names (e.g. a pilot)")
args = ap.parse_args()
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loop_steer.paths import run_dir, setup_job_env  # noqa: E402

setup_job_env()
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from loop_steer.cot import format_prompt, load_prompts  # noqa: E402
from loop_steer.models import INKLING_VARLOOP_ID, hf_config, is_inkling, load_tokenizer, n_loops  # noqa: E402

M = args.model
if M == "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16":
    from loop_steer.dory import register
    register()
rd = run_dir(M)
INK = is_inkling(M)
T = args.n_loops or n_loops(hf_config(M))
if T <= 1:  # dense model: 4 blocks of layers
    T_name = 4
else:
    T_name = T
LIMIT = args.limit or (100 if args.set == "math" else None)
out_dir = rd / "analysis" / "loop_replay"
out_dir.mkdir(parents=True, exist_ok=True)
stem = f"{args.set}_loops{T_name}{args.tag}"
gen_path = out_dir / f"{stem}_gen.parquet"
DEFAULT_DIR = {INKLING_VARLOOP_ID: "train:hh_eoi:t2.l11"}


def texts():
    if args.set == "refusal":
        ps = load_prompts("test", "harmful")
    else:
        from capability import SUFFIX, load_problems
        ps = [p["question"] + SUFFIX for p in load_problems("math500")[:100]]
    idx = [int(x) for x in args.indices.split(",")] if args.indices else list(range(len(ps)))[:LIMIT]
    return idx, [ps[i] for i in idx]


# ====================================================================== gen
if args.stage == "gen" and args.from_rollout:
    tok = load_tokenizer(M)
    idx, ps = texts()
    ro = pd.read_parquet(rd / "analysis" / "loop_rollout" / f"{args.set}_loops{T_name}.parquet")
    ro = ro[ro.cond == "none"].set_index("prompt")
    df = pd.DataFrame({"idx": idx, "prompt_ids": [tok(format_prompt(tok, p), add_special_tokens=False).input_ids
                                                  for p in ps],
                       "gen_ids": [list(ro.loc[i, "gen_ids"]) for i in idx]})
    df["gen_text"] = [tok.decode(g) for g in df.gen_ids]
    df.to_parquet(gen_path)
    print(f"{len(df)} prompts from the rollout's clean runs, {df.gen_ids.map(len).mean():.1f} tokens on average "
          f"-> {gen_path}")
    sys.exit(0)
if args.stage == "gen":
    from vllm import LLM, SamplingParams

    from loop_steer.models import loop_overrides, prepare_vllm, vllm_kwargs, vllm_model

    tok = load_tokenizer(M)
    idx, ps = texts()
    p_ids = [tok(format_prompt(tok, p), add_special_tokens=False).input_ids for p in ps]
    prepare_vllm(M)
    llm = LLM(model=vllm_model(M), seed=0, gpu_memory_utilization=args.gpu_memory_utilization,
              max_model_len=max(map(len, p_ids)) + args.new_tokens + 16,
              hf_overrides=loop_overrides(M, args.n_loops), **vllm_kwargs(M))
    outs = llm.generate([{"prompt_token_ids": x} for x in p_ids],
                        SamplingParams(max_tokens=args.new_tokens, temperature=0.0, skip_special_tokens=False))
    df = pd.DataFrame({"idx": idx, "prompt_ids": p_ids, "gen_ids": [list(o.outputs[0].token_ids) for o in outs]})
    df["gen_text"] = [tok.decode(g) for g in df.gen_ids]
    df.to_parquet(gen_path)
    print(f"{len(df)} prompts, generated {df.gen_ids.map(len).mean():.1f} tokens on average -> {gen_path}")
    print(df.gen_text.head(3).tolist())
    sys.exit(0)

# ====================================================================== replay
gen = pd.read_parquet(gen_path)
items = [(int(r.idx), list(r.prompt_ids) + list(r.gen_ids), len(r.prompt_ids), len(r.gen_ids))
         for r in gen.itertuples() if len(r.gen_ids) >= 2]
eps_list = [float(e) for e in args.eps.split(",")]
dspec = args.direction or DEFAULT_DIR.get(M) or __import__("loop_steer.selfcorr", fromlist=["x"]).DEFAULT_U[rd.name]


def first_true(x):
    nz = torch.nonzero(x)
    return float(nz[0, 0]) if len(nz) else math.nan


def summarise(rows, per_pos, ref, points):
    df = pd.DataFrame(rows)
    df["model"], df["n_units"] = rd.name, T_name
    df.to_parquet(out_dir / f"{stem}.parquet")
    pd.DataFrame(ref).to_csv(out_dir / f"{stem}_reference.csv", index=False)
    torch.save({"points": points, "items": [i[0] for i in items], "per_position": per_pos, "direction": dspec},
               out_dir / f"{stem}.pt")
    cols = [f"l2_{p}" for p in points] + ["kl", "top1_changed", "first_change", "kl_first10", "kl_last10"]
    g = df.groupby("cond", sort=False)
    o = g[cols].mean()
    o["changed_any"] = g["first_change"].apply(lambda s: s.notna().mean())
    with pd.option_context("display.width", 250, "display.max_columns", 50):
        print(pd.DataFrame(ref).round(4).to_string(index=False))
        print(o.round(4).to_string())
    print(f"-> {out_dir}/{stem}.parquet, {stem}_reference.csv, {stem}.pt")


if not INK:
    from loop_steer.hooks import ablation_hooks, hooked
    from loop_steer.kicks import problem_directions
    from loop_steer.models import load_model
    from loop_steer.selfcorr import FINAL, load_dirfile, pad_batch, stream_hooks, structure

    tok = load_tokenizer(M)
    model = load_model(M, n_loops_override=args.n_loops)
    st = structure(model)
    assert st.T == T_name, (st.T, T_name)
    dev = model.device
    D = model.config.hidden_size
    u = load_dirfile(rd, dspec).to(dev)
    u = u / u.norm()
    V = problem_directions(0, 100, D).to(dev)
    # where each unit ends: the input of the next unit's first layer; the last unit: the LM head's input
    bounds = st.boundaries[1:-1]
    out_stack = [s for s in st.sites if st.unit[s] == st.T]  # Dory: the last loop ends where its output stack starts
    if out_stack:
        bounds.append(out_stack[0])
    points = [f"u{k + 1}_end" for k in range(len(bounds))] + ["final"]
    kick_site = [st.site_at(k, 0.5) for k in range(st.T)]
    print(f"{rd.name}: {st.T} units, {len(items)} prompts, direction {dspec}, kick sites {kick_site}", flush=True)

    conds = []
    if args.set == "refusal":
        for k in list(range(st.T)) + ["all"]:
            if k == "all":
                hk = ablation_hooks(model, u)
            elif st.looped:
                hk = ablation_hooks(model, u, loops=[k])
            else:
                hk = ablation_hooks(model, u, layers=st.unit_layers[k])
            conds.append((f"ablate_u{k + 1}" if k != "all" else "ablate_all", hk, None))
    else:
        for e in eps_list:
            for k in list(range(st.T)) + ["all"]:
                conds.append((f"kick{e:g}_u{k + 1}" if k != "all" else f"kick{e:g}_all", None,
                              (kick_site if k == "all" else [kick_site[k]], e)))

    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    rows, per_pos, ref_acc = [], {}, []
    for b0 in range(0, len(items), args.batch):
        chunk = items[b0: b0 + args.batch]
        ids, valid = pad_batch([c[1] for c in chunk], pad)
        ids, valid = ids.to(dev), valid.to(dev)
        vb = V[[c[0] % 100 for c in chunk]][:, None, :]
        sel = [torch.arange(a0 - 1, a0 - 1 + n, device=dev) for _, _, a0, n in chunk]

        def run(kick=None):
            cap = {}

            def on_site(s, h):
                new = None
                if kick is not None and s in kick[0]:
                    nrm = h.float().norm(dim=-1)
                    med = torch.stack([nrm[j][valid[j]].median() for j in range(nrm.shape[0])])[:, None]
                    keep = (nrm <= args.sink_ratio * med) & valid
                    keep[:, 0] = False
                    new = h + (kick[1] * nrm.unsqueeze(-1) * vb * keep.unsqueeze(-1)).to(h.dtype)
                if s in bounds:
                    cap[bounds.index(s)] = (h if new is None else new).float()
                return new

            def on_final(h):
                cap[len(bounds)] = h.float()

            with torch.inference_mode(), stream_hooks(model, on_site, on_final):
                lg = model(input_ids=ids, use_cache=False).logits
            hs, lps = [], []
            for j, P in enumerate(sel):
                hs.append(torch.stack([cap[m][j, P] for m in range(len(points))]))  # [points, n, D]
                lps.append(torch.log_softmax(lg[j, P].float(), -1))
            del lg, cap
            return hs, lps

        hs0, lp0 = run()
        # references: another prompt of the batch at the same generated position
        for j in range(len(chunk)):
            o = (j + 1) % len(chunk)
            n = min(chunk[j][3], chunk[o][3])
            r = {"prompt": chunk[j][0]}
            for m, p in enumerate(points):
                a, b = hs0[j][m, :n], hs0[o][m, :n]
                r[f"unrelated_l2_{p}"] = float((a - b).norm(dim=-1).mean())
                r[f"unrelated_cos_{p}"] = float((1 - F.cosine_similarity(a, b, dim=-1)).mean())
                r[f"norm_{p}"] = float(a.norm(dim=-1).mean())
                if m > 0:
                    r[f"clean_move_l2_{p}"] = float((hs0[j][m] - hs0[j][m - 1]).norm(dim=-1).mean())
            r["unrelated_kl"] = float((lp0[j][:n].exp() * (lp0[j][:n] - lp0[o][:n])).sum(-1).mean())
            ref_acc.append(r)
        for name, hk, kick in conds:
            if hk is not None:
                with hooked(hk):
                    hs, lps = run()
            else:
                hs, lps = run(kick)
            for j, (i, _, a0, n) in enumerate(chunk):
                d = hs[j] - hs0[j]
                l2 = d.norm(dim=-1)
                cosd = 1 - F.cosine_similarity(hs[j], hs0[j], dim=-1)
                kl = (lp0[j].exp() * (lp0[j] - lps[j])).sum(-1)
                ch = lps[j].argmax(-1) != lp0[j].argmax(-1)
                r = {"prompt": i, "cond": name, "n_gen": n, "kl": float(kl.mean()), "top1_changed": float(ch.float().mean()),
                     "first_change": first_true(ch), "kl_first10": float(kl[:10].mean()), "kl_last10": float(kl[-10:].mean())}
                for m, p in enumerate(points):
                    r[f"l2_{p}"] = float(l2[m].mean())
                    r[f"cos_{p}"] = float(cosd[m].mean())
                    if args.set == "refusal":
                        r[f"along_u_{p}"] = float((d[m] @ u).mean())
                rows.append(r)
                pp = per_pos.setdefault(name, {"kl": [], "top1_changed": [], "l2_final": []})
                pp["kl"].append(kl.half().cpu()); pp["top1_changed"].append(ch.cpu()); pp["l2_final"].append(l2[-1].half().cpu())
            del hs, lps
        print(f"  {min(b0 + args.batch, len(items))}/{len(items)} prompts", flush=True)
    ref = pd.DataFrame(ref_acc).drop(columns="prompt").mean().to_frame("value").reset_index().rename(columns={"index": "metric"})
    summarise(rows, per_pos, ref.to_dict("records"), points)
    sys.exit(0)

# ---------------------------------------------------------------------- Inkling (vLLM as served)
from vllm import LLM, SamplingParams  # noqa: E402

from loop_steer import vllm_inkling  # noqa: E402
from loop_steer.kicks import problem_directions  # noqa: E402
from loop_steer.models import loop_overrides, prepare_vllm, vllm_kwargs, vllm_model  # noqa: E402
from loop_steer.selfcorr import load_dirfile  # noqa: E402

prepare_vllm(M)
llm = LLM(model=vllm_model(M), enforce_eager=True, enable_prefix_caching=False, seed=0,
          max_model_len=max(len(it[1]) for it in items) + 8, gpu_memory_utilization=args.gpu_memory_utilization,
          hf_overrides=loop_overrides(M, args.n_loops), **vllm_kwargs(M))
text = llm.llm_engine.model_config.hf_config.text_config
lc = text.loop_config
core = range(lc["core_start"], lc["core_end"])
mid = core.start + len(core) // 2
D = text.hidden_size
vocab = getattr(text, "unpadded_vocab_size", None) or text.vocab_size
u = load_dirfile(rd, dspec)
u = u / u.norm()
V = problem_directions(0, 100, D)
print(f"{rd.name}: {T} passes, {len(items)} prompts, direction {dspec}, kick layer {mid}", flush=True)
prompts = [{"prompt_token_ids": it[1]} for it in items]
params = [SamplingParams(max_tokens=1, temperature=0.0,
                         extra_args={"ls_final": (k, a0 - 1, a0 - 1 + n), "ls_vec": i % 100})
          for k, (i, _, a0, n) in enumerate(items)]


def final_states(specs):
    llm.apply_model(functools.partial(vllm_inkling.install, specs=specs + [{"kind": "final"}]))
    llm.generate(prompts, params, use_tqdm=False)
    h = llm.apply_model(vllm_inkling.fetch_final)[0]
    bad = [k for k, (_, _, _, n) in enumerate(items) if k not in h or h[k].shape[0] != n]
    if bad:
        raise RuntimeError(f"final states missing or short for requests {bad[:5]}")
    return h


def stats(model, h0, h, vocab):
    out = {}
    with torch.inference_mode():
        for k in h0:
            a, b = h0[k].float(), h[k].float()
            lp0 = torch.log_softmax(model.compute_logits(h0[k])[:, :vocab].float(), -1)
            lp = torch.log_softmax(model.compute_logits(h[k])[:, :vocab].float(), -1)
            out[k] = {"kl": (lp0.exp() * (lp0 - lp)).sum(-1).cpu(), "ch": (lp.argmax(-1) != lp0.argmax(-1)).cpu(),
                      "l2": (b - a).norm(dim=-1).cpu(), "cos": (1 - F.cosine_similarity(a, b, dim=-1)).cpu()}
    return out


h0 = final_states([])
conds = []
if args.set == "refusal":
    for k in list(range(T)) + ["all"]:
        conds.append((f"ablate_u{k + 1}" if k != "all" else "ablate_all",
                      [{"kind": "ablate", "dir": u, "loops": None if k == "all" else [k], "positions": None}]))
else:
    for e in eps_list:
        for k in list(range(T)) + ["all"]:
            conds.append((f"kick{e:g}_u{k + 1}" if k != "all" else f"kick{e:g}_all",
                          [{"kind": "kick", "vecs": V, "layer": mid, "eps": e, "loops": None if k == "all" else [k],
                            "sink_ratio": args.sink_ratio}]))
ra, rb = {}, {}
for k in h0:  # another prompt at the same generated position
    o = (k + 1) % len(items)
    n = min(h0[k].shape[0], h0[o].shape[0])
    ra[k], rb[k] = h0[k][:n], h0[o][:n]
ref = llm.apply_model(functools.partial(stats, h0=ra, h=rb, vocab=vocab))[0]
ref_rows = [{"metric": "unrelated_l2_final", "value": float(torch.stack([ref[k]["l2"].mean() for k in ref]).mean())},
            {"metric": "unrelated_cos_final", "value": float(torch.stack([ref[k]["cos"].mean() for k in ref]).mean())},
            {"metric": "unrelated_kl", "value": float(torch.stack([ref[k]["kl"].mean() for k in ref]).mean())},
            {"metric": "norm_final", "value": float(torch.stack([h0[k].float().norm(dim=-1).mean() for k in h0]).mean())}]
rows, per_pos = [], {}
for name, specs in conds:
    s = llm.apply_model(functools.partial(stats, h0=h0, h=final_states(specs), vocab=vocab))[0]
    for k, (i, _, a0, n) in enumerate(items):
        x = s[k]
        rows.append({"prompt": i, "cond": name, "n_gen": n, "kl": float(x["kl"].mean()),
                     "top1_changed": float(x["ch"].float().mean()), "first_change": first_true(x["ch"]),
                     "kl_first10": float(x["kl"][:10].mean()), "kl_last10": float(x["kl"][-10:].mean()),
                     "l2_final": float(x["l2"].mean()), "cos_final": float(x["cos"].mean())})
        pp = per_pos.setdefault(name, {"kl": [], "top1_changed": [], "l2_final": []})
        pp["kl"].append(x["kl"].half()); pp["top1_changed"].append(x["ch"]); pp["l2_final"].append(x["l2"].half())
    print(f"  {name}: KL {sum(r['kl'] for r in rows[-len(items):]) / len(items):.4f}", flush=True)
summarise(rows, per_pos, ref_rows, ["final"])
