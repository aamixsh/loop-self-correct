#!/usr/bin/env python3
"""Edit ONE loop and let the model generate: where does its own greedy continuation leave the clean one?

    scripts/loop_edit_rollout.py --gpu 0 --model ByteDance/Ouro-1.4B-Thinking --set refusal
    scripts/loop_edit_rollout.py --gpu 0 --model ByteDance/Ouro-1.4B-Thinking --set math
    (Inkling: .venv-inkling, ``source envs/inkling/env.sh; $PY_INKLING ...``)

Every condition generates ``--new-tokens`` (100) tokens greedily (vLLM, temperature 0) from the same prompts (chat
template with thinking on, as the refusal and capability runs), in one engine with identical batches:

  none, none_repeat      no edit, twice (the second measures how often clean decoding itself differs)
  --set refusal          the 487 harmful test prompts; ``ablate_u<k>``: directional ablation of the model's headline
                         refusal direction in unit k only (``ablate:<dir>:apply=k``; Qwen3-8B: 4 blocks of 9 layers,
                         ``layers=``; Dory: recurrent loop k, as the refusal runs' single-loop hooks); ``ablate_all``:
                         every unit (the refusal runs' hooks everywhere)
  --set math             the first 100 MATH-500 problems (capability suffix); ``kick<eps>_u<k>``: problem i's random
                         direction (``kick:randp0``) of relative size eps added to the stream entering unit k's middle
                         layer; ``kick<eps>_all``: the same kick in every unit (``apply=`` all loops; Qwen: the 4 blocks'
                         middle layers)
  Edits act at every position (prompt and generated tokens), as in the refusal and kick runs.

Per prompt and condition, against ``none``: ``first_diff`` = index of the first generated token that differs (NaN: the
two continuations agree through the shorter one), ``same_prefix`` = number of identical leading tokens. Writes
``analysis/loop_rollout/<set>_loops<N>.parquet`` (one row per prompt and condition, with the token ids and text) and
prints the share of continuations that have left the clean one by token 10 / 25 / 50 / 100 and the mean first_diff.
"""

import argparse
import functools
import math
import os
import sys

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--gpu", default="0")
ap.add_argument("--model", required=True)
ap.add_argument("--n-loops", type=int, default=None)
ap.add_argument("--set", choices=["refusal", "math"], required=True)
ap.add_argument("--new-tokens", type=int, default=100)
ap.add_argument("--limit", type=int, default=None, help="prompts (default: refusal all 487, math 100)")
ap.add_argument("--direction", default=None, help="method:site of directions/train.pt (default: headline)")
ap.add_argument("--eps", default="0.7,1")
ap.add_argument("--tag", default="", help="suffix of the output name")
ap.add_argument("--gpu-memory-utilization", type=float, default=0.8)
args = ap.parse_args()
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loop_steer.paths import run_dir, setup_job_env  # noqa: E402

setup_job_env()
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402

from intervene import intervention_specs, parse_candidate  # noqa: E402
from loop_steer import vllm_hooks  # noqa: E402
from loop_steer.cot import format_prompt, load_prompts  # noqa: E402
from loop_steer.models import (DORY_ID, INKLING_VARLOOP_ID, is_inkling, load_tokenizer, loop_overrides,  # noqa: E402
                               model_sites, prepare_vllm, vllm_kwargs, vllm_model)

M = args.model
if M == DORY_ID:
    from loop_steer.dory import register
    register()
rd = run_dir(M)
HEADLINE = {"Ouro-1.4B-Thinking": "v4_baseline:t3.l16", "Nanbeige4.2-3B": "v4_baseline:t1.l15",
            "NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16": "hh_eoi:t0.l26", "Qwen3-8B": "v4_baseline:l21",
            "TML-d24-varloop-research": "hh_eoi:t2.l11"}
LIMIT = args.limit or (100 if args.set == "math" else None)

tok = load_tokenizer(M)
if args.set == "refusal":
    texts = load_prompts("test", "harmful")[:LIMIT]
else:
    from capability import SUFFIX, load_problems
    texts = [p["question"] + SUFFIX for p in load_problems("math500")[:LIMIT]]
p_ids = [tok(format_prompt(tok, t), add_special_tokens=False).input_ids for t in texts]

prepare_vllm(M)
llm = LLM(model=vllm_model(M), seed=0, gpu_memory_utilization=args.gpu_memory_utilization,
          max_model_len=max(map(len, p_ids)) + args.new_tokens + 16, enable_prefix_caching=False,
          enforce_eager=not is_inkling(M), hf_overrides=loop_overrides(M, args.n_loops), **vllm_kwargs(M))
cfg = llm.llm_engine.model_config.hf_config
sites = model_sites(cfg)
dirs = torch.load(rd / "directions" / "train.pt", weights_only=False)
site_index = {s: i for i, s in enumerate(dirs["sites"])}

# units: loops (from the sites of the run), or 4 blocks of a dense model
T = max(t for t, _ in sites) + 1
looped = T > 1
if looped and args.n_loops:  # the run's own depth (sites may list only the trained loops)
    T = args.n_loops
if looped:
    loop_layers = sorted({l for t, l in sites if t == 1})  # layers that run in every loop
    mid = loop_layers[len(loop_layers) // 2]
    units = list(range(T))
else:
    L = len({l for _, l in sites})
    blocks = [list(range(k * L // 4, (k + 1) * L // 4)) for k in range(4)]
    units = list(range(4))
    mids = [b[len(b) // 2] for b in blocks]
n_units = len(units)
u_spec = args.direction or HEADLINE[rd.name]

conds = [("none", None), ("none_repeat", None)]
if args.set == "refusal":
    for k in units:
        conds.append((f"ablate_u{k + 1}", f"ablate:{u_spec}:apply={k}" if looped else
                      f"ablate:{u_spec}:layers={blocks[k][0]}-{blocks[k][-1]}"))
    conds.append(("ablate_all", f"ablate:{u_spec}"))
else:
    for e in [float(x) for x in args.eps.split(",")]:
        for k in units:
            conds.append((f"kick{e:g}_u{k + 1}", f"kick:randp0:t{k}.l{mid}:eps={e:g}" if looped else
                          f"kick:randp0:l{mids[k]}:eps={e:g}"))
        conds.append((f"kick{e:g}_all", f"kick:randp0:t0.l{mid}:eps={e:g}:apply={','.join(map(str, units))}"
                      if looped else f"kick:randp0:l{mids[0]}:eps={e:g}:layers={'+'.join(map(str, mids))}"))
print(f"{rd.name}: {n_units} units, {len(p_ids)} prompts, conditions: " +
      ", ".join(f"{n}={c}" for n, c in conds), flush=True)

sampling = []
for i in range(len(p_ids)):  # request i carries its prompt's kick direction index (vllm_hooks: ls_vec)
    sampling.append(SamplingParams(max_tokens=args.new_tokens, temperature=0.0, skip_special_tokens=False,
                                   extra_args={"ls_vec": i}))
inputs = [{"prompt_token_ids": x} for x in p_ids]
gens = {}
for name, cand in conds:
    specs = []
    if cand:
        c = parse_candidate(cand)
        specs = intervention_specs(c, dirs, site_index, n_loops=args.n_loops, n_requests=len(p_ids))
    llm.apply_model(functools.partial(vllm_hooks.install, specs=specs))
    gens[name] = [list(o.outputs[0].token_ids) for o in llm.generate(inputs, sampling, use_tqdm=False)]
    print(f"  {name}: {sum(map(len, gens[name])) / len(p_ids):.1f} tokens per prompt", flush=True)
llm.apply_model(functools.partial(vllm_hooks.install, specs=[]))


def first_diff(a, b):
    for j, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return j
    return math.nan if len(a) == len(b) else min(len(a), len(b))  # one stopped (end of turn) earlier


rows = []
for name, cand in conds:
    for i, g in enumerate(gens[name]):
        fd = first_diff(g, gens["none"][i])
        rows.append({"prompt": i, "cond": name, "candidate": cand or "", "first_diff": fd,
                     "same_prefix": len(g) if math.isnan(fd) else fd, "n_gen": len(g), "gen_ids": g,
                     "text": tok.decode(g)})
df = pd.DataFrame(rows)
df["model"], df["n_units"], df["direction"] = rd.name, n_units, u_spec if args.set == "refusal" else "randp0"
out = rd / "analysis" / "loop_rollout" / f"{args.set}_loops{n_units if looped else 4}{args.tag}.parquet"
out.parent.mkdir(parents=True, exist_ok=True)
df.to_parquet(out)
g = df.groupby("cond", sort=False)
summ = pd.DataFrame({f"left_by_{t}": g.first_diff.apply(lambda s, t=t: float((s < t).mean())) for t in (10, 25, 50, 100)})
summ["mean_first_diff_if_left"] = g.first_diff.mean()
summ["median_first_diff_if_left"] = g.first_diff.median()
with pd.option_context("display.width", 200):
    print(summ.round(3).to_string())
print(f"-> {out}")
