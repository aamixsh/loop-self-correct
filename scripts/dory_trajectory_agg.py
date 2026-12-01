#!/usr/bin/env python3
"""Dory: distance of every state to the unedited run's LAST loop, over many tokens (aggregate trajectories).

    scripts/dory_trajectory_agg.py --gpu 0 --set refusal    # steering push along the refusal direction
    scripts/dory_trajectory_agg.py --gpu 0 --set math       # random kick of the same size

Teacher-forced replay of the unedited 4-loop model's greedy replies (100 tokens; ``analysis/loop_rollout/
<set>_loops4.parquet``, cond ``none``), prompt + reply, twice: unedited, and with a vector of length ``--size`` added to
the input of recurrent sublayer 26 at every position in loops 1 and 2.
  refusal  the first ``--n`` harmful test prompts; vector = -size x the unit ``hh_eoi:t0.l26`` direction (the steering
           push; size 0.656 = 8x the article's push, -4 x the raw vector of norm 0.164)
  math     the first ``--n`` MATH-500 problems (capability suffix); vector = size x problem i's random unit direction
           (``kicks.problem_directions(0, 100, D)[i]``, as ``kick:randp0``)
At the reply positions (100 per prompt) the state is recorded at the loop entry and after each of the 40 recurrent
sublayers of every loop and compared with the SAME sublayer of the unedited run's last loop:
  d = state - unedited_last_loop[sublayer];  saved |d| and d . e (e = unit direction of the added vector), for both runs,
  plus |edited - unedited| at the same point and whether the final top token changed.
Writes ``analysis/trajectory/agg_<set>.pt``.
"""

import argparse
import os

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--gpu", default="0")
ap.add_argument("--set", choices=["refusal", "math"], required=True)
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--size", type=float, default=0.656)
ap.add_argument("--layer", type=int, default=26)
ap.add_argument("--edit-loops", default="0,1")
args = ap.parse_args()
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loop_steer.paths import run_dir, setup_job_env  # noqa: E402

setup_job_env()
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from loop_steer.cot import format_prompt, load_prompts  # noqa: E402
from loop_steer.hooks import decoder_layers  # noqa: E402
from loop_steer.kicks import problem_directions  # noqa: E402
from loop_steer.models import load_model, load_tokenizer  # noqa: E402

MODEL = "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"
T = 4
EDIT = [int(x) for x in args.edit_loops.split(",")]
rd = run_dir(MODEL)
tok = load_tokenizer(MODEL)
model = load_model(MODEL, n_loops_override=T)
layers = decoder_layers(model)
cfg = model.config
n_in, n_rec = cfg.n_input_layers, cfg.n_recurrent_layers
rec = list(range(n_in, n_in + n_rec))
assert args.layer in rec
dev = model.device
D = cfg.hidden_size

ro = pd.read_parquet(rd / "analysis/loop_rollout" / f"{args.set}_loops4.parquet")
ro = ro[ro.cond == "none"].set_index("prompt").sort_index()
if args.set == "refusal":
    texts = load_prompts("test", "harmful")
    dirs = torch.load(rd / "directions" / "train.pt", weights_only=False)
    raw = dirs["hh_eoi"]["dirs"][dirs["sites"].index((0, 26))].float()
    E_dir = lambda i: -raw / raw.norm()  # noqa: E731  (the push subtracts the refusal direction)
else:
    from capability import SUFFIX, load_problems
    texts = [p["question"] + SUFFIX for p in load_problems("math500")[:100]]
    V = problem_directions(0, 100, D)
    E_dir = lambda i: V[i % 100]  # noqa: E731
idx = list(ro.index)[: args.n]

cap = {}


def put(key, h):
    cap[key] = h[0].float()


layers[rec[0]].register_forward_pre_hook(
    lambda m, a, kw: put(("in", kw.get("loop_idx", 0)), a[0] if a else kw["hidden_states"]), with_kwargs=True)
for j, li in enumerate(rec):
    layers[li].register_forward_hook(
        lambda m, a, kw, out, j=j: put((j, kw.get("loop_idx", 0)), out[0] if isinstance(out, tuple) else out),
        with_kwargs=True)
add = {"vec": None}


def push(m, a, kw):
    if add["vec"] is None or kw.get("loop_idx", 0) not in EDIT:
        return None
    h = a[0]
    return (h + add["vec"].to(h), *a[1:]), kw


layers[args.layer].register_forward_pre_hook(push, with_kwargs=True)  # after the recorders: recorded input is pre-push


@torch.inference_mode()
def run(ids, P):
    cap.clear()
    top = model(input_ids=ids).logits[0, P].argmax(-1)
    S = torch.stack([torch.stack([cap[("in", t)][P]] + [cap[(j, t)][P] for j in range(n_rec)], 1) for t in range(T)], 1)
    return S, top  # [N, T, 41, D]


res = {k: [] for k in ("norm_clean", "along_clean", "norm_edit", "along_edit", "edit_vs_clean", "top1_changed",
                       "prompt")}
for n_done, i in enumerate(idx):
    p_ids = tok(format_prompt(tok, texts[i]), add_special_tokens=False).input_ids
    g = list(ro.loc[i, "gen_ids"])
    ids = torch.tensor([p_ids + g], device=dev)
    P = torch.arange(len(p_ids) - 1, len(p_ids) - 1 + len(g), device=dev)
    e = E_dir(i).to(dev)
    add["vec"] = None
    S0, top0 = run(ids, P)
    add["vec"] = args.size * e
    S1, top1 = run(ids, P)
    add["vec"] = None
    ref = S0[:, T - 1: T]  # the unedited last loop, every sublayer
    d0, d1 = S0 - ref, S1 - ref
    res["norm_clean"].append(d0.norm(dim=-1).cpu()); res["along_clean"].append((d0 @ e).cpu())
    res["norm_edit"].append(d1.norm(dim=-1).cpu()); res["along_edit"].append((d1 @ e).cpu())
    res["edit_vs_clean"].append((S1 - S0).norm(dim=-1).cpu())
    res["top1_changed"].append((top1 != top0).cpu())
    res["prompt"].append(torch.full((len(g),), i))
    if n_done % 10 == 0:
        print(f"{n_done + 1}/{len(idx)} prompt {i}: loop-end |edit - clean| "
              f"{[round(float(x), 4) for x in res['edit_vs_clean'][-1][:, :, -1].mean(0)]}", flush=True)

out = {k: torch.cat(v) for k, v in res.items()}
out.update(set=args.set, size=args.size, layer=args.layer, edit_loops=[k + 1 for k in EDIT], prompts=idx,
           points=["in"] + [str(j + 1) for j in range(n_rec)])
dest = rd / "analysis/trajectory"
dest.mkdir(parents=True, exist_ok=True)
torch.save(out, dest / f"agg_{args.set}.pt")
m = out["edit_vs_clean"][:, :, -1]
print(f"{len(out['prompt'])} tokens; loop-end |edit - clean| mean {m.mean(0).tolist()}, median {m.median(0).values.tolist()}; "
      f"top-1 changed {float(out['top1_changed'].float().mean()):.3f} -> {dest}/agg_{args.set}.pt")
