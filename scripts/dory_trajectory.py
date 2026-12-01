#!/usr/bin/env python3
"""Dory: the real path of the hidden state through four loops, unedited and edited in loops 1 and 2.

    scripts/dory_trajectory.py --gpu 0 [--n-loops 4] [--path-every 10]

Teacher-forced replay of the ten fixed refusal prompts (the unedited 4-loop model's greedy replies,
``analysis/loop_replay/refusal_loops4_fixed10_gen.parquet``), once per condition:

  clean   no edit
  push    the steering push of the article (``scripts/dory_steer_state.py``): -0.5 x the raw ``hh_eoi:t0.l26``
          vector added to the input of sublayer 26, every position, in loops 1 and 2
  ablate  directional ablation of the unit direction (every sublayer input and write), loops 1 and 2
  push<c> the same push with coefficient c (``--big-pushes``, default -2 and -4: 4x and 8x)
  tiny    the push at 1/100 of its size (-0.005): a perturbation whose true effect after two clean loops should be
          ~100x smaller than the push's, so whatever distance remains at loop 4 is the bfloat16 rounding floor

Recorded at the positions that predict a reply token (100 per prompt), the stream at 1 + 41 x T points: the input
stack's output x, then per loop the loop's entry state justnorm(state + x) and the output of each of the 40 recurrent
sublayers (the last one is the loop's end state), then the LM head's input. Recorders run before any edit hook at the
same sublayer (an ablated loop entry is recorded before its projection; a push at sublayer 26 shows in sublayer 26's
output).

Writes ``analysis/trajectory/loops<T>.pt``:
  points          names of the recorded points
  paths[cond]     [prompts, n_path_tokens, n_points, D] bfloat16: every point for every ``--path-every``-th position
  ends[cond]      [prompts, 100, T + 2, D] bfloat16: x, each loop's end state, the LM head input, every position
  dist_fix[cond]  [prompts, 100, n_points] float32: distance to the clean run's final loop-end state (same token)
  dist_clean[cond][prompts, 100, n_points] float32: distance to the clean run at the same point (same token)
  top1_changed[cond] [prompts, 100] bool
"""

import argparse
import os

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--gpu", default="0")
ap.add_argument("--n-loops", type=int, default=4)
ap.add_argument("--path-every", type=int, default=10)
ap.add_argument("--direction", default="hh_eoi:t0.l26")
ap.add_argument("--edit-loops", default="0,1", help="zero-based loops that get the edit")
ap.add_argument("--big-pushes", default="-2,-4", help="extra push coefficients (conditions push<c>)")
args = ap.parse_args()
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
from loop_steer.paths import run_dir, setup_job_env  # noqa: E402

setup_job_env()
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from loop_steer.hooks import ablation_hooks, actadd_hooks, decoder_layers, hooked  # noqa: E402
from loop_steer.models import load_model  # noqa: E402

MODEL = "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"
T = args.n_loops
EDIT = [int(x) for x in args.edit_loops.split(",")]
rd = run_dir(MODEL)
gen = pd.read_parquet(rd / "analysis/loop_replay/refusal_loops4_fixed10_gen.parquet")
dirs = torch.load(rd / "directions" / "train.pt", weights_only=False)
method, site = args.direction.split(":")
s_loop, s_layer = (int(x) for x in site.replace("t", "").replace("l", "").split("."))
raw = dirs[method]["dirs"][dirs["sites"].index((s_loop, s_layer))].float()
unit = raw / raw.norm()

model = load_model(MODEL, n_loops_override=T)
layers = decoder_layers(model)
cfg = model.config
n_in, n_rec = cfg.n_input_layers, cfg.n_recurrent_layers
rec = list(range(n_in, n_in + n_rec))
dev = model.device
POINTS = ["x"] + [f"L{t + 1}.{'in' if j < 0 else j + 1}" for t in range(T) for j in range(-1, n_rec)] + ["final"]
END_IDX = [0] + [1 + t * (n_rec + 1) + n_rec for t in range(T)] + [len(POINTS) - 1]  # x, loop ends, final
print(f"Dory, {T} loops, {len(gen)} prompts, {len(POINTS)} points, direction {args.direction} "
      f"(raw norm {float(raw.norm()):.3f}), edit loops {[k + 1 for k in EDIT]}", flush=True)

cap = {}


def put(key, h):
    cap[key] = h[0].float()


def rec_hooks():
    hs = [layers[n_in - 1].register_forward_hook(lambda m, a, kw, out: put("x", out), with_kwargs=True)]
    hs.append(layers[rec[0]].register_forward_pre_hook(
        lambda m, a, kw: put(("in", kw.get("loop_idx", 0)), a[0] if a else kw["hidden_states"]), with_kwargs=True))
    for j, li in enumerate(rec):
        hs.append(layers[li].register_forward_hook(
            lambda m, a, kw, out, j=j: put((j, kw.get("loop_idx", 0)), out[0] if isinstance(out, tuple) else out),
            with_kwargs=True))
    hs.append(model.lm_head.register_forward_pre_hook(lambda m, a: put("final", a[0])))
    return hs


rec_hooks()  # registered first: they run before any edit hook on the same module

CONDS = {
    "clean": None,
    "push": actadd_hooks(model, raw.to(dev), s_layer, coeff=-0.5, loops=EDIT),
    "ablate": ablation_hooks(model, unit.to(dev), loops=EDIT),
    "tiny": actadd_hooks(model, raw.to(dev), s_layer, coeff=-0.005, loops=EDIT),
}
for c in [float(x) for x in args.big_pushes.split(",") if x]:
    CONDS[f"push{c:g}"] = actadd_hooks(model, raw.to(dev), s_layer, coeff=c, loops=EDIT)


@torch.inference_mode()
def run(ids, P):
    cap.clear()
    logits = model(input_ids=ids).logits[0]
    order = [cap["x"]] + [cap[("in", t)] if j < 0 else cap[(j, t)] for t in range(T) for j in range(-1, n_rec)]
    order.append(cap["final"])
    return torch.stack([s[P] for s in order], 1), logits[P].argmax(-1)  # [N, points, D], [N]


out = {"points": POINTS, "end_idx": END_IDX, "prompts": gen.idx.tolist(), "direction": args.direction,
       "edit_loops": [k + 1 for k in EDIT], "paths": {}, "ends": {}, "dist_fix": {}, "dist_clean": {},
       "top1_changed": {}, "along_u": {}}
for r in gen.itertuples():
    ids = torch.tensor([list(r.prompt_ids) + list(r.gen_ids)], device=dev)
    a0, n = len(r.prompt_ids), len(r.gen_ids)
    P = torch.arange(a0 - 1, a0 - 1 + n, device=dev)
    S0, top0 = run(ids, P)
    fix = S0[:, END_IDX[T]]  # clean final loop-end state
    for name, hk in CONDS.items():
        if hk is None:
            S, top = S0, top0
        else:
            with hooked(hk):
                S, top = run(ids, P)
        out["paths"].setdefault(name, []).append(S[:: args.path_every].bfloat16().cpu())
        out["ends"].setdefault(name, []).append(S[:, END_IDX].bfloat16().cpu())
        out["dist_fix"].setdefault(name, []).append((S - fix[:, None]).norm(dim=-1).cpu())
        out["dist_clean"].setdefault(name, []).append((S - S0).norm(dim=-1).cpu())
        out["along_u"].setdefault(name, []).append((S @ unit.to(dev)).cpu())
        out["top1_changed"].setdefault(name, []).append((top != top0).cpu())
    d = {k: float(out["dist_clean"][k][-1][:, END_IDX[1:]].mean()) for k in CONDS}
    print(f"prompt {r.idx}: {n} reply positions; mean distance to clean summed over ends {d}", flush=True)

for key in ("paths", "ends", "dist_fix", "dist_clean", "along_u", "top1_changed"):
    out[key] = {k: torch.stack(v) for k, v in out[key].items()}
dest = rd / "analysis" / "trajectory"
dest.mkdir(parents=True, exist_ok=True)
torch.save(out, dest / f"loops{T}.pt")
print("\nmean distance to the clean run at each loop end (x, L1..L4, final):")
for k in CONDS:
    print(f"  {k:7s}", " ".join(f"{float(v):.4f}" for v in out["dist_clean"][k][..., END_IDX].mean((0, 1))))
print("mean distance to the clean final loop-end state:")
for k in CONDS:
    print(f"  {k:7s}", " ".join(f"{float(v):.4f}" for v in out["dist_fix"][k][..., END_IDX].mean((0, 1))))
print(f"-> {dest}/loops{T}.pt")
