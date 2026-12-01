#!/usr/bin/env python3
"""Every loop vs the unedited LAST loop, layer by layer, after an edit in the first loops (HF models: Dory, Ouro,
Nanbeige).  Inkling: ``scripts/loop_trajectory_inkling.py``.

    scripts/loop_trajectory.py --gpu 0 --model ByteDance/Ouro-1.4B-Thinking --set refusal --edit push
    scripts/loop_trajectory.py --gpu 0 --model ... --set refusal --edit ablate
    scripts/loop_trajectory.py --gpu 0 --model ... --set math --edit kick

Text: the first ``--n`` prompts of ``analysis/loop_rollout/<set>_loops<G>.parquet`` (cond ``none``: the unedited model's
greedy 100-token replies at its standard depth G), prompt + reply teacher-forced twice at ``--n-loops`` loops:
unedited, and edited in ``--edit-loops`` (default: loops 1 and 2, Nanbeige loop 1). Edits, every position:
  push    -eps x |h| x u added to the input of the loop's middle layer (u: the model's headline refusal direction,
          ``selfcorr.DEFAULT_U``; position 0 and attention sinks with |h| > 10 x the median are left alone)
  kick    +eps x |h| x v_i, v_i problem i's random unit direction (``kicks.problem_directions(0, 100, D)[i]``)
  ablate  directional ablation of u (the headline hooks, ``hooks.ablation_hooks``) in the edited loops
At the reply positions the OUTPUT of every layer of every loop is recorded and compared with the same layer's output in
the unedited run's last loop: rel_dist = |state - ref| / |ref| (unedited run included). The loop's last layer output
also gives the correction made by each loop: corr = |out_t - out_(t-1)| / |out_(t-1)|.
Writes ``analysis/trajectory/<set>_<edit>_loops<T>.pt``.
"""

import argparse
import os

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--gpu", default="0")
ap.add_argument("--model", required=True)
ap.add_argument("--set", choices=["refusal", "math"], required=True)
ap.add_argument("--edit", choices=["push", "kick", "ablate"], required=True)
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--n-loops", type=int, default=None)
ap.add_argument("--edit-loops", default=None, help="zero-based; default 0,1 (Nanbeige 0)")
ap.add_argument("--eps", type=float, default=0.656, help="push/kick length relative to the token's |h|")
ap.add_argument("--sink-ratio", type=float, default=10.0)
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
from loop_steer.hooks import _loop, ablation_hooks, decoder_layers, hooked  # noqa: E402
from loop_steer.kicks import problem_directions  # noqa: E402
from loop_steer.models import NANBEIGE_ID, hf_config, load_model, load_tokenizer, n_loops  # noqa: E402
from loop_steer.selfcorr import DEFAULT_U, load_dirfile, structure  # noqa: E402

M = args.model
if M == "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16":
    from loop_steer.dory import register
    register()
rd = run_dir(M)
G = n_loops(hf_config(M))  # standard depth: the replies were generated there
T = args.n_loops or (G if G >= 4 else (4 if M != NANBEIGE_ID else G))
EDIT = [int(x) for x in args.edit_loops.split(",")] if args.edit_loops else ([0] if T <= 2 else [0, 1])
assert max(EDIT) < T - 1, "leave at least one unedited loop"
tok = load_tokenizer(M)
model = load_model(M, n_loops_override=T)
st = structure(model)
assert st.looped and st.T == T, (st.T, T)
LAYERS = st.unit_layers[0]
blocks = decoder_layers(model)
mid = st.site_at(0, 0.5)[1]
dev = model.device
D = model.config.hidden_size
u = load_dirfile(rd, DEFAULT_U[rd.name]).float().to(dev)
u = u / u.norm()

ro = pd.read_parquet(rd / "analysis/loop_rollout" / f"{args.set}_loops{G}.parquet")
ro = ro[ro.cond == "none"].set_index("prompt").sort_index()
if args.set == "refusal":
    texts = load_prompts("test", "harmful")
else:
    from capability import SUFFIX, load_problems
    texts = [p["question"] + SUFFIX for p in load_problems("math500")[:100]]
V = problem_directions(0, 100, D).to(dev)
idx = list(ro.index)[: args.n]
print(f"{rd.name}: {T} loops (replies from {G}), layers {LAYERS[0]}..{LAYERS[-1]}, edit {args.edit} in loops "
      f"{[k + 1 for k in EDIT]} at layer {mid}, {len(idx)} prompts", flush=True)

cap = {}


def rec(module, a, kw, out, layer=None):
    cap[(_loop(kw), layer)] = (out[0] if isinstance(out, tuple) else out)[0].float()


for l in LAYERS:
    blocks[l].register_forward_hook(lambda m, a, kw, out, l=l: rec(m, a, kw, out, l), with_kwargs=True)
state = {"vec": None}


def push(m, a, kw):  # registered after the recorders (they are forward hooks; this is a pre-hook: no ordering issue)
    if state["vec"] is None or _loop(kw) not in EDIT:
        return None
    h = a[0] if a else kw["hidden_states"]
    nrm = h.float().norm(dim=-1)
    keep = nrm <= args.sink_ratio * nrm[0, 1:].median()
    keep[:, 0] = False
    new = h + (args.eps * nrm.unsqueeze(-1) * state["vec"] * keep.unsqueeze(-1)).to(h.dtype)
    if a:
        return (new, *a[1:]), kw
    return a, {**kw, "hidden_states": new}


blocks[mid].register_forward_pre_hook(push, with_kwargs=True)
abl = ablation_hooks(model, u, loops=EDIT) if args.edit == "ablate" else None


@torch.inference_mode()
def run(ids, P):
    cap.clear()
    top = model(input_ids=ids).logits[0, P].argmax(-1)
    S = torch.stack([torch.stack([cap[(t, l)][P] for l in LAYERS], 1) for t in range(T)], 1)  # [N, T, L, D]
    return S, top


res = {k: [] for k in ("rel_clean", "rel_edit", "corr_clean", "corr_edit", "edit_vs_clean", "top1_changed", "prompt",
                       "ref_norm", "dir_clean", "dir_edit", "dcorr_clean", "dcorr_edit", "norm_clean", "norm_edit", "dir_vs_clean")}
for n_done, i in enumerate(idx):
    p_ids = tok(format_prompt(tok, texts[i]), add_special_tokens=False).input_ids
    g = list(ro.loc[i, "gen_ids"])
    ids = torch.tensor([p_ids + g], device=dev)
    P = torch.arange(len(p_ids) - 1, len(p_ids) - 1 + len(g), device=dev)
    state["vec"] = None
    S0, top0 = run(ids, P)
    if args.edit == "ablate":
        with hooked(abl):
            S1, top1 = run(ids, P)
    else:
        state["vec"] = -u if args.edit == "push" else V[i % 100]
        S1, top1 = run(ids, P)
        state["vec"] = None
    ref = S0[:, T - 1:T]
    rn = ref.norm(dim=-1)
    res["rel_clean"].append(((S0 - ref).norm(dim=-1) / rn).cpu())
    res["rel_edit"].append(((S1 - ref).norm(dim=-1) / rn).cpu())
    res["edit_vs_clean"].append(((S1 - S0).norm(dim=-1) / S0.norm(dim=-1)).cpu())
    for k, S in (("corr_clean", S0), ("corr_edit", S1)):
        o = S[:, :, -1]  # each loop's last layer output, [N, T, D]
        res[k].append(((o[:, 1:] - o[:, :-1]).norm(dim=-1) / o[:, :-1].norm(dim=-1)).cpu())
    unit = lambda x: x / x.norm(dim=-1, keepdim=True)  # noqa: E731  (direction only: the norms between loops drop scale)
    res["dir_vs_clean"].append((unit(S1) - unit(S0)).norm(dim=-1).cpu())  # edited vs unedited, same loop and layer
    for k, S in (("clean", S0), ("edit", S1)):
        res[f"dir_{k}"].append((unit(S) - unit(ref)).norm(dim=-1).cpu())
        o = unit(S[:, :, -1])
        res[f"dcorr_{k}"].append((o[:, 1:] - o[:, :-1]).norm(dim=-1).cpu())
        res[f"norm_{k}"].append(S.norm(dim=-1).cpu())
    res["ref_norm"].append(rn[:, 0].cpu())
    res["top1_changed"].append((top1 != top0).cpu())
    res["prompt"].append(torch.full((len(g),), i))
    if n_done % 20 == 0:
        print(f"{n_done + 1}/{len(idx)}: loop-end rel distance edited {res['rel_edit'][-1][:, :, -1].median(0).values.tolist()}"
              f"; correction edited {res['corr_edit'][-1].median(0).values.tolist()}", flush=True)

out = {k: torch.cat(v) for k, v in res.items()}
out.update(model=rd.name, set=args.set, edit=args.edit, n_loops=T, reply_depth=G, edit_loops=[k + 1 for k in EDIT],
           edit_layer=mid, layers=LAYERS, eps=args.eps, direction=DEFAULT_U[rd.name], prompts=idx)
dest = rd / "analysis/trajectory"
dest.mkdir(parents=True, exist_ok=True)
path = dest / f"{args.set}_{args.edit}_loops{T}.pt"
torch.save(out, path)
med = lambda x: [round(float(v), 4) for v in x.median(0).values]  # noqa: E731
print(f"{len(out['prompt'])} tokens. median loop-end rel distance: clean {med(out['rel_clean'][:, :, -1])}, edited "
      f"{med(out['rel_edit'][:, :, -1])}; median correction (loop 2..T): clean {med(out['corr_clean'])}, edited "
      f"{med(out['corr_edit'])}; DIRECTION distance clean {med(out['dir_clean'][:, :, -1])}, edited "
      f"{med(out['dir_edit'][:, :, -1])}, correction clean {med(out['dcorr_clean'])}, edited {med(out['dcorr_edit'])}; top-1 changed {float(out['top1_changed'].float().mean()):.3f} -> {path}")
