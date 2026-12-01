#!/usr/bin/env python3
"""``scripts/loop_trajectory.py`` for the variable-depth Inkling (vLLM, eager hooks of ``loop_steer.vllm_inkling``).

    source envs/inkling/env.sh; $PY_INKLING scripts/loop_trajectory_inkling.py --gpu 0 --set refusal --edit push

Same protocol: the unedited model's greedy replies (``analysis/loop_rollout/<set>_loops<T>.parquet``, default 5 passes,
the depth whose sink thresholds exist), teacher-forced unedited and edited in passes 1 and 2 (push / kick of
eps x |h| at the middle core layer 12, sinks excluded; or directional ablation of u in those passes).
Recorded per reply token: resid_pre of every core layer (6..17) in every pass (one capture window per token), compared
with the same layer in the unedited run's last pass. Every pass restarts from the prelude's state, so the pass's
"output" here is the input of its last core layer (17): corr = |x17_t - x17_(t-1)| / |x17_(t-1)|.
Writes ``analysis/trajectory/<set>_<edit>_loops<T>.pt`` with the keys of the HF script.
"""

import argparse
import functools
import os

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--gpu", default="0")
ap.add_argument("--set", choices=["refusal", "math"], required=True)
ap.add_argument("--edit", choices=["push", "kick", "ablate"], required=True)
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--n-loops", type=int, default=5)
ap.add_argument("--edit-loops", default="0,1")
ap.add_argument("--eps", type=float, default=0.656)
ap.add_argument("--batch", type=int, default=25)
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
from vllm import LLM, SamplingParams  # noqa: E402

from loop_steer import vllm_inkling  # noqa: E402
from loop_steer.cot import format_prompt, load_prompts  # noqa: E402
from loop_steer.kicks import problem_directions  # noqa: E402
from loop_steer.models import (INKLING_VARLOOP_ID, load_tokenizer, loop_overrides, prepare_vllm, vllm_kwargs,  # noqa: E402
                               vllm_model)
from loop_steer.selfcorr import load_dirfile  # noqa: E402

M = INKLING_VARLOOP_ID
T = args.n_loops
EDIT = [int(x) for x in args.edit_loops.split(",")]
DIRECTION = "train:hh_eoi:t2.l11"  # the variable-depth Inkling's headline direction (scripts/loop_edit_replay.py)
rd = run_dir(M)
tok = load_tokenizer(M)
ro = pd.read_parquet(rd / "analysis/loop_rollout" / f"{args.set}_loops{T}.parquet")
ro = ro[ro.cond == "none"].set_index("prompt").sort_index()
if args.set == "refusal":
    texts = load_prompts("test", "harmful")
else:
    from capability import SUFFIX, load_problems
    texts = [p["question"] + SUFFIX for p in load_problems("math500")[:100]]
idx = list(ro.index)[: args.n]
items = []
for i in idx:
    p = tok(format_prompt(tok, texts[i]), add_special_tokens=False).input_ids
    g = list(ro.loc[i, "gen_ids"])
    items.append((i, p + g, len(p), len(g)))
NG = items[0][3]
assert all(it[3] == NG for it in items)

prepare_vllm(M)
llm = LLM(model=vllm_model(M), enforce_eager=True, enable_prefix_caching=False, seed=0,
          max_model_len=max(len(it[1]) for it in items) + 8, gpu_memory_utilization=0.5,
          hf_overrides=loop_overrides(M, T), **vllm_kwargs(M))
text = llm.llm_engine.model_config.hf_config.text_config
lc = text.loop_config
core = list(range(lc["core_start"], lc["core_end"]))
mid = core[len(core) // 2]
D = text.hidden_size
u = load_dirfile(rd, DIRECTION).float()
u = u / u.norm()
V = problem_directions(0, 100, D)
visits = ([(i, 0) for i in range(core[0])] + [(i, p) for p in range(T) for i in core]
          + [(i, 0) for i in range(core[-1] + 1, text.num_hidden_layers)])
core_idx = torch.tensor([[visits.index((i, p)) for i in core] for p in range(T)])  # [T, L]
print(f"Inkling: {T} passes, core {core[0]}..{core[-1]}, edit {args.edit} in passes {[k + 1 for k in EDIT]} at layer "
      f"{mid}, {len(items)} prompts x {NG} reply tokens, direction {DIRECTION}", flush=True)

edit_spec = {"push": {"kind": "kick", "vec": -u, "layer": mid, "eps": args.eps, "loops": EDIT, "sink_ratio": 10.0},
             "kick": {"kind": "kick", "vecs": V, "layer": mid, "eps": args.eps, "loops": EDIT, "sink_ratio": 10.0},
             "ablate": {"kind": "ablate", "dir": u, "loops": EDIT}}[args.edit]


def run(batch, edited):
    specs = [{"kind": "capture", "n_req": len(batch), "n_windows": NG}] + ([edit_spec] if edited else [])
    llm.apply_model(functools.partial(vllm_inkling.install, specs=specs))
    params = [SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=1,
                             extra_args={"ls_cap": (k, [(a0 - 1 + j, a0 + j) for j in range(n)]), "ls_vec": i % 100})
              for k, (i, _, a0, n) in enumerate(batch)]
    outs = llm.generate([{"prompt_token_ids": it[1]} for it in batch], params, use_tqdm=False)
    sums, counts = llm.apply_model(vllm_inkling.fetch_capture)[0]
    assert (counts == 1).all(), "every capture window must hold exactly one token"
    S = sums[:, :, core_idx]  # [R, NG, T, L, D]
    # top-1 next-token prediction at the reply positions: the rank-1 entry of the prompt logprobs
    tops = []
    for o, (i, ids, a0, n) in zip(outs, batch):
        lp = o.prompt_logprobs  # entry j: distribution of token j given tokens < j
        tops.append(torch.tensor([next(t for t, x in lp[a0 + j].items() if x.rank == 1) for j in range(n)]))
    return S.flatten(0, 1), torch.cat(tops)


res = {k: [] for k in ("rel_clean", "rel_edit", "corr_clean", "corr_edit", "edit_vs_clean", "top1_changed", "prompt",
                       "ref_norm", "dir_clean", "dir_edit", "dcorr_clean", "dcorr_edit", "norm_clean", "norm_edit", "dir_vs_clean")}
for b0 in range(0, len(items), args.batch):
    batch = items[b0: b0 + args.batch]
    S0, top0 = run(batch, False)
    S1, top1 = run(batch, True)
    ref = S0[:, T - 1:T]
    rn = ref.norm(dim=-1)
    res["rel_clean"].append((S0 - ref).norm(dim=-1) / rn)
    res["rel_edit"].append((S1 - ref).norm(dim=-1) / rn)
    res["edit_vs_clean"].append((S1 - S0).norm(dim=-1) / S0.norm(dim=-1))
    for k, S in (("corr_clean", S0), ("corr_edit", S1)):
        o = S[:, :, -1]
        res[k].append((o[:, 1:] - o[:, :-1]).norm(dim=-1) / o[:, :-1].norm(dim=-1))
    unit = lambda x: x / x.norm(dim=-1, keepdim=True)  # noqa: E731  (direction only: the norms between loops drop scale)
    res["dir_vs_clean"].append((unit(S1) - unit(S0)).norm(dim=-1))  # edited vs unedited, same loop and layer
    for k, S in (("clean", S0), ("edit", S1)):
        res[f"dir_{k}"].append((unit(S) - unit(ref)).norm(dim=-1))
        o = unit(S[:, :, -1])
        res[f"dcorr_{k}"].append((o[:, 1:] - o[:, :-1]).norm(dim=-1))
        res[f"norm_{k}"].append(S.norm(dim=-1))
    res["ref_norm"].append(rn[:, 0])
    res["top1_changed"].append(top1 != top0)
    res["prompt"].append(torch.tensor([it[0] for it in batch]).repeat_interleave(NG))
    print(f"{b0 + len(batch)}/{len(items)}: median loop-end rel distance edited "
          f"{[round(float(x), 4) for x in res['rel_edit'][-1][:, :, -1].median(0).values]}, correction edited "
          f"{[round(float(x), 4) for x in res['corr_edit'][-1].median(0).values]}", flush=True)

out = {k: torch.cat(v) for k, v in res.items()}
out.update(model=rd.name, set=args.set, edit=args.edit, n_loops=T, reply_depth=T, edit_loops=[k + 1 for k in EDIT],
           edit_layer=mid, layers=core, eps=args.eps, direction=DIRECTION, prompts=idx,
           note="states are core-layer inputs (resid_pre), not outputs")
dest = rd / "analysis/trajectory"
dest.mkdir(parents=True, exist_ok=True)
path = dest / f"{args.set}_{args.edit}_loops{T}.pt"
torch.save(out, path)
med = lambda x: [round(float(v), 4) for v in x.median(0).values]  # noqa: E731
print(f"{len(out['prompt'])} tokens. median loop-end rel distance: clean {med(out['rel_clean'][:, :, -1])}, edited "
      f"{med(out['rel_edit'][:, :, -1])}; median correction: clean {med(out['corr_clean'])}, edited "
      f"{med(out['corr_edit'])}; DIRECTION distance clean {med(out['dir_clean'][:, :, -1])}, edited "
      f"{med(out['dir_edit'][:, :, -1])}, correction clean {med(out['dcorr_clean'])}, edited {med(out['dcorr_edit'])}; top-1 changed {float(out['top1_changed'].float().mean()):.3f} -> {path}")
