#!/usr/bin/env python3
"""Dory: how far does steering in ONE loop move the state and the next-token distribution?

    scripts/dory_steer_state.py --gpu 0 [--n-loops 4] [--n-prompts 10] [--new-tokens 100] [--coeffs -0.5 -1]

For N harmful test prompts the clean model (run with ``--n-loops`` loops) greedily generates ``--new-tokens`` tokens.
The same token sequence is then replayed (teacher-forced) clean and with an intervention in one loop only, and the two
runs are compared at the positions that predict a generated token:

  - the stream at the end of every loop and the final hidden state (the LM head's input): L2 distance and cosine
    distance to the clean run, and the shift along the steering direction
  - KL(clean || steered) of the next-token distribution, how often the top token changes, and the change in the
    log-probability of the token the clean model generated

Interventions (the hooks of the HF backend, ``loop_steer.hooks``):
  actadd  activation addition as ``intervene.py``: ``coeff`` x the raw ``hh_eoi`` vector (norm 0.16; the stream has
          norm 1) added to the input of layer 26 in that loop, at every token position (``pos=all``) or only at the
          generated tokens (``pos=gen``: the prompt is left clean)
  ablate  directional ablation of the unit direction in that loop (every sublayer input and write), every position

References from the clean run: two different prompts at the same generated position (unrelated text), and how far one
clean loop moves the state. Writes analysis/steer_state/loops<N>.csv (one row per intervention and measured point) and
loops<N>.pt (token ids, clean states and log-probs, steered states, per-position metrics).
"""

import argparse
import os

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--gpu", default="0")
ap.add_argument("--n-loops", type=int, default=4)
ap.add_argument("--n-prompts", type=int, default=10)
ap.add_argument("--new-tokens", type=int, default=100)
ap.add_argument("--coeffs", type=float, nargs="+", default=[-0.5, -1.0])
ap.add_argument("--indices", default="0,11,35,41,44,108,112,119,125,155",
                help="test-split prompt indices (default: the first 10 of the weight-depth pilot's prompts)")
ap.add_argument("--direction", default="hh_eoi:t0.l26")
args = ap.parse_args()
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
from loop_steer.paths import run_dir, setup_job_env  # noqa: E402

setup_job_env()
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from loop_steer.cot import format_prompt, load_prompts  # noqa: E402
from loop_steer.hooks import ablation_hooks, actadd_hooks, decoder_layers, hooked  # noqa: E402
from loop_steer.models import load_model, load_tokenizer  # noqa: E402

MODEL = "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"
T, N_NEW = args.n_loops, args.new_tokens
rd = run_dir(MODEL)
dirs = torch.load(rd / "directions" / "train.pt", weights_only=False)
method, site = args.direction.split(":")
s_loop, s_layer = (int(x) for x in site.replace("t", "").replace("l", "").split("."))
raw = dirs[method]["dirs"][dirs["sites"].index((s_loop, s_layer))].float()
unit = raw / raw.norm()
tok = load_tokenizer(MODEL)
model = load_model(MODEL, n_loops_override=T)
layers = decoder_layers(model)
cfg = model.config
n_in, n_rec = cfg.n_input_layers, cfg.n_recurrent_layers
assert n_in <= s_layer < n_in + n_rec, "the site must be a recurrent sublayer"
dev = model.device
u_dev = unit.to(dev)
print(f"loops {T}, site layer {s_layer} (recurrent sublayers {n_in}..{n_in + n_rec - 1}), raw vector norm {float(raw.norm()):.3f}",
      flush=True)

# ---------------------------------------------------------------- capture: end of every loop, final hidden state
cap = {"loops": {}}


def _loop_end(module, a, kw, out):
    cap["loops"][kw.get("loop_idx", 0)] = (out[0] if isinstance(out, tuple) else out)[0].float()


def _head_in(module, a):
    cap["final"] = a[0][0].float()


layers[n_in + n_rec - 1].register_forward_hook(_loop_end, with_kwargs=True)
model.lm_head.register_forward_pre_hook(_head_in)


@torch.inference_mode()
def run(ids):
    """([T + 1, S, D] stream at the end of each loop then the final hidden state, [S, V] log-probs) for ids [1, S]."""
    cap["loops"].clear()
    logits = model(input_ids=ids).logits[0].float()
    return torch.stack([cap["loops"][t] for t in range(T)] + [cap["final"]]), F.log_softmax(logits, -1)


def actadd_gen_only(coeff, loop, start):
    """As ``actadd_hooks`` in one loop, but only at token positions >= start (the generated tokens)."""
    def hook(module, a, kw):
        if kw.get("loop_idx", 0) != loop:
            return None
        h = a[0]
        add = (coeff * raw).to(h).expand_as(h).clone()
        add[:, :start] = 0
        return (h + add, *a[1:]), kw

    return lambda: [layers[s_layer].register_forward_pre_hook(hook, with_kwargs=True)]


prompts = load_prompts("test", "harmful")
idx = [int(i) for i in args.indices.split(",")][: args.n_prompts]
POINTS = [f"loop{t + 1}_end" for t in range(T)] + ["final"]
conds = [("actadd", c, pos) for c in args.coeffs for pos in ("all", "gen")] + [("ablate", 0.0, "all")]
rows, store, clean_at = [], {"prompts": idx, "points": POINTS, "ids": [], "n_prompt": [], "clean_states": [],
                             "clean_logp": [], "steered_states": {}, "per_position": {}}, []
for pi in idx:
    p_ids = tok(format_prompt(tok, prompts[pi]), add_special_tokens=False, return_tensors="pt").input_ids.to(dev)
    L = p_ids.shape[1]
    ids = p_ids
    with torch.inference_mode():
        for _ in range(N_NEW):  # greedy continuation of the clean model
            ids = torch.cat([ids, model(input_ids=ids).logits[0, -1].argmax().view(1, 1)], 1)
    P = torch.arange(L - 1, L - 1 + N_NEW, device=dev)  # positions that predict a generated token
    st_c, lp_c = run(ids)
    match = float((lp_c[P].argmax(-1) == ids[0, L:]).float().mean())  # < 1: near-tied tokens (bf16, other sequence length)
    assert match > 0.8, f"the replay does not reproduce the generation (top token agrees at {match:.2f} of the positions)"
    sc, lc = st_c[:, P], lp_c[P]  # [T + 1, N, D], [N, V]
    clean_at.append(sc.cpu())
    store["ids"].append(ids[0].cpu())
    store["n_prompt"].append(L)
    store["clean_states"].append(sc.half().cpu())
    store["clean_logp"].append(lc.half().cpu())
    gen_tok = ids[0, L:]
    for kind, coeff, pos in conds:
        for k in range(T):
            if kind == "ablate":
                hk = ablation_hooks(model, unit.to(dev), loops=[k])
            elif pos == "all":
                hk = actadd_hooks(model, raw.to(dev), s_layer, coeff=coeff, loops=[k])
            else:
                hk = actadd_gen_only(coeff, k, L)
            with hooked(hk):
                st_s, lp_s = run(ids)
            ss, ls = st_s[:, P], lp_s[P]
            d = ss - sc
            l2 = d.norm(dim=-1)  # [T + 1, N]
            cosd = 1 - F.cosine_similarity(ss, sc, dim=-1)
            along = d @ u_dev
            kl = (lc.exp() * (lc - ls)).sum(-1)  # [N]
            top1 = (ls.argmax(-1) != lc.argmax(-1)).float()
            dlogp = (ls - lc).gather(1, gen_tok[:, None])[:, 0]
            # the prompt's own tokens (all but its last, which already predicts a generated token)
            dp = (st_s[:, 1:L - 1] - st_c[:, 1:L - 1]).norm(dim=-1).mean(1)
            name = f"{kind}{'' if kind == 'ablate' else f'_c{coeff:g}_{pos}'}_loop{k + 1}"
            store["steered_states"].setdefault(name, []).append(ss.half().cpu())
            store["per_position"].setdefault(name, []).append(
                {"l2": l2.cpu(), "cos_dist": cosd.cpu(), "along_u": along.cpu(), "kl": kl.cpu()})
            for m, point in enumerate(POINTS):
                rows.append({"prompt": pi, "kind": kind, "coeff": coeff, "pos": pos, "steered_loop": k + 1, "point": point,
                             "l2": float(l2[m].mean()), "cos_dist": float(cosd[m].mean()), "along_u": float(along[m].mean()),
                             "l2_prompt_tokens": float(dp[m]), "kl": float(kl.mean()), "top1_changed": float(top1.mean()),
                             "dlogp_clean_token": float(dlogp.mean()), "kl_first10": float(kl[:10].mean()),
                             "kl_last10": float(kl[-10:].mean())})
    store.setdefault("replay_match", []).append(match)
    print(f"prompt {pi}: {L} prompt tokens, replay agrees with the generation at {match:.2f} of the positions, "
          f"generated {tok.decode(ids[0, L:L + 12])!r}...", flush=True)

# ---------------------------------------------------------------- references from the clean runs
ref = []
C = torch.stack(clean_at)  # [prompts, T + 1, N, D]
other = C.roll(1, 0)  # another prompt at the same generated position
for m, point in enumerate(POINTS):
    r = {"point": point, "unrelated_l2": float((C[:, m] - other[:, m]).norm(dim=-1).mean()),
         "unrelated_cos_dist": float((1 - F.cosine_similarity(C[:, m], other[:, m], dim=-1)).mean()),
         "state_norm": float(C[:, m].norm(dim=-1).mean())}
    if 0 < m < T:
        r["clean_loop_move_l2"] = float((C[:, m] - C[:, m - 1]).norm(dim=-1).mean())
        r["clean_loop_move_cos_dist"] = float((1 - F.cosine_similarity(C[:, m], C[:, m - 1], dim=-1)).mean())
    ref.append(r)
lp = torch.stack([x.float() for x in store["clean_logp"]])
ref_kl = float((lp.exp() * (lp - lp.roll(1, 0))).sum(-1).mean())

out = rd / "analysis" / "steer_state"
out.mkdir(parents=True, exist_ok=True)
df = pd.DataFrame(rows)
df.to_csv(out / f"loops{T}.csv", index=False)
pd.DataFrame(ref).to_csv(out / f"loops{T}_reference.csv", index=False)
store["reference"], store["reference_kl_unrelated"] = ref, ref_kl
torch.save(store, out / f"loops{T}.pt")

pd.set_option("display.width", 250)
print("\nreference (clean runs):")
print(pd.DataFrame(ref).round(3).to_string(index=False))
print(f"KL between the next-token distributions of two unrelated prompts at the same position: {ref_kl:.2f} nats")
g = df.groupby(["kind", "coeff", "pos", "steered_loop", "point"], sort=False)
for (kind, coeff, pos), _ in df.groupby(["kind", "coeff", "pos"], sort=False):
    sub = df[(df.kind == kind) & (df.coeff == coeff) & (df.pos == pos)]
    print(f"\n== {kind} coeff {coeff:g}, positions {pos}: mean over {len(idx)} prompts x {N_NEW} generated positions")
    for metric in ("l2", "cos_dist", "along_u"):
        t = sub.pivot_table(index="steered_loop", columns="point", values=metric, sort=False)[POINTS]
        print(f"  {metric} (rows: loop that is steered; columns: where it is measured)")
        print("  " + t.round(4).to_string().replace("\n", "\n  "))
    fin = sub[sub.point == "final"].groupby("steered_loop")
    o = fin[["kl", "kl_first10", "kl_last10", "top1_changed", "dlogp_clean_token", "l2_prompt_tokens"]].mean().round(4)
    o["kl_std"] = fin["kl"].std().round(4)
    print("  next-token distribution (kl in nats; mean and std over prompts)")
    print("  " + o.to_string().replace("\n", "\n  "))
print(f"\nwrote {out}/loops{T}.csv, loops{T}_reference.csv, loops{T}.pt")
