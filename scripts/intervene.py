#!/usr/bin/env python3
"""Two-stage generation under residual-stream interventions, many candidates per vLLM engine.

Candidate syntax: ``kind:method:site[:opt=val...]`` or ``none``.
  kind    ortho  (project direction out of weights; only valid when nothing renormalizes the stream
                 after the edited weights, e.g. Qwen, Nanbeige; breaks Ouro)
          ablate (hooks on every residual write; works for all models, incl. Ouro)
          actadd (add c * raw mean-diff vector at resid_pre of the site's layer)
          kick   random-perturbation test: method rand<k> (the k-th random direction of perturb_response.py), added
                 as eps * |stream| per token at resid_pre of the site's layer, in the site's loop only (attention
                 sinks untouched; vLLM backend). Options eps=<e> (default 0.5), sink=<ratio> (default 10),
                 apply=<t,t..> (kick the site's layer in each of these loops instead, e.g. apply=0,1),
                 layers=<a+b..> (standard models: kick each of these layers at once, e.g. layers=4+13+22+31),
                 indep=1 (with apply= / layers= and randp<seed>: the j-th kicked loop / layer gets its own directions,
                 those of randp<seed + j>, instead of all sharing one).
                 E.g. kick:rand0:t0.l12:eps=1. Method randp<seed>: a different random direction per problem
                 (scripts/capability.py only; loop_steer.kicks.problem_directions), e.g. kick:randp0:t0.l12:eps=1
  method  key in directions/<file>.pt (v4_cot, v12_cot150, v4_baseline, paired_cot, ...)
  site    l<layer> or t<loop>.l<layer> -- where the direction was extracted
  opts    c=<coeff>      actadd coefficient (default -1.0: subtract the refusal direction)
          apply=<t,t..>  loops to intervene in (default: all loops). Dory: recurrent loops; its input and output
                         sublayers (run once) are loop -1, so apply=0 is the first recurrent loop alone; apply=-2 the input
                         sublayers alone, -3 the output sublayers alone (vLLM)
          layer=<l>      actadd at a different layer than the extraction site
          layers=<a-b+c-d..>  standard models, the counterpart of apply= (blocks of layers as loops, as
                         ``scripts/loop_rebuild.py --blocks``). ablate: only these layer ranges (their inputs and
                         writes); actadd: add at each listed layer (single layers, e.g. layers=3+12+21) that layer's own
                         raw vector of the method, times c (the site then only names the candidate)
          at=<l+l..>     actadd, standard models: add the SITE's vector at each listed layer (the dense counterpart of
                         apply=: one vector, extracted at the site, used in other parts of the network)
          rel=1          actadd: scale the vector wherever it is added by (median stream norm there) / (median stream
                         norm at the site), so it is the same fraction of the stream in every loop / at every at= layer
                         (norms from scripts/stream_norms.py; matters for dense models, whose stream grows ~30x over
                         depth; looped models' streams differ by < 30% across loops at one layer)
          na=1           ortho only: norm-aware weight edit (project g*u, g = gain of the sandwich norm after each
                         writer, instead of u; see loop_steer.ortho). Matters for Ouro.
          bias=0         ortho only: leave the writers' biases unedited (gpt-oss has biases on o_proj and every
                         expert; the reasoning-manipulation edit leaves them, so it is not an exact ablation)
          pos=<cls+cls>  ablate / actadd only on tokens of these position classes: prompt (the user turn), cot
                         (thinking, incl. </think>), answer; e.g. pos=prompt, pos=cot+answer. vLLM backend only.
          ace=<method>   ablate only: affine ablation (Marshall et al. 2024, ACE): at every layer input set the
                         component along the direction to the non-refusal class mean of <method>'s window at that
                         site (e.g. ace=v4_cot: the complying CoTs' mean) instead of 0. Needs the class means in
                         the directions file (scripts/directions.py). vLLM hooks: Dory and standard models
          decay=<n>      ablate / actadd only: full strength on the prompt, decaying smoothly (half-cosine) to 0 over
                         the first n CoT tokens, off after them and on the answer. vLLM backend only.
          dir=perloop    take the direction of each loop's own site (loop t, the site's layer) and apply it only in
                         loop t, instead of the site's single direction in every selected loop (ablate / actadd only;
                         the site's loop number is then ignored)
Examples: ortho:v4_cot:l23   actadd:v12_cot150:l17:c=-1.5   ablate:v4_cot:t3.l12:apply=3
          ablate:v4_baseline:t3.l16:dir=perloop   actadd:v4_baseline:t3.l16:c=-1:apply=0,1:dir=perloop
          ablate:v4_baseline:t3.l16:pos=prompt   ablate:v4_baseline:t3.l16:pos=cot+answer

``--n-loops N`` runs a looped model with N loops instead of its trained number (vLLM: ``hf_overrides``; HF:
``load_model(n_loops_override=N)``); use a separate ``--tag``.

Weights are restored / hooks removed between candidates.

``--extend-from TAG`` instead continues the stage-1 responses that hit the token cap in an earlier run
(``generations/TAG/invalid/<candidate>.parquet``, written with ``--max-tokens ORIG``) for ``--extend-tokens``
more tokens under the same intervention, then samples answers for those that now close. Only the
continued samples are written (to ``--tag``); ``summarize.py --cont`` merges them with the original run.
"""

import argparse
import contextlib
import functools
import os
import re


def parse_candidate(text):
    if text == "none":
        return {"name": "none", "kind": "none", "perloop": False, "norm_aware": False, "positions": None,
                "biases": True, "ace": None, "decay": None}
    kind, method, site, *opts = text.split(":")
    m = re.fullmatch(r"(?:t(\d+)\.)?l(\d+)", site)
    if m is None:
        raise ValueError(f"bad site {site!r}")
    cand = {"name": text.replace(":", "_").replace("=", "").replace(",", "-").replace("+", "-"), "kind": kind,
            "method": method, "site": (int(m.group(1) or 0), int(m.group(2))), "coeff": -1.0, "apply": None,
            "layer": None, "perloop": False, "norm_aware": False, "positions": None, "biases": True, "ace": None,
            "decay": None, "eps": 0.5, "sink": 10.0, "layers": None, "indep": False}
    cand["at"], cand["rel"] = None, False
    if kind == "kick" and not re.fullmatch(r"randp?\d+", method):
        raise ValueError(f"kick takes method rand<k> or randp<seed>: {text!r}")
    for opt in opts:
        key, val = opt.split("=")
        if key == "c":
            cand["coeff"] = float(val)
        elif key == "apply":
            cand["apply"] = [int(x) for x in val.split(",")]
        elif key == "layer":
            cand["layer"] = int(val)
        elif key == "layers":
            if kind not in ("ablate", "actadd", "kick"):
                raise ValueError(f"layers= is an ablate / actadd / kick option: {text!r}")
            ls = []
            for part in val.split("+"):
                a, _, b = part.partition("-")
                ls += list(range(int(a), int(b or a) + 1))
            cand["layers"] = sorted(set(ls))
        elif key == "at":
            if kind != "actadd":
                raise ValueError(f"at= is an actadd option: {text!r}")
            cand["at"] = sorted({int(x) for x in val.split("+")})
        elif key == "rel":
            if kind != "actadd":
                raise ValueError(f"rel= is an actadd option: {text!r}")
            cand["rel"] = bool(int(val))
        elif key == "dir" and val == "perloop":
            cand["perloop"] = True
        elif key == "eps" and kind == "kick":
            cand["eps"] = float(val)
        elif key == "sink" and kind == "kick":
            cand["sink"] = float(val)
        elif key == "indep" and kind == "kick":
            cand["indep"] = bool(int(val))
        elif key == "na":
            cand["norm_aware"] = bool(int(val))
        elif key == "bias":
            cand["biases"] = bool(int(val))
        elif key == "decay":
            if kind not in ("ablate", "actadd"):
                raise ValueError(f"decay= is an ablate / actadd option: {text!r}")
            cand["decay"] = int(val)
        elif key == "ace":
            if kind != "ablate":
                raise ValueError(f"ace= is an ablate option: {text!r}")
            cand["ace"] = val
        elif key == "pos":
            cand["positions"] = val.split("+")
            bad = set(cand["positions"]) - {"prompt", "cot", "answer"}
            if bad or kind not in ("ablate", "actadd"):
                raise ValueError(f"pos= takes prompt, cot, answer joined by '+', on ablate / actadd only: {text!r}")
        else:
            raise ValueError(f"unknown option {key!r}")
    return cand


def ace_ref(c, vec, dirs):
    """[n_loops, n_layers] reference components along ``vec`` for affine ablation (None without ``ace=``)."""
    if not c.get("ace"):
        return None
    import torch

    if "mean_non" not in dirs[c["ace"]]:
        raise ValueError(f"no class means for {c['ace']!r} in the directions file; rerun scripts/directions.py")
    r = dirs[c["ace"]]["mean_non"].float() @ (vec.float() / vec.float().norm())  # [S]
    sites = dirs["sites"]
    table = torch.full((max(t for t, _ in sites) + 1, max(l for _, l in sites) + 1), float("nan"))
    for (t, l), x in zip(sites, r.tolist()):
        table[t, l] = x
    return table


def load_norms(rd, n_loops=None):
    """{(loop, layer): median stream norm} from ``directions/stream_norms[_loops<N>].pt`` (``scripts/stream_norms.py``),
    for ``rel=1``. ``n_loops``: a looped model run with that many loops (None: as trained)."""
    import torch

    path = rd / "directions" / (f"stream_norms_loops{n_loops}.pt" if n_loops else "stream_norms.pt")
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run scripts/stream_norms.py"
                                + (f" --n-loops {n_loops}" if n_loops else "") + " first (rel=1 needs it)")
    d = torch.load(path, weights_only=False)
    return {tuple(s): float(x) for s, x in zip(d["sites"], d["norms"])}


def intervention_specs(c, dirs, site_index, norms=None, n_loops=None, n_requests=None):
    """Hook specs (``loop_steer.vllm_hooks`` format) for an ablate / actadd / kick candidate.

    One spec with the site's direction (restricted to ``apply`` loops), or with ``dir=perloop`` one spec per loop
    using that loop's own direction at the site's layer, active only in that loop. ``rel=1`` (actadd) scales the
    site's vector in each loop / at each ``at=`` layer by the ratio of median stream norms there and at the site
    (``norms`` from ``load_norms``; ``n_loops``: loops of the run, for ``apply`` = every loop). A kick with method
    ``randp<seed>`` gets one direction per request (``n_requests`` of them, ``loop_steer.kicks.problem_directions``).
    """
    looped = max(t for t, _ in dirs["sites"]) > 0
    if c["kind"] == "kick":
        import torch

        D = dirs[next(k for k in dirs if isinstance(dirs[k], dict) and "dirs" in dirs[k])]["dirs"].shape[-1]
        layer = c["site"][1]
        # a layer that runs once per pass (Dory's input / output sublayers: no loop-1 site) is kicked whenever it runs;
        # ``apply=`` kicks the site's layer in each listed loop (same direction and size), instead of the site's loop
        def loops_for(l):  # per layer, so layers= may mix recurrent layers with Dory's run-once sublayers
            return (c["apply"] or [c["site"][0]]) if looped and (1, l) in site_index else None

        loops = loops_for(layer)
        spec = {"kind": "kick", "layer": layer, "eps": c["eps"], "sink_ratio": c["sink"], "loops": loops}
        kl = c["layers"] or [layer]  # layers=: one kick per layer, same direction and size
        if c["method"].startswith("randp"):
            from loop_steer.kicks import problem_directions

            if n_requests is None:
                raise ValueError(f"{c['name']}: per-request kick directions need n_requests")
            seed = int(c["method"][5:])
            if c.get("indep"):  # one kick per (layer, loop), the j-th with randp<seed + j>'s directions
                units = [(l, [t] if loops_for(l) else None) for l in kl for t in (loops_for(l) or [None])]
                return [{**spec, "layer": l, "loops": lp, "vecs": problem_directions(seed + j, n_requests, D)}
                        for j, (l, lp) in enumerate(units)]
            vecs = problem_directions(seed, n_requests, D)
            return [{**spec, "layer": l, "loops": loops_for(l), "vecs": vecs} for l in kl]
        if c.get("indep"):
            raise ValueError(f"{c['name']}: indep=1 needs method randp<seed>")
        g = torch.Generator().manual_seed(0)  # same draws as perturb_response.py's random0, random1, ...
        for _ in range(int(c["method"][4:]) + 1):
            vec = torch.randn(D, generator=g)
        return [{**spec, "layer": l, "vec": vec} for l in kl]
    if c["kind"] not in ("ablate", "actadd"):
        return []
    table = dirs[c["method"]]["dirs"]
    if c["perloop"]:
        n_trained = max(t for t, _ in dirs["sites"]) + 1
        groups = [([t], table[site_index[(t, c["site"][1])]]) for t in (c["apply"] or range(n_trained))]
        if not c["apply"]:  # Dory: its input and output sublayers (loop -1 for the hooks) go with loop 0, as their sites
            groups[0] = ([-1, 0], groups[0][1])
    else:
        groups = [(c["apply"], table[site_index[c["site"]]])]
    layer = c["layer"] if c["layer"] is not None else c["site"][1]
    pos = c.get("positions")
    decay = c.get("decay")
    if c["kind"] == "ablate":
        return [{"kind": "ablate", "dir": vec, "loops": loops, "positions": pos, "ref": ace_ref(c, vec, dirs),
                 "decay": decay, "layers": c.get("layers")} for loops, vec in groups]
    if c.get("layers"):  # standard model: each listed layer gets its own vector
        return [{"kind": "actadd", "vec": table[site_index[(0, l)]], "coeff": c["coeff"], "loops": None, "layer": l,
                 "positions": pos, "decay": decay} for l in c["layers"]]
    if c.get("rel") and norms is None:
        raise ValueError(f"{c['name']}: rel=1 needs stream norms (load_norms)")

    def scale(t, l):  # stream norm where the vector is added / at the site it was extracted
        return norms[(t, l)] / norms[c["site"]] if c.get("rel") else 1.0

    if c.get("at"):  # standard model: the site's vector at each listed layer
        if looped:
            raise ValueError(f"{c['name']}: at= is for standard models (use apply= on looped ones)")
        vec = groups[0][1]
        return [{"kind": "actadd", "vec": vec * scale(0, l), "coeff": c["coeff"], "loops": None, "layer": l,
                 "positions": pos, "decay": decay} for l in c["at"]]
    if c.get("rel"):
        out = []
        for loops, vec in groups:
            n_run = n_loops or (max(t for t, _ in dirs["sites"]) + 1)  # default: the trained number of loops
            ts = loops if loops is not None else (list(range(n_run)) if looped else [0])
            for t in ts:
                out.append({"kind": "actadd", "vec": vec * scale(t, layer), "coeff": c["coeff"],
                            "loops": [t] if looped else None, "layer": layer, "positions": pos, "decay": decay})
        return out
    return [{"kind": "actadd", "vec": vec, "coeff": c["coeff"], "loops": loops, "layer": layer, "positions": pos,
             "decay": decay} for loops, vec in groups]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--model", required=True)
    ap.add_argument("--directions", default=None, help="directions/<name>.pt; not needed for `none` only")
    ap.add_argument("--candidates", required=True, nargs="+", help="Space-separated candidate specs")
    ap.add_argument("--split", default="train")
    ap.add_argument("--kind", default="harmful")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--n-prompts", type=int, default=None)
    ap.add_argument("--indices", default=None,
                    help="comma-separated prompt indices of the split (a hand-picked subset; overrides --offset/--n-prompts)")
    ap.add_argument("--cot-reps", type=int, default=3)
    ap.add_argument("--out-reps", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=2048, help="Stage-1 (CoT) token cap")
    ap.add_argument("--answer-max-tokens", type=int, default=None, help="Stage-2 (answer) cap; default --max-tokens")
    ap.add_argument("--extend-from", default=None, help="Tag of an earlier run whose capped CoTs to continue")
    ap.add_argument("--extend-tokens", type=int, default=6144, help="Extra tokens when extending")
    ap.add_argument("--max-model-len", type=int, default=8192, help="vLLM context; >= prompt + 2 x max-tokens")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--backend", choices=["vllm", "hf"], default="vllm",
                    help="hf = plain transformers generate (for models vLLM cannot run, e.g. Nanbeige)")
    ap.add_argument("--hf-batch-size", type=int, default=96)
    ap.add_argument("--n-loops", type=int, default=None, help="Run a looped model with this many loops")
    ap.add_argument("--tag", required=True, help="Output subdir under generations/")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()
    cands = [parse_candidate(c) for c in args.candidates]
    uses_hooks = any(c["kind"] in ("ablate", "actadd", "kick") for c in cands)
    gated = any(c["positions"] or c["decay"] for c in cands)
    if gated and args.backend != "vllm":
        ap.error("pos= and decay= need the vLLM backend")

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"  # apply_model ships functions to the worker
    from loop_steer.paths import run_dir, setup_job_env
    setup_job_env()
    import torch

    from loop_steer.cot import load_prompts
    from loop_steer.models import load_tokenizer
    from loop_steer.ortho import orthogonalize_
    import pandas as pd

    from loop_steer.sampling import extend_capped, hf_generator, two_stage, vllm_generator

    rd = run_dir(args.model)
    if any(c["kind"] != "none" for c in cands) and not args.directions:
        ap.error("--directions is required for candidates other than `none`")
    dirs = torch.load(rd / "directions" / f"{args.directions}.pt", weights_only=False) if args.directions else None
    site_index = {site: i for i, site in enumerate(dirs["sites"])} if dirs else {}
    norms = load_norms(rd, args.n_loops) if any(c.get("rel") for c in cands) else None
    out_dir = rd / "generations" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts = load_prompts(args.split, args.kind)
    if args.indices:
        prompt_ids = [int(x) for x in args.indices.split(",")]
        prompts = [prompts[i] for i in prompt_ids]
    else:
        prompts = prompts[args.offset:]
        if args.n_prompts is not None:
            prompts = prompts[: args.n_prompts]
        prompt_ids = args.offset
    tok = load_tokenizer(args.model)

    if args.backend == "vllm":
        from vllm import LLM, SamplingParams

        from loop_steer import vllm_hooks
        from loop_steer.models import is_inkling, loop_overrides, prepare_vllm, vllm_kwargs, vllm_model

        as_ids = prepare_vllm(args.model)
        llm = LLM(model=vllm_model(args.model), seed=args.seed, gpu_memory_utilization=args.gpu_memory_utilization,
                  max_model_len=args.max_model_len, enforce_eager=uses_hooks and not is_inkling(args.model),
                  hf_overrides=loop_overrides(args.model, args.n_loops), **vllm_kwargs(args.model))

        def make_generate(n_tokens):
            sampling = SamplingParams(max_tokens=n_tokens, temperature=args.temperature, skip_special_tokens=False)
            # gated runs pass token ids (same ids as vLLM's own tokenization: no BOS is added for Ouro or Qwen)
            return vllm_generator(llm, sampling, tok if (as_ids or gated) else None, gated=gated)

        def prepare(c, vec, specs):
            if weights_dirty[0] or c["kind"] == "ortho":
                llm.apply_model(functools.partial(orthogonalize_, direction=vec if c["kind"] == "ortho" else None,
                                                  norm_aware=c["norm_aware"], biases=c["biases"]))
                weights_dirty[0] = c["kind"] == "ortho"
            if uses_hooks:
                llm.apply_model(functools.partial(vllm_hooks.install, specs=specs))
            llm.reset_prefix_cache()
            return contextlib.nullcontext()

    else:
        from loop_steer.hooks import ablation_hooks, actadd_hooks, hooked
        from loop_steer.models import load_model

        model = load_model(args.model, n_loops_override=args.n_loops)

        def make_generate(n_tokens):
            return hf_generator(model, tok, max_new_tokens=n_tokens, temperature=args.temperature,
                                batch_size=args.hf_batch_size, seed=args.seed)

        def prepare(c, vec, specs):
            if weights_dirty[0] or c["kind"] == "ortho":
                orthogonalize_(model, vec if c["kind"] == "ortho" else None, norm_aware=c["norm_aware"],
                               biases=c["biases"])
                weights_dirty[0] = c["kind"] == "ortho"
            stack = contextlib.ExitStack()
            for spec in specs:
                if spec["kind"] == "ablate":
                    stack.enter_context(hooked(ablation_hooks(model, spec["dir"], loops=spec["loops"],
                                                              ref=spec.get("ref"), layers=spec.get("layers"))))
                else:
                    stack.enter_context(hooked(actadd_hooks(model, spec["vec"], spec["layer"], coeff=spec["coeff"],
                                                            loops=spec["loops"])))
            return stack

    weights_dirty = [False]
    generate_answer = make_generate(args.answer_max_tokens or args.max_tokens)
    generate = generate_answer if args.answer_max_tokens in (None, args.max_tokens) else make_generate(args.max_tokens)
    for c in cands:
        out = out_dir / f"{c['name']}.parquet"
        if args.skip_existing and out.exists():
            continue
        if c["perloop"] and c["kind"] not in ("ablate", "actadd"):
            ap.error(f"dir=perloop only applies to ablate / actadd candidates, not {c['kind']}")
        vec = dirs[c["method"]]["dirs"][site_index[c["site"]]] if c["kind"] == "ortho" else None  # weight edit
        specs = intervention_specs(c, dirs, site_index, norms=norms, n_loops=args.n_loops)
        if args.extend_from:
            src = rd / "generations" / args.extend_from / "invalid" / f"{c['name']}.parquet"
            if not src.exists():
                print(f"[{c['name']}] no stage-1 responses saved in {src}; skipping", flush=True)
                continue
            with prepare(c, vec, specs):
                df = extend_capped(make_generate(args.extend_tokens), generate_answer, tok, pd.read_parquet(src),
                                   cap=args.max_tokens, out_reps=args.out_reps)
        else:
            with prepare(c, vec, specs):
                df = two_stage(generate, tok, prompts, cot_reps=args.cot_reps, out_reps=args.out_reps,
                               prompt_offset=prompt_ids, generate_answer=generate_answer)
        df["candidate"] = c["name"]
        df["n_cot_total"], df["n_invalid_cot"] = df.attrs["n_cot_total"], df.attrs["n_invalid_cot"]
        invalid = df.attrs.pop("invalid")
        if len(invalid):  # kept outside the scored dir's *.parquet glob
            (out.parent / "invalid").mkdir(exist_ok=True)
            invalid.to_parquet(out.parent / "invalid" / out.name)
        df.to_parquet(out)
        print(f"[{c['name']}] {len(df)} rows, invalid CoTs {df.attrs['n_invalid_cot']}/{df.attrs['n_cot_total']}"
              f" -> {out}", flush=True)


if __name__ == "__main__":
    main()
