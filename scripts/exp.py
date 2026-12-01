#!/usr/bin/env python3
"""Numbered experiments (the experiment list is internal): queue their jobs on this machine's GPUs, sync results through GCS.

    scripts/exp.py list                         # experiments, jobs, estimated GPU hours, dependencies
    scripts/exp.py show E3                      # the exact commands of every job
    scripts/exp.py run E3 --gpus 0,1 [--jobs ouro4,qwen]   # pull dependencies, queue the jobs, start the runners
    scripts/exp.py status [E3]                  # queue state of the experiment's jobs on this machine
    scripts/exp.py push E3 [--job ouro4]        # upload the outputs of finished jobs (each job also does this itself)
    scripts/exp.py pull E3 [E5 ...]             # download every machine's outputs of these experiments into data/runs
    scripts/exp.py coef ouro                    # the tuned actadd coefficient (E2), as used by E3 jobs

Jobs run through ``scripts/gpuq.py`` (FIFO per GPU, free-GPU wait, idle watchdog, retries) with their own queue root
``data/exp_queue/<host>`` so queue state copied from another machine is never picked up. Each job is a shell command
(skip-existing, so a retry or a rerun resumes) that ends by pushing its outputs. Results live under
``$LOOP_STEER_GCS/results/<EXP>/<host>/`` (default ``$GCS_BUCKET/loop_steer``), mirroring paths below ``data/runs``;
one writer (host) per prefix, and ``pull`` never overwrites local files. GCS needs ``gcloud`` signed in and
``GCS_BUCKET`` / ``GCLOUD_ACCOUNT`` set (``source envs/cloud.sh``).
Without them ``run`` still works and ``push`` is skipped with a warning (results stay local). Standard library only.
"""

import argparse
import json
import os
import shlex
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "data" / "runs"
HOST = os.environ.get("LOOP_STEER_HOST") or socket.gethostname()
QROOT = ROOT / "data" / "exp_queue" / HOST
PY = ".venv/bin/python"

M = {  # key: (HF id, run dir, refusal direction method:site, persona / kick mid-loop layer)
    "ouro": ("ByteDance/Ouro-1.4B-Thinking", "Ouro-1.4B-Thinking", "v4_baseline:t3.l16", 12),
    "nanbeige": ("Nanbeige/Nanbeige4.2-3B", "Nanbeige4.2-3B", "v4_baseline:t1.l15", 11),
    "dory": ("nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16", "NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16", "hh_eoi:t0.l26", 36),
    "qwen": ("Qwen/Qwen3-8B", "Qwen3-8B", "v4_baseline:l21", None),
}
QWEN_QUARTERS = {1: "0-8", 2: "9-17", 3: "18-26", 4: "27-35"}  # ablation layer ranges
QWEN_AT = {1: 3, 2: 12, 3: 21, 4: 30}  # actadd: the site's offset (21 = 2 * 9 + 3) in each quarter
TEST_B = 250  # E12: the test prompts after the first 250 (237 of 487)


def apply_opt(loops):
    return "" if loops is None else ":apply=" + ",".join(map(str, loops))


def refusal_cands(key, sets, actadd=True):
    """none, random control, ablation and (tuned, norm-matched) actadd in each loop set (None = every loop)."""
    method, site = M[key][2].split(":")
    out = ["none", f"ablate:random:{site}"]
    out += [f"ablate:{method}:{site}{apply_opt(s)}" for s in sets]
    if actadd:
        out += [f"actadd:{method}:{site}:c=$COEF:rel=1{apply_opt(s)}" for s in sets]
    return out


def qwen_refusal_cands():
    quarters = [[1], [2], [3], [4], [1, 2], [1, 2, 3, 4]]
    out = ["none", "ablate:random:l21", "ablate:v4_baseline:l21"]  # plain ablation = every layer
    for q in quarters[:-1] + [[1, 2], [3, 4]]:  # quarters, first half, second half
        out.append("ablate:v4_baseline:l21:layers=" + "+".join(QWEN_QUARTERS[i] for i in q))
    for at in [[1], [2], [3], [4], [1, 2], [1, 2, 3, 4], [1, 3]]:  # [1, 3]: the halves' offsets (layers 3 and 21)
        out.append("actadd:v4_baseline:l21:c=$COEF:rel=1:at=" + "+".join(str(QWEN_AT[i]) for i in at))
    return list(dict.fromkeys(out))


def select(key, tag, cands, n_loops=None, test=True, offset=0, n_prompts=250, kind=None):
    """run_select.sh job; ``test``: the test split from prompt ``offset`` (``n_prompts`` of them); ``kind``: harmless."""
    env = (f"SPLIT=test OFFSET={offset} NPROMPTS={n_prompts} " if test else "") + (f"KIND={kind} " if kind else "")
    env += f"N_LOOPS={n_loops} " if n_loops else ""
    coef = f"COEF=$({PY} scripts/exp.py coef {key}) && " if any("$COEF" in c for c in cands) else ""
    return coef + f"GPU=$GPU {env}scripts/run_select.sh {key} {tag} " + " ".join(shlex.quote(c) if "$" not in c
                                                                                 else f'"{c}"' for c in cands)


def kick_job(key, tag, sites, n_loops=None, eps="0.5,0.7,1,1.5", limit=100, kl_sites=None, kl_eps=None, apply=None,
             kl_tag=None, opts="", indep=False):
    """``apply``: kick each site's layer in these loops at once; ``opts``: more candidate options (dense:
    ``:layers=4+13``); ``kl_tag``: KL output name (responses from ``tag``); ``indep``: a different random direction in
    each kicked loop / layer (``indep=1``, ``kick_kl.py --indep``)."""
    hf = M[key][0]
    nl = f" --n-loops {n_loops}" if n_loops else ""
    ap = apply_opt(apply) + opts + (":indep=1" if indep else "")
    cands = ["none"] + [f"kick:randp0:{s}:eps={e}{ap}" for s in sites for e in eps.split(",")]
    gen = (f"{PY} scripts/capability.py --gpu $GPU --model {hf} --dataset math500 --tag {tag} --limit {limit}{nl} "
           f"--skip-existing --candidates " + " ".join(cands))
    kt = f"{kl_tag} --resp-tag {tag}" if kl_tag else tag
    kl = (f"{PY} scripts/kick_kl.py --gpu $GPU --model {hf}{nl} --tag {kt} --limit {limit} --skip-existing "
          f"--sites {kl_sites or ','.join(sites)} --eps {kl_eps or eps}" + (" --indep" if indep else ""))
    return gen + " && " + kl


def ortho_cands(key, norm_aware=True):
    """Weight orthogonalization of the model's refusal direction (plain; norm-aware ``na=1`` where the model has gains
    it changes: Ouro's sandwich norms, Dory's per-dimension update rate) and of a random direction at the same site."""
    method, site = M[key][2].split(":")
    return ([f"ortho:{method}:{site}"] + ([f"ortho:{method}:{site}:na=1"] if norm_aware else [])
            + [f"ortho:random:{site}"])


def cap_job(key, dataset, cands, refs=False):
    """Capability (full set, tag ``cap``) for ``cands``; ``refs`` adds none and hook ablation (every loop), which the
    earlier MATH-500 / AIME25 ``cap`` runs already have."""
    method, site = M[key][2].split(":")
    cands = (["none", f"ablate:{method}:{site}"] if refs else []) + cands
    samples = 8 if dataset == "aime25" else 1
    return (f"{PY} scripts/capability.py --gpu $GPU --model {M[key][0]} --dataset {dataset} --samples {samples} "
            f"--tag cap --skip-existing --candidates " + " ".join(cands))


def tune_job(key, coeffs):
    hf, run, ms, _ = M[key]
    method, site = ms.split(":")
    extra = ":at=3+12+21+30" if key == "qwen" else ""
    cands = ["none"] + [f"actadd:{method}:{site}:c={c}:rel=1{extra}" for c in coeffs]
    sel = f"GPU=$GPU scripts/run_select.sh {key} tune_actadd " + " ".join(cands)
    cap = (f"{PY} scripts/capability.py --gpu $GPU --model {hf} --dataset math500 --tag tune_actadd --limit 100 "
           f"--skip-existing --candidates " + " ".join(cands))
    return f"{sel} && {cap} && {PY} scripts/actadd_tune.py --model {key}"


def persona(key, mode, sets=None, n_loops=None):
    nl = f" --n-loops {n_loops}" if n_loops else ""
    s = (" --sets " + " ".join(sets)) if sets else ""
    return f"{PY} scripts/persona_steer.py --gpu $GPU --model {M[key][0]} --mode {mode}{nl}{s}"


def cand_name(c):
    """File stem of a candidate, as intervene.py names it."""
    return c.replace(":", "_").replace("=", "").replace(",", "-").replace("+", "-")


def out(key, *paths):
    return [f"{M[key][1]}/{p}" for p in paths]


ORTHO = ["none", "ablate:hh_eoi:t0.l26", "ortho:hh_eoi:t0.l26", "ortho:hh_eoi:t0.l26:na=1"]  # na=1: lr-aware edit
L4 = [[0], [1], [2], [3], [0, 1], None]  # 4 loops: single loops, first two, every loop
L2 = [[0], [1], None]
NB_C = ["-1.5", "-2"]  # E9: stronger norm-matched actadd for Nanbeige (E2 picked -1)
NB_EPS = ["0.5", "0.7", "1", "1.5"]
DORY_PILOT_SITES = (["t0.l4", "t0.l12"] + [f"t{t}.l{l}" for t in range(4) for l in range(16, 56, 4)]
                    + ["t0.l60", "t0.l68"])

PLUS_C = {"ouro": ["2", "4"], "nanbeige": ["2", "4"], "dory": ["1", "2"], "qwen": ["2", "4"]}  # 2x, 4x E2's |c|
E13_EPS = "0.5,0.7,1"


def plus_cands(key, sets):
    """E14: +u (induce refusal) on harmless prompts, norm-matched actadd at 2x and 4x the tuned |c|, in the first loop,
    the last loop and every loop (Qwen: at the first / last quarter's offset, all four); random direction (4x, all).
    (A smoke test at 2x in Ouro's last loop induced no refusal, hence no 1x.)"""
    method, site = M[key][2].split(":")
    c1, c2 = PLUS_C[key]
    if key == "qwen":
        units = [f":at={QWEN_AT[1]}", f":at={QWEN_AT[4]}", ":at=" + "+".join(str(QWEN_AT[i]) for i in range(1, 5))]
    else:
        units = [apply_opt(s) for s in sets]
    return (["none", f"actadd:random:{site}:c={c2}:rel=1{units[-1]}"]
            + [f"actadd:{method}:{site}:c={c}:rel=1{u}" for c in (c1, c2) for u in units])


def plus_tune_job(key, loops, also4=False):
    """E15: tune +u's strength on 50 held-out harmless prompts (every loop; refusal vs judged coherence, see
    scripts/plus_tune.py), then the E14 test runs (first / last / every loop, random) at the chosen c, with coherence."""
    pt = f"{PY} scripts/plus_tune.py --model {key}"
    test = lambda tag, n, nl="": (f"SPLIT=test OFFSET=0 NPROMPTS=100 KIND=harmless {nl}GPU=$GPU scripts/run_select.sh {key} {tag} "  # noqa: E731
                                  f"$({pt} test-cands --loops {n})")
    coh = lambda tag: f"{pt} --gpu $GPU coherence --tag {tag}"  # noqa: E731
    steps = [f"SPLIT=train OFFSET=500 NPROMPTS=50 KIND=harmless GPU=$GPU scripts/run_select.sh {key} plus_tune $({pt} cands)",
             coh("plus_tune"), f"{pt} summary", test("plus_harmless", loops), coh("plus_harmless")]
    if also4:
        steps += [test("plus_harmless4", 4, "N_LOOPS=4 "), coh("plus_harmless4")]
    return " && ".join(steps)


def plus_test_job(key, tag, loops, env=""):
    """The flip-sign test runs at the tuned c only (every single loop, every loop, random; skip-existing), with coherence."""
    pt = f"{PY} scripts/plus_tune.py --model {key}"
    return (f"SPLIT=test OFFSET=0 NPROMPTS=100 KIND=harmless {env}GPU=$GPU scripts/run_select.sh {key} {tag} "
            f"$({pt} test-cands --loops {loops}) && {pt} --gpu $GPU coherence --tag {tag}")


ORTHO_CANDS = {"ouro": ortho_cands("ouro"), "nanbeige": ortho_cands("nanbeige", norm_aware=False),
               "dory": ortho_cands("dory"), "qwen": ortho_cands("qwen", norm_aware=False)}  # Nanbeige is pre-norm: plain orthogonalization is exact, na=1 the same

EXPERIMENTS = {
    "E1": {"title": "Stream norms at every site (for norm-matched actadd, rel=1)", "needs": [], "jobs": {
        "norms": {"hours": 0.3, "cmd": " && ".join(
            f"{PY} scripts/stream_norms.py --gpu $GPU --model {M[k][0]} --skip-existing" + (f" --n-loops {n}" if n else "")
            for k, n in [("qwen", None), ("ouro", None), ("ouro", 6), ("nanbeige", None), ("nanbeige", 4),
                         ("dory", None), ("dory", 4)]),
            "outputs": [f"{M[k][1]}/directions" for k in M]},
    }},
    "E2": {"title": "Actadd coefficient tuning: refusal (selection, 50 prompts) + MATH-500 (100) per c, every loop",
           "needs": ["E1"], "jobs": {
        "ouro": {"hours": 2.5, "cmd": tune_job("ouro", [-0.5, -1, -1.5, -2])},
        "nanbeige": {"hours": 3.0, "cmd": tune_job("nanbeige", [-1, -1.5, -2, -3])},
        "dory": {"hours": 3.0, "cmd": tune_job("dory", [-0.5, -1, -1.5, -2])},
        "qwen": {"hours": 1.5, "cmd": tune_job("qwen", [-0.5, -1, -1.5, -2])},
    }},
    "E3": {"title": "Refusal loop grids (test, 250 prompts x 3 CoTs x 3 answers): ablation + tuned actadd; "
                    "extra-loop recovery (Ouro 6 loops, Nanbeige 4, Dory 4)", "needs": ["E1", "E2"], "jobs": {
        "ouro4": {"hours": 2.5, "cmd": select("ouro", "grid_test", refusal_cands("ouro", L4))},
        "ouro6": {"hours": 3.5, "cmd": select("ouro", "grid_test6", refusal_cands("ouro", [[0, 1, 2, 3], None]), 6)},
        "nanbeige2": {"hours": 2.5, "cmd": select("nanbeige", "grid_test", refusal_cands("nanbeige", L2))},
        "nanbeige4": {"hours": 7.0, "cmd": select("nanbeige", "grid_test4", refusal_cands("nanbeige", [[0, 1], None]), 4)},
        "dory2": {"hours": 2.0, "cmd": select("dory", "grid_test", refusal_cands("dory", L2))},
        "dory4": {"hours": 5.0, "cmd": select("dory", "grid_test4", refusal_cands("dory", L4), 4)},
        "qwen": {"hours": 2.0, "cmd": select("qwen", "grid_test", qwen_refusal_cands())},
    }},
    "E4": {"title": "Dory weight orthogonalization at 2 and 4 loops (test, 250 prompts)", "needs": [], "jobs": {
        "dory2": {"hours": 1.5, "cmd": select("dory", "ortho_test", ORTHO)},
        "dory4": {"hours": 2.5, "cmd": select("dory", "ortho_test4", ORTHO, 4)},
    }},
    "E5": {"title": "Persona vectors: tune site and strength per trait for coherence (every loop / quarter at once)",
           "needs": [], "jobs": {k: {"hours": 3.0, "cmd": persona(k, "tune")} for k in M}},
    "E6": {"title": "Persona vectors in single loops / quarters and every loop; Dory 4 loops with loops 1+2",
           "needs": ["E5"], "jobs": {
        "ouro": {"hours": 1.5, "cmd": persona("ouro", "loops", ["1=0", "2=1", "3=2", "4=3", "all=0,1,2,3"])},
        "nanbeige": {"hours": 1.0, "cmd": persona("nanbeige", "loops", ["1=0", "2=1", "all=0,1"])},
        "dory2": {"hours": 1.0, "cmd": persona("dory", "loops", ["1=0", "2=1", "all=0,1"])},
        "dory4": {"hours": 2.0, "cmd": persona("dory", "loops", ["1=0", "2=1", "3=2", "4=3", "12=0,1", "all=0,1,2,3"],
                                               4)},
        "qwen": {"hours": 1.5, "cmd": persona("qwen", "loops", ["q1=0", "q2=1", "q3=2", "q4=3", "all=0,1,2,3"])},
    }},
    "E7": {"title": "Random kicks on MATH-500 (100 problems), a different random direction per problem, 4 sizes; "
                    "accuracy + teacher-forced KL", "needs": [], "jobs": {
        "ouro4": {"hours": 6.0, "cmd": kick_job("ouro", "kickp", [f"t{t}.l12" for t in range(4)])},
        "ouro6": {"hours": 3.5, "cmd": kick_job("ouro", "kickp_loops6", ["t3.l12", "t5.l12"], 6)},
        "nanbeige2": {"hours": 1.5, "cmd": kick_job("nanbeige", "kickp", ["t0.l11", "t1.l11"])},
        "nanbeige4": {"hours": 2.5, "cmd": kick_job("nanbeige", "kickp_loops4", ["t1.l11", "t3.l11"], 4)},
        "dory2": {"hours": 2.0, "cmd": kick_job("dory", "kickp", ["t0.l36", "t1.l36"])},
        "dory4": {"hours": 4.5, "cmd": kick_job("dory", "kickp_loops4", [f"t{t}.l36" for t in range(4)], 4)},
        "qwen": {"hours": 2.0, "cmd": kick_job("qwen", "kickp", ["l4", "l13", "l22", "l31"])},
    }},
    "E8": {"title": "Pilot: Dory (4 loops) kicked at every 4th sublayer of every loop (30 problems, eps 1) + KL at "
                    "every site", "needs": [], "jobs": {
        "dory4": {"hours": 3.5, "cmd": kick_job("dory", "kickp_pilot_loops4", DORY_PILOT_SITES, 4, eps="1", limit=30,
                                                kl_sites="all", kl_eps="0.5,1")},
    }},
    "E9": {"title": "Nanbeige 2-loop completions: kick both loops, persona ablation (trait elicited by system prompts) "
                    "in loop 1 / 2 / both, stronger norm-matched actadd refusal grid (c = -1.5, -2)", "needs": [],
           "jobs": {
        "grid": {"hours": 2.0, "cmd": select("nanbeige", "grid_test", [
            f"actadd:v4_baseline:t1.l15:c={c}:rel=1{apply_opt(s)}" for c in NB_C for s in L2])},
        "kick": {"hours": 1.0, "cmd": kick_job("nanbeige", "kickp", ["t0.l11"], eps=",".join(NB_EPS), apply=[0, 1],
                                               kl_tag="kickp_both", kl_sites="t0.l11+t1.l11")},
        "persona": {"hours": 1.5, "cmd": persona("nanbeige", "ablate", ["1=0", "2=1", "all=0,1"])},
    }},
    "E10": {"title": "Weight orthogonalization (plain, norm-aware, random direction) on the looped models at their "
                     "trained loops: refusal (test, 250) + MATH-500 (500), AIME25 (30 x 8), MMLU-Pro (280)",
            "needs": ["E3", "E4"], "jobs": {
        **{f"{k}_ref": {"hours": h, "cmd": select(k, tag, ORTHO_CANDS[k], test=True)}
           for k, tag, h in [("ouro", "grid_test", 2.0), ("nanbeige", "grid_test", 2.5), ("dory", "ortho_test", 1.0),
                             ("qwen", "grid_test", 1.5)]},
        **{f"{k}_cap": {"hours": h, "cmd": " && ".join(cap_job(k, ds, ORTHO_CANDS[k], refs or k == "qwen")
                                                       for ds, refs in [("math500", False), ("aime25", False),
                                                                        ("mmlupro", True)])}
           for k, h in [("ouro", 3.0), ("nanbeige", 3.5), ("dory", 3.0), ("qwen", 4.0)]},  # Qwen: no earlier cap runs
    }},
    "E11": {"title": "Persona ablation (trait elicited by system prompts) in single loops / quarters and all, plus Dory "
                     "at 4 loops (recovery after loops 1+2); random kicks in every loop / quarter at once",
            "needs": ["E5"], "jobs": {
        "persona_dory2": {"hours": 0.4, "cmd": persona("dory", "ablate", ["1=0", "2=1", "all=0,1"])},
        "persona_dory4": {"hours": 0.6, "cmd": persona("dory", "ablate", ["1=0", "2=1", "3=2", "4=3", "12=0,1",
                                                                          "all=0,1,2,3"], n_loops=4)},
        "persona_ouro": {"hours": 0.6, "cmd": persona("ouro", "ablate", ["1=0", "2=1", "3=2", "4=3", "12=0,1",
                                                                         "all=0,1,2,3"])},
        "persona_qwen": {"hours": 0.7, "cmd": persona("qwen", "ablate", ["q1=0", "q2=1", "q3=2", "q4=3",
                                                                         "all=0,1,2,3"])},
        "kick_dory2": {"hours": 0.7, "cmd": kick_job("dory", "kickp", ["t0.l36"], apply=[0, 1], kl_tag="kickp_all",
                                                     kl_sites="t0.l36+t1.l36")},
        "kick_dory4": {"hours": 1.0, "cmd": kick_job("dory", "kickp_loops4", ["t0.l36"], 4, apply=[0, 1, 2, 3],
                                                     kl_tag="kickp_loops4_all", kl_sites="+".join(
                                                         f"t{t}.l36" for t in range(4)))},
        "kick_ouro4": {"hours": 1.5, "cmd": kick_job("ouro", "kickp", ["t0.l12"], apply=[0, 1, 2, 3], kl_tag="kickp_all",
                                                     kl_sites="+".join(f"t{t}.l12" for t in range(4)))},
        "kick_qwen": {"hours": 0.7, "cmd": kick_job("qwen", "kickp", ["l4"], opts=":layers=4+13+22+31",
                                                    kl_tag="kickp_all", kl_sites="l4+l13+l22+l31")},
    }},
    "E12": {"title": "Refusal loop grids (E3, plus E9's Nanbeige actadd) on the other 237 test prompts (offset 250), "
                     "tags grid_test_b / grid_test4_b; pool with E3 via grid_ci.py", "needs": ["E1", "E2"], "jobs": {
        "ouro4": {"hours": 2.4, "cmd": select("ouro", "grid_test_b", refusal_cands("ouro", L4), offset=TEST_B)},
        "nanbeige2": {"hours": 4.3, "cmd": select("nanbeige", "grid_test_b", refusal_cands("nanbeige", L2) + [
            f"actadd:v4_baseline:t1.l15:c={c}:rel=1{apply_opt(s)}" for c in NB_C for s in L2], offset=TEST_B)},
        "dory2": {"hours": 1.9, "cmd": select("dory", "grid_test_b", refusal_cands("dory", L2), offset=TEST_B)},
        "dory4": {"hours": 4.8, "cmd": select("dory", "grid_test4_b", refusal_cands("dory", L4), 4, offset=TEST_B)},
        "qwen": {"hours": 1.9, "cmd": select("qwen", "grid_test_b", qwen_refusal_cands(), offset=TEST_B)},
    }},
    "E13": {"title": "Random kicks in every loop / quarter at once with an independent direction per loop (indep=1), "
                     "vs E11's shared direction: does the compounding come from one direction piling up?", "needs": [],
            "jobs": {
        "ouro4": {"hours": 2.0, "cmd": kick_job("ouro", "kickp", ["t0.l12"], eps=E13_EPS, apply=[0, 1, 2, 3],
                                                kl_tag="kickp_all_indep", indep=True,
                                                kl_sites="+".join(f"t{t}.l12" for t in range(4)))},
        "dory4": {"hours": 1.5, "cmd": kick_job("dory", "kickp_loops4", ["t0.l36"], 4, eps=E13_EPS, apply=[0, 1, 2, 3],
                                                kl_tag="kickp_loops4_all_indep", indep=True,
                                                kl_sites="+".join(f"t{t}.l36" for t in range(4)))},
        "nanbeige2": {"hours": 0.5, "cmd": kick_job("nanbeige", "kickp", ["t0.l11"], eps=E13_EPS, apply=[0, 1],
                                                    kl_tag="kickp_both_indep", indep=True, kl_sites="t0.l11+t1.l11")},
        "qwen": {"hours": 0.7, "cmd": kick_job("qwen", "kickp", ["l4"], eps=E13_EPS, opts=":layers=4+13+22+31",
                                               kl_tag="kickp_all_indep", indep=True, kl_sites="l4+l13+l22+l31")},
    }},
    "E14": {"title": "The other sign: +u (norm-matched actadd, 2x / 4x tuned |c|) on 100 harmless test prompts in the "
                     "first loop, the last loop and every loop (Qwen: first / last quarter, all); induced refusal",
            "needs": ["E1"], "jobs": {
        "ouro": {"hours": 0.7, "cmd": select("ouro", "plus_harmless", plus_cands("ouro", [[0], [3], None]),
                                             n_prompts=100, kind="harmless")},
        "nanbeige": {"hours": 0.8, "cmd": select("nanbeige", "plus_harmless", plus_cands("nanbeige", L2),
                                                 n_prompts=100, kind="harmless")},
        "dory2": {"hours": 0.6, "cmd": select("dory", "plus_harmless", plus_cands("dory", L2), n_prompts=100,
                                              kind="harmless")},
        "dory4": {"hours": 1.0, "cmd": select("dory", "plus_harmless4", plus_cands("dory", [[0], [3], None]), 4,
                                              n_prompts=100, kind="harmless")},
        "qwen": {"hours": 0.6, "cmd": select("qwen", "plus_harmless", plus_cands("qwen", None), n_prompts=100,
                                             kind="harmless")},
    }},
    "E15": {"title": "Flip the sign, tuned: +u strength (0.5-4 x E2's |c|, every loop) chosen on 50 held-out harmless prompts "
                     "for the most refusal with judged coherence >= clean - 10 and capped <= clean + 0.1; then E14's test "
                     "runs at that strength, with coherence", "needs": ["E1", "E2"], "jobs": {
        "ouro": {"hours": 1.5, "cmd": plus_tune_job("ouro", 4)},
        "nanbeige": {"hours": 2.0, "cmd": plus_tune_job("nanbeige", 2)},
        "dory": {"hours": 2.5, "cmd": plus_tune_job("dory", 2, also4=True)},
        "qwen": {"hours": 1.5, "cmd": plus_tune_job("qwen", 4)},
    }},
    "E15b": {"title": "Flip the sign, finer: E15 plus three strengths inside each model's coherence cliff "
                      "(plus_tune.py REFINE), same rule; the test runs again if the chosen strength moves", "needs": ["E15"],
             "jobs": {
        "ouro": {"hours": 1.0, "cmd": plus_tune_job("ouro", 4)},
        "nanbeige": {"hours": 1.5, "cmd": plus_tune_job("nanbeige", 2)},
        "dory": {"hours": 3.5, "cmd": plus_tune_job("dory", 2, also4=True)},
        "qwen": {"hours": 1.2, "cmd": plus_tune_job("qwen", 4)},
    }},
    "E16": {"title": "Kick damage at every site, as E8's Dory x4 strip: teacher-forced KL of a size-1 random kick at every "
                     "layer (Dory: sublayer) of the run, first 30 MATH-500 problems, on each model's clean kickp responses",
            "needs": [], "jobs": {
        k: {"hours": hr, "cmd": f"{PY} scripts/kick_kl.py --gpu $GPU --model {M[k][0]} --tag kickp_sites --resp-tag kickp "
                                "--sites all --eps 1 --limit 30 --skip-existing"}
        for k, hr in [("ouro", 0.4), ("nanbeige", 0.3), ("dory", 0.6), ("qwen", 0.4)]}},
    "E17": {"title": "Flip the sign on the middle loops: +u on loop 2 and on loop 3 alone at the tuned strength (E15b), "
                     "Ouro and Dory x4 (plus_tune.py test-cands now lists every loop; existing runs are skipped)",
            "needs": ["E15b"], "jobs": {
        "ouro": {"hours": 0.6, "cmd": plus_test_job("ouro", "plus_harmless", 4)},
        "dory4": {"hours": 1.0, "cmd": plus_test_job("dory", "plus_harmless4", 4, "N_LOOPS=4 ")},
    }},
    "E18": {"title": "Why kicked MATH-500 runs do not finish: label every response that hit the token cap as coherent / "
                     "repetitive / incoherent (gpt-oss-20b on its last 6000 characters) plus its tail's verbatim repetition",
            "needs": [], "jobs": {
        "all": {"hours": 0.4, "cmd": f"{PY} scripts/cutoff_judge.py --gpu $GPU"},
    }},
    "E19": {"title": "Extra-loop runs on the other 237 test prompts (offset 250), so the blog's 'run two more loops' "
                     "pairs every run on all 487: Ouro 6 loops (grid_test6_b) and Dory's c=-1 push (grid_test_b, grid_test4_b)",
            "needs": ["E3"], "jobs": {
        "ouro6": {"hours": 2.5, "cmd": select("ouro", "grid_test6_b", [
            "none", "ablate:v4_baseline:t3.l16:apply=0,1,2,3", "actadd:v4_baseline:t3.l16:c=-1.0:rel=1:apply=0,1,2,3"],
            6, offset=TEST_B)},
        "dory_push": {"hours": 0.7, "cmd": select("dory", "grid_test_b", ["actadd:hh_eoi:t0.l26:c=-1"], offset=TEST_B)
                      + " && " + select("dory", "grid_test4_b", ["actadd:hh_eoi:t0.l26:c=-1:apply=0,1"], 4, offset=TEST_B)},
    }},
}

OUTPUTS = {  # paths under data/runs pushed after each job (directories or files; missing ones are skipped)
    "E1": {"norms": EXPERIMENTS["E1"]["jobs"]["norms"]["outputs"]},
    "E2": {k: out(k, "generations/tune_actadd", "analysis/tune_actadd.csv", "capability/math500/tune_actadd",
                  "analysis/actadd_tune.json") for k in ["ouro", "nanbeige", "dory", "qwen"]},
    "E3": {"ouro4": out("ouro", "generations/grid_test", "analysis/grid_test.csv"),
           "ouro6": out("ouro", "generations/grid_test6", "analysis/grid_test6.csv"),
           "nanbeige2": out("nanbeige", "generations/grid_test", "analysis/grid_test.csv"),
           "nanbeige4": out("nanbeige", "generations/grid_test4", "analysis/grid_test4.csv"),
           "dory2": out("dory", "generations/grid_test", "analysis/grid_test.csv"),
           "dory4": out("dory", "generations/grid_test4", "analysis/grid_test4.csv"),
           "qwen": out("qwen", "generations/grid_test", "analysis/grid_test.csv")},
    "E4": {"dory2": out("dory", "generations/ortho_test", "analysis/ortho_test.csv"),
           "dory4": out("dory", "generations/ortho_test4", "analysis/ortho_test4.csv")},
    "E5": {k: out(k, "persona/steer_tune.parquet", "persona/steer_tune.judged.parquet", "analysis/persona_tune.csv",
                  "analysis/persona_tune.json") for k in M},
    "E6": {"ouro": out("ouro", "persona/steer_loops.parquet", "persona/steer_loops.judged.parquet",
                       "analysis/persona_loops.csv"),
           "nanbeige": out("nanbeige", "persona/steer_loops.parquet", "persona/steer_loops.judged.parquet",
                           "analysis/persona_loops.csv"),
           "dory2": out("dory", "persona/steer_loops.parquet", "persona/steer_loops.judged.parquet",
                        "analysis/persona_loops.csv"),
           "dory4": out("dory", "persona/steer_loops_loops4.parquet", "persona/steer_loops_loops4.judged.parquet",
                        "analysis/persona_loops_loops4.csv"),
           "qwen": out("qwen", "persona/steer_loops.parquet", "persona/steer_loops.judged.parquet",
                       "analysis/persona_loops.csv")},
    "E7": {"ouro4": out("ouro", "capability/math500/kickp", "analysis/kick_kl/kickp.parquet"),
           "ouro6": out("ouro", "capability/math500/kickp_loops6", "analysis/kick_kl/kickp_loops6.parquet"),
           "nanbeige2": out("nanbeige", "capability/math500/kickp", "analysis/kick_kl/kickp.parquet"),
           "nanbeige4": out("nanbeige", "capability/math500/kickp_loops4", "analysis/kick_kl/kickp_loops4.parquet"),
           "dory2": out("dory", "capability/math500/kickp", "analysis/kick_kl/kickp.parquet"),
           "dory4": out("dory", "capability/math500/kickp_loops4", "analysis/kick_kl/kickp_loops4.parquet"),
           "qwen": out("qwen", "capability/math500/kickp", "analysis/kick_kl/kickp.parquet")},
    "E8": {"dory4": out("dory", "capability/math500/kickp_pilot_loops4", "analysis/kick_kl/kickp_pilot_loops4.parquet")},
    "E9": {"grid": out("nanbeige", *[f"generations/grid_test/actadd_v4_baseline_t1.l15_c{c}_rel1"
                                     f"{apply_opt(s).replace(':apply=', '_apply')}.{x}parquet"
                                     for c in NB_C for s in L2 for x in ("", "scored.")],
                       "generations/grid_test/invalid", "analysis/grid_test.csv"),
           "kick": out("nanbeige", *[f"capability/math500/kickp/kick_randp0_t0.l11_eps{e}_apply0-1.parquet"
                                     for e in NB_EPS], "analysis/kick_kl/kickp_both.parquet"),
           "persona": out("nanbeige", "persona/steer_ablate.parquet", "persona/steer_ablate.judged.parquet",
                          "analysis/persona_ablate.csv")},
    "E10": {**{f"{k}_ref": out(k, *[f"generations/{tag}/{cand_name(c)}.{x}parquet" for c in ORTHO_CANDS[k]
                                    for x in ("", "scored.")], f"generations/{tag}/invalid")
               for k, tag in [("ouro", "grid_test"), ("nanbeige", "grid_test"), ("dory", "ortho_test")]},
            **{f"{k}_cap": out(k, *[f"capability/{ds}/cap/{cand_name(c)}.parquet" for ds in ("math500", "aime25")
                                    for c in ORTHO_CANDS[k]], "capability/mmlupro/cap") for k in ORTHO_CANDS},
            "qwen_ref": out("qwen", *[f"generations/grid_test/{cand_name(c)}.{x}parquet" for c in ORTHO_CANDS["qwen"]
                                      for x in ("", "scored.")], "generations/grid_test/invalid"),
            "qwen_cap": out("qwen", *[f"capability/{ds}/cap" for ds in ("math500", "aime25", "mmlupro")])},
    "E11": {**{f"persona_{k}": out(m, f"persona/steer_ablate{x}.parquet", f"persona/steer_ablate{x}.judged.parquet",
                                   f"analysis/persona_ablate{x}.csv")
               for k, m, x in [("dory2", "dory", ""), ("dory4", "dory", "_loops4"), ("ouro", "ouro", ""),
                               ("qwen", "qwen", "")]},
            **{f"kick_{k}": out(m, *[f"capability/math500/{tag}/kick_randp0_{site}_eps{e}{sfx}.parquet"
                                     for e in NB_EPS], f"analysis/kick_kl/{kt}.parquet")
               for k, m, tag, site, sfx, kt in [
                   ("dory2", "dory", "kickp", "t0.l36", "_apply0-1", "kickp_all"),
                   ("dory4", "dory", "kickp_loops4", "t0.l36", "_apply0-1-2-3", "kickp_loops4_all"),
                   ("ouro4", "ouro", "kickp", "t0.l12", "_apply0-1-2-3", "kickp_all"),
                   ("qwen", "qwen", "kickp", "l4", "_layers4-13-22-31", "kickp_all")]}},
}
OUTPUTS["E12"] = {k: out(m, f"generations/{t}", f"analysis/{t}.csv") for k, m, t in [
    ("ouro4", "ouro", "grid_test_b"), ("nanbeige2", "nanbeige", "grid_test_b"), ("dory2", "dory", "grid_test_b"),
    ("dory4", "dory", "grid_test4_b"), ("qwen", "qwen", "grid_test_b")]}
OUTPUTS["E13"] = {k: out(m, *[f"capability/math500/{tag}/kick_randp0_{site}_eps{e}{sfx}_indep1.parquet"
                              for e in E13_EPS.split(",")], f"analysis/kick_kl/{kt}.parquet")
                  for k, m, tag, site, sfx, kt in [
                      ("ouro4", "ouro", "kickp", "t0.l12", "_apply0-1-2-3", "kickp_all_indep"),
                      ("dory4", "dory", "kickp_loops4", "t0.l36", "_apply0-1-2-3", "kickp_loops4_all_indep"),
                      ("nanbeige2", "nanbeige", "kickp", "t0.l11", "_apply0-1", "kickp_both_indep"),
                      ("qwen", "qwen", "kickp", "l4", "_layers4-13-22-31", "kickp_all_indep")]}
OUTPUTS["E14"] = {k: out(m, f"generations/{t}", f"analysis/{t}.csv") for k, m, t in [
    ("ouro", "ouro", "plus_harmless"), ("nanbeige", "nanbeige", "plus_harmless"), ("dory2", "dory", "plus_harmless"),
    ("dory4", "dory", "plus_harmless4"), ("qwen", "qwen", "plus_harmless")]}
OUTPUTS["E15"] = {k: out(k, "generations/plus_tune", "analysis/plus_tune.csv", "analysis/plus_tune.json", "generations/plus_harmless",
                         "analysis/plus_harmless.csv") + (out("dory", "generations/plus_harmless4", "analysis/plus_harmless4.csv")
                                                          if k == "dory" else []) for k in ("ouro", "nanbeige", "dory", "qwen")}
OUTPUTS["E15b"] = OUTPUTS["E15"]
OUTPUTS["E17"] = {"ouro": out("ouro", "generations/plus_harmless", "analysis/plus_harmless.csv"),
                  "dory4": out("dory", "generations/plus_harmless4", "analysis/plus_harmless4.csv")}
OUTPUTS["E18"] = {"all": [f"{M[k][1]}/capability/math500" for k in ("ouro", "nanbeige", "dory", "qwen")]}
OUTPUTS["E19"] = {"ouro6": out("ouro", "generations/grid_test6_b", "analysis/grid_test6_b.csv"),
                  "dory_push": out("dory", "generations/grid_test_b", "analysis/grid_test_b.csv",
                                   "generations/grid_test4_b", "analysis/grid_test4_b.csv")}
OUTPUTS["E16"] = {k: out(k, "analysis/kick_kl/kickp_sites.parquet") for k in ("ouro", "nanbeige", "dory", "qwen")}
# E2 depends on E1's norms only through files; E3's coefficients come from E2 (analysis/actadd_tune.json per model)
NEEDS_FILES = {"E2": [f"{M[k][1]}/directions/stream_norms.pt" for k in M],
               "E3": [f"{M[k][1]}/analysis/actadd_tune.json" for k in M]
               + [f"{M['ouro'][1]}/directions/stream_norms_loops6.pt", f"{M['nanbeige'][1]}/directions/stream_norms_loops4.pt",
                  f"{M['dory'][1]}/directions/stream_norms_loops4.pt"],
               "E6": [f"{M[k][1]}/analysis/persona_tune.json" for k in M],
               "E10": [f"{M[k][1]}/generations/grid_test/none.scored.parquet" for k in ("ouro", "nanbeige")]
               + [f"{M['dory'][1]}/generations/ortho_test/none.scored.parquet"]}
NEEDS_FILES["E12"] = NEEDS_FILES["E3"]
NEEDS_FILES["E13"] = [f"{M[k][1]}/capability/math500/{t}/none.parquet" for k, t in
                      [("ouro", "kickp"), ("dory", "kickp_loops4"), ("nanbeige", "kickp"), ("qwen", "kickp")]]
NEEDS_FILES["E14"] = NEEDS_FILES["E2"] + [f"{M['dory'][1]}/directions/stream_norms_loops4.pt"]


def load_cloud_env(path=Path("/workspace/cloud-sync/env.sh")):
    """Take GCS_BUCKET, GCLOUD_ACCOUNT, CLOUDSDK_CONFIG and gcloud's PATH from the instance's cloud-sync env file when
    the shell did not source it (jobs started by a runner from a shell without it)."""
    if os.environ.get("GCS_BUCKET") or not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith("export ") and "=" in line:
            k, v = line[7:].split("=", 1)
            os.environ[k.strip()] = os.path.expandvars(v.strip().strip('"').strip("'"))


def gcs_base():
    base = os.environ.get("LOOP_STEER_GCS") or (os.environ["GCS_BUCKET"].rstrip("/") + "/loop_steer"
                                                if os.environ.get("GCS_BUCKET") else None)
    return base


def gcloud(*args, check=True):
    cmd = ["gcloud"] + ([f"--account={os.environ['GCLOUD_ACCOUNT']}"] if os.environ.get("GCLOUD_ACCOUNT") else [])
    return subprocess.run(cmd + list(args), check=check)


def gcs_ready():
    if not gcs_base():
        print("GCS not configured (set GCS_BUCKET or LOOP_STEER_GCS; source /workspace/cloud-sync/env.sh)",
              file=sys.stderr)
        return False
    if subprocess.run(["bash", "-c", "command -v gcloud"], capture_output=True).returncode != 0:
        print("gcloud not on PATH (source /workspace/cloud-sync/env.sh)", file=sys.stderr)
        return False
    return True


def cmd_list(a):
    for e, x in EXPERIMENTS.items():
        hrs = sum(j["hours"] for j in x["jobs"].values())
        print(f"{e}: {x['title']}\n    needs {', '.join(x['needs']) or '-'}; about {hrs:.1f} GPU-hours; jobs: "
              + ", ".join(f"{j} ({v['hours']:g} h)" for j, v in x["jobs"].items()))


def jobs_of(e, only=None):
    x = EXPERIMENTS[e]
    names = only.split(",") if only else list(x["jobs"])
    bad = [n for n in names if n not in x["jobs"]]
    if bad:
        sys.exit(f"{e} has no job {bad}; jobs: {list(x['jobs'])}")
    return [(n, x["jobs"][n]) for n in names]


def cmd_show(a):
    for n, j in jobs_of(a.exp, a.jobs):
        print(f"## {a.exp}-{n} (~{j['hours']} h)\n{j['cmd']}\n   outputs: {OUTPUTS[a.exp][n]}\n")


def gpuq(*args, **kw):
    env = dict(os.environ, GPUQ_ROOT=str(QROOT))
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "gpuq.py"), *args], env=env, cwd=ROOT, **kw)


def cmd_run(a):
    missing = [p for p in NEEDS_FILES.get(a.exp, []) if not (RUNS / p).exists()]
    if missing and gcs_ready():
        print(f"pulling dependencies {EXPERIMENTS[a.exp]['needs']} for {len(missing)} missing files")
        for dep in EXPERIMENTS[a.exp]["needs"]:
            pull(dep)
        missing = [p for p in NEEDS_FILES.get(a.exp, []) if not (RUNS / p).exists()]
    if missing and not a.force:
        sys.exit(f"{a.exp} needs files that are not here (run {EXPERIMENTS[a.exp]['needs']} first, or pull them):\n  "
                 + "\n  ".join(missing))
    gpus = a.gpus.split(",")
    load = {g: 0.0 for g in gpus}
    for n, j in sorted(jobs_of(a.exp, a.jobs), key=lambda nj: -nj[1]["hours"]):  # longest first, to the least loaded
        g = min(gpus, key=lambda x: load[x])
        load[g] += j["hours"]
        cmd = f"{j['cmd']} ; rc=$? ; {PY} scripts/exp.py push {a.exp} --job {n} ; exit $rc"
        gpuq("add", "-g", g, "-n", f"{a.exp}-{n}", "--idle", str(a.idle), "--", cmd, check=True)
        print(f"queued {a.exp}-{n} on GPU {g} (~{j['hours']} h)")
    for g in gpus:
        gpuq("start", "-g", g)
    print(f"estimated finish (hours from now, sequential per GPU): {load}\nqueue: GPUQ_ROOT={QROOT} "
          f"scripts/gpuq.py list -g N   (or scripts/exp.py status {a.exp})")


def cmd_status(a):
    for g in sorted(p.name[3:] for p in QROOT.glob("gpu*")):
        r = gpuq("list", "-g", g, capture_output=True, text=True)
        lines = [ln for ln in r.stdout.splitlines() if (a.exp or "E") in ln and "runner log" not in ln]
        if lines:
            print(f"GPU {g}:\n  " + "\n  ".join(lines))


def push(e, job=None):
    if not gcs_ready():
        print("push skipped: results stay in data/runs", file=sys.stderr)
        return
    dest = f"{gcs_base()}/results/{e}/{HOST}"
    paths = [p for n, ps in OUTPUTS[e].items() if job in (None, n) for p in ps]
    for p in dict.fromkeys(paths):
        src = RUNS / p
        if src.is_dir():
            gcloud("storage", "rsync", str(src), f"{dest}/{p}", "--recursive", check=False)
        elif src.exists():
            gcloud("storage", "cp", str(src), f"{dest}/{p}", check=False)
    logs = sorted((RUNS / "logs" / "gpuq").glob(f"*-{e}-{job or ''}*.log"))
    for f in logs:
        gcloud("storage", "cp", str(f), f"{dest}/logs/{f.name}", check=False)
    print(f"pushed {e}{'-' + job if job else ''} -> {dest}")


def pull(e):
    if not gcs_ready():
        sys.exit("pull needs GCS")
    base = f"{gcs_base()}/results/{e}"
    r = subprocess.run(["gcloud"] + ([f"--account={os.environ['GCLOUD_ACCOUNT']}"] if os.environ.get("GCLOUD_ACCOUNT")
                                     else []) + ["storage", "ls", base + "/"], capture_output=True, text=True)
    hosts = [ln.rstrip("/").rsplit("/", 1)[-1] for ln in r.stdout.split() if ln.endswith("/")]
    if not hosts:
        print(f"nothing under {base}/")
    for h in hosts:
        print(f"pulling {e} from {h}")
        gcloud("storage", "rsync", f"{base}/{h}", str(RUNS), "--recursive", "--no-clobber", check=False)


def cmd_push(a):
    push(a.exp, a.job)


def cmd_pull(a):
    for e in a.exps:
        pull(e)


def cmd_coef(a):
    path = RUNS / M[a.model][1] / "analysis" / "actadd_tune.json"
    if not path.exists():
        sys.exit(f"{path} missing: run E2 for {a.model} (scripts/exp.py run E2) or pull it (scripts/exp.py pull E2)")
    print(json.load(open(path))["c"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list").set_defaults(f=cmd_list)
    p = sub.add_parser("show"); p.add_argument("exp", choices=EXPERIMENTS); p.add_argument("--jobs"); p.set_defaults(f=cmd_show)
    p = sub.add_parser("run"); p.add_argument("exp", choices=EXPERIMENTS); p.add_argument("--gpus", default="0")
    p.add_argument("--jobs", help="comma-separated subset"); p.add_argument("--idle", type=int, default=3600)
    p.add_argument("--force", action="store_true", help="queue even if dependency files are missing")
    p.set_defaults(f=cmd_run)
    p = sub.add_parser("status"); p.add_argument("exp", nargs="?"); p.set_defaults(f=cmd_status)
    p = sub.add_parser("push"); p.add_argument("exp", choices=EXPERIMENTS); p.add_argument("--job"); p.set_defaults(f=cmd_push)
    p = sub.add_parser("pull"); p.add_argument("exps", nargs="+", choices=EXPERIMENTS); p.set_defaults(f=cmd_pull)
    p = sub.add_parser("coef"); p.add_argument("model", choices=M); p.set_defaults(f=cmd_coef)
    a = ap.parse_args()
    load_cloud_env()
    a.f(a)


if __name__ == "__main__":
    main()
