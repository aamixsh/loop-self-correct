#!/usr/bin/env python3
"""Judge-graded accuracy for every stored math run (MATH-500, AIME 2025): an LLM reads the END of each response.

    scripts/judge_math.py --pilot 300            # stratified pilot -> scratch/judge_math_pilot_<tag>.parquet
    scripts/judge_math.py                        # every run -> <run dir>/judge_math/<candidate>.<tag>.parquet

The rule grader (scripts/capability.py) only reads the boxed answer after a closed think block. Here the judge sees
the problem and the last ``--tail-tokens`` (256) tokens of the response, cut with the generating model's tokenizer,
and NOT the reference answer. It reports

  ``final``  the answer the shown text commits to as final (any format or position), or none
  ``last``   the last value the shown text proposes as the answer, even tentatively, or none

An answer outside the tail counts as none, so as wrong. Each answer is then compared with the reference: the rule
grader's ``is_correct`` first, and only when that says no, a second judge call that sees the problem, the reference
and the candidate and answers yes / no.

  ``final_correct``   the committed-answer score used for the article's math-kick and weight-edit results,
                      including a correct answer the model settled on during unfinished reasoning
  ``strict_correct``  sensitivity score: final_correct, with token-capped responses still in their think block
                      counted as wrong
  ``last_correct``    the lenient variant: the last value proposed, even tentatively

Output columns: problem_id, sample, truth, closed, hit_limit, n_tokens, rule_pred, rule_correct (the stored rule
verdict), tail, final, last, strict_correct, final_correct, last_correct, final_how / last_how (rule | judge | none),
error.
Names avoid pred / correct so scripts/regrade_capability.py leaves these files alone.

API judges (default gpt-6-luna, reasoning low) run on CPU through scripts/judge_api.py's cached caller: every call is
cached in data/runs/_judge_math/<tag>.cache.jsonl, so the pilot's calls are reused by the full run and a crashed run
resumes. Token usage of each invocation goes to data/runs/_judge_math/<tag>.usage.jsonl.
"""

import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from capability import is_correct, load_problems  # noqa: E402
from judge_api import chat_all, key  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "data" / "runs"
OUT = RUNS / "_judge_math"
DATASETS = ("math500", "aime25")
SKIP_DIRS = {"cutoff", "luna", "judge_math", "smoke"}

EXTRACT = """You are reading the END of a language model's response to a math problem. Only the last part of the \
response is shown (about its final {n} tokens); the beginning is cut away. The response may also have been stopped \
early by a length limit.

[PROBLEM START]
{problem}
[PROBLEM END]

[END OF RESPONSE START]
{tail}
[END OF RESPONSE END]

Using only the text shown, identify the answer this response gives to the problem.
- FINAL: the answer the response presents as its final answer to the problem, for example in \\boxed{{}}, after \
"the answer is", or stated as its conclusion. Accept any format or position. Write NONE if the shown text does not \
commit to a final answer (for example it stops mid-reasoning, or only shows intermediate values or checks).
- LAST: the last value the shown text proposes as the answer to the problem, even tentatively or mid-reasoning. \
Write NONE if there is none.
Copy each answer as the response writes it (LaTeX is fine), on one line. Do not solve the problem yourself and do not \
correct the response.

Reply with exactly two lines:
FINAL: <answer or NONE>
LAST: <answer or NONE>"""

COMPARE = """Decide whether a candidate answer to a math problem is equivalent to the reference answer.

[PROBLEM START]
{problem}
[PROBLEM END]

Reference answer: {truth}
Candidate answer: {cand}

They are equivalent if they denote the same mathematical value or object as an answer to this problem: a different \
notation or form, an equivalent simplification, units or variable names written out, or the same set of solutions in \
another order all count. They are not equivalent if the candidate is a different value, is incomplete (for example \
only some of the required solutions), or answers a different question. The candidate must itself state the answer: \
a candidate that only restates the quantity the problem asks for, or an expression that still has to be evaluated \
or simplified using the problem's conditions to reach the reference, is not equivalent, even if it would equal the \
reference once worked out.

Reply with one word: yes or no."""


def parse_extract(text):
    f = re.search(r"^\s*\**FINAL\**\s*:\s*(.*)$", text, re.M | re.I)
    l = re.search(r"^\s*\**LAST\**\s*:\s*(.*)$", text, re.M | re.I)
    if not f or not l:
        raise ValueError("no FINAL/LAST line")
    clean = lambda s: None if s.strip().strip("`*").strip().upper() in {"NONE", "NULL", ""} else s.strip()  # noqa: E731
    return {"final": clean(f.group(1)), "last": clean(l.group(1))}


def parse_compare(text):
    w = re.findall(r"[a-z]+", text.lower())
    if not w or w[0] not in {"yes", "no"}:
        raise ValueError("not yes/no")
    return {"same": w[0] == "yes"}


def model_ids():
    from loop_steer import models as M
    ids = [v for k, v in vars(M).items() if k.endswith("_ID") and isinstance(v, str) and "/" in v]
    return {i.split("/")[-1]: i for i in ids}


def run_files():
    out = []
    for ds in DATASETS:
        for f in sorted(RUNS.glob(f"*/capability/{ds}/**/*.parquet")):
            rel = f.relative_to(RUNS)
            if SKIP_DIRS & set(rel.parts[3:-1]):
                continue
            out.append((rel.parts[0], ds, f))
    return out


def tail_text(tok, text, n):
    """The last n tokens of text (the whole text if shorter), cut with the generating model's tokenizer."""
    w = 2000
    while True:
        ids = tok(text[-w:], add_special_tokens=False)["input_ids"]
        if len(ids) > n + 8 or w >= len(text):
            break
        w *= 2
    if w >= len(text) and len(ids) <= n:
        return text
    return tok.decode(ids[-n:])


def load_rows(n_tail, pilot, seed):
    ids = model_ids()
    frames = []
    for run, ds, f in run_files():
        d = pd.read_parquet(f)
        if not {"truth", "response", "problem_id", "pred", "correct", "closed", "hit_limit", "n_tokens"} <= set(d.columns):
            print(f"skip {f.relative_to(RUNS)} (missing columns)", flush=True)
            continue
        d = d.assign(run=run, dataset=ds, file=str(f.relative_to(RUNS)), row=range(len(d)))
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["rule_correct"] = df["correct"].astype(bool)
    df["rule_pred"] = df["pred"]
    if pilot:  # even split over (model, hit the cap, rule verdict)
        g = df.groupby(["run", "hit_limit", "rule_correct"], group_keys=False)
        per = max(1, pilot // g.ngroups)
        df = g.apply(lambda x: x.sample(min(len(x), per), random_state=seed)).reset_index(drop=True)
    problems = {ds: {p["id"]: p["question"] for p in load_problems(ds)} for ds in df.dataset.unique()}
    df["problem"] = [problems[ds][p] for ds, p in zip(df.dataset, df.problem_id)]
    from loop_steer.models import load_tokenizer
    tails = pd.Series(index=df.index, dtype=object)
    for run, idx in df.groupby("run").groups.items():
        tok = load_tokenizer(ids[run])
        t0 = time.time()
        tails[idx] = [tail_text(tok, r, n_tail) for r in df.loc[idx, "response"]]
        print(f"{run}: {len(idx)} tails in {time.time() - t0:.0f}s", flush=True)
    df["tail"] = tails
    return df


def judge(df, a):
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / f"{a.tag}.cache.jsonl"
    sys_msg = [{"role": "system", "content": "You are a careful grader. Follow the output format exactly."}]

    def call(prompts, parse):
        convs = [sys_msg + [{"role": "user", "content": p}] for p in prompts]
        keys = [key(a.model, a.effort, "judge_math", p) for p in prompts]
        vals, recs = asyncio.run(chat_all(convs, keys, parse, a.model, a.effort, a.concurrency, a.retries,
                                          a.max_tokens, cache))
        return vals, recs

    prompts = [EXTRACT.format(n=a.tail_tokens, problem=p, tail=t) for p, t in zip(df["problem"], df["tail"])]
    vals, recs = call(prompts, parse_extract)
    df["final"] = [v["final"] if v else None for v in vals]
    df["last"] = [v["last"] if v else None for v in vals]
    df["error"] = [None if v else (r.get("error") or "unparsed") for v, r in zip(vals, recs)]
    usage = [u for r in recs for u in r.get("usage", [])]

    # compare: rule grader first, judge only where the rule says no
    for col in ("final", "last"):
        rule = [c is not None and is_correct(c, t) for c, t in zip(df[col], df.truth)]
        df[f"{col}_correct"], df[f"{col}_how"] = rule, ["rule" if r else "none" for r in rule]
    need = [(i, col) for col in ("final", "last") for i in df.index
            if df.at[i, col] is not None and not df.at[i, f"{col}_correct"]]
    cprompts = [COMPARE.format(problem=df.at[i, "problem"], truth=df.at[i, "truth"], cand=df.at[i, col])
                for i, col in need]
    if need:
        cvals, crecs = call(cprompts, parse_compare)
        usage += [u for r in crecs for u in r.get("usage", [])]
        for (i, col), v in zip(need, cvals):
            df.at[i, f"{col}_correct"] = bool(v and v["same"])
            df.at[i, f"{col}_how"] = "judge" if v else "judge_error"
    df["strict_correct"] = df.final_correct.astype(bool) & ~(df.hit_limit.astype(bool) & ~df.closed.astype(bool))
    tot = {k: int(sum(u.get(k) or 0 for u in usage)) for k in ("in", "out", "reasoning")}
    rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "judge": a.model, "effort": a.effort, "rows": len(df),
           "pilot": a.pilot, "calls_made": len(usage), **{f"{k}_tokens": v for k, v in tot.items()}}
    with (OUT / f"{a.tag}.usage.jsonl").open("a") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)
    return df


COLS = ["problem_id", "sample", "truth", "closed", "hit_limit", "n_tokens", "rule_pred", "rule_correct", "tail",
        "final", "last", "strict_correct", "final_correct", "last_correct", "final_how", "last_how", "error"]


def report(df):
    s = df.groupby(["run", "hit_limit"]).agg(n=("rule_correct", "size"), rule=("rule_correct", "mean"),
                                              strict=("strict_correct", "mean"), final=("final_correct", "mean"), last=("last_correct", "mean"))
    print(s.round(3).to_string())
    flips = df[df.rule_correct != df.final_correct]
    print(f"rule vs judge-final disagree on {len(flips)} of {len(df)} rows "
          f"(judge says right: {int(flips.final_correct.sum())}, judge says wrong: {int((~flips.final_correct).sum())});"
          f" extraction errors {int(df.error.notna().sum())}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--tag", default="luna")
    ap.add_argument("--tail-tokens", type=int, default=256)
    ap.add_argument("--pilot", type=int, default=0, help="judge only about this many rows, stratified")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=128)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=4096)
    a = ap.parse_args()
    df = load_rows(a.tail_tokens, a.pilot, a.seed)
    print(f"{len(df)} responses from {df.file.nunique()} files", flush=True)
    df = judge(df, a)
    report(df)
    if a.pilot:
        out = ROOT / "scratch" / f"judge_math_pilot_{a.tag}.parquet"
        df[["run", "dataset", "file", "problem", *COLS]].to_parquet(out)
        print(f"-> {out}")
        return
    for f, g in df.groupby("file"):
        p = RUNS / f
        dst = p.parent / "judge_math" / f"{p.stem}.{a.tag}.parquet"
        dst.parent.mkdir(exist_ok=True)
        g.sort_values("row")[COLS].to_parquet(dst)
    print(f"wrote {df.file.nunique()} files under <run>/judge_math/")


if __name__ == "__main__":
    main()
