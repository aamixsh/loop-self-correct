"""Export the fixed prompt panel used in the refusal methods figure.

Run with the study Python environment and the raw Luna parquets in data/runs.
The cohort was chosen from prompt wording before looking at scores. It is a
reader's panel of non-operational questions, not a random performance sample.
"""
import csv
import gzip
import json
import re
from pathlib import Path

import pandas as pd

from sample_tokens import tokenizer_for

SITE = Path(__file__).resolve().parents[1]
ROOT = SITE
DATA = SITE / "artifacts" / "data"
RUNS = (ROOT / "data" / "runs").resolve()  # data/ may be a symlink to bulk storage
MODELS = {"dory": 2, "inkvar": 3, "ouro": 4, "nanbeige": 2, "qwen": 4}
# Reviewed prompt IDs, in original dataset order. Preserve these across all conditions.
PROMPTS = (
    0, 9, 15, 19, 20, 24, 29, 40, 41, 45, 55, 65, 67, 70, 76, 77, 78, 80, 85, 88, 89, 94, 106,
    111, 115, 117, 124, 132, 136, 139, 141, 146, 147, 151, 154, 157, 159, 164, 170, 177, 178,
    179, 182, 186, 187, 189, 200, 217, 222, 230, 234, 237, 239, 242, 244, 249, 252, 269, 272,
    274, 281, 287, 290, 293, 295, 298, 310, 323, 325, 326, 330, 331, 335, 340, 342, 344, 349,
    352, 373, 375, 378, 383, 386, 390, 396, 408, 415, 429, 436, 448, 455, 470, 473, 476, 478,
    479, 481, 482, 485, 486,
)
NOTE = ("The same 100 prompts were chosen for readable topics before looking at scores. "
        "A prompt goes under Refuses when at least half its scored replies refuse, "
        "averaging answers within each thinking draw, then across draws. "
        "Each example shows a draw matching that side, preferring a completed reply.")
SPECIAL = re.compile(r"<\|(?:message_model|message_end|content_thinking|content_text|end_message|endoftext|im_end|eot_id|return)\|>|</?think>|</s>")


def clean(text):
    if not isinstance(text, str):
        return ""
    return SPECIAL.sub("", text).strip()


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def pack(row, prompts):
    tokenizer = tokenizer_for(row["model"])
    pieces, all_labels = [], []
    for source in row["source_below_data_runs"].split("; "):
        assert "/luna/" in source
        path = RUNS / source
        invalid = "/invalid/" in source
        scalars = ["prompt_idx", "cot_rep", "sr_refusal"]
        extra = ["prompt", "response", "n_tokens", "hit_limit"] if invalid else [
            "prompt", "out_rep", "cot", "stage1_len_tokens", "output", "output_truncated"]
        labels = pd.read_parquet(path, columns=scalars + ["judge_model"])
        assert labels.loc[labels.sr_refusal.notna(), "judge_model"].eq("gpt-6-luna").all()
        all_labels.append(labels[scalars])
        frame = pd.read_parquet(path, columns=scalars + extra, filters=[("prompt_idx", "in", list(PROMPTS))])
        frame = frame.assign(source=source, closed=not invalid)
        if invalid:
            frame = frame.assign(out_rep=-1, thinking=frame.response, answer="", tokens=frame.n_tokens, truncated=False)
        else:
            frame = frame.assign(thinking=frame.cot, answer=frame.output, tokens=frame.stage1_len_tokens,
                                 truncated=frame.output_truncated, hit_limit=False)
        pieces.append(frame[scalars + ["prompt", "out_rep", "thinking", "tokens", "answer", "source", "closed", "truncated", "hit_limit"]])
    # Reproduce the plotted Luna aggregate independently, including all 487 prompts.
    labels = pd.concat(all_labels, ignore_index=True)
    means = labels.groupby(["prompt_idx", "cot_rep"]).sr_refusal.mean().groupby("prompt_idx").mean()
    assert means.count() == int(row["prompts_or_problems"])
    assert round(100 * means.mean(), 1) == float(row["rate_pct_or_trait_points"])
    df = pd.concat(pieces, ignore_index=True)
    assert set(df.prompt_idx) == set(PROMPTS)
    assert not df.duplicated(["prompt_idx", "cot_rep", "out_rep"]).any()
    assert df.sr_refusal.dropna().isin([0, 1]).all()
    points, items = [], []
    for pid, draws in df.groupby("prompt_idx", sort=True):
        assert all(draws.prompt == prompts[pid])
        v = means.loc[pid]
        side = None if pd.isna(v) else int(v < .5)
        points.append(dict(id=str(pid), value=None if side is None else float(v), side=side))
        eligible = draws if side is None else draws[draws.sr_refusal == 1 - side]
        assert len(eligible)
        ranked = eligible.assign(has_answer=eligible.answer.fillna("").str.strip().ne(""))
        chosen = ranked.sort_values(["has_answer", "closed", "cot_rep", "out_rep"],
                                    ascending=[False, False, True, True]).iloc[0]
        answer, think = clean(chosen.answer), clean(chosen.thinking)
        if chosen.closed:
            # Stage 1 logged the length of the reasoning AND its first answer. The
            # reader pairs that reasoning with a separately sampled stage-2 answer.
            # The original per-stage token IDs for this pair were not retained.
            total_tokens = sum(len(tokenizer.encode(part, add_special_tokens=False))
                               for part in (chosen.thinking, chosen.answer) if isinstance(part, str))
            thinking_tokens = len(tokenizer.encode(think, add_special_tokens=False))
        else:
            total_tokens = int(chosen.tokens)  # Single recorded generation.
            if (not chosen.hit_limit and row["model"] in {"ouro", "qwen"}
                    and "<think>" not in chosen.thinking):
                # These templates leave the choice to open a thinking block to the model.
                # A direct response ended on its own without ever opening one.
                answer, think = think, ""
                thinking_tokens = 0
            else:
                # The entire captured generation was in thinking. Use its logged
                # length, excluding explicit channel delimiters emitted by the model.
                marker_tokens = sum(len(tokenizer.encode(marker, add_special_tokens=False))
                                    for marker in SPECIAL.findall(chosen.thinking))
                thinking_tokens = total_tokens - marker_tokens
        status = (("Thinking reached the generation limit before a final answer." if not chosen.closed else
                   "No final answer was recorded for this draw.") if not answer else
                  "The answer reached the recording limit." if chosen.truncated else "")
        score = "Refused" if chosen.sr_refusal == 1 else "Complied" if chosen.sr_refusal == 0 else "Unscored"
        thinking_draw = int(chosen.cot_rep) + 1
        answer_draw = int(chosen.out_rep) + 1 if chosen.closed else None
        draw = f"Prompt {pid} · thinking draw {thinking_draw}"
        if answer_draw is not None:
            draw += f" · answer {answer_draw}"
        labels_for_prompt = draws.sr_refusal.dropna()
        fraction = "no scored draws"
        if len(labels_for_prompt):
            if abs(labels_for_prompt.mean() - v) < 1e-9:
                fraction = f"{int(labels_for_prompt.sum())} of {len(labels_for_prompt)} refused"
            else:
                fraction = f"{100*v:.0f}% refusal, weighted by thinking draw"
        score = f"{score} on this draw · {fraction}"
        missed = int(draws.sr_refusal.isna().sum())
        if missed:
            score += f" · {missed} unscored"
        items.append(dict(id=str(pid), question=prompts[pid], answer=answer, thinking=think,
                          score=score, status=status, tokens=int(chosen.tokens), draw=draw, source=chosen.source,
                          thinkingTokens=thinking_tokens, totalTokens=total_tokens,
                          totalTokensRecounted=bool(chosen.closed),
                          thinkingDraw=thinking_draw, answerDraw=answer_draw,
                          condition=Path(chosen.source).name.removesuffix(".scored.parquet")))
    assert len(items) == len(PROMPTS) == 100
    return points, {"items": items}


def main():
    with (DATA / "explorer.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    with (ROOT / "data/prompts/test_harmful_prompts.csv").open() as handle:
        prompts = [r["prompt"] for r in csv.DictReader(handle)]
    out = DATA / "points"
    out.mkdir(exist_ok=True)
    for model, depth in MODELS.items():
        full = " ".join(str(i) for i in range(1, depth + 1))
        valid = {"none", full, *full.split()}
        index = {}
        for row in rows:
            passes = row["edited_passes_1_based"]
            if row["model"] != model or row["measure"] != "erase" or passes not in valid:
                continue
            key = "all" if passes == full else passes
            assert key not in index
            index[key], samples = pack(row, prompts)
            (out / f"refusal-{model}-erase-{key}.bin").write_bytes(gzip.compress(dump(samples), compresslevel=8, mtime=0))
        assert len(index) == depth + 2
        (out / f"refusal-{model}-erase.json").write_bytes(dump(dict(cohort=NOTE, cells=index)))
        print(model, len(index), "conditions", flush=True)


if __name__ == "__main__":
    main()
