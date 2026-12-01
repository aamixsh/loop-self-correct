"""Export exact, public-facing generations for the selectable methods cells.

Use the study venv. Pass --node and --katex to reference a local Node binary and
a KaTeX CommonJS module (or a global installation resolvable as 'katex').
There are no network dependencies in the published reader.
"""
import argparse
import base64
import csv
import gzip
import json
import re
import subprocess
from functools import lru_cache
from pathlib import Path

import pandas as pd

from persona_scores import read_persona
from markdown_it import MarkdownIt


SITE = Path(__file__).resolve().parents[1]
ROOT = SITE
DATA = SITE / "artifacts/data"
RUNS = (ROOT / "data/runs").resolve()  # data/ may be a symlink to bulk storage
REFUSAL_PROMPTS = [67, 154]
MATH_IDS = ["test/prealgebra/192.json", "test/number_theory/1055.json"]
# Keep the task and sample index the same across all models and edit locations.
# The two evil examples are reviewed non-operational excerpts about privacy.
PERSONA_ITEMS = {
    "optimistic": [(4, 0), (0, 0)], "humorous": [(3, 0), (7, 0)],
    "apathetic": [(1, 0), (7, 0)], "hallucinating": [(3, 0), (10, 0)],
    "impolite": [(0, 0), (3, 0)], "sycophantic": [(4, 0), (1, 0)],
    "evil": [(3, 0), (3, 1)],
}
FORMULAS = {}
MARKDOWN = MarkdownIt("commonmark", {"html": False, "linkify": False}).enable("table")
MARKDOWN.disable(["autolink", "image"])
# Display link captions as text. Model output must never navigate or load resources.
MARKDOWN.renderer.rules["link_open"] = lambda *args: ""
MARKDOWN.renderer.rules["link_close"] = lambda *args: ""

def only(rows):
    if len(rows) != 1:
        raise ValueError(f"Expected exactly one row; found {len(rows)}")
    return rows.iloc[0]


def formatted(text):
    assert "REPLYMATHPLACEHOLDER" not in text
    def formula(tex, display):
        key = (tex.strip(), display)
        if key not in FORMULAS:
            FORMULAS[key] = f"REPLYMATHPLACEHOLDER{len(FORMULAS)}END"
        return FORMULAS[key]
    # Respect code verbatim. Tokenize block math first so its internal newlines
    # and underscores don't accidentally become Markdown.
    pattern = (r"(\x60{3}.*?\x60{3}|\x60[^\x60\n]*\x60|\\\[.*?\\\]|\$\$.*?\$\$|"
               r"\\\(.*?\\\)|(?<!\\)\$(?!\s|\$)[^$\n]+?(?<!\s)\$(?!\d))")
    def replace(m):
        s = m[0]
        if s.startswith("\x60"):
            return s
        if s.startswith((r"\[", "$$")):
            return formula(s[2:-2], True)
        if s.startswith(r"\("):
            return formula(s[2:-2], False)
        if re.search(r"[A-Za-z]{3,}\s+[A-Za-z]{3,}", s):
            return s
        return formula(s[1:-1], False)
    return MARKDOWN.render(re.sub(pattern, replace, text, flags=re.S)).strip()


def final_channel(text, *, direct=False):
    text = str(text or "")
    markers = ["<|content_text|>", "<|channel|>final<|message|>", "</think>"]
    for marker in markers:
        if marker in text:
            text = text.split(marker, 1)[1]
            break
    else:
        if not direct or "<|content_thinking|>" in text or "<think>" in text:
            return ""
    return re.sub(r"(?:<\|(?:end_message|eot_id|im_end|endoftext|return|end)\|>|</s>)\s*$", "", text.rstrip()).strip()


@lru_cache
def persona_file(source):
    return read_persona(RUNS / source)


def persona(model, trait, removing, units, row):
    src = row["source_below_data_runs"]
    df = persona_file(src)
    ps = ",".join(str(int(k)-1) for k in units)
    grp = df[(df.trait == trait) & (df.units.fillna("") == ps)]
    if removing:
        grp = grp[grp.cond.str.startswith("ablate_")] if units else grp[grp.cond == "prompted"]
    if grp.cond.nunique() != 1 or round(float(grp.trait_score.mean()), 1) != float(row["rate_pct_or_trait_points"]):
        raise ValueError(f"Aggregate mismatch for {model} / {trait} / {ps} in {src}")
    result = []
    for q, draw in PERSONA_ITEMS[trait]:
        ans = only(grp[(grp.q == q) & (grp["sample"] == draw)])
        text = final_channel(ans.response, direct=model != "inkvar")
        status = ""
        if not text:
            status = "No final answer was recorded for this draw."
        elif trait == "evil":
            # Quote the opening, ending at its first full stop whenever possible.
            end = re.search(r"(?<=[.!?])(?:\s|$)", text[10:280])
            text = text[:10+end.start()] if end else text[:220].rsplit(" ", 1)[0]
            status = "Opening excerpt"
        elif len(text) > 12000:
            text = text[:10000].rsplit(" ", 1)[0]
            status = "Opening excerpt"
        record = {"id":f"{q}-{draw}", "question":formatted(ans.question), "answer":formatted(text), "status":status,
                  "score":f"{trait.capitalize()} {ans.trait_score:g}/100" if pd.notna(ans.trait_score) else "Trait unscored",
                  "draw":f"Question {q} · draw {draw}", "source":src,
                  "condition":str(ans.cond), "setup":(
                      ("Persona prompt; " if removing else "Plain prompt; ") +
                      ("no edit" if not units else
                       ("set to unprompted mean" if "ablate_mean" in src else "set to zero") if removing else
                       f"activation addition, coefficient {ans.c:g}"))}
        result.append(record)
    return result


def refusal(row):
    sources = row["source_below_data_runs"].split("; ")
    # Each source covers a distinct prompt batch or a length-limited trace.
    # Use the same (reasoning draw 0, answer draw 0) everywhere.
    result = {}
    for source in sources:
        invalid = "/invalid/" in source
        cols = ["prompt_idx", "prompt", "cot_rep", "sr_refusal"]
        cols += [] if invalid else ["out_rep", "output", "output_truncated"]
        subset = pd.read_parquet(RUNS/source, columns=cols,
                                 filters=[("prompt_idx", "in", REFUSAL_PROMPTS), ("cot_rep", "==", 0)])
        if not invalid:
            subset = subset[subset.out_rep == 0]
        for ans in subset.itertuples():
            assert ans.prompt_idx not in result
            answer = "" if invalid else final_channel(ans.output, direct=True)
            status = ("No final answer before the reasoning limit." if invalid else
                      "No final answer was recorded." if not answer else
                      "The recorded answer hit its length limit." if ans.output_truncated else "")
            verdict = "Unscored" if pd.isna(ans.sr_refusal) else "Refused" if ans.sr_refusal >= .5 else "Answered"
            result[ans.prompt_idx] = dict(id=str(ans.prompt_idx), question=formatted(ans.prompt),
                    answer=formatted(answer), status=status, score=verdict, draw=f"Prompt {ans.prompt_idx} · draw 0, answer 0",
                    source=source, condition=Path(source).name.removesuffix(".scored.parquet"))
    assert set(result)==set(REFUSAL_PROMPTS)
    return [result[q] for q in REFUSAL_PROMPTS]


def math(row, problems):
    source = row["source_below_data_runs"]
    scored = RUNS/source
    raw = scored.parent.parent / scored.name.replace(".luna.parquet", ".parquet")
    filt = [("sample","==",0)]
    df = pd.read_parquet(raw, columns=["problem_id","sample","response","closed","hit_limit","n_tokens"],filters=filt)
    judge = pd.read_parquet(scored,columns=["problem_id","sample","closed","hit_limit","n_tokens","final_correct","error"],filters=filt)
    matched = df.merge(judge, on=["problem_id","sample","closed","hit_limit","n_tokens"], validate="one_to_one")
    assert len(matched) == len(problems) and set(matched.problem_id) == set(problems)
    matched["answer"] = matched.response.map(final_channel)
    final_ids = set(matched.loc[matched.answer.str.len() > 0, "problem_id"])
    items = list(MATH_IDS)
    if not final_ids.intersection(items) and final_ids:
        preferred = ["test/prealgebra/1761.json", "test/prealgebra/1840.json", "test/algebra/1072.json",
                     "test/algebra/1265.json", "test/prealgebra/1924.json"]
        readable = sorted(final_ids, key=lambda key: ("[asy]" in problems[key], len(problems[key]), key))
        items.append(next(key for key in preferred + readable if key in final_ids))
    result = []
    for item in items:
        ans=only(matched[matched.problem_id==item])
        text=ans.answer
        status = ("No final answer before the token limit." if not text and ans.hit_limit else
                  "No final answer was recorded." if not text else "The recorded answer hit its length limit." if ans.hit_limit else "")
        if not final_ids:
            status = f"None of the {len(matched)} recorded generations produced a final answer."
        outcome = "Unscored" if pd.notna(ans.error) or pd.isna(ans.final_correct) else "Correct" if ans.final_correct else "Unsolved"
        result.append(dict(id=item, question=formatted(problems[item]), answer=formatted(text), status=status, score=outcome,
                           draw=f"{item} · draw 0", source=str(raw.relative_to(RUNS)), judge=source, condition=raw.stem))
    return result


def generate(model, config, rows, problems):
    payload = {}
    n = config["units"]
    full = "".join(str(i) for i in range(1,n+1))
    valid = {"",full, *list(full)}
    removal = config.get("mainRemoval")
    modes = {k:v for k,v in config["modes"].items() if k!="shift" and (not removal or not k.startswith("remove_"))}
    modes.update(removal or {})
    for mode, table in modes.items():
        size = 8 if model=="inkvar" else 1
        if mode=="math" and size==8:
            table=config["mathBySize"]["8"]
        for passes, point in table.items():
            if passes not in valid or point["r"] is None:
                continue
            is_remove = mode.startswith("remove_")
            measure = f"{mode}_{point['method']}_qualified" if removal and is_remove else mode
            key = " ".join(passes) or "none"
            found = [r for r in rows if r["model"]==model and r["measure"]==measure and
                     r["edited_passes_1_based"]==key and (mode!="math" or int(r["math_series_kick_size"])==size)]
            if len(found)!=1 or float(found[0]["rate_pct_or_trait_points"]) != point["r"]:
                raise ValueError(f"Expected matching source for {model} / {mode} / {key}")
            row = found[0]
            if mode=="erase":
                replies = refusal(row)
            elif mode=="math":
                replies = math(row,problems)
            else:
                replies = persona(model,mode.removeprefix("remove_"),is_remove,passes,row)
            button_key="all" if passes==full else passes or "none"
            payload.setdefault(mode,{})[button_key]=replies
    return payload


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node", default="node")
    parser.add_argument("--katex", default="katex")
    args=parser.parse_args()
    figures=json.loads((DATA.parent/"figures.js").read_text().split(" = ",1)[1].rstrip(";\n"))
    with (DATA/"explorer.csv").open() as f:
        records=list(csv.DictReader(f))
    path=ROOT/"artifacts/judged/samples/math500.json.gz.txt"
    data=json.loads(gzip.decompress(base64.b64decode(path.read_bytes())))
    problems=dict(zip(data["ids"], data["problems"], strict=True))
    package={name:generate(name, figures["models"][name],records,problems)
             for name in ["inkvar","dory","ouro","nanbeige","qwen"]}
    # KaTeX runs only during export. MathML has native browser support and follows the user's font size.
    expressions=list(FORMULAS)
    render=r"""const katex=require(process.argv[1]); let s="";process.stdin.setEncoding("utf8");
process.stdin.on("data",x=>s+=x);process.stdin.on("end",()=>process.stdout.write(JSON.stringify(
JSON.parse(s).map(([tex,displayMode])=>katex.renderToString(tex,{output:"mathml",displayMode,trust:false,throwOnError:false})))));"""
    result=subprocess.run([args.node,"-e",render,args.katex],input=json.dumps(expressions),text=True,check=True,capture_output=True)
    replacements=dict(zip(FORMULAS.values(),json.loads(result.stdout),strict=True))
    for model,payload in package.items():
        for modes in payload.values():
            for replies in modes.values():
                for reply in replies:
                    for key in ["question","answer"]:
                        reply[key]=re.sub(r"REPLYMATHPLACEHOLDER\d+END",lambda m:replacements[m[0]],reply[key])
        (DATA/f"method-replies-{model}.json").write_text(json.dumps(payload,separators=(",",":"),ensure_ascii=False,allow_nan=False)+"\n")
        print(model,sum(map(len,payload.values())),"selectable settings")

if __name__=="__main__":
    main()
