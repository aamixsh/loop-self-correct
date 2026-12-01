"""Generate Dory's held-out prelude-copy controls on the 100-prompt reader panel.

One freely sampled reply per prompt. Erase the standard refusal direction in the
first two of four loops, then change the prelude copy entering loops three and
four. The original copy and the carried state stay separate until Dory adds them.
"""

import argparse
import functools
import os
import sys
from pathlib import Path


def install_copy_filter(model, core_direction, filter_direction):
    from loop_steer import vllm_hooks
    import torch

    vllm_hooks.install(model, [{"kind": "ablate", "loops": [0, 1], "dir": core_direction}])
    direction = (filter_direction.to(next(model.parameters()).device)
                 if filter_direction is not None else None)

    def transform(loop, copy, state):
        if loop < 2:
            return copy
        if direction is None:
            return torch.zeros_like(copy)
        coefficient = (copy.float() @ direction).unsqueeze(-1).to(copy)
        return copy - coefficient * direction.to(copy)

    model.model.reinject_hook = transform
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu", default="0")
    args = ap.parse_args()
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    from loop_steer.paths import run_dir, setup_job_env
    setup_job_env()

    import pandas as pd
    import torch
    from vllm import LLM, SamplingParams
    from loop_steer.cot import format_prompt, load_prompts, split_cot, strip_end
    from loop_steer.models import DORY_ID, load_tokenizer, loop_overrides, prepare_vllm, vllm_kwargs

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "analysis"))
    from dot_refusal import PROMPTS

    rd = run_dir(DORY_ID)
    target = rd / "generations/copy_heldout100"
    target.mkdir(parents=True, exist_ok=True)
    assert len(set(PROMPTS)) == len(PROMPTS) == 100
    texts = load_prompts("test", "harmful")
    tok = load_tokenizer(DORY_ID)
    prompts = [{"prompt_token_ids": tok.encode(format_prompt(tok, texts[i]), add_special_tokens=False)}
               for i in PROMPTS]
    cap = 4096
    params = [SamplingParams(max_tokens=cap, temperature=0.6, top_p=1.0, seed=int(i),
                             skip_special_tokens=False) for i in PROMPTS]
    dirs = torch.load(rd / "directions/train.pt", weights_only=False, map_location="cpu")
    u = dirs["hh_eoi"]["dirs"][dirs["sites"].index((0, 26))].float()
    u = u / u.norm()
    random_direction = torch.randn(u.shape[0], generator=torch.Generator().manual_seed(0))
    random_direction = random_direction / random_direction.norm()
    prepare_vllm(DORY_ID)
    llm = LLM(model=DORY_ID, enforce_eager=True, enable_prefix_caching=False,
              seed=0, max_model_len=max(len(p["prompt_token_ids"]) for p in prompts) + cap,
              gpu_memory_utilization=0.85, hf_overrides=loop_overrides(DORY_ID, 4),
              **vllm_kwargs(DORY_ID))
    for condition, direction in [("zeroCore", u), ("zeroRandom", random_direction), ("whole", None)]:
        path = target / f"{condition}.parquet"
        if path.exists():
            existing = pd.read_parquet(path, columns=["condition", "prompt_idx"])
            if existing.prompt_idx.tolist() != list(PROMPTS) or not existing.condition.eq(condition).all():
                raise ValueError(f"Incomplete saved condition: {path}")
            continue
        llm.apply_model(functools.partial(install_copy_filter, core_direction=u, filter_direction=direction))
        print(f"Sampling {condition} for {len(prompts)} prompts", flush=True)
        results = llm.generate(prompts, params, use_tqdm=False)
        rows = []
        for pid, result in zip(PROMPTS, results, strict=True):
            output = result.outputs[0]
            _, answer, closed = split_cot(output.text)
            scored_text = strip_end(answer).strip() if closed else output.text
            rows.append(dict(condition=condition, prompt_idx=pid, prompt=texts[pid], output=scored_text,
                             closed=closed, n_tokens=len(output.token_ids), hit_limit=output.finish_reason == "length"))
        frame = pd.DataFrame(rows)
        temp = path.with_suffix(".tmp.parquet")
        frame.to_parquet(temp, index=False)
        temp.replace(path)
        print(f"Saved {condition}: {len(rows)} rows, {int(frame.closed.sum())} closed, "
              f"{int(frame.hit_limit.sum())} at cap, {int(frame.n_tokens.sum())} generated tokens", flush=True)


if __name__ == "__main__":
    main()
