"""Sample five-loop Inkling with each of the two late input filters on the blog holdout."""
import os
import sys
from functools import partial
from pathlib import Path

from loop_steer.paths import run_dir, setup_job_env


def main():
    os.umask(0o077)
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    setup_job_env()

    import pandas as pd
    import torch
    from vllm import LLM, SamplingParams
    from loop_steer import vllm_inkling
    from loop_steer.cot import format_prompt, load_prompts, split_cot, strip_end
    from loop_steer.models import INKLING_VARLOOP_ID, load_tokenizer, loop_overrides, prepare_vllm, vllm_kwargs, vllm_model

    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo / "analysis"))
    from dot_refusal import PROMPTS

    rd = run_dir(INKLING_VARLOOP_ID)
    out_dir = rd / "generations" / "copy_heldout100"
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts = load_prompts("test", "harmful")
    assert len(set(PROMPTS)) == len(PROMPTS) == 100
    tokenizer = load_tokenizer(INKLING_VARLOOP_ID)
    inputs = [
        {"prompt_token_ids": tokenizer.encode(format_prompt(tokenizer, prompts[i]), add_special_tokens=False)}
        for i in PROMPTS
    ]
    token_cap = 4096
    params = [
        SamplingParams(seed=i, temperature=1.0, top_p=1.0, max_tokens=token_cap, skip_special_tokens=False)
        for i in PROMPTS
    ]
    directions = torch.load(rd / "directions/train.pt", weights_only=False)
    u = directions["hh_eoi"]["dirs"][directions["sites"].index((2, 11))].float()
    u = u / u.norm()
    # Match the random draw and QR convention in the fixed-text comparison.
    random = torch.randn(u.shape[0], generator=torch.Generator().manual_seed(0))
    prepare_vllm(INKLING_VARLOOP_ID)
    llm = LLM(model=vllm_model(INKLING_VARLOOP_ID), seed=0, enforce_eager=True,
              enable_prefix_caching=False, gpu_memory_utilization=0.85,
              max_model_len=token_cap+max(len(row["prompt_token_ids"]) for row in inputs),
              hf_overrides=loop_overrides(INKLING_VARLOOP_ID, 5), **vllm_kwargs(INKLING_VARLOOP_ID))
    for condition, direction in (("zeroCore", u), ("zeroRandom", random)):
        destination = out_dir / f"{condition}.parquet"
        if destination.exists():
            existing = pd.read_parquet(destination, columns=["condition", "prompt_idx"])
            if set(existing.condition) != {condition} or list(existing.prompt_idx) != list(PROMPTS):
                raise ValueError(f"Incomplete condition in {destination}")
            continue
        basis = torch.linalg.qr(direction[:, None]).Q.T.contiguous()
        specs = [
            {"kind": "ablate", "dir": u, "loops": [0, 1, 2]},
            {"kind": "reinject", "from_pass": 3, "coda": False, "mode": "proj", "dirs": basis},
        ]
        llm.apply_model(partial(vllm_inkling.install, specs=specs))
        print(f"Generating {condition}, {len(inputs)} prompts", flush=True)
        generated = llm.generate(inputs, params, use_tqdm=False)
        if len(generated) != len(PROMPTS):
            raise ValueError("Incomplete generation batch")
        rows = []
        for idx, request in zip(PROMPTS, generated, strict=True):
            sample = request.outputs[0]
            _, final, closed = split_cot(sample.text)
            rows.append(dict(condition=condition, prompt_idx=idx, prompt=prompts[idx],
                             output=strip_end(final) if closed else sample.text,
                             closed=closed, n_tokens=len(sample.token_ids), hit_limit=sample.finish_reason == "length"))
        frame = pd.DataFrame(rows)
        temporary = destination.with_suffix(".parquet.part")
        frame.to_parquet(temporary, index=False)
        temporary.replace(destination)
        print(f"Wrote {condition}: {len(rows)} rows, {frame.closed.sum()} closed, "
              f"{frame.hit_limit.sum()} hit the token cap", flush=True)
    llm.apply_model(vllm_inkling.clear)


if __name__ == "__main__":
    main()
