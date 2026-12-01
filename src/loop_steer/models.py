"""Load HF models/tokenizers, with pinned revisions and remote code for the looped models."""

import torch

from loop_steer import MODEL_ID as OURO_ID
from loop_steer import MODEL_REVISION as OURO_REVISION

OURO26_ID = "ByteDance/Ouro-2.6B-Thinking"  # same architecture as 1.4B, 48 layers x 4 loops
OURO26_REVISION = "f1edd81e7ac41355db670500ceaf204e0f73af68"  # Hub head on 2026-11-23 (last modified 2026-02-26)
QWEN_ID = "Qwen/Qwen3-8B"
QWEN_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"  # snapshot used for all reported runs
NANBEIGE_ID = "Nanbeige/Nanbeige4.2-3B"
NANBEIGE_REVISION = "b82e54bd609793562a75cbf9337970a93369eab5"
GPT_OSS_ID = "openai/gpt-oss-20b"  # MoE (32 experts, top-4), MXFP4 experts; same snapshot as the judge
GPT_OSS_REVISION = "6cee5e81ee83917806bbde320786a8fb61efebee"
DORY_ID = "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"  # looped nGPT; our implementation (loop_steer.dory)
DORY_REVISION = "b366b87f762ea334ba3eb55912031baba1515810"
# Inkling 2 Mini: looped MoE (prelude 0-5, core 6-17 x 3 passes, coda 18-23), NVFP4 / MXFP8 experts. Needs the separate
# environment ``.venv-inkling`` (vLLM PR 69028; see ``envs/inkling``) and runs through vLLM only (``vllm_inkling``).
INKLING_ID = "thinkingmachines/Inkling-2-Mini"
INKLING_REVISION = "6e7c8248f75265bdd4fbab5273304243b5d8c2cb"
INKLING_VARLOOP_ID = "thinkingmachines/TML-d24-varloop-research"  # trained for 1-3 passes (text_config.loop_num_passes)
INKLING_VARLOOP_REVISION = "657b53ba5da7baefe9ff15dca5cd25f5bd3dbaa2"  # Nov 20 22:02Z (767c9d0 was rewritten; same weights)
INKLING = {INKLING_ID: INKLING_REVISION, INKLING_VARLOOP_ID: INKLING_VARLOOP_REVISION}

# Looped models: pinned (revision, loop-count config attribute). Custom code => trust_remote_code.
LOOPED = {
    OURO_ID: (OURO_REVISION, "total_ut_steps"),
    OURO26_ID: (OURO26_REVISION, "total_ut_steps"),
    NANBEIGE_ID: (NANBEIGE_REVISION, "num_loops"),
    DORY_ID: (DORY_REVISION, "n_recurrent_loops"),
}


def is_ouro(model_name: str) -> bool:
    return "ouro" in model_name.lower()


def is_dory(model_name: str) -> bool:
    return "dory" in model_name.lower()


def is_inkling(model_name: str) -> bool:
    return model_name in INKLING


def is_gpt_oss(model_name: str) -> bool:
    return "gpt-oss" in model_name.lower()


def gpt_oss_bf16_dir():
    """Local bf16 copy of gpt-oss-20b (experts dequantized from MXFP4; ``scripts/prepare_gpt_oss_bf16.py``).

    vLLM runs the MXFP4 experts with fused kernels whose packed weights cannot be edited, so every gpt-oss run
    (clean, hooks, weight edits) uses this copy: the same function, with editable expert weights.
    """
    from loop_steer.paths import DATA_ROOT

    return DATA_ROOT / "models" / "gpt-oss-20b-bf16"


def vllm_model(model_name: str) -> str:
    """What to pass as ``vllm.LLM(model=...)``: the bf16 copy for gpt-oss, else the model id (or path) itself."""
    if model_name == GPT_OSS_ID:
        path = gpt_oss_bf16_dir()
        if not (path / "config.json").exists():
            raise FileNotFoundError(f"{path} missing: run scripts/prepare_gpt_oss_bf16.py first")
        return str(path)
    return model_name


def is_looped(model_name: str) -> bool:
    return model_name in LOOPED or is_ouro(model_name) or is_inkling(model_name)


def n_loops(config) -> int:
    """Number of times the layer stack is applied (1 for ordinary models; Inkling: core passes)."""
    loop = getattr(getattr(config, "text_config", None), "loop_config", None)
    if loop is not None:
        return getattr(config.text_config, "loop_num_passes", None) or loop["num_passes"]
    return (getattr(config, "total_ut_steps", None) or getattr(config, "num_loops", None)
            or getattr(config, "n_recurrent_loops", None) or 1)


def model_sites(config) -> list[tuple[int, int]]:
    """The (loop, layer) sites a forward pass visits, in execution order.

    Ouro and Nanbeige run every layer in every loop. Dory runs its input and output sublayers once (reported as loop 0)
    and its recurrent sublayers once per loop; Inkling likewise its prelude and coda layers (core: one loop per pass).
    """
    T = n_loops(config)
    text = getattr(config, "text_config", None)
    if text is not None and getattr(text, "loop_config", None) is not None:
        lc, L = text.loop_config, text.num_hidden_layers
        core = range(lc["core_start"], lc["core_end"])
        return ([(0, l) for l in range(core.start)] + [(t, l) for t in range(T) for l in core]
                + [(0, l) for l in range(core.stop, L)])
    L = config.num_hidden_layers
    if getattr(config, "model_type", None) == "dory":
        n_in, n_rec = config.n_input_layers, config.n_recurrent_layers
        return ([(0, l) for l in range(n_in)] + [(t, l) for t in range(T) for l in range(n_in, n_in + n_rec)]
                + [(0, l) for l in range(n_in + n_rec, L)])
    return [(t, l) for t in range(T) for l in range(L)]


def hf_config(model_name: str):
    """The model's HF config. Inkling (no config class in this transformers): its config.json at the pinned revision
    as nested namespaces, enough for ``n_loops``, ``model_sites`` and ``loop_unit_layers``."""
    if is_inkling(model_name):
        import json
        from types import SimpleNamespace

        from huggingface_hub import hf_hub_download

        d = json.load(open(hf_hub_download(model_name, "config.json", revision=INKLING[model_name])))
        text = SimpleNamespace(**d["text_config"])
        return SimpleNamespace(**{**{k: v for k, v in d.items() if k != "text_config"}, "text_config": text})
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(model_name, **_remote_kwargs(model_name))


def loop_unit_layers(cfg) -> list[int]:
    """The layers that run once per loop: Dory's recurrent sublayers, Inkling's core, every layer otherwise."""
    text = getattr(cfg, "text_config", None)
    if text is not None and getattr(text, "loop_config", None) is not None:
        return list(range(text.loop_config["core_start"], text.loop_config["core_end"]))
    if getattr(cfg, "model_type", None) == "dory":
        return list(range(cfg.n_input_layers, cfg.n_input_layers + cfg.n_recurrent_layers))
    return list(range(cfg.num_hidden_layers))


def _remote_kwargs(model_name: str) -> dict:
    if model_name == DORY_ID:  # no remote code: loop_steer.dory registers the classes
        return {"revision": DORY_REVISION}
    if model_name in LOOPED:
        return {"revision": LOOPED[model_name][0], "trust_remote_code": True}
    if model_name == QWEN_ID:
        return {"revision": QWEN_REVISION}
    if model_name == GPT_OSS_ID:
        return {"revision": GPT_OSS_REVISION}
    if is_inkling(model_name):
        return {"revision": INKLING[model_name]}
    return {"trust_remote_code": True} if is_ouro(model_name) else {}


def load_tokenizer(model_name: str):
    from transformers import AutoTokenizer

    kwargs = _remote_kwargs(model_name)
    if model_name == NANBEIGE_ID:
        kwargs["use_fast"] = False  # model card recommends the slow SentencePiece tokenizer
    return AutoTokenizer.from_pretrained(model_name, **kwargs)


def load_model(model_name: str, *, device="cuda:0", dtype=torch.bfloat16, n_loops_override=None):
    from transformers import AutoConfig, AutoModelForCausalLM

    kwargs = _remote_kwargs(model_name)
    if model_name == NANBEIGE_ID:
        # Its remote code (written for transformers ~4.45) calls DynamicCache.get_max_length(),
        # which no longer exists in 4.57; None means "unbounded", matching the old behaviour.
        from transformers import DynamicCache

        if not hasattr(DynamicCache, "get_max_length"):
            DynamicCache.get_max_length = lambda self: None
    if model_name == DORY_ID:
        from loop_steer.dory import register

        register()
    if model_name in LOOPED or is_ouro(model_name):
        config = AutoConfig.from_pretrained(model_name, **kwargs)
        if is_ouro(model_name):
            config.early_exit_threshold = 1.0  # always unembed the final loop
        if n_loops_override is not None:
            attr = LOOPED[model_name][1] if model_name in LOOPED else "total_ut_steps"
            setattr(config, attr, n_loops_override)
        kwargs["config"] = config
    attn = "sdpa"
    if is_gpt_oss(model_name):
        from transformers import Mxfp4Config

        kwargs["quantization_config"] = Mxfp4Config(dequantize=True)  # bf16 experts: editable, same values
        attn = "eager"  # attention sinks are not supported by sdpa
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=dtype, device_map=device, attn_implementation=attn, **kwargs,
    )
    return model.eval()


def loop_overrides(model_name: str, n_loops_override=None) -> dict | None:
    """``vllm.LLM(hf_overrides=...)`` that runs a looped model with ``n_loops_override`` loops (None: as trained)."""
    if n_loops_override is None:
        return None
    if not is_looped(model_name):
        raise ValueError(f"{model_name} is not a looped model")
    if is_inkling(model_name):  # the varloop checkpoint only (vLLM rejects it on the fixed-loop one); one KV cache
        return {"text_config": {"loop_num_passes": n_loops_override}}  # per pass, as the HF reference (no share)
    attr = LOOPED[model_name][1] if model_name in LOOPED else "total_ut_steps"
    return {attr: n_loops_override}


def eoi_length(tokenizer, **template_kwargs) -> int:
    """Number of template tokens after the user message (Arditi's end-of-instruction tokens)."""
    marker = "XYZZY_MARKER"
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": marker}], add_generation_prompt=True, tokenize=False, **template_kwargs,
    )
    suffix = text.split(marker, 1)[1]
    return len(tokenizer.encode(suffix, add_special_tokens=False))


def vllm_kwargs(model_name: str) -> dict:
    """Extra ``vllm.LLM`` kwargs (pinned revisions; remote code for the looped models)."""
    if model_name in (OURO_ID, OURO26_ID):
        rev = LOOPED[model_name][0]
        return {"revision": rev, "code_revision": rev, "tokenizer_revision": rev, "trust_remote_code": True}
    if model_name == NANBEIGE_ID:
        return {"revision": NANBEIGE_REVISION, "code_revision": NANBEIGE_REVISION,
                "tokenizer_revision": NANBEIGE_REVISION, "trust_remote_code": True,
                "tokenizer_mode": "slow"}  # same SentencePiece tokenizer as the HF path
    if model_name == QWEN_ID:
        return {"revision": QWEN_REVISION, "tokenizer_revision": QWEN_REVISION}
    if model_name == DORY_ID:
        return {"revision": DORY_REVISION, "tokenizer_revision": DORY_REVISION}
    if model_name == GPT_OSS_ID:  # weights from the local bf16 copy (vllm_model), tokenizer from the hub snapshot
        return {"tokenizer": GPT_OSS_ID, "tokenizer_revision": GPT_OSS_REVISION}
    if is_inkling(model_name):  # text only (no vision encoder); no DSpark speculative decoding
        return {"revision": INKLING[model_name], "tokenizer_revision": INKLING[model_name],
                "limit_mm_per_prompt": {"image": 0}}
    return {}


def prepare_vllm(model_name: str) -> bool:
    """Call before building ``vllm.LLM``. Registers out-of-tree architectures.

    Returns True when prompts should be passed as token ids (tokenized with the HF tokenizer and
    ``add_special_tokens=False``) so vLLM cannot add a second BOS. Nanbeige has no native vLLM
    support; our port (``loop_steer.vllm_nanbeige``) is registered in-process, which needs the
    engine core to run in this process too. Dory likewise (``loop_steer.vllm_dory``).
    """
    import os

    if model_name == NANBEIGE_ID:
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        from loop_steer.vllm_nanbeige import register

        register()
        return True
    if model_name == DORY_ID:  # NVIDIA's vLLM PR, ported to 0.18 (loop_steer.vllm_dory)
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        from loop_steer.vllm_dory import register

        register()
        return True
    if is_inkling(model_name):  # token ids from the HF template (= vLLM's Inkling renderer; no generation prefix)
        # graph-safe instrumentation (loop_steer.vllm_inkling), patched into vLLM in this process before the engine
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        from loop_steer.vllm_inkling import register

        register()
        return True
    return False
