"""Load the study's pinned tokenizers for counting text in the sample readers."""
from functools import lru_cache
from pathlib import Path

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from loop_steer import models


@lru_cache(maxsize=5)
def tokenizer_for(model):
    checkpoints = {
        "dory": (models.DORY_ID, models.DORY_REVISION),
        "inkvar": (models.INKLING_VARLOOP_ID, models.INKLING_VARLOOP_REVISION),
        "nanbeige": (models.NANBEIGE_ID, models.NANBEIGE_REVISION),
        "ouro": (models.OURO_ID, models.OURO_REVISION),
        "qwen": (models.QWEN_ID, models.QWEN_REVISION),
    }
    repo, revision = checkpoints[model]
    snapshot = snapshot_download(repo, revision=revision, local_files_only=True)
    if model == "inkvar":  # The study environment predates Inkling's model config.
        return PreTrainedTokenizerFast(tokenizer_file=str(Path(snapshot) / "tokenizer.json"))
    # Match the study's SentencePiece tokenizer for Nanbeige.
    return AutoTokenizer.from_pretrained(snapshot, use_fast=model != "nanbeige", local_files_only=True)
