"""Read the original numeric Luna scores and its trait-only follow-up on prior REFUSALs."""
import hashlib
from functools import lru_cache
from pathlib import Path

import pandas as pd

RUNS = (Path(__file__).resolve().parents[1] / "data/runs").resolve()  # data/ may be a symlink to bulk storage


@lru_cache(maxsize=1)
def supplement():
    scores = pd.read_parquet(RUNS / "_persona_luna_trait_only/rescores.parquet")
    if (scores.duplicated(["source_file", "source_row"]).any() or
            not scores.original_label.eq("REFUSAL").all() or scores.judge_error.notna().any() or
            not scores.trait_score.between(0, 100).all()):
        raise ValueError("Incomplete or ambiguous trait-only Luna supplement")
    return {name: rows.set_index("source_row") for name, rows in scores.groupby("source_file")}


@lru_cache(maxsize=64)
def verify_source(path, digest):
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != digest:
            raise ValueError(f"Original persona judgments have changed in {path.name}")


def read_persona(path, columns=None):
    """Keep original judgments on disk. Optionally expose trait_rescored for individual replies."""
    path = Path(path)
    if not path.name.endswith(".judged_luna.parquet"):
        return pd.read_parquet(path, columns=columns)
    flag = columns is not None and "trait_rescored" in columns
    fields = None if columns is None else [c for c in columns if c != "trait_rescored"]
    if fields is not None and "trait_score" not in fields and not flag:
        return pd.read_parquet(path, columns=fields)
    if fields is not None and "trait_score" not in fields:
        fields.append("trait_score")
    frame = pd.read_parquet(path, columns=fields)
    if flag:
        frame["trait_rescored"] = False
    source = str(path.resolve().relative_to(RUNS))
    rows = supplement().get(source)
    if rows is not None:
        digests = rows.source_sha256.unique()
        if len(digests) != 1:
            raise ValueError(f"Ambiguous source digest for {source}")
        verify_source(path, digests[0])
        if not frame.index.is_unique or not frame.loc[rows.index, "trait_score"].isna().all():
            raise ValueError(f"Follow-up overlaps original numeric scores in {source}")
        frame.loc[rows.index, "trait_score"] = rows.trait_score
        if flag:
            frame.loc[rows.index, "trait_rescored"] = True
    return frame if columns is None else frame[columns]
