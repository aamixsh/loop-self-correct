"""Export the first changed next-token prediction in Dory's four-loop text replays.

Each row describes one prompt and one loop edit. Positions start at 1 for the
first generated token. A blank first_changed_position means the two replays
agreed through the end of the observation window.

Run with the study's Python environment and cached Dory checkpoint. This reads
the recorded final states on CPU and applies only the frozen vocabulary readout.
"""

import csv
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

from loop_steer.models import DORY_ID, DORY_REVISION
from loop_steer.paths import run_dir


OUTPUT = Path(__file__).resolve().parents[1] / "artifacts/downloads/dory-first-token-change.csv"
REPLAY = run_dir(DORY_ID) / "analysis/steer_state"
CONDITIONS = {
    ("ablate", 0.0): ("Refusal ablation", "ablate"),
    ("actadd", -0.5): ("Steering push", "actadd_c-0.5_all"),
}


def readout_top(states, weight, scale):
    # The archive saved the bfloat16 stream in float16. The readout's matrix
    # product is bfloat16; its learned per-vocabulary scale is applied in float32.
    scores = torch.nn.functional.linear(states[-1].bfloat16(), weight).float() * scale
    return scores.argmax(dim=-1)


def four_loop_replays(weight, scale):
    depth = 4
    store = torch.load(REPLAY / f"loops{depth}.pt", weights_only=True, map_location="cpu", mmap=True)
    with (REPLAY / f"loops{depth}.csv").open() as source:
        rates = {
            (int(row["prompt"]), row["kind"], float(row["coeff"]), int(row["steered_loop"])):
                float(row["top1_changed"])
            for row in csv.DictReader(source) if row["point"] == "final" and row["pos"] == "all"
        }
    rows = []
    for i, prompt in enumerate(store["prompts"]):
        clean = readout_top(store["clean_states"][i], weight, scale)
        if not torch.equal(clean, store["clean_logp"][i].argmax(dim=-1)):
            raise ValueError(f"Clean predictions differ from the recorded replay for prompt {prompt}, depth {depth}")
        for (kind, coeff), (label, key) in CONDITIONS.items():
            for loop in range(1, depth + 1):
                states = store["steered_states"][f"{key}_loop{loop}"][i]
                edited = readout_top(states, weight, scale)
                changed = (clean != edited).nonzero(as_tuple=True)[0]
                expected = round(rates[prompt, kind, coeff, loop] * len(clean))
                if len(changed) != expected:
                    raise ValueError(f"Change count differs for prompt {prompt}, depth {depth}, {key}, loop {loop}")
                rows.append(dict(depth=depth, intervention=label, edited_loop=loop, test_prompt_index=prompt,
                                 positions_observed=len(clean), positions_changed=len(changed),
                                 first_changed_position=int(changed[0]) + 1 if len(changed) else None))
    return rows


if __name__ == "__main__":
    snapshot = Path(snapshot_download(DORY_ID, revision=DORY_REVISION, local_files_only=True))
    init_scale = json.loads((snapshot / "config.json").read_text())["initializer_range"]
    with safe_open(snapshot / "model.safetensors", framework="pt", device="cpu") as weights:
        weight = weights.get_tensor("lm_head.weight")
        scale = weights.get_tensor("lm_head.logit_scale").float() / init_scale
    rows = four_loop_replays(weight, scale)
    with OUTPUT.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
