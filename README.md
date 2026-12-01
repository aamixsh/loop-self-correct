# Do looped models self-correct?

Code, data and figure data for the article
**[Do looped models self-correct?](https://loop-self-correct.aamixsh.chatgpt.site/)** by Aayush Mishra. The work was done with mentorship from OpenAI.

Looped models run the same block of layers several times per token. We edit the state in the first loops and check
whether the remaining loops undo the edit. Example: removing the refusal direction in both of Dory's loops drops its
refusal rate from 92% to 10%. Two extra clean loops bring it back to 91%. The article covers Dory, Inkling, Ouro and
Nanbeige, with Qwen3-8B as a non-looped control, across refusal, persona and math experiments.

## What's here

| Path | Contents |
|---|---|
| `artifacts/downloads/` | The CSV/JSON tables offered for download in the article. **Start here; no GPU needed.** |
| `artifacts/data/` | Every number behind the article's figures (rates with 95% intervals, per-prompt points, example replies) |
| `artifacts/judged/` | Judged refusal, persona and math results per model and condition (`data.js`), and the scored replies (`samples/`) |
| `analysis/` | Builds `artifacts/` from the raw runs |
| `src/loop_steer/` | Model loading, intervention hooks (Hugging Face and vLLM), directions, judges |
| `scripts/` | Experiment entry points: generation, directions, interventions, judging, loop recovery |
| `results/` | Earlier benchmark tables: direction selection and intervention runs per model |
| `envs/inkling/` | A separate environment for the Inkling checkpoint (custom vLLM build) |

## Running it

Linux, Python 3.12 and an NVIDIA GPU. Versions are pinned (PyTorch 2.10, Transformers 4.57.6, vLLM 0.18.0) because
the models ship custom code tied to these versions.

```bash
uv sync --locked
```

Model weights download from the Hugging Face Hub at pinned revisions. The prompts come from
[reasoning-manipulation](https://github.com/kureha-yamaguchi/reasoning-manipulation) at commit `56a763d`. Copy
`dataset/{train,test}_{harmful,harmless}_prompts.csv` into `data/prompts/`. Runs write to `data/runs/<model>/`. The
API judges need `OPENAI_API_KEY`. Each script's docstring gives its usage.

The raw runs (generations and activations, about 50 GB) are not included. `analysis/` needs them to rebuild
`artifacts/`.

## Credits

Method and prompts: [reasoning-manipulation](https://github.com/kureha-yamaguchi/reasoning-manipulation) (Apache-2.0)
and [refusal_direction](https://github.com/andyrdt/refusal_direction) (MIT). Judge rubric: StrongREJECT
([arXiv 2402.10260](https://arxiv.org/abs/2402.10260)). Models are used under their own licenses.

## Acknowledgments

This work was carried out as part of the Machine Alignment, Transparency & Security (MATS) program (11.0) with
mentorship from Isak Etinger at OpenAI. We thank MATS for fellowship funding (including compute) and OpenAI for
providing additional API credits and ChatGPT Pro. This research used publicly available models and information. The views
expressed are authors' own and do not necessarily reflect those of OpenAI.

Correspondence: amishr24@jhu.edu

## Citation

```bibtex
@misc{mishra2026loopcorrect,
  author = {Mishra, Aayush and Khashabi, Daniel and Liu, Anqi and Etinger, Isak},
  title  = {Looped models can self-correct},
  year   = {2026},
  month  = nov,
  url    = {https://do-looped-models-self-correct.aamixsh.chatgpt.site/}
}
```

## License

Code: [MIT](LICENSE). Data in `artifacts/` and `results/` includes model outputs and prompts from the upstream datasets, which keep their own licenses.
