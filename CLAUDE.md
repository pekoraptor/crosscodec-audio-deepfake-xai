# CLAUDE.md

Research project: explaining cross-codec failures of AI-generated speech detectors (C5) and per-quantizer-level evidence (C4). Scope, research questions and plan are in `docs/project.md`; structure and conventions are in `README.md`.

## Constraints

- **Open access only.** Every dataset, codec and detector checkpoint must be downloadable without a request form, approval, email or institutional login. Hugging Face gated repos that need only a click-through are acceptable; anything needing an author's approval is not. Verify this before committing to a resource and note its licence in `data/README.md` or the paper summary.
- **Hardware.** The primary machine is an M4 Pro MacBook Pro with 24 GB unified memory and about 128 GB free disk, using PyTorch on MPS with CPU fallback. Everything should run on it: lightweight detectors, codec inference, attribution. A secondary option is a desktop with an RTX 2060 (6 GB VRAM), an old i5 and 16 GB RAM, reachable only over the home LAN. Use it only if a job is CUDA-only or clearly faster there.
- Keep data downloads small: fetch only the codec subsets that are needed.

## Rule: every major action leaves an artifact

Reading a paper, running an experiment, and training or evaluating a model each produce a committed file. If it left no artifact, it did not happen. Add a line for each artifact to `docs/log.md` (newest first): `YYYY-MM-DD · type · one-line outcome · path`.

### Papers → `docs/papers/<year>_<first-author>_<short-name>.md`

```markdown
# <Title> (<Authors>, <Venue> <Year>)
Link: <url or DOI>
## In one sentence
## What I found interesting
## Relevance to this project (RQ1 / RQ2 / RQ3, design choices, baselines)
## Methods, data, code or checkpoints we could reuse
## Doubts and open questions
```

### Experiments, training and evaluation → `results/experiments/<YYYY-MM-DD>_<slug>/`

Each run gets its own folder with:

- `README.md`: the question it answers, the setup (data split, codecs, detector, config file, seed, git commit), results with uncertainty, and the takeaway in two or three sentences. Write it up even when the result is negative or the run failed.
- `config.yaml`: the exact config used, copied rather than linked.
- `metrics.json`: numbers in machine-readable form (EER, AUC, CIs, per-condition and per-speaker/generator breakdowns).
- `figures/`: the plots the README refers to.

Training runs save weights to `checkpoints/<run-folder-name>/`. That folder is not committed, so the run README records the checkpoint path, its sha256, the epoch/step, and the validation metric it was selected on. Evaluation runs name the checkpoint they evaluated, by path and sha256.

Results headed for the report get copied to `results/figures/` and `results/tables/`, and their source run folder is named next to them.

## Notebooks and code

- Most work happens in notebooks under `notebooks/`, named `NN_<slug>.ipynb` (for example `03_encodec_rvq_levels.ipynb`). A notebook that produces a result writes its artifacts to a run folder as described above. Output that only exists in a notebook cell does not count.
- Core logic lives in `src/crosscodec_xai/` and is imported, never copy-pasted: data loading and splits, codec wrappers, detectors, explainers, metrics. Move a function to `src/` as soon as a second notebook or script needs it, or when a result depends on it.
- `scripts/` holds entry points for long or repeatable jobs (data preparation, training, batch evaluation). Each script takes a config from `configs/` and writes a run folder.
- Start notebooks with `%load_ext autoreload` and `%autoreload 2` so that edits in `src/` are picked up.
- Fix and log seeds. Report numbers only from speaker- and generator-disjoint test splits, and never tune on them.
