# crosscodec-audio-deepfake-xai

Explaining why detectors of AI-generated speech fail when the neural audio codec changes, and which codec quantizer levels carry the detection evidence.

Joint semester project for SIWY (explainable AI) and WIMU (audio and latent representations); a possible contribution to a master's thesis on artifacts and latent representations of neural audio codecs.

- **Main (C5):** train a codec-aware detector on audio processed by codec A, evaluate on codec B (both directions, plus a no-codec reference), and use attribution and targeted ablations to explain the failures.
- **Side experiment (C4):** measure per-quantizer-level (RVQ) contributions to the detector's decision and relate them to the cross-codec failures.

Full scope, research questions, plan and risks: [docs/project.md](docs/project.md).

## Structure

```
docs/                 project description and notes
configs/              experiment configs (codecs, data splits, detector, explainers)
src/crosscodec_xai/
  data/               dataset loading, splits (speaker/generator-disjoint), normalization
  codecs/             codec wrappers: encode/decode, per-level RVQ access
  detectors/          lightweight detectors and probes
  explain/            attribution methods, faithfulness tests, ablations
  analysis/           metrics, cross-codec comparison, quantizer-level analysis
scripts/              entry points (prepare data, train, evaluate, explain)
notebooks/            exploration only; results must be reproducible from scripts
tests/                unit tests
data/                 raw/ and processed/ audio (not committed)
checkpoints/          model weights (not committed)
results/              figures/ and tables/ for the report
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

Dependencies are added to `pyproject.toml` once the codecs, detector and attribution library are chosen.

## Conventions

- Code, comments, identifiers and config keys are in English.
- Every experiment is run from a config in `configs/` and a script in `scripts/`; fix random seeds and log them.
- Splits must be speaker- and generator-disjoint. Never tune on the test set.
- Normalize sample rate, segment length and loudness identically across codec conditions.

## License

MIT, see [LICENSE](LICENSE).
