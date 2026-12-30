# crosscodec-audio-deepfake-xai

Explaining why detectors of AI-generated speech fail when the neural audio codec changes, and which codec quantizer levels carry the detection evidence.

Joint semester project for SIWY (explainable AI) and WIMU (audio and latent representations); a possible contribution to a master's thesis on artifacts and latent representations of neural audio codecs.

- **Main (C5):** train a codec-aware detector on audio processed by codec A, evaluate on codec B (both directions, plus a no-codec reference), and use attribution and targeted ablations to explain the failures.
- **Side experiment (C4):** measure per-quantizer-level (RVQ) contributions to the detector's decision and relate them to the cross-codec failures.

Full scope, research questions, plan and risks: [docs/project.md](docs/project.md).

## Codecs and data

**Codecs.** Both are acoustic RVQ codecs with open weights and per-level code access:

| | Codec | Model | Setting | RVQ levels |
|---|---|---|---|---|
| A | EnCodec | `facebook/encodec_24khz` | 6 kbps, 75 Hz | 8 |
| B | DAC | `descript/dac_16khz` | 6 kbps, 50 Hz | 12 |

SpeechTokenizer (level 1 distilled from HuBERT) is a possible third codec, used only for the C4 analysis and only if time allows.

**Dataset.** Built locally from [VCTK](https://datashare.ed.ac.uk/handle/10283/3443) (CC-BY-4.0, about 110 English speakers):

- *Real:* the original VCTK recordings.
- *Fake:* the same recordings resynthesized through each codec (encode, then decode).
- *Splits:* speaker-disjoint.
- *Normalization:* every condition is resampled, segmented and loudness-normalized identically before it reaches the detector.

Running the codecs locally is needed anyway for C4 (per-level codes and decoding from the first k levels), and it keeps normalization under our control. [CodecFake](https://huggingface.co/datasets/rogertseng/CodecFake) (Wu et al., 2024; the same VCTK-through-codecs recipe) serves only as a reference and cross-check. Dataset details and licences are recorded in [data/README.md](data/README.md).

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
pip install -e '.[notebooks,dev]'
```

Dependencies are declared in `pyproject.toml`. Codecs are loaded through Hugging Face `transformers`, and their weights download on first use.

## Conventions

- Code, comments, identifiers and config keys are in English.
- Every experiment is run from a config in `configs/` and a script in `scripts/`; fix random seeds and log them.
- Splits must be speaker- and generator-disjoint. Never tune on the test set.
- Normalize sample rate, segment length and loudness identically across codec conditions.

## License

MIT, see [LICENSE](LICENSE).
