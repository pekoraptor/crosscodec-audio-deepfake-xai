# Project handoff: C5 (main) + C4 (side experiment)

**Working title:** Which codec-related cues explain detector failures across neural codecs, and which quantizer levels carry them?

**Context:** Joint semester project for SIWY (explainable AI) and WIMU (audio / latent representations). It may feed a master's thesis on artifacts and latent representations of neural audio codecs in AI-generated speech detection. The supervisor approved **C5 as the main project** and **C4 as a side experiment** on top of it. The original proposals are in `siwy_wimu_project_topics_proposal.html` (same folder); this file is the combined scope.

---

## 1. Goal

**Main (C5):** Train a codec-aware real-vs-synthetic speech detector on audio processed by codec A. Evaluate it on codec B, in both directions, plus a no-codec reference. Use attribution and targeted feature ablations to explain *why* performance changes, and separate transferable forensic cues from codec-specific ones.

**Side (C4):** For the residual-vector-quantized (RVQ) codecs in the study, measure how much each quantizer level contributes to the detector's decision. Test whether that evidence holds up on held-out speakers and generators. Then link it back to C5: does cross-codec failure correspond to reliance on levels or cues that do not transfer?

The focus is **diagnosis and interpretation**, not a new detector and not a broad benchmark. Codec fingerprinting, cross-codec detection (CodecFake / Codecfake) and quantizer-aware detection already exist. The contribution is the explanation of what evidence changes across codecs.

## 2. Research questions

- **RQ1 (C5):** When a codec-aware detector is evaluated on a codec it did not see in training, which features explain the errors? Are any of those features shared across codecs?
- **RQ2 (C4):** Which quantizer levels carry the detector's real-vs-synthetic signal? Is the evidence concentrated in a few levels or distributed?
- **RQ3 (link):** Does the cross-codec performance drop from RQ1 correlate with a shift in per-level reliance from RQ2? In other words, is the transferable evidence at particular levels (for example coarse or early levels) and the codec-specific evidence at others?

## 3. Scope and design

### 3.1 Shared infrastructure (build once, use for both parts)

- **Codecs:** Two open neural codecs on the same audio type (speech). Both should be RVQ-based and expose codebook indices and per-level outputs, so C4 applies to both. Candidates: EnCodec (confirmed public encoder and decoder) plus one of DAC, SpeechTokenizer or Mimi. Verify availability, licences and per-level access before committing. If latents are incompatible across codecs, compare shared signal features or reconstruction errors instead of codebook indices (fallback stated in the proposal).
- **Data:** Public real and synthetic speech with **speaker, generator and source metadata kept**. It must support speaker-disjoint and generator-disjoint splits. Candidates are in the reading list, for example Codecfake and CodecFake. Check licences.
- **Normalization control:** Codecs differ in sample rate, segment length and level normalization. Resample, segment and loudness-normalize identically for every condition. Otherwise the detector can learn these differences instead of codec cues. This is the main C5 risk.
- **Detector:** Lightweight and trainable in-house. Options are a classifier on spectrogram features, one on codec reconstruction-error features (original minus decoded signal), or a probe on codec latents. Optionally compare with an existing codec-aware or foundation detector if a checkpoint is available. Do not train a large model or a codec from scratch.

### 3.2 Main experiment (C5)

1. Prepare the dataset. Apply codec A and codec B to every recording, and keep an unprocessed version.
2. Train and tune the detector on codec-A audio. Evaluate on A (in-domain), B (cross-codec) and unprocessed (reference).
3. Repeat in the reverse direction (train on B, test on A and unprocessed).
4. Report EER / AUC and error breakdowns per condition, and per speaker and generator. Include confidence intervals.
5. Explain the failures:
   - Compute attribution maps (for example Integrated Gradients, Grad-CAM or SHAP-style methods, depending on the detector) for correct and failed samples.
   - Run targeted feature ablations or perturbations (for example band-limiting, removing or perturbing reconstruction-error regions) to test whether the cues the maps highlight actually drive the decision. Use random-map controls, and follow *Debugging Tests for Model Explanations* for faithfulness checks.
   - Identify cues that are stable across A and B (transferable) and cues that appear only under one codec (codec-specific).

### 3.3 Side experiment (C4)

1. Reuse the C5 codecs and data. Extract RVQ codebook indices or per-level quantized outputs.
2. Compute simple per-level statistics: code usage, entropy, transitions.
3. Measure each level's contribution to the detector score by level ablation (zero or drop level k and following levels, or keep only the first k) and, where possible, attribution. Add a lightweight per-level probe if needed.
4. Evaluate on held-out speakers and generators, and check stability when content or codec settings change (for example bitrate or number of levels).
5. Compare the level profile under codec A vs codec B and relate it to the C5 failure patterns (RQ3).

**C4 is bounded.** If a codec or the quantizer-aware baseline cannot be reproduced, use EnCodec plus a simple probe and report the analysis on that alone.

## 4. Deliverables

- Reproducible pipeline: data prep, codec processing, detector training and evaluation, attribution, ablations.
- Cross-codec results table (A→A, A→B, B→B, B→A, plus reference) with uncertainty.
- Explanation of the main error patterns, with attribution and ablation evidence and random baselines.
- Per-quantizer-level contribution analysis, including held-out speaker/generator results.
- Short written report. Include what the findings imply for a practical pipeline: one codec, several codecs, or codec-independent features. A **negative result is acceptable and informative** (for example maps that do not track codec artifacts, or evidence spread across all levels).

## 5. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Detector learns speaker, content, loudness or sample-rate differences instead of synthesis cues | Speaker- and generator-disjoint splits; identical resampling, segmenting and normalization; conclusions based on unseen sources |
| Codec latents not exportable or incompatible between codecs | Pick RVQ codecs with documented per-level access; fall back to reconstruction-error or spectral features for C5 |
| Quantizer-aware baseline has no public code or checkpoint | Use a simple probe or own lightweight detector; do not claim reproduction |
| Attribution maps look plausible but are unfaithful | Faithfulness tests, random controls, and multiple attribution methods |
| Scope creep into a full benchmark | Two codecs, one detector family, one main dataset; C4 stays a side analysis |

## 6. Suggested order of work

1. Confirm codecs, dataset, licences and checkpoints. Check that per-level codes can be exported and that speaker-/generator-disjoint splits exist.
2. Data pipeline and codec processing with controlled normalization.
3. Detector training and the cross-codec evaluation grid (C5 core).
4. Attribution and ablation analysis of failures (C5 core).
5. Quantizer-level analysis (C4), then the RQ3 link.
6. Report.

Steps 1–4 are the priority. C4 must not block C5.

## 7. Open decisions (confirm with the supervisor)

- Which two codecs, and the bitrate / number of RVQ levels to use.
- Which dataset, and which detector (own lightweight model vs an existing checkpoint).
- Which attribution methods to compare.
- Evaluation metrics and the report format required for the courses.

## 8. Reading list

**C5**
- [EnCodec: High Fidelity Neural Audio Compression](https://arxiv.org/abs/2210.13438)
- [The Codecfake Dataset and Countermeasures for the Universal Detection of Deepfake Audio](https://arxiv.org/abs/2405.04880)
- [Neural Codec Source Tracing](https://arxiv.org/abs/2501.06514)
- [Unmasking Neural Codecs: Forensic Identification of AI-compressed Speech](https://www.isca-archive.org/interspeech_2024/moussa24_interspeech.html)
- [Neural Audio Codec for Robust Audio Deepfake Detection](https://arxiv.org/abs/2609.39651)
- [Exposing and Mitigating Neural Codec Vulnerabilities in Audio Deepfake Detection](https://arxiv.org/abs/2610.07216)
- [Debugging Tests for Model Explanations](https://arxiv.org/abs/2011.05429)

**C4**
- [Quantizer-Aware Hierarchical Neural Codec Modeling for Speech Deepfake Detection](https://arxiv.org/abs/2603.16914)
- [CodecFake: Enhancing Anti-Spoofing Models Against Deepfake Audios from Codec-Based Speech Synthesis Systems](https://arxiv.org/abs/2406.07237)
- [AntiDeepfake: Post-Trained Foundation Models for Audio Deepfake Detection](https://arxiv.org/abs/2506.21090)
- [Learning Interpretable Features in Audio Latent Spaces via Sparse Autoencoders](https://arxiv.org/abs/2510.23802)
- [AudioSAE](https://arxiv.org/abs/2602.05027)
- [Interpreting and Steering a Text-to-Speech Language Model with Sparse Autoencoders](https://arxiv.org/abs/2606.10029)

**General / explainability**
- [Do Feature Attribution Methods Correctly Attribute Features?](https://arxiv.org/abs/2104.14403)
- [A Fourier Explanation of AI-Music Artifacts](https://arxiv.org/abs/2506.19108)
- [AASIST](https://arxiv.org/abs/2110.01200)
- [Kyutai: Neural Codec Explainer](https://kyutai.org/codec-explainer)

*Links are copied from the proposal. Verify that they resolve before relying on them.*
