# High Fidelity Neural Audio Compression (EnCodec; Défossez, Copet, Synnaeve, Adi; TMLR 2023, arXiv 2022)
Link: https://arxiv.org/abs/2210.13438

## In one sentence
Meta's streaming neural audio codec: a convolutional and LSTM encoder and decoder, RVQ with codebooks of 1024 entries, trained with multi-scale STFT adversarial losses, at 1.5–24 kbps.

## What I found interesting
- Bitrate is just how many levels you use: 6 kbps means 8 levels.
- It's trained to work with only the first few levels, so "use only the first k levels" is a fair test.
- It's trained to sound right on spectrograms, so whatever artifacts are left are probably subtle.

## Relevance to this project
- The most likely codec A: open, well documented, and with per-level access by design.
- C4: the natural ablation grid is k ∈ {2, 4, 8, 16, 32} levels at 24 kHz.
- Codecfake (Xie et al.) found that higher EnCodec bitrates are harder to detect. Bitrate should therefore be fixed and reported, and possibly varied as the C4 stability check.

## Methods, data, code or checkpoints we could reuse
- github.com/facebookresearch/encodec, and `facebook/encodec_24khz` in Hugging Face `transformers`. Code and weight licences are **not yet verified**; I recall MIT code and CC-BY-NC weights, which is fine for coursework.
- Per-level code extraction: `model.encode()` returns codes shaped [B, n_q, T]. Not yet verified hands-on.

## Doubts and open questions
- Which bandwidth to use? 6 kbps (8 levels) matches what CodecFake and Codecfake use, so it is the likely default.
- The 24 kHz model is mono and our data is speech, so use the 24 kHz model, not the 48 kHz one.
