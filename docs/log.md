# Log

One line per artifact, newest first: `YYYY-MM-DD · type · outcome · path`. Types: paper, experiment, train, eval.

2026-12-30 · experiment · Built VCTK dataset: 44,283 utts × real/EnCodec/DAC, 41.2 h each, 87/11/11 speakers; fixed 1-sample EnCodec length mismatch · results/experiments/2026-12-30_prepare-vctk/
2026-12-30 · experiment · Codec check: both codecs run on MPS, quality rises with k; fixed DAC tail-drop and 8-sample lead; EnCodec suppresses noise between words · results/experiments/2026-12-30_codec-check/
2026-12-30 · paper · Debugging Tests: validate attributions with planted cue, weight randomization, rank-correlation; avoid Guided Backprop/LRP · docs/papers/2020_adebayo_debugging-tests.md
2026-12-30 · paper · CodecFake (Wu): VCTK × 15 public codecs, CC-BY, HF, speaker IDs; strong dataset candidate · docs/papers/2024_wu_codecfake-vctk.md
2026-12-30 · paper · Codecfake (Xie): 7 retrained codecs, CC BY-NC-ND, no speaker split; baselines + checkpoints only · docs/papers/2024_xie_codecfake.md
2026-12-30 · paper · EnCodec: 75 Hz, 1024-entry RVQ, bitrate = #levels, prefix decoding in-distribution · docs/papers/2022_defossez_encodec.md
2026-12-30 · paper · Kyutai codec explainer: RVQ mechanics; Mimi level 1 = semantic · docs/papers/2025_volhejn_kyutai-codec-explainer.md
