# Codec check: EnCodec 24 kHz and DAC 16 kHz

**Question.** Do both codecs run on the M4 Pro, expose per-level RVQ codes, and decode sensibly from only the first k levels? How fast are they?

**Setup.**
- Notebook `notebooks/01_codec_check.ipynb`, torch 2.16 on MPS, models from Hugging Face `transformers`.
- Clips: 4 utterances of 4–10 s (one speaker), plus 20 for timing, from `hf-internal-testing/librispeech_asr_dummy` (LibriSpeech, 16 kHz). VCTK was still downloading. Because the input is 16 kHz, EnCodec gets upsampled audio with no content above 8 kHz.
- Quality is measured on the common detector input (16 kHz, −23 LUFS, 10 ms edges trimmed) as log-mel L1 distance and SNR against the original.
- Seed 0. Git commit: see `metrics.json` of the next run (code not yet committed at the time of this run).

**Results.**

| | EnCodec 24 kHz, 6 kbps | DAC 16 kHz |
|---|---|---|
| Levels, frame rate | 8, 75 Hz | 12, 50 Hz |
| Log-mel L1, k = 1 / all levels | 1.53 / 0.89 | 2.06 / 0.50 |
| SNR, k = 1 / all levels | 2.1 / 6.6 dB | −0.5 / 9.4 dB |
| Real-time factor (MPS) | 0.015 (9 min per 10 h of audio) | 0.046 (27 min per 10 h) |

- Quality rises steadily with k for both codecs (`figures/prefix_decoding_quality.png`), so decoding from the first k levels behaves as expected.
- Level 1 has the lowest code entropy for both codecs (6.5 and 7.2 bits vs about 7.4 and 8.3 for later levels), so each later level uses more of its codebook than level 1 does.
- Full VCTK (about 44 k utterances, roughly 40 h, to be measured in the dataset run) should take about 0.6 h through EnCodec and 2 h through DAC.

**Bugs found and fixed** (in `src/crosscodec_xai/codecs`, covered by `tests/test_codecs.py`):
- The `transformers` DAC drops the last partial frame (up to 20 ms). Zero-padding back to the input length left digital silence at the end of every fake, an obvious shortcut for a detector. Fixed by padding the input to a whole number of frames before encoding.
- DAC output leads the input by a constant 8 samples, which made the SNR about 0 dB. Fixed by shifting the output back. The resulting 0.5 ms of zeros at the start is removed by trimming 10 ms from both edges of *every* condition.
- The official `descript-audio-codec` package does not import with torch 2.16, so it is not used.

**Takeaway.** Both codecs work on the Mac, give per-level codes, and degrade gracefully with fewer levels, so the C4 design is feasible. The spectrograms (`figures/spectrograms.png`) show a first cue hypothesis: EnCodec strongly suppresses the background noise between words, while DAC keeps the noise floor. A detector trained on EnCodec may learn "silence too clean", which would not transfer to DAC. That is worth checking in the attribution analysis.

**Licences.** DAC code and weights: MIT. EnCodec code: MIT. Neither its repo nor its Hugging Face card gives the weights a separate licence. No download needs approval.
