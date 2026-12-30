# Build the local VCTK dataset (real, EnCodec, DAC)

**Question.** Produce the C5/C4 dataset: every VCTK mic1 recording in three conditions (real, EnCodec 24 kHz at 6 kbps, DAC 16 kHz), normalized identically, with speaker-disjoint splits and per-level RVQ codes.

**Setup.**
- `scripts/prepare_vctk.py --config configs/data/vctk.yaml` (copied here as `config.yaml`), on the M4 Pro with MPS.
- The final commit is `b7bde18`. The first pass ran at `e4dce74`, and the second pass regenerated the EnCodec files whose length was off (see below).
- Split seed 0. The split is in `speakers.csv` here.
- Processing and outputs are documented in `data/README.md`.

**Results.**

| Split | Speakers (F / M) | Utterances per condition |
|---|---|---|
| train | 87 (51 / 36) | 35,290 |
| val | 11 (6 / 5) | 4,415 |
| test | 11 (6 / 5) | 4,578 |

- 44,283 utterances × 3 conditions = 132,849 files, 41.2 h per condition, 7.0 GB including 0.5 GB of codes. The first pass took 2 h 41 min.
- Sanity checks on 300 random utterances (all conditions):
  - Loudness is −23.0 LUFS, with an SD of 0.06–0.07 dB in every condition.
  - Lengths are identical across conditions for all utterances, and no speaker is in more than one split.
  - The last 20 ms have the same level in all conditions (about −47 dB), so there is no digital silence at the ends.
  - Codes are 8 × 75 Hz (EnCodec) and 12 × 50 Hz (DAC).

| Condition | First 20 ms (dB) | Noise floor, 10th-pct frame energy (dB) | Peak |
|---|---|---|---|
| real | −47.7 | −50.3 | 0.53 |
| EnCodec | −49.6 | −51.1 | 0.58 |
| DAC | −47.3 | −50.2 | 0.54 |

**Issue found and fixed.** EnCodec audio is resampled 48 → 24 → 16 kHz, while real audio goes 48 → 16 kHz. For 7,127 utterances (16%) the EnCodec version came out one sample longer. Codec outputs are now cropped to the real length before trimming and normalization. The affected files were regenerated, and the change is covered by `tests/test_data.py`.

**Takeaway.** The dataset is ready for detector training. The non-codec differences between conditions are small, but not zero: EnCodec is about 1–2 dB quieter in pauses and at the start of clips, and has slightly higher peaks. This is the "too-clean silence" cue from the codec check, and the attribution analysis should test whether the detector relies on it.
