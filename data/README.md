# Data

Datasets are not committed. Put raw corpora in `raw/` and codec-processed audio in `processed/`.
Record source, version and licence of each dataset here. Keep speaker, generator and codec metadata for every file.

## VCTK 0.92 (`raw/vctk/`)

- Source: CSTR VCTK Corpus 0.92, https://datashare.ed.ac.uk/handle/10283/3443 (direct download, no registration), `VCTK-Corpus-0.92.zip`, 12 GB.
- Licence: CC-BY-4.0.
- Extracted to `raw/vctk/VCTK-Corpus-0.92/`: `speaker-info.txt`, `txt/`, and the mic1 recordings in `wav48_silence_trimmed/` (44,455 files, 48 kHz FLAC, 6.1 GB). The mic2 recordings were not extracted.
- Speaker p315 is excluded (no transcripts), which leaves 109 speakers.

## Processed VCTK (`processed/vctk/`)

Built by `scripts/prepare_vctk.py --config configs/data/vctk.yaml`. Each mic1 recording exists in three conditions:

| Condition | How it is made |
|---|---|
| `real` | the original recording |
| `encodec_24khz_6kbps` | resampled to 24 kHz, encoded and decoded by EnCodec at 6 kbps (8 levels) |
| `dac_16khz` | resampled to 16 kHz, encoded and decoded by DAC 16 kHz (12 levels) |

All conditions then get the same final step: resample to 16 kHz, trim 10 ms from both edges, normalize loudness to −23 LUFS, and save as 16-bit FLAC. Files in all three conditions have identical lengths.

- `metadata.csv`: one row per file, with utt_id, speaker, gender, accent, split, condition, label, path, n_samples and codes_path.
- `speakers.csv`: the speaker-disjoint split, 87 / 11 / 11 speakers for train / val / test, stratified by gender (seed 0). A copy is committed in the run folder.
- `codes/<codec>/<speaker>/<utt>.npy`: RVQ codes, int16, shaped [levels, frames], for the quantizer-level analysis.

## LibriSpeech test sample (`raw/librispeech_dummy/`)

73 clips from one speaker, taken from `hf-internal-testing/librispeech_asr_dummy` (LibriSpeech, CC-BY-4.0). They are used only by the codec check notebook.
