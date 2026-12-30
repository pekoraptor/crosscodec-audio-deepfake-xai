# The Codecfake Dataset and Countermeasures for the Universal Detection of Deepfake Audio (Xie et al., 2024, arXiv v3)
Link: https://arxiv.org/abs/2405.04880

## In one sentence
A large (~1.06 M files) bilingual (VCTK English, AISHELL-3 Mandarin) dataset of codec-resynthesized speech from 7 codecs, plus a co-training method (CSAM, sharpness-aware minimization) that makes a W2V2-AASIST detector generalize across codec and vocoder fakes.

## What I found interesting
- Detectors trained on older AI voices miss codec fakes almost completely.
- EnCodec fakes are harder to spot at higher bitrates, so the evidence seems to be in what the missing levels fail to add back.
- A strong detector still works on an unseen codec. The failure may only show up with a small detector like ours.
- Nobody explains why. That's our gap.

## Relevance to this project
- Confirms the C5 premise and supplies baseline numbers.
- **Probably not our main dataset.**
  - The licence is CC BY-NC-ND 4.0, and no-derivatives sits awkwardly with re-processing.
  - No speaker-disjoint split is documented, and per-file speaker metadata is unclear (label.zip not inspected).
  - It is split across 6 Zenodo records, and part 1 alone is 32 GB.

## Methods, data, code or checkpoints we could reuse
- Pretrained checkpoints in the GitHub repo, `pretrained_model/` (Mel-LCNN, W2V2-LCNN, W2V2-AASIST; vocoder-, codec- and co-trained). These could serve as an "existing detector" comparison. Not yet checked whether the files are real or Git LFS pointers.
- github.com/xieyuankun/Codecfake has the training code, with hardcoded paths. Code licence unchecked.
- Zenodo, e.g. record 13838106, marked open with no request step. Other records unchecked.

## Doubts and open questions
- Their codecs were *retrained* on LibriTTS, not the public checkpoints, so their "EnCodec" is not `facebook/encodec_24khz`.
- The detector downsamples everything to 16 kHz and 4 s. That is a normalization choice worth copying.
