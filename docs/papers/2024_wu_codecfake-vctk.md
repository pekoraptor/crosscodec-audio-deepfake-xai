# CodecFake: Enhancing Anti-Spoofing Models Against Deepfake Audios from Codec-Based Speech Synthesis Systems (Wu, Tseng, Lee; Interspeech 2024)
Link: https://arxiv.org/abs/2406.07237 · project: https://codecfake.github.io/

## In one sentence
VCTK resynthesized through 15 *public* pretrained codec checkpoints from 6 families (SpeechTokenizer, AcademiCodec, AudioDec, DAC, EnCodec, FunCodec). An AASIST-L detector is trained on each subset and tested on the others and on VALL-E fakes.

## What I found interesting
- It's the same recipe we're using: VCTK run through public codecs, with every file labelled by speaker and codec.
- A detector trained on one codec often fails badly on another. The paper shows this but doesn't explain it.
- Training on SpeechTokenizer generalizes best, probably because its first level holds only the words.

## Relevance to this project
- **Strong candidate for our main dataset.**
  - CC-BY-4.0 licence.
  - Open on Hugging Face.
  - Per-file `speaker_id` and `codec_name`.
  - A speaker-disjoint split defined in the paper: val p226/p229, test p227/p228, train the rest.
- Weakness: the test split has only 2 speakers, so confidence intervals will be wide. We might define our own speaker-disjoint split with more test speakers.
- "Generator-disjoint" here can only mean codec-disjoint. There are no TTS generators apart from the VALL-E eval set.

## Methods, data, code or checkpoints we could reuse
- `rogertseng/CodecFake` (parquet, 102 GB) and `rogertseng/CodecFake_wavs` (WAV, 79 GB). No gating seen. We only need 2 codec subsets plus the real ones, so we must check whether a single subset can be downloaded on its own.
- github.com/roger-tseng/CodecDetect: training code. Licence unchecked, and no released checkpoints found.
- Fallback that avoids the big download: VCTK itself (CC-BY-4.0, ~11 GB), resynthesized locally with EnCodec and DAC. It is the same recipe, gives us full control over normalization, and is feasible on the M4.

## Doubts and open questions
- The HF viewer shows 109 speakers vs 107 in the paper, and one split only. Derive the splits from `speaker_id` ourselves.
- Each codec outputs audio at its native sample rate (16/24/44.1 kHz). This is exactly the normalization trap, so resample everything to one rate.
- Fig. 2 values could not be extracted as text. Read them from the PDF.
