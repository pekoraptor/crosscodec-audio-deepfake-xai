# Neural audio codecs: how to get audio into LLMs (Václav Volhejn, Kyutai blog, 2025)
Link: https://kyutai.org/codec-explainer

## In one sentence
A tutorial on how neural audio codecs turn audio into discrete tokens: encoder, residual vector quantization (RVQ), decoder. It builds a toy codec and then explains Mimi.

## What I found interesting
- Each codec level fixes what the previous levels got wrong. More levels means better sound.
- In Mimi, level 1 holds the words and the other levels hold the voice. Swap the later levels and you get the same sentence in a different voice.
- The codec is trained to work with fewer levels, so testing with only the first few is fair.

## Relevance to this project
- Background for C4 (RQ2): what the quantizer levels mean.
- Mimi as a candidate second codec: 24 kHz, 12.5 Hz frame rate, 32 levels, about 1.1 kbps. If we pick it, the level-1 semantic split gives C4 a ready-made hypothesis: synthesis evidence should *not* live in level 1, because level 1 carries only content.
- Says nothing about detection. Don't cite it for detection claims.

## Methods, data, code or checkpoints we could reuse
- `kyutai/mimi` on Hugging Face: CC-BY-4.0, no gating seen (download not yet tested). Also supported in `transformers`, to be verified.
- github.com/kyutai-labs/nanoGPTaudio: toy codec code and notebooks. It has hardcoded paths and its licence is unchecked. Only useful for learning.

## Doubts and open questions
- Mimi's frame rate (12.5 Hz) is very different from EnCodec's (75 Hz), so per-level comparisons across codecs need care.
- The Mimi model card says it was "trained to produce only one voice". Does that affect resynthesis of many speakers? Verify by listening before choosing it.
