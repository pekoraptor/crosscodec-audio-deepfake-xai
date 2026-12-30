# Debugging Tests for Model Explanations (Adebayo, Muelly, Liccardi, Kim; NeurIPS 2020)
Link: https://arxiv.org/abs/2011.05429

## In one sentence
Tests whether feature attribution methods can reveal three kinds of model bugs (spurious training correlations, broken or randomized weights, out-of-distribution inputs) and whether humans use attributions to catch them.

## What I found interesting
- Heatmaps can catch an obvious shortcut the model learned, like a fixed background.
- Some methods (Guided Backprop, LRP) barely change even when the model is broken. Don't trust them.
- Two heatmaps can look alike and still disagree on what matters most. Compare their rankings, not their looks.

## Relevance to this project
The faithfulness protocol for C5 step 5. Checks to adopt:
1. **Planted cue.** Inject a known artifact correlated with "fake" (for example a band-limit or a tone) into a training subset. Check that attributions find it, scored by IoU or rank correlation against the known mask, with random maps as the baseline. This validates the attribution methods *before* we trust them on real codec cues.
2. **Cascading weight randomization.** Maps must change when weights are randomized.
3. **Cross-codec map comparison.** Compare maps with Spearman rank correlation, not visual similarity.
4. **Baseline sensitivity for Integrated Gradients** (silence vs minimum-dB spectrogram).
5. **Ablation as the final check.** Remove the highlighted regions and measure the score drop against removing random regions.

## Methods, data, code or checkpoints we could reuse
- Methodology only. Captum (PyTorch) implements IG, Grad-CAM, SHAP-style methods and noise tunnels, and works on CPU. Not yet tested on MPS.

## Doubts and open questions
- Per-method results for IG and Gradient under randomization are in a figure that wasn't read. Check the PDF before claiming which methods pass.
- Only the standard supervised setup on images was studied. Audio spectrograms differ: the frequency axis is not translation-invariant.
