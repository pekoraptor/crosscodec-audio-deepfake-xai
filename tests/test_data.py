import pandas as pd
import torch

from crosscodec_xai.data import audio, vctk


def test_speaker_splits_are_disjoint_and_balanced():
    speakers = pd.DataFrame({"speaker": [f"p{i}" for i in range(100)], "gender": ["F", "M"] * 50})
    s = vctk.speaker_splits(speakers, seed=0)
    assert s["speaker"].is_unique
    assert set(s["split"]) == {"train", "val", "test"}
    for split in ("val", "test"):
        assert s[s.split == split].gender.value_counts().min() >= 4
    assert s.equals(vctk.speaker_splits(speakers, seed=0))


def test_loudness_normalize_hits_target():
    import pyloudnorm

    t = torch.arange(audio.TARGET_SR * 3) / audio.TARGET_SR
    wav = 0.01 * torch.sin(2 * torch.pi * 440 * t)
    y = audio.loudness_normalize(wav, audio.TARGET_SR)
    lufs = pyloudnorm.Meter(audio.TARGET_SR).integrated_loudness(y.double().numpy())
    assert abs(lufs - audio.TARGET_LUFS) < 0.5
