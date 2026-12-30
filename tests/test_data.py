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


def test_detector_input_length_matches_across_resampling_paths():
    for n in (48_000 * 3 + 7, 48_000 * 2 + 1, 99_999):
        wav = torch.randn(n) * 0.1
        real = audio.to_detector_input(wav, 48_000)
        via24 = audio.resample(wav, 48_000, 24_000)
        fake = audio.to_detector_input(via24, 24_000, length=audio.resample(wav, 48_000, audio.TARGET_SR).numel())
        assert fake.numel() == real.numel()
