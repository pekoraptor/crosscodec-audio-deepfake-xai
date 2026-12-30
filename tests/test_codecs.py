import pytest
import torch

from crosscodec_xai.codecs import CODECS, Codec


def _harmonic(sr: int, seconds: float = 2.0) -> torch.Tensor:
    t = torch.arange(int(sr * seconds)) / sr
    f0 = 120 + 40 * torch.sin(2 * torch.pi * 0.5 * t)
    phase = 2 * torch.pi * torch.cumsum(f0, 0) / sr
    return 0.2 * sum(torch.sin(k * phase) / k for k in range(1, 15))


@pytest.mark.parametrize("name", list(CODECS))
def test_codes_shape_and_prefix_decoding(name):
    codec = Codec.load(name)
    wav = _harmonic(codec.sample_rate)
    codes = codec.encode(wav)
    assert codes.shape[0] == codec.n_levels
    assert abs(codes.shape[1] - wav.numel() / codec.sample_rate * codec.frame_rate) <= 2

    def err(k):
        return (codec.decode(codes, k, length=wav.numel()) - wav).pow(2).mean().item()

    errors = [err(k) for k in (1, codec.n_levels // 2, codec.n_levels)]
    assert errors[0] > errors[1] > errors[2], errors
    y, _ = codec.resynthesize(wav)
    assert y.numel() == wav.numel()


@pytest.mark.parametrize("name", list(CODECS))
@pytest.mark.parametrize("trim", [0, 1, 157])
def test_resynthesis_is_aligned_and_keeps_the_tail(name, trim):
    codec = Codec.load(name)
    wav = _harmonic(codec.sample_rate)
    wav = wav[: wav.numel() - trim]
    y, _ = codec.resynthesize(wav)

    def corr(lag):
        a, b = (y[lag:], wav[: wav.numel() - lag]) if lag >= 0 else (y[:lag], wav[-lag:])
        return (a * b).sum().item()

    assert max(range(-20, 21), key=corr) == 0
    tail = codec.sample_rate // 100  # last 10 ms
    assert y[-tail:].abs().max() > 0.1 * wav[-tail:].abs().max()
