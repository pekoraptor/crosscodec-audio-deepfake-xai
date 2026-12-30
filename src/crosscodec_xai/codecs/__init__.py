"""Neural audio codec wrappers with per-level RVQ access.

Both codecs are loaded through Hugging Face ``transformers``. The ``descript-audio-codec``
package does not import with torch >= 2.16 (it uses the removed ``torch.jit.script``).

Two fixes make the ``transformers`` DAC match the original package (checked in tests/test_codecs.py):
- The input is right-padded to a whole number of frames before encoding. Otherwise the last partial
  frame is dropped and the decoded audio ends early.
- The decoded audio leads the input by ``DAC_DECODER_LEAD`` samples, so it is shifted back.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

CODECS = {
    # name: (hf model id, encode kwargs, number of RVQ levels used)
    "encodec_24khz_6kbps": ("facebook/encodec_24khz", {"bandwidth": 6.0}, 8),
    "dac_16khz": ("descript/dac_16khz", {}, 12),
}

DAC_DECODER_LEAD = 8  # samples; measured, constant across input lengths


def default_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


@dataclass
class Codec:
    """Encode audio to RVQ codes [n_levels, frames] and decode from the first k levels."""

    name: str
    model: torch.nn.Module
    encode_kwargs: dict
    n_levels: int
    device: str

    @classmethod
    def load(cls, name: str, device: str | None = None) -> "Codec":
        from transformers import DacModel, EncodecModel

        model_id, kwargs, n_levels = CODECS[name]
        model_cls = EncodecModel if "encodec" in model_id else DacModel
        device = device or default_device()
        model = model_cls.from_pretrained(model_id).to(device).eval()
        return cls(name, model, kwargs, n_levels, device)

    @property
    def is_encodec(self) -> bool:
        return self.model.__class__.__name__ == "EncodecModel"

    @property
    def sample_rate(self) -> int:
        return self.model.config.sampling_rate

    @property
    def frame_rate(self) -> float:
        return self.model.config.frame_rate

    @property
    def hop_length(self) -> int:
        """Audio samples per code frame."""
        return round(self.sample_rate / self.frame_rate)

    @torch.no_grad()
    def encode(self, wav: torch.Tensor) -> torch.Tensor:
        """wav: [samples] mono at ``self.sample_rate``. Returns codes [n_levels, frames] (int64, CPU)."""
        x = wav.reshape(1, 1, -1).to(self.device, torch.float32)
        x = torch.nn.functional.pad(x, (0, -x.shape[-1] % self.hop_length))
        enc = self.model.encode(x, **self.encode_kwargs)
        codes = enc.audio_codes
        if self.is_encodec:  # [chunks=1, batch, n_q, frames]
            if getattr(enc, "audio_scales", [None])[0] is not None:
                raise RuntimeError("Expected no per-chunk scales for the 24 kHz EnCodec model.")
            codes = codes[0]
        return codes[0].cpu()

    @torch.no_grad()
    def decode(self, codes: torch.Tensor, n_levels: int | None = None, length: int | None = None) -> torch.Tensor:
        """Decode from the first ``n_levels`` levels (all if None). Returns [samples] float32 on CPU,
        cropped or zero-padded to ``length`` if given."""
        k = n_levels or codes.shape[0]
        c = codes[:k].unsqueeze(0).to(self.device)
        if self.is_encodec:
            y = self.model.decode(c.unsqueeze(0), [None]).audio_values
        else:
            z = self.model.quantizer.from_codes(c)[0]
            y = self.model.decoder(z)
            y = torch.nn.functional.pad(y, (DAC_DECODER_LEAD, 0))
        y = y.reshape(-1).float().cpu()
        if length is not None:
            y = y[:length] if y.numel() >= length else torch.nn.functional.pad(y, (0, length - y.numel()))
        return y

    def resynthesize(self, wav: torch.Tensor, n_levels: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode then decode; output has the same length as the input. Returns (audio, codes)."""
        codes = self.encode(wav)
        return self.decode(codes, n_levels, length=wav.numel()), codes
