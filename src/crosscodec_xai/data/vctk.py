"""VCTK 0.92 indexing and speaker-disjoint splits."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

MIC = "mic1"


def read_speakers(root: Path) -> pd.DataFrame:
    """Parse speaker-info.txt into columns speaker, age, gender, accent."""
    rows = []
    for line in (root / "speaker-info.txt").read_text().splitlines()[1:]:
        parts = line.split()
        if len(parts) < 4:
            continue
        spk = parts[0] if parts[0].startswith(("p", "s")) else f"p{parts[0]}"
        rows.append({"speaker": spk, "age": int(parts[1]), "gender": parts[2], "accent": parts[3]})
    return pd.DataFrame(rows)


def index_utterances(root: Path) -> pd.DataFrame:
    """One row per mic1 recording: utt_id, speaker, path (relative to root)."""
    pattern = re.compile(rf"^(?P<spk>[ps]\d+)_(?P<num>\d+)_{MIC}\.flac$")
    rows = []
    for path in sorted((root / "wav48_silence_trimmed").glob(f"*/*_{MIC}.flac")):
        m = pattern.match(path.name)
        if m:
            rows.append({"utt_id": f"{m['spk']}_{m['num']}", "speaker": m["spk"], "path": str(path.relative_to(root))})
    return pd.DataFrame(rows)


def speaker_splits(speakers: pd.DataFrame, fractions=(0.8, 0.1, 0.1), seed: int = 0) -> pd.DataFrame:
    """Assign each speaker to train/val/test, stratified by gender so every split is balanced."""
    rng = np.random.default_rng(seed)
    out = []
    for _, group in speakers.groupby("gender", sort=True):
        spk = group["speaker"].to_numpy().copy()
        rng.shuffle(spk)
        n_val = max(1, round(len(spk) * fractions[1]))
        n_test = max(1, round(len(spk) * fractions[2]))
        labels = ["test"] * n_test + ["val"] * n_val + ["train"] * (len(spk) - n_val - n_test)
        out += list(zip(spk, labels))
    split = pd.DataFrame(out, columns=["speaker", "split"])
    return speakers.merge(split, on="speaker").sort_values("speaker").reset_index(drop=True)
