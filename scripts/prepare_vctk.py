"""Build the local VCTK dataset: real audio plus resynthesis through each codec.

Every condition gets the same final step (resample to 16 kHz, then loudness-normalize to -23 LUFS)
and is saved as 16-bit FLAC. RVQ codes are saved as int16 .npy for the quantizer-level analysis.
Resumable: existing outputs are skipped.

Usage: python scripts/prepare_vctk.py --config configs/data/vctk.yaml
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import yaml
from tqdm import tqdm

from crosscodec_xai.codecs import Codec
from crosscodec_xai.data import audio, vctk

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/data/vctk.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load((REPO / args.config).read_text())

    root, out = REPO / cfg["vctk_root"], REPO / cfg["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    speakers = vctk.read_speakers(root)
    speakers = speakers[~speakers["speaker"].isin(cfg["exclude_speakers"])]
    speakers = vctk.speaker_splits(speakers, cfg["split_fractions"], cfg["split_seed"])
    utts = vctk.index_utterances(root).merge(speakers, on="speaker")
    if cfg.get("limit_utterances"):
        utts = utts.groupby("split", group_keys=False).head(cfg["limit_utterances"])

    codecs = [Codec.load(name) for name in cfg["codecs"]]
    rows, t0 = [], time.time()
    for u in tqdm(utts.itertuples(), total=len(utts)):
        targets = {"real": out / "real" / u.speaker / f"{u.utt_id}.flac"}
        targets |= {c.name: out / c.name / u.speaker / f"{u.utt_id}.flac" for c in codecs}
        codes_paths = {c.name: out / "codes" / c.name / u.speaker / f"{u.utt_id}.npy" for c in codecs}

        todo = [k for k, p in targets.items() if not p.exists()] + [k for k, p in codes_paths.items() if not p.exists()]
        if todo:
            wav, sr = audio.load_mono(root / u.path)
            length16 = audio.resample(wav, sr, audio.TARGET_SR).numel()
            if not targets["real"].exists():
                _save(targets["real"], audio.to_detector_input(wav, sr))
            for c in codecs:
                if targets[c.name].exists() and codes_paths[c.name].exists():
                    continue
                y, codes = c.resynthesize(audio.resample(wav, sr, c.sample_rate))
                _save(targets[c.name], audio.to_detector_input(y, c.sample_rate, length16))
                codes_paths[c.name].parent.mkdir(parents=True, exist_ok=True)
                np.save(codes_paths[c.name], codes.numpy().astype(np.int16))

        for cond, path in targets.items():
            rows.append({
                "utt_id": u.utt_id, "speaker": u.speaker, "gender": u.gender, "accent": u.accent, "split": u.split,
                "condition": cond, "label": "real" if cond == "real" else "fake",
                "path": str(path.relative_to(out)), "n_samples": sf.info(str(path)).frames,
                "codes_path": str(codes_paths[cond].relative_to(out)) if cond in codes_paths else "",
            })

    meta = pd.DataFrame(rows)
    meta.to_csv(out / "metadata.csv", index=False)
    speakers.to_csv(out / "speakers.csv", index=False)
    _write_run(cfg, args.config, meta, speakers, time.time() - t0)


def _save(path: Path, wav: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    audio.save(path, wav)


def _write_run(cfg, config_path, meta, speakers, seconds) -> None:
    name = "prepare-vctk" if not cfg.get("limit_utterances") else "prepare-vctk-test"
    run = REPO / "results" / "experiments" / f"{date.today()}_{name}"
    run.mkdir(parents=True, exist_ok=True)
    shutil.copy(REPO / config_path, run / "config.yaml")
    speakers.to_csv(run / "speakers.csv", index=False)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=REPO).stdout.strip()
    counts = meta.groupby(["split", "condition"]).size().unstack()
    hours = meta.groupby("condition")["n_samples"].sum() / audio.TARGET_SR / 3600
    metrics = {
        "n_speakers": speakers.groupby("split").size().to_dict(),
        "n_speakers_by_gender": speakers.groupby(["split", "gender"]).size().unstack().to_dict(orient="index"),
        "n_files": counts.to_dict(orient="index"),
        "hours_per_condition": hours.round(2).to_dict(),
        "wall_clock_minutes_this_run": round(seconds / 60, 1),
        "git_commit": commit,
    }
    (run / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
