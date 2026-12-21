"""Verify the frozen clip inventory and derive features from official WAVs."""

import csv
import hashlib
import json
from pathlib import Path, PurePosixPath

import numpy as np

from audio_features import extract_features, mel_filterbank, prepare_signal, read_audio

ROOT = Path(__file__).resolve().parents[1]
SPLIT_FILE = ROOT / "data/split_manifest.csv"
AUDIO_CONFIG = ROOT / "configs/audio.json"
MODEL_CONFIG = ROOT / "configs/phase3.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_config(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_split(config):
    with SPLIT_FILE.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        path = PurePosixPath(row["path"])
        if (
            len(path.parts) != 2 or path.parts[0] != row["label"]
            or row["label"] not in config["labels"] or path.suffix != ".wav"
            or not row["speaker_id"] or row["low_energy"] not in {"True", "False"}
            or row["split"] not in config["expected_clips"]
        ):
            raise ValueError(f"Invalid manifest row: {row['path']}")
    if len({r["path"] for r in rows}) != len(rows) or len({r["pcm_sha256"] for r in rows}) != len(rows):
        raise ValueError("Duplicate paths or PCM identities in the retained manifest")
    partitions = {key: [r for r in rows if r["split"] == key] for key in config["expected_clips"]}
    speaker_splits = {}
    for split, clips in partitions.items():
        ids = {r["speaker_id"] for r in clips}
        if len(clips) != config["expected_clips"][split] or len(ids) != config["expected_speakers"][split]:
            raise ValueError(f"Unexpected clip or speaker count in {split}")
        if ids.intersection(speaker_splits):
            raise ValueError("A speaker ID spans partitions")
        speaker_splits.update(dict.fromkeys(ids, split))
    return partitions


def audio_root(override):
    paths = [override] if override else [
        ROOT.parent / "data/raw/mini_speech_commands",
        ROOT / "data/raw/mini_speech_commands",
    ]
    for path in paths:
        if path.is_dir() and (path / "down").is_dir():
            return path.resolve()
    raise FileNotFoundError("Run src/download_data.py or provide --audio-root with the WAV directory")


def representation(rows, audio, config, gains):
    """Derive MFCC summaries and full log-mel sequences for each fixed gain."""
    n_frames = 1 + (config["target_samples"] - config["window_samples"]) // config["hop_samples"]
    bank = mel_filterbank(config)
    mfcc = np.empty((len(gains), len(rows), 4 * config["n_mfcc"]), dtype=np.float64)
    mel = np.empty((len(gains), len(rows), n_frames, config["n_mels"]), dtype=np.float32)
    multipliers = [10.0 ** (gain / 20) for gain in gains]
    for i, row in enumerate(rows):
        waveform, rate = read_audio(audio / row["path"], row["file_sha256"])
        duration = len(waveform) / rate
        for g, multiplier in enumerate(multipliers):
            prepared, _ = prepare_signal(waveform * multiplier, rate, config)
            summary, detail = extract_features(prepared, duration, config, bank)
            mfcc[g, i] = summary[:mfcc.shape[-1]]
            mel[g, i] = detail["logmel"]
    return mfcc, mel
