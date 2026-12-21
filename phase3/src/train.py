"""Fit all families using train and validation, then freeze the benchmark."""

import argparse
import json
import platform

import joblib
import numpy as np
import scipy
import sklearn
import torch
from benchmark_mfcc import fit_candidates, write_rows
from cnn import fit_cnn
from inputs import AUDIO_CONFIG, MODEL_CONFIG, ROOT, SPLIT_FILE, audio_root, digest, load_config
from inputs import read_split, representation

TABLES = ROOT / "reports/tables"
MODELS = ROOT / "models/final"
SELECTION = ROOT / "reports/frozen_selection.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-root", type=type(ROOT))
    args = parser.parse_args()
    cfg = load_config(MODEL_CONFIG)
    spectra = load_config(AUDIO_CONFIG)
    partitions = read_split(cfg)
    audio = audio_root(args.audio_root)
    label_indices = {label: i for i, label in enumerate(cfg["labels"])}
    train, val = partitions["train"], partitions["validation"]
    # Test metadata is used for disjointness checks. Test audio never enters this command.
    print("Extracting training and validation features from verified audio", flush=True)
    train_mfcc, train_mel = representation(train, audio, spectra, [0])
    val_mfcc, val_mel = representation(val, audio, spectra, [0])
    y_train = np.asarray([row["label"] for row in train])
    y_val = np.asarray([row["label"] for row in val])
    search, selected = fit_candidates(cfg, train_mfcc[0], y_train, val_mfcc[0], y_val)
    for name, (record, _, _, _) in selected.items():
        print(f"{name}: validation Macro-F1 {record['macro_f1']:.4f}", flush=True)

    checkpoint, history = fit_cnn(
        train_mel[0], np.asarray([label_indices[y] for y in y_train]),
        val_mel[0], np.asarray([label_indices[y] for y in y_val]), cfg,
    )
    TABLES.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    validation = {}
    for name, (record, estimator, _, _) in selected.items():
        joblib.dump(estimator, MODELS / f"{name}.joblib", compress=3)
        validation[name] = record
    torch.save(checkpoint, MODELS / "logmel_cnn.pt")
    validation["logmel_cnn"] = {
        "model": "logmel_cnn",
        "parameters": {k: checkpoint[k] for k in ("learning_rate", "epoch")},
        "macro_f1": float(checkpoint["validation_macro_f1"]),
        "trainable_parameters": checkpoint["parameters"],
    }

    write_rows(TABLES / "validation_mfcc_search.csv", search)
    write_rows(TABLES / "validation_cnn_history.csv", history)
    write_rows(TABLES / "validation_selected.csv", [
        {"model": name, "parameters": json.dumps(row["parameters"]), "macro_f1": row["macro_f1"]}
        for name, row in validation.items()
    ])
    model_names = [f"{name}.joblib" for name in selected] + ["logmel_cnn.pt"]
    frozen_paths = [AUDIO_CONFIG, MODEL_CONFIG, SPLIT_FILE, *[MODELS / f for f in model_names]]
    frozen = {
        "selection_metric": cfg["selected_metric"],
        "selection_split": "validation",
        "fit_split": "train",
        "validation": validation,
        "eligible_models": list(validation),
        "selected_model": max(validation, key=lambda m: validation[m]["macro_f1"]),
        "sha256": {file.relative_to(ROOT).as_posix(): digest(file) for file in frozen_paths},
        "versions": {
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__, "torch": torch.__version__, "joblib": joblib.__version__,
        },
    }
    SELECTION.write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
    print(f"Frozen validation selection: {frozen['selected_model']}", flush=True)


if __name__ == "__main__":
    main()
