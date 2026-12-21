"""Score the four frozen models once on the registered speaker-held-out test."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.metrics import confusion_matrix

from benchmark_mfcc import interval, measurements, score, speaker_bootstrap, write_rows
from cnn import LogMelCNN, infer, normalize
from inputs import AUDIO_CONFIG, MODEL_CONFIG, ROOT, audio_root, digest, load_config
from inputs import read_split, representation
from train import MODELS, SELECTION, TABLES


def verify_selection():
    selection = load_config(SELECTION)
    config = load_config(MODEL_CONFIG)
    if (selection["fit_split"], selection["selection_split"], selection["selection_metric"]) != (
        "train", "validation", config["selected_metric"]
    ):
        raise ValueError("Expected training-only fitting and validation-based selection")
    validation = selection["validation"]
    if (set(selection["eligible_models"]) != set(validation)
            or selection["selected_model"] != max(validation, key=lambda model: validation[model]["macro_f1"])):
        raise ValueError("Selected model is inconsistent with the validation scores")
    for path, checksum in selection["sha256"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"Frozen input or model changed: {path}")
    return selection


def extract_examples(rows, predictions, matrix, labels):
    mistakes = matrix.copy()
    np.fill_diagonal(mistakes, 0)
    order = np.argsort(-mistakes, axis=None, kind="stable")
    examples = []
    for index in order:
        i, j = np.unravel_index(index, mistakes.shape)
        if mistakes[i, j] == 0:
            break
        matching = [r for r, p in zip(rows, predictions, strict=True)
                    if r["label"] == labels[i] and p == labels[j]]
        example = min(matching, key=lambda row: row["path"])
        examples.append({
            "true_label": labels[i], "predicted_label": labels[j],
            "failures_in_pair": int(mistakes[i, j]), "illustrative_path": example["path"],
            "low_energy_flag": example["low_energy"],
        })
        if len(examples) == 5:
            break
    return examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-root", type=Path)
    args = parser.parse_args()
    selected = verify_selection()
    cfg = load_config(MODEL_CONFIG)
    spectra = load_config(AUDIO_CONFIG)
    test = read_split(cfg)["test"]
    labels = cfg["labels"]
    gains = cfg["evaluation_gain_db"]
    if gains[0] != 0 or any(gain > 0 for gain in gains):
        raise ValueError("Use the original recordings followed by attenuation conditions")
    true = np.asarray([row["label"] for row in test])
    speakers = [row["speaker_id"] for row in test]
    n_speakers = len(set(speakers))
    draws = np.random.default_rng(cfg["seed"]).integers(
        n_speakers, size=(cfg["bootstrap_repeats"], n_speakers)
    )
    print("Recomputing features from matched test clips at the registered gains", flush=True)
    mfcc, mel = representation(test, audio_root(args.audio_root), spectra, gains)
    torch.set_num_threads(cfg["cnn"]["cpu_threads"])
    checkpoint = torch.load(MODELS / "logmel_cnn.pt", map_location="cpu", weights_only=True)
    cnn = LogMelCNN(cfg["cnn"], len(labels))
    cnn.load_state_dict(checkpoint["state_dict"])
    classical = {name: joblib.load(MODELS / f"{name}.joblib") for name in selected["eligible_models"]
                 if name != "logmel_cnn"}

    rows_metrics = []
    rows_classes = []
    rows_confusion = []
    rows_predictions = []
    rows_subgroups = []
    matrices = {}
    boot = {}
    errors = None
    for g, gain in enumerate(gains):
        predictions = {name: estimator.predict(mfcc[g]) for name, estimator in classical.items()}
        encoded = infer(
            cnn, normalize(mel[g], checkpoint["mean"].numpy(), checkpoint["scale"].numpy()),
            cfg["cnn"]["batch_size"],
        )
        predictions["logmel_cnn"] = np.asarray(labels)[encoded]
        for i, row in enumerate(test):
            rows_predictions.append({
                "gain_db": gain, "path": row["path"], "speaker_id": row["speaker_id"],
                "true_label": row["label"], "low_energy": row["low_energy"],
                **{name: y[i] for name, y in predictions.items()},
            })
        for name, y in predictions.items():
            cm = confusion_matrix(true, y, labels=labels)
            metrics = score(cm)
            sample = speaker_bootstrap(true, y, speakers, labels, draws)
            boot[name, gain] = sample
            matrices[name, gain] = cm
            low, high = interval(sample)
            rows_metrics.append({
                "model": name, "gain_db": gain, "clips": len(test), "speakers": n_speakers,
                **metrics, "macro_f1_ci_low": low, "macro_f1_ci_high": high,
            })
            precision, recall, f1 = measurements(cm)
            for i, label in enumerate(labels):
                rows_classes.append({
                    "model": name, "gain_db": gain, "label": label,
                    "support": int(cm[i].sum()), "correct": int(cm[i, i]),
                    "precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]),
                })
                for j, predicted_label in enumerate(labels):
                    rows_confusion.append({
                        "model": name, "gain_db": gain, "true_label": label,
                        "predicted_label": predicted_label, "count": int(cm[i, j]),
                    })
            if gain != 0:
                continue
            low_energy = np.array([row["low_energy"] == "True" for row in test])
            for group, mask in (("low_energy", low_energy), ("other", ~low_energy)):
                hits = int(np.sum(y[mask] == true[mask]))
                rows_subgroups.append({
                    "model": name, "group": group, "clips": int(mask.sum()),
                    "speakers": len({speaker for speaker, include in zip(speakers, mask) if include}),
                    "correct": hits, "accuracy": float(hits / mask.sum()) if mask.any() else "",
                })
        if gain == 0:
            errors = extract_examples(test, predictions["logmel_cnn"], matrices["logmel_cnn", 0], labels)

    indexed = {(r["model"], r["gain_db"]): r for r in rows_metrics}
    pairs = []
    for name in selected["eligible_models"]:
        for gain in gains[1:]:
            delta = boot[name, gain] - boot[name, 0]
            low, high = interval(delta)
            pairs.append({
                "kind": "gain_minus_original", "model": name, "reference_model": name, "gain_db": gain,
                "macro_f1_delta": indexed[name, gain]["macro_f1"] - indexed[name, 0]["macro_f1"],
                "ci_low": low, "ci_high": high,
            })
    for left, right in [("mfcc_logistic", "majority"), ("mfcc_rbf_svm", "mfcc_logistic"),
                        ("logmel_cnn", "mfcc_logistic"), ("logmel_cnn", "mfcc_rbf_svm")]:
        low, high = interval(boot[left, 0] - boot[right, 0])
        pairs.append({
            "kind": "model_minus_reference", "model": left, "reference_model": right, "gain_db": 0,
            "macro_f1_delta": indexed[left, 0]["macro_f1"] - indexed[right, 0]["macro_f1"],
            "ci_low": low, "ci_high": high,
        })

    outputs = {
        "test_benchmark.csv": rows_metrics, "test_per_class.csv": rows_classes,
        "test_confusion.csv": rows_confusion, "test_predictions.csv": rows_predictions,
        "test_subgroups.csv": rows_subgroups, "test_paired_differences.csv": pairs,
        "test_cnn_error_examples.csv": errors,
    }
    for name, rows in outputs.items():
        write_rows(TABLES / name, rows)
    summary = {
        "test_clips": len(test), "test_speakers": n_speakers, "gains_db": gains,
        "selection_record_sha256": digest(SELECTION),
        "selected_model": selected["selected_model"],
        "bootstrap_repeats": cfg["bootstrap_repeats"],
        "baseline_and_model_results": rows_metrics,
        "paired_differences": pairs,
        "output_sha256": {name: digest(TABLES / name) for name in outputs},
    }
    (ROOT / "reports/evaluation.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for name in selected["eligible_models"]:
        print(f"{name}: test Macro-F1 {indexed[name, 0]['macro_f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
