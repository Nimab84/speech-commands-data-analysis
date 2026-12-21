"""Reconcile the frozen models, exported scores, and report before packaging."""

import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from PIL import Image
from pypdf import PdfReader
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from cnn import LogMelCNN, infer, normalize
from evaluate import verify_selection
from inputs import AUDIO_CONFIG, MODEL_CONFIG, ROOT, audio_root, digest, load_config
from inputs import read_split, representation
from train import MODELS, SELECTION, TABLES


def read(name):
    with (TABLES / f"{name}.csv").open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-root", type=Path)
    args = parser.parse_args()
    cfg = load_config(MODEL_CONFIG)
    labels = cfg["labels"]
    partitions = read_split(cfg)
    test = partitions["test"]
    gains = cfg["evaluation_gain_db"]
    frozen = verify_selection()
    selected = frozen["selected_model"]
    assert selected == max(frozen["validation"], key=lambda n: frozen["validation"][n]["macro_f1"])
    bench = load_config(ROOT / "reports/evaluation.json")
    assert bench["selection_record_sha256"] == digest(SELECTION)
    assert bench["selected_model"] == selected
    for name, fingerprint in bench["output_sha256"].items():
        assert digest(TABLES / name) == fingerprint
    expected_models = ["majority", "mfcc_logistic", "mfcc_rbf_svm", "logmel_cnn"]
    results = read("test_benchmark")
    predictions = read("test_predictions")
    confusion = read("test_confusion")
    per_class = read("test_per_class")
    assert len(results) == 12 and len(predictions) == 3 * len(test)
    assert len(confusion) == 12 * 8 * 8 and len(per_class) == 12 * 8
    true = np.asarray([row["label"] for row in test])
    by_gain = {}
    for gain in gains:
        pred_rows = [r for r in predictions if int(r["gain_db"]) == gain]
        assert [r["path"] for r in pred_rows] == [r["path"] for r in test]
        assert [r["speaker_id"] for r in pred_rows] == [r["speaker_id"] for r in test]
        assert np.array_equal([r["true_label"] for r in pred_rows], true)
        by_gain[gain] = pred_rows
        for model in expected_models:
            predicted = [r[model] for r in pred_rows]
            row, = [r for r in results if r["model"] == model and int(r["gain_db"]) == gain]
            cm_rows = [r for r in confusion if r["model"] == model and int(r["gain_db"]) == gain]
            matrix = np.array([int(r["count"]) for r in cm_rows]).reshape(8, 8)
            assert np.array_equal(matrix, confusion_matrix(true, predicted, labels=labels))
            for key, func in [
                ("macro_f1", f1_score), ("macro_precision", precision_score),
                ("macro_recall", recall_score),
            ]:
                expected = func(true, predicted, labels=labels, average="macro", zero_division=0)
                assert np.isclose(float(row[key]), expected)
            assert np.isclose(float(row["accuracy"]), accuracy_score(true, predicted))
            cls = [r for r in per_class if r["model"] == model and int(r["gain_db"]) == gain]
            assert [r["label"] for r in cls] == labels
            expected_recall = recall_score(true, predicted, labels=labels, average=None, zero_division=0)
            assert np.allclose([float(r["recall"]) for r in cls], expected_recall)
    for condition in by_gain.values():
        assert {r["majority"] for r in condition} == {"stop"}
    for row in read("test_paired_differences"):
        assert -1 <= float(row["ci_low"]) <= float(row["ci_high"]) <= 1
    for row in read("test_cnn_error_examples"):
        assert any(p["path"] == row["illustrative_path"] and p["true_label"] == row["true_label"]
                   and p["logmel_cnn"] == row["predicted_label"] for p in by_gain[0])

    # Replay four models from original WAVs on two clips per command at all gains.
    sample_idx = [i for label in labels for i in [j for j, r in enumerate(test) if r["label"] == label][:2]]
    sample = [test[i] for i in sample_idx]
    mfcc, mel = representation(sample, audio_root(args.audio_root), load_config(AUDIO_CONFIG), gains)
    torch.set_num_threads(cfg["cnn"]["cpu_threads"])
    ckpt = torch.load(MODELS / "logmel_cnn.pt", map_location="cpu", weights_only=True)
    cnn = LogMelCNN(cfg["cnn"], len(labels))
    cnn.load_state_dict(ckpt["state_dict"])
    for g, gain in enumerate(gains):
        prediction = infer(cnn, normalize(mel[g], ckpt["mean"].numpy(), ckpt["scale"].numpy()),
                           cfg["cnn"]["batch_size"])
        assert [labels[i] for i in prediction] == [by_gain[gain][i]["logmel_cnn"] for i in sample_idx]
    for model in expected_models[:-1]:
        fitted = joblib.load(MODELS / f"{model}.joblib")
        if model != "majority":
            assert fitted.named_steps["standardscaler"].n_samples_seen_ == cfg["expected_clips"]["train"]
        for g, gain in enumerate(gains):
            assert list(fitted.predict(mfcc[g])) == [by_gain[gain][i][model] for i in sample_idx]

    pdf = ROOT / "reports/phase3.pdf"
    reader = PdfReader(pdf)
    layout = load_config(ROOT / "reports/report_layout.json")
    assert reader.metadata.author == "Nima Balotf"
    assert len(reader.pages) == len(layout["pages"]) == 10 and layout["figures"] == 5
    assert all(len(p.extract_text()) > 120 and p.extract_text().isascii() for p in reader.pages)
    assert layout["minimum_content_y"] >= 54
    img_paths = list((ROOT / "figures").glob("*.png"))
    assert len(img_paths) == 5
    for path in img_paths:
        with Image.open(path) as image:
            image.verify()
    verified = {
        "status": "passed",
        "report_sha256": digest(pdf),
        "evaluation_sha256": digest(ROOT / "reports/evaluation.json"),
        "checks": [
            "registered split counts, no speaker or PCM overlap",
            "frozen input and checkpoint fingerprints",
            "test tables and resampling interval bounds",
            "independent metric and confusion matrix recomputation",
            "192 clip-model predictions replayed from verified WAVs",
            "classical scaling fitted on 6266 training clips",
            "ten English pages and five readable figures",
        ],
    }
    (ROOT / "reports/verification.json").write_text(json.dumps(verified, indent=2) + "\n", encoding="utf-8")
    print("Phase 3 verification passed")


if __name__ == "__main__":
    main()
