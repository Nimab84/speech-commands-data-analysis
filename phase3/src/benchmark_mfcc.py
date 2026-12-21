"""Fit MFCC baselines on the registered speaker split and score validation only."""

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
DEVELOPMENT_SPLITS = ("train", "validation")


def read_development(phase2, config):
    source = phase2 / "data" / "processed"
    identity_path = source / "retained_clips.csv"
    feature_path = source / "features.csv"
    with identity_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    identities = {row["path"]: row for row in rows}
    if len(identities) != len(rows) or len({row["pcm_sha256"] for row in rows}) != len(rows):
        raise ValueError("Phase 2 rows must have unique paths and PCM identities")
    if set(row["split"] for row in rows) != set(config["expected_clips"]):
        raise ValueError("Unexpected partitions in the Phase 2 manifest")
    by_split = {
        split: [row for row in rows if row["split"] == split]
        for split in config["expected_clips"]
    }
    speaker_sets = {
        split: {row["speaker_id"] for row in members} for split, members in by_split.items()
    }
    if any(not speaker for speakers in speaker_sets.values() for speaker in speakers):
        raise ValueError("A speaker ID is missing")
    if {split: len(members) for split, members in by_split.items()} != config["expected_clips"]:
        raise ValueError("Retained clip counts differ from the registered Phase 2 split")
    if {split: len(ids) for split, ids in speaker_sets.items()} != config["expected_speakers"]:
        raise ValueError("Speaker counts differ from the registered Phase 2 split")
    if any(a & b for a, b in itertools.combinations(speaker_sets.values(), 2)):
        raise ValueError("Speaker overlap across splits")

    mfcc = config["mfcc"]
    columns = [
        f"mfcc_{i:02}_{stat}" for stat in mfcc["statistics"] for i in range(mfcc["coefficients"])
    ]
    seen = set()
    values = {}
    with feature_path.open(newline="", encoding="utf-8") as handle:
        table = csv.DictReader(handle)
        if not set(columns + ["path"]) <= set(table.fieldnames or []):
            raise ValueError("Required MFCC columns are missing")
        for row in table:
            path = row["path"]
            if path in seen or path not in identities:
                raise ValueError(f"Unexpected or duplicate feature path: {path}")
            seen.add(path)
            if identities[path]["split"] in DEVELOPMENT_SPLITS:
                values[path] = [float(row[column]) for column in columns]
    if seen != set(identities):
        raise ValueError("Feature paths do not match the retained inventory")

    data = {}
    for split in DEVELOPMENT_SPLITS:
        members = by_split[split]
        matrix = np.asarray([values[row["path"]] for row in members])
        target = np.asarray([row["label"] for row in members])
        if not np.isfinite(matrix).all() or set(target) != set(config["labels"]):
            raise ValueError(f"Missing/non-finite features or incomplete classes in {split}")
        data[split] = (matrix, target, members)
    return data, columns, [identity_path, feature_path]


def divide(numerator, denominator):
    """Zero support or predictions contribute zero to the fixed-class averages."""
    return np.divide(
        numerator, denominator, out=np.zeros_like(numerator, dtype=float), where=denominator > 0
    )


def measurements(matrix):
    true_positive = np.diagonal(matrix, axis1=-2, axis2=-1)
    support = matrix.sum(axis=-1)
    predicted = matrix.sum(axis=-2)
    return (
        divide(true_positive, predicted),
        divide(true_positive, support),
        divide(2 * true_positive, support + predicted),
    )


def score(matrix):
    precision, recall, f1 = measurements(matrix)
    return {
        "macro_f1": float(f1.mean()),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "accuracy": float(np.trace(matrix) / matrix.sum()),
    }


def speaker_bootstrap(true, predicted, speakers, labels, draws):
    """Pool clip counts for each speaker resample and recompute macro-F1."""
    label_index = {label: i for i, label in enumerate(labels)}
    _, groups = np.unique(speakers, return_inverse=True)
    group_counts = np.zeros((int(groups.max()) + 1, len(labels), len(labels)), dtype=np.int64)
    pairs = ([label_index[y] for y in true], [label_index[y] for y in predicted])
    np.add.at(group_counts, (groups, *pairs), 1)
    counts = group_counts[draws].sum(axis=1)
    return measurements(counts)[2].mean(axis=-1)


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fit_candidates(config, x_train, y_train, x_val, y_val):
    labels = config["labels"]
    logistic = config["logistic_regression"]
    svm = config["rbf_svm"]
    runs = []
    selected = {}

    def evaluate(family, parameters, estimator):
        estimator.fit(x_train, y_train)
        predicted = estimator.predict(x_val)
        counts = confusion_matrix(y_val, predicted, labels=labels)
        metrics = score(counts)
        record = {"model": family, "parameters": parameters, **metrics}
        runs.append(record)
        # Iterate from lower C to higher C; use the first candidate on exact ties.
        if family not in selected or metrics["macro_f1"] > selected[family][0]["macro_f1"]:
            selected[family] = (record, estimator, predicted, counts)

    evaluate("majority", {"strategy": "most_frequent"}, DummyClassifier(strategy="most_frequent"))
    for c in sorted(logistic["c_values"]):
        evaluate("mfcc_logistic", {"C": c, "max_iter": logistic["max_iter"], "solver": "lbfgs"},
                 make_pipeline(StandardScaler(), LogisticRegression(
                     C=c, max_iter=logistic["max_iter"], solver="lbfgs",
                 )))
    for c, gamma in itertools.product(sorted(svm["c_values"]), svm["gamma_values"]):
        evaluate("mfcc_rbf_svm", {"C": c, "gamma": gamma},
                 make_pipeline(StandardScaler(), SVC(C=c, gamma=gamma, kernel="rbf")))
    return runs, selected


def interval(values):
    return tuple(map(float, np.quantile(values, [0.025, 0.975])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase2-dir", type=Path, default=ROOT.parent / "phase2")
    args = parser.parse_args()
    config_path = ROOT / "configs" / "phase3.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    data, columns, sources = read_development(args.phase2_dir, config)
    x_train, y_train, _ = data["train"]
    x_val, y_val, rows = data["validation"]
    runs, selected = fit_candidates(config, x_train, y_train, x_val, y_val)

    report = ROOT / "reports" / "development"
    models = ROOT / "models"
    report.mkdir(parents=True, exist_ok=True)
    models.mkdir(exist_ok=True)
    labels = config["labels"]
    speakers = [row["speaker_id"] for row in rows]
    n_speakers = len(set(speakers))
    rng = np.random.default_rng(config["seed"])
    # Share speaker draws so comparisons are paired across models.
    draws = rng.integers(n_speakers, size=(config["bootstrap_repeats"], n_speakers))
    bootstrap = {}
    benchmark = []
    all_classes = []
    all_pairs = []
    predictions = [
        {"path": row["path"], "speaker_id": row["speaker_id"], "true_label": row["label"]}
        for row in rows
    ]
    for name, (record, estimator, predicted, counts) in selected.items():
        bootstrap[name] = speaker_bootstrap(y_val, predicted, speakers, labels, draws)
        low, high = interval(bootstrap[name])
        benchmark.append({**record, "macro_f1_ci_low": low, "macro_f1_ci_high": high})
        precision, recall, f1 = measurements(counts)
        for i, label in enumerate(labels):
            all_classes.append({
                "model": name, "label": label, "support": int(counts[i].sum()),
                "precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]),
            })
            for j, predicted_label in enumerate(labels):
                all_pairs.append({
                    "model": name, "true_label": label, "predicted_label": predicted_label,
                    "count": int(counts[i, j]),
                })
        for row, label in zip(predictions, predicted, strict=True):
            row[name] = label
        joblib.dump({"model": estimator, "features": columns, "labels": labels}, models / f"{name}.joblib")

    write_rows(report / "validation_search.csv", runs)
    write_rows(report / "validation_benchmark.csv", benchmark)
    write_rows(report / "validation_per_class.csv", all_classes)
    write_rows(report / "validation_confusion.csv", all_pairs)
    write_rows(report / "validation_predictions.csv", predictions)
    comparisons = []
    for left, right in [("mfcc_logistic", "majority"), ("mfcc_rbf_svm", "mfcc_logistic")]:
        low, high = interval(bootstrap[left] - bootstrap[right])
        comparisons.append({
            "model": left, "comparison": right,
            "macro_f1_difference": selected[left][0]["macro_f1"] - selected[right][0]["macro_f1"],
            "ci_low": low, "ci_high": high,
        })
    write_rows(report / "validation_paired_differences.csv", comparisons)
    metadata = {
        "evaluation": "validation used to select hyperparameters; no final test scores",
        "bootstrap": "percentile intervals conditional on the fitted models and selected settings",
        "feature_columns": columns,
        "split_counts": config["expected_clips"],
        "speaker_counts": config["expected_speakers"],
        "versions": {"numpy": np.__version__, "scikit-learn": sklearn.__version__, "joblib": joblib.__version__},
        "input_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [config_path, *sources]},
    }
    (report / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    for record in benchmark:
        print(f"{record['model']}: validation Macro-F1 {record['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
