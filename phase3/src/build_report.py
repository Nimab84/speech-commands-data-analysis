"""Build the English Phase 3 benchmark report from the saved evidence."""

import json

from inputs import AUDIO_CONFIG, MODEL_CONFIG, ROOT, load_config
from make_figures import NAMES, ORDER, read
from report_layout import CW, Report


def f3(x):
    return f"{float(x):.3f}"


def signed(x):
    return f"{float(x):+.3f}"


def pct(x):
    return f"{float(x):.1%}"


def main():
    cfg = load_config(MODEL_CONFIG)
    audio = load_config(AUDIO_CONFIG)
    frozen = load_config(ROOT / "reports/frozen_selection.json")
    evidence = load_config(ROOT / "reports/evaluation.json")
    scores = {(r["model"], r["gain_db"]): r for r in evidence["baseline_and_model_results"]}
    chosen = evidence["selected_model"]
    chosen_score = scores[chosen, 0]
    deltas = evidence["paired_differences"]
    val = frozen["validation"]
    cnn_val = val["logmel_cnn"]
    cnn_pair = next(r for r in deltas if r["kind"] == "model_minus_reference"
                    and r["model"] == "logmel_cnn" and r["reference_model"] == "mfcc_rbf_svm")
    gain_rows = {(r["model"], r["gain_db"]): r for r in deltas if r["kind"] == "gain_minus_original"}
    classes = {(r["model"], int(r["gain_db"]), r["label"]): r for r in read("test_per_class")}
    errors = read("test_cnn_error_examples")
    cnn_counts = {(x["true_label"], x["predicted_label"]): int(x["count"])
                  for x in read("test_confusion") if x["model"] == "logmel_cnn" and x["gain_db"] == "0"}
    groups = {(r["model"], r["group"]): r for r in read("test_subgroups")}
    weak = min(cfg["labels"], key=lambda label: float(classes[chosen, 0, label]["recall"]))
    r = Report(ROOT / "reports/phase3.pdf", 10)

    r.new("Recognizing Commands from New Speakers", "Phase 3 report | Path D: Google Speech Commands")
    r.p("How reliably can a small model identify a spoken command from a speaker whose recordings were excluded from training?", size=12, leading=19)
    r.kpis([
        ("7,973", "Deduplicated recordings"),
        ("843", "Held-out test recordings"),
        ("174", "Held-out speaker/session IDs"),
        (f3(chosen_score["macro_f1"]), "Selected model test Macro-F1"),
    ])
    r.callout("Model selection used validation Macro-F1",
              f"Validation selected {NAMES[chosen]}. The final comparison includes the constant rule, "
              "MFCC logistic regression, MFCC RBF SVM, and a compact classifier on a full log-mel sequence.")
    r.section("Main question")
    r.p("Which model best predicts one of eight English keywords on new speaker/session IDs, and how sensitive is its benchmark score to a controlled reduction in signal level?")
    r.section("Evidence")
    r.p("The report carries forward the Phase 2 clip partition and exact-copy policy. It presents model selection, held-out class metrics, paired speaker uncertainty, systematic errors, and a matched gain experiment.")

    r.new("Task, Data, and Speaker Split")
    r.section("Prediction contract")
    r.p("The prediction unit is a single presegmented WAV clip, available at inference time. The target is its command folder label. The eight possible outputs are down, go, left, no, right, stop, up, and yes. Use the classifier only when the clip is assumed to contain one of these commands.")
    r.table(["Partition", "Clips", "IDs", "Use"], [
        [k.title(), str(cfg["expected_clips"][k]), str(cfg["expected_speakers"][k]), use]
        for k, use in [("train","Fit all learned parameters"),("validation","Select models and settings"),("test","Evaluate the frozen benchmark")]
    ], widths=[CW*.2,CW*.13,CW*.12,CW*.55])
    r.section("Dataset continuity")
    r.p("The official TensorFlow mini archive supplies 8,000 WAVs in eight classes. Phase 2 kept the first path alphabetically from each exact PCM duplicate group and retained 7,973 files. The Phase 1 speaker hash split remains fixed. This phase preserves the exact retained paths, speaker IDs and split labels. The manifest also stores the Phase 1 low-energy flag for error analysis.")
    r.p("The split manifest verifies zero ID overlap and unique retained PCM fingerprints. WAV hashes are checked during feature extraction. The feature code receives the waveform and audio settings. Command labels are used as targets, and file paths, speaker IDs and quality flags support grouping and audit.")
    r.section("Test access")
    r.p("The training program reads test identifiers for the split audit and extracts waveforms only for train and validation. The evaluation command checks the selected model and file fingerprints before constructing test inputs. The record documents the configured data roles and model files. Evidence of execution order comes from the actual workflow.")

    r.new("Representations and Model Families")
    r.section("Shared signal preparation")
    r.p("Read PCM16, convert to mono and resample when needed. Subtract the mean of the recorded signal. Pad short clips on the right or center crop longer clips to 16,000 samples at 16 kHz. Preserve recording-level variation by keeping amplitude normalization disabled.")
    r.p("Use pre-emphasis 0.97, a 400-sample Hann window, hop 160, 512-point real FFT, and 40 HTK mel filters over 20-7,600 Hz. Windowed power is scaled by the squared window sum, floored at 1e-10, and converted to dB. Each spectrogram has 98 time frames and 40 mel bands.")
    r.table(["Family", "Predictor input", "Settings"], [
        ["Majority", "Training class frequencies", "Constant most frequent class"],
        ["MFCC logistic", "52 standardized MFCC summary features", "L2 logistic regression. C: 0.01, 0.1, 1, 10"],
        ["MFCC RBF SVM", "Same 52 standardized MFCC features", "C: 1, 10, 30. Gamma: scale, 0.05"],
        ["Log-mel CNN", "98 by 40 time-frequency log power", "Learning rates 0.001 and 0.003. AdamW"],
    ], widths=[CW*.19,CW*.36,CW*.45], size=8.6)
    r.p("MFCC input uses the means and standard deviations of coefficients 0-12 and their deltas. Both classical pipelines fit scalers inside training. CNN normalization uses the mean and standard deviation of each mel band over training clips and frames.")
    r.section("Convolutional classifier")
    r.p(f"Three convolution blocks use 16, 32 and 48 channels, batch normalization and ReLU. The first convolution strides by two. Max pooling follows the first two blocks. Adaptive pooling to 4 by 2 preserves coarse time-frequency position. The head has 64 hidden units, dropout 0.2 and eight logits. The network has {cnn_val['trainable_parameters']:,} trainable parameters.")
    r.p("Cross-entropy, batch size 96, weight decay 0.0001, and CPU seed 42 were fixed. A run uses up to 32 epochs, stopping after six epochs without better validation Macro-F1.")

    r.new("Validation and Model Freeze")
    r.figure("validation", max_h=225)
    r.table(["Model", "Selected settings", "Validation F1"], [
        ["Majority", "stop", f3(val["majority"]["macro_f1"])],
        ["MFCC logistic", "C = " + str(val["mfcc_logistic"]["parameters"]["C"]), f3(val["mfcc_logistic"]["macro_f1"])],
        ["MFCC RBF SVM", f"C = {val['mfcc_rbf_svm']['parameters']['C']}, gamma = {val['mfcc_rbf_svm']['parameters']['gamma']}", f3(val["mfcc_rbf_svm"]["macro_f1"])],
        ["Log-mel CNN", f"LR {cnn_val['parameters']['learning_rate']:g}, epoch {cnn_val['parameters']['epoch']}", f3(cnn_val["macro_f1"])],
    ], widths=[CW*.26,CW*.5,CW*.24], row_h=24)
    r.analysis(
        f"The strongest validation candidate was {NAMES[chosen]} with Macro-F1 {f3(val[chosen]['macro_f1'])}. The table records the best setting in each family.",
        "All options share the same 864 development clips and speaker boundaries. This makes the comparison aligned. The validation score reflects hyperparameter selection.",
        "Carry each family winner to the final benchmark without refitting on validation. Choose the recommended family from the frozen validation record.")
    r.p("Exact ties retain the first candidate in the registered order. For the CNN, earlier epochs are retained on ties and learning rates are tried in increasing order.")

    r.new("Frozen Test Benchmark")
    r.figure("benchmark", max_h=220)
    r.table(["Model", "Macro-F1", "Macro precision", "Macro recall", "Accuracy"], [
        [NAMES[name], *[f3(scores[name,0][key]) for key in ["macro_f1","macro_precision","macro_recall","accuracy"]]]
        for name in ORDER
    ], widths=[CW*.26,CW*.17,CW*.19,CW*.18,CW*.20], row_h=25, size=8.6)
    r.analysis(
        f"{NAMES[chosen]} reached {f3(chosen_score['macro_f1'])} Macro-F1 on the 843 original test clips. The log-mel CNN led the MFCC SVM by {signed(cnn_pair['macro_f1_delta'])}, with paired interval [{f3(cnn_pair['ci_low'])}, {f3(cnn_pair['ci_high'])}].",
        "The comparison changes the classifier and the audio representation together. The observed lead applies to that combination. The paired interval quantifies uncertainty in the difference on the same speakers.",
        "Use the per-command results and error counts to assess costs for individual controls, especially false triggers and missed stop commands.")
    r.p("Percentile intervals use 1,000 resamples of the 174 test IDs. All clips for a sampled ID are carried together and draws are shared across models and conditions. These intervals are conditional on the fitted models and this corpus.")

    r.new("Confusion Patterns")
    r.figure("confusion", max_h=340)
    top = errors[0]
    r.analysis(
        f"The CNN's most frequent directed error was {top['true_label']} classified as {top['predicted_label']} ({top['failures_in_pair']} clips). Cell labels are counts. Color divides each count by the support of the true class.",
        "Different command pairs fail at different rates. Similar pronunciation, signal level and timing are possible explanations to investigate. The confusion matrix alone gives no causal attribution.",
        "Start listening review from the documented example paths. Examine errors in both directions for opposing commands.")
    r.p("The full test table contains all four confusion matrices at all three gain settings. It also retains the speaker, clip path, and predictions for auditing each cell.", size=9.7)

    r.new("Per-Command Recall and Error Examples")
    r.figure("comparison", max_h=200)
    r.table(["Command", "Test clips", "MFCC logistic", "MFCC SVM", "CNN"], [
        [label, classes["logmel_cnn",0,label]["support"],
         *[pct(classes[name,0,label]["recall"]) for name in ORDER[1:]]]
        for label in cfg["labels"]
    ], widths=[CW*.18,CW*.17,CW*.23,CW*.21,CW*.21], row_h=23, size=8.6)
    r.analysis(
        f"The selected model had its lowest recall on {weak} ({pct(classes[chosen,0,weak]['recall'])}). Its stop recall was {pct(classes[chosen,0,'stop']['recall'])}.",
        "A model may perform well overall while missing specific commands. The exact support in the table shows how many clips underlie each percentage.",
        "Use command-level error costs to prioritize the next round of analysis. Include precision and false activations in a later deployment-oriented task.")

    r.new("Controlled Gain Sensitivity")
    r.figure("gain", max_h=215)
    r.table(["Model","Original","-6 dB delta","-12 dB delta"], [
        [NAMES[name], f3(scores[name,0]["macro_f1"]),
         signed(gain_rows[name,-6]["macro_f1_delta"]), signed(gain_rows[name,-12]["macro_f1_delta"])]
        for name in ORDER
    ], widths=[CW*.28,CW*.22,CW*.25,CW*.25], row_h=24, size=8.6)
    r.p("Each difference is the attenuated score minus the original score.", size=8.7)
    g12 = gain_rows[chosen, -12]
    r.analysis(
        f"At -12 dB, {NAMES[chosen]} scored {f3(scores[chosen,-12]['macro_f1'])}. Its change was {signed(g12['macro_f1_delta'])} with paired interval [{f3(g12['ci_low'])}, {f3(g12['ci_high'])}].",
        "The paired interval includes zero, so the benchmark leaves the direction of the small change uncertain. The comparison measures sensitivity to attenuation. Background-noise robustness would need a separate experiment with added noise.",
        "If low recording levels are expected, evaluate gain augmentation or level-robust features on a future validation protocol.")
    r.p("Multiply the decoded waveform by 10^(gain_dB/20) before signal preparation, then extract features again with identical settings. Original recordings are the reference and can include ambient noise. There is no model adaptation or injected noise during this test.")

    r.new("Error Analysis and Limits")
    r.section("Directed CNN confusion examples")
    r.table(["True", "Predicted", "Count", "Representative path"], [
        [e["true_label"],e["predicted_label"],e["failures_in_pair"],e["illustrative_path"]]
        for e in errors
    ], widths=[CW*.14,CW*.15,CW*.12,CW*.59], row_h=25, size=8.2)
    r.p("Counts rank the directed pairs. The representative is the first path alphabetically among clips in that pair. The table guides a subsequent listening review.")
    r.p(f"Opposing CNN directions on the original recordings: left to right {cnn_counts['left','right']} "
        f"and right to left {cnn_counts['right','left']}; up to down {cnn_counts['up','down']} "
        f"and down to up {cnn_counts['down','up']}. For confirmation, yes to no was "
        f"{cnn_counts['yes','no']} and no to yes was {cnn_counts['no','yes']}.", size=9.6)
    r.section("Low-energy slice in the original recordings")
    low, rest = groups[chosen,"low_energy"], groups[chosen,"other"]
    r.table(["Slice", "Clips", "IDs", "Selected model accuracy"], [
        ["Phase 1 RMS below -45 dBFS", low["clips"], low["speakers"], pct(low["accuracy"])],
        ["Other clips", rest["clips"], rest["speakers"], pct(rest["accuracy"])],
    ], widths=[CW*.36,CW*.14,CW*.13,CW*.37])
    r.p("The low-energy slice is observational and may differ in command mix or recording conditions. The matched attenuation experiment supplies a separate gain comparison. The threshold is an amplitude screen.")
    r.section("Scope and data governance")
    r.p("The corpus covers eight prompted English words and provides limited device, demographic and recording context. Speaker/session IDs are pseudonymous grouping keys. The study does not infer participant identities. Lowering gain does not measure continuous-listening false triggers, background-noise robustness, or performance on speech outside this vocabulary. The ZIP shares model outputs and metadata without the original recordings.")

    r.new("Reproduction and References")
    r.section("Reproduce the benchmark")
    for line in [
        "python -m pip install -r requirements.txt",
        "python src/download_data.py",
        "python src/train.py",
        "python src/evaluate.py",
        "python src/make_figures.py",
        "python src/build_report.py",
        "python src/verify_phase3.py",
    ]:
        r.latin(line, size=8.6, gap=15)
    r.p("The training command stores configuration and checkpoint fingerprints before the evaluation command opens test audio. The report builder reads saved tables. See README.md for the CPU environment and file map, and AI_USAGE.md for assistance disclosure.")
    r.section("References")
    for name, url in [
        ("Warden (2018). Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition.",
         "https://arxiv.org/abs/1804.03209"),
        ("TensorFlow. Simple audio recognition and the official mini archive.",
         "https://www.tensorflow.org/tutorials/audio/simple_audio"),
        ("PyTorch. Two-dimensional convolution.",
         "https://docs.pytorch.org/docs/2.7/generated/torch.nn.Conv2d.html"),
        ("scikit-learn. F1 score and averaging.",
         "https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html"),
    ]:
        r.p(name, size=9.1, leading=13, gap=4)
        r.link(url, url, size=8)
    r.save()
    (ROOT / "reports/report_layout.json").write_text(json.dumps({
        "pages": r.pages, "figures": r.figure_number, "minimum_content_y": min(r.page_bottoms)
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
