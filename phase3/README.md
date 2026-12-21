# Phase 3 - Keyword Recognition for Unseen Speakers

Nima Balotf | Data Analysis | Path D, Speech Commands

The benchmark compares four families on the 7,973 recordings retained in Phase 2, using 6,266 training clips, 864 validation clips, and 843 test clips. The 174 test speaker/session IDs are separate from train and validation. The target is one of eight English keywords and the input is a complete, presegmented WAV clip.

| Model | Validation Macro-F1 | Test Macro-F1 |
|---|---:|---:|
| Training-majority rule | 0.025 | 0.028 |
| MFCC logistic regression | 0.673 | 0.638 |
| MFCC radial-basis SVM | 0.683 | 0.646 |
| Log-mel CNN | 0.910 | 0.885 |

The log-mel CNN was selected on validation. Its original-recording test Macro-F1 is 0.885 (95% speaker-bootstrap interval 0.843 to 0.920). Its lead over the MFCC SVM measures the combined difference in architecture and representation. At -6 and -12 dB it scored 0.885 and 0.882, respectively. The paired interval for the -12 dB change includes zero. This gain experiment addresses attenuation. The test benchmark records precision, recall and confusion for each keyword, and paired score differences by speaker.

## Files

| Path | Contents |
|---|---|
| reports/phase3.pdf | Final English benchmark report |
| reports/tables/validation_selected.csv | Model and setting selection on validation |
| reports/tables/test_benchmark.csv | Overall model metrics for all three gain conditions |
| reports/tables/test_per_class.csv | Per-command test metrics and supports |
| reports/tables/test_confusion.csv | Confusion counts for all models and conditions |
| reports/tables/test_paired_differences.csv | Paired score changes and 95% speaker-bootstrap intervals |
| reports/tables/test_predictions.csv | Clip-level predictions with matching speaker IDs |
| reports/frozen_selection.json | Validation selection, configured data roles, and fingerprints for the frozen inputs and models |
| models/final/ | Four fitted objects and the CNN's training-fitted normalization |
| configs/phase3.json | Hyperparameters, split sizes, seeds, gain and resampling settings |
| configs/audio.json | Signal processing settings inherited from Phase 2 |
| data/split_manifest.csv | Retained paths, labels, splits, speaker IDs and clip fingerprints |
| figures/ | The five report figures |
| AI_USAGE.md | Assistance and verification disclosure |

## Reproduce

Use Python 3.12 with a CPU build of PyTorch and run the following from the Phase 3 directory. On Windows, use an environment with an ASCII installation path if native-library discovery has trouble with Unicode paths. The project directory can contain Persian characters.

~~~powershell
python -m pip install -r requirements.txt
python src/download_data.py
python src/train.py
python src/evaluate.py
python src/make_figures.py
python src/build_report.py
python src/verify_phase3.py
~~~

The downloader finds the WAVs in the course repository when present. For a standalone extracted package, it retrieves the official mini archive and verifies the registered byte count and checksum. Training, evaluation and verification accept --audio-root with the path to the mini_speech_commands directory. The training command uses the train and validation waveforms. The evaluation command checks the selection and file fingerprints and measures the frozen models. The selection record documents these data roles and checks file consistency. Evidence of execution order comes from the actual workflow. For audit replay, run evaluation and verification using the distributed model files. Fits reproduced on a different numerical backend may differ slightly.

The search tables include all classical configurations and CNN epochs. All hyperparameters and the model architecture are recorded in the code and config. Speaker-bootstrap intervals are conditional on the fitted models and corpus. The controlled gain test measures attenuation sensitivity in this vocabulary and recording format.

## Delivery

For the course platform, submit phase3_path_d.zip. For the existing GitHub repository, the upload folder provides the phase3 folder plus the updated root README, project card and AI disclosure. Place these four items at the root of the existing repository. Once committed, publish a release with the phase-3 tag pointing to that commit on main. Raw recordings and the downloaded archive stay local.

To recreate the ZIP and the upload folder after verifying the report, run python src/package_phase3.py. Use --root-docs with the project root if the Phase 3 folder lives separately.

## Sources

- [TensorFlow tutorial and mini archive](https://www.tensorflow.org/tutorials/audio/simple_audio)
- [Warden, Speech Commands (2018)](https://arxiv.org/abs/1804.03209)
- [PyTorch Conv2d documentation](https://docs.pytorch.org/docs/2.7/generated/torch.nn.Conv2d.html)
- [scikit-learn F1 documentation](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html)
