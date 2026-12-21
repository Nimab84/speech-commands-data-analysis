"""Build and validate the submission ZIP and the manual GitHub upload folder."""

import argparse
import shutil
import zipfile
from pathlib import Path

from inputs import ROOT, digest, load_config
from train import TABLES

DOCS = ["README.md", "PROJECT_CARD.md", "AI_USAGE.md"]


def sources():
    exact = [
        "README.md", "AI_USAGE.md", "requirements.txt", ".gitignore",
        "configs/phase3.json", "configs/audio.json",
        "data/split_manifest.csv", "data/source_manifest.json", "data/source_hashes.json",
        "data/mini_source_README.md", "data/README.md",
        "reports/phase3.pdf", "reports/frozen_selection.json", "reports/evaluation.json",
        "reports/report_layout.json", "reports/verification.json",
    ]
    paths = [ROOT / name for name in exact]
    paths += sorted((ROOT / "src").glob("*.py"))
    paths += sorted((ROOT / "figures").glob("*.png"))
    paths += sorted(TABLES.glob("*.csv"))
    paths += sorted((ROOT / "models/final").glob("*.joblib"))
    paths += sorted((ROOT / "models/final").glob("*.pt"))
    return {path.relative_to(ROOT).as_posix(): path for path in paths}


def updated_root_docs(original):
    evaluated = load_config(ROOT / "reports/evaluation.json")
    winner = evaluated["selected_model"]
    name = {
        "majority": "training-majority rule", "mfcc_logistic": "MFCC logistic regression",
        "mfcc_rbf_svm": "MFCC RBF SVM", "logmel_cnn": "log-mel CNN",
    }[winner]
    score = next(r["macro_f1"] for r in evaluated["baseline_and_model_results"]
                 if r["model"] == winner and r["gain_db"] == 0)
    rendered = ROOT / "tmp/root_docs"
    rendered.mkdir(parents=True, exist_ok=True)
    additions = {
        "README.md": (
            "- **Phase 3:** [keyword classification benchmark](phase3/reports/phase3.pdf), "
            "with training, evaluation, and gain analysis in [the Phase 3 folder](phase3/README.md).\n"
        ),
        "PROJECT_CARD.md": (
            f"The completed [Phase 3 benchmark](phase3/reports/phase3.pdf) compares the constant "
            f"rule, MFCC logistic regression, MFCC RBF SVM, and a log-mel CNN. Validation selects "
            f"the {name}, which obtains test Macro-F1 {score:.3f}. The protocol uses "
            "843 retained test clips from 174 held-out speaker IDs, per-class analysis, speaker "
            "resampling, and matched attenuation at -6 and -12 dB.\n"
        ),
        "AI_USAGE.md": (
            "Phase 3 assistance included experimental design, code, evaluation, interpretation, "
            "and packaging. See [the phase-specific disclosure](phase3/AI_USAGE.md) and "
            "the verification record for check scope.\n"
        ),
    }
    for filename in DOCS:
        body = (original / filename).read_text(encoding="utf-8").rstrip()
        if "phase3/reports/phase3.pdf" not in body and "phase3/AI_USAGE.md" not in body:
            if filename == "README.md":
                body = body.replace("\n\nPhase 2 removes", "\n" + additions[filename] + "\nPhase 2 removes", 1)
            else:
                body += "\n\n## Phase 3 predictive benchmark\n\n" + additions[filename]
        target = rendered / filename
        target.write_text(body.rstrip() + "\n", encoding="utf-8")
        yield filename, target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root-docs", type=Path, default=ROOT.parent,
                        help="Directory holding the current root README, project card and disclosure")
    args = parser.parse_args()
    verification = load_config(ROOT / "reports/verification.json")
    if verification["status"] != "passed" or verification["report_sha256"] != digest(ROOT / "reports/phase3.pdf"):
        raise ValueError("Verify the current report before packaging")
    files = sources()
    out = ROOT / "output"
    out.mkdir(exist_ok=True)
    target = out / "phase3_path_d.zip"
    temp = out / "phase3_path_d.zip.part"
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, file in files.items():
            archive.write(file, name)
    with zipfile.ZipFile(temp) as archive:
        assert archive.testzip() is None
        assert set(archive.namelist()) == files.keys()
        assert all(archive.read(name) == path.read_bytes() for name, path in files.items())
    temp.replace(target)

    upload = out / "github_upload"
    # GitHub's browser folder picker skips dotfiles.
    expected = {"phase3/" + name: file for name, file in files.items() if not name.startswith(".")}
    if all((args.root_docs / name).is_file() for name in DOCS):
        expected.update(updated_root_docs(args.root_docs))
    existing = {p.relative_to(upload).as_posix() for p in upload.rglob("*") if p.is_file()}
    if existing - expected.keys():
        raise ValueError("The upload directory has unexpected files. Inspect it before publishing.")
    for name, file in expected.items():
        dest = upload / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, dest)
    assert len(expected) <= 100
    assert all(f.stat().st_size <= 25 * 1024**2 for f in expected.values())
    assert all((upload / name).read_bytes() == file.read_bytes() for name, file in expected.items())
    print(f"CW: {target.name} ({len(files)} files, {target.stat().st_size:,} bytes)")
    print(f"GitHub: {len(expected)} visible files in {upload.name}")


if __name__ == "__main__":
    main()
