"""Create a submission ZIP without bundling the dataset or virtual environment."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "dist" / "industrial_defect_detection_submission.zip"

INCLUDE_FILES = ("README.md", "requirements.txt")
INCLUDE_DIRS = ("src", "scripts", "docs", "results")
EXCLUDED_PARTS = {
    ".git", ".venv", "venv", "__pycache__", ".pytest_cache",
    "dataset", "dist", ".idea", ".vscode",
}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".tmp", ".log"}


def should_include(path: Path) -> bool:
    relative = path.relative_to(ROOT)
    if any(part in EXCLUDED_PARTS for part in relative.parts):
        return False
    if path.suffix.lower() in EXCLUDED_SUFFIXES:
        return False
    return path.is_file()


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    candidates = []

    for name in INCLUDE_FILES:
        path = ROOT / name
        if path.is_file():
            candidates.append(path)

    for dirname in INCLUDE_DIRS:
        directory = ROOT / dirname
        if directory.is_dir():
            candidates.extend(path for path in directory.rglob("*") if should_include(path))

    unique_paths = sorted(set(path for path in candidates if should_include(path)))
    if not unique_paths:
        raise SystemExit("No project files found to package.")

    required = [
        ROOT / "docs" / "PROJECT_REPORT.md",
        ROOT / "results" / "splits" / "train.csv",
        ROOT / "results" / "splits" / "validation.csv",
        ROOT / "results" / "splits" / "test.csv",
        ROOT / "results" / "classical" / "metrics.csv",
        ROOT / "results" / "cnn" / "multi_seed_metrics.csv",
        ROOT / "results" / "cnn" / "multi_seed_summary.csv",
    ]
    missing = [str(path.relative_to(ROOT)) for path in required if not path.is_file()]
    if missing:
        print("WARNING: Some expected experiment artifacts are missing:")
        for item in missing:
            print(f"  - {item}")
        print("Run the corresponding experiment scripts before final submission.")

    OUTPUT.unlink(missing_ok=True)
    with ZipFile(OUTPUT, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for path in unique_paths:
            archive.write(path, path.relative_to(ROOT).as_posix())

    with ZipFile(OUTPUT, "r") as archive:
        names = archive.namelist()
        bad = archive.testzip()
        if bad is not None:
            raise SystemExit(f"ZIP integrity check failed at: {bad}")

    print(f"Created: {OUTPUT.relative_to(ROOT)}")
    print(f"Files included: {len(names)}")
    print(f"ZIP size: {OUTPUT.stat().st_size / (1024 * 1024):.2f} MB")
    print("ZIP integrity: PASS")
    print("Dataset and virtual environment: excluded")


if __name__ == "__main__":
    main()
