"""Create a small source-only ZIP for uploading the project to Google Colab."""

import argparse
import os
from pathlib import Path
import zipfile


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIRECTORIES = (
    "common", "hw01_realnvp", "hw02_autoencoder", "hw03_vae", "hw04_gan", "reports", "tests", "scripts",
)
EXCLUDED_DIRECTORIES = {
    ".git", ".venv", "venv", "__pycache__", ".ipynb_checkpoints", "data", "outputs", "exports",
}
SOURCE_SUFFIXES = {".py", ".md", ".ipynb", ".toml", ".png", ".json", ".csv", ".txt"}


def package_project(destination: Path) -> Path:
    selected = [PROJECT_ROOT / name for name in ("pyproject.toml", "README.md", "VALIDATION.md", ".gitignore")]
    selected.extend(sorted(PROJECT_ROOT.glob("0*.ipynb")))
    for directory in SOURCE_DIRECTORIES:
        for current, folders, filenames in os.walk(PROJECT_ROOT / directory, followlinks=False):
            folders[:] = [name for name in folders if name not in EXCLUDED_DIRECTORIES
                          and not (Path(current) / name).is_symlink()]
            selected.extend(Path(current) / name for name in filenames
                            if Path(name).suffix.lower() in SOURCE_SUFFIXES)
    destination = destination.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as bundle:
        for path in sorted(set(selected)):
            if path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(PROJECT_ROOT):
                bundle.write(path, "CV-1/" + path.relative_to(PROJECT_ROOT).as_posix())
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "exports" / "CV-1-source.zip")
    arguments = parser.parse_args()
    archive = package_project(arguments.output)
    print(f"Colab source ZIP: {archive} ({archive.stat().st_size / 1024**2:.2f} MiB)")
