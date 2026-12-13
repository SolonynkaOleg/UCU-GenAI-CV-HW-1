"""Execute each homework notebook in a fresh kernel using its offline smoke profile.

Run from the repository root:
    python scripts/validate_notebooks.py

This validates execution, not trained image quality. Full dataset experiments are
explicitly selected in the notebooks and are not part of this offline check.
"""

from __future__ import annotations

import argparse
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import sys
import time

import nbformat
from nbclient import NotebookClient


PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = (
    "01_realnvp.ipynb",
    "02_autoencoder.ipynb",
    "03_vae.ipynb",
    "04_gan.ipynb",
)
OPTIONAL_NOTEBOOKS = ("01_realnvp_fast.ipynb", "02_autoencoder_fast.ipynb", "03_vae_fast.ipynb", "04_gan_fast.ipynb")


def environment_versions() -> dict[str, str]:
    result = {"python": platform.python_version(), "executable": sys.executable}
    for package in ("torch", "torchvision", "numpy", "matplotlib", "nbclient", "nbformat"):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = "not installed"
    return result


def run(notebooks: list[str], output_dir: Path, timeout: int) -> bool:
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    kernel_root = output_dir / "jupyter"
    kernel_dir = kernel_root / "kernels" / "cv1-validation"
    kernel_dir.mkdir(parents=True, exist_ok=True)
    kernel_spec = {
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "CV-1 validation",
        "language": "python",
    }
    (kernel_dir / "kernel.json").write_text(json.dumps(kernel_spec), encoding="utf-8")

    settings = {
        "CV1_PROFILE": "smoke",
        "CV1_INSTALL_DEPENDENCIES": "0",
        "CV1_OUTPUT_ROOT": str(output_dir / "artifacts"),
        "CV1_EXPORT_DIR": str(output_dir / "exports"),
        "CV1_DOWNLOAD_RESULTS": "0",
        "JUPYTER_PATH": str(kernel_root),
        "JUPYTER_RUNTIME_DIR": str(kernel_root / "runtime"),
        "JUPYTER_DATA_DIR": str(kernel_root / "data"),
        "IPYTHONDIR": str(kernel_root / "ipython"),
        "MPLCONFIGDIR": str(kernel_root / "matplotlib"),
        "MPLBACKEND": "Agg",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "PYTHONUTF8": "1",
    }
    for key in ("JUPYTER_RUNTIME_DIR", "JUPYTER_DATA_DIR", "IPYTHONDIR", "MPLCONFIGDIR"):
        Path(settings[key]).mkdir(parents=True, exist_ok=True)
    original_environment = {key: os.environ.get(key) for key in settings}
    report = {
        "profile": "offline synthetic smoke",
        "environment": environment_versions(),
        "notebooks": [],
        "limitation": "Synthetic smoke execution does not establish real-data generation quality.",
    }
    os.environ.update(settings)
    try:
        for filename in notebooks:
            print(f"Running {filename} (offline smoke)...", flush=True)
            notebook = nbformat.read(PROJECT_ROOT / filename, as_version=4)
            nbformat.validate(notebook)
            started = time.perf_counter()
            result = {"notebook": filename, "status": "passed"}
            try:
                client = NotebookClient(
                    notebook,
                    timeout=timeout,
                    kernel_name="cv1-validation",
                    resources={"metadata": {"path": str(PROJECT_ROOT)}},
                    allow_errors=False,
                )
                client.execute()
            except Exception as exc:
                result["status"] = "failed"
                result["error"] = f"{type(exc).__name__}: {exc}"
            result["seconds"] = round(time.perf_counter() - started, 2)
            nbformat.write(notebook, output_dir / filename)
            report["notebooks"].append(result)
            (output_dir / "report.json").write_text(
                json.dumps(report, indent=2), encoding="utf-8"
            )
            print(f"{result['status'].upper()}: {filename} ({result['seconds']}s)", flush=True)
            if result["status"] == "failed":
                print(result["error"], flush=True)
    finally:
        for key, previous in original_environment.items():
            if previous is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = previous
    print(f"Execution report: {output_dir / 'report.json'}", flush=True)
    return all(result["status"] == "passed" for result in report["notebooks"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebooks", nargs="+", choices=NOTEBOOKS + OPTIONAL_NOTEBOOKS, default=list(NOTEBOOKS))
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "notebook_validation")
    parser.add_argument("--timeout", type=int, default=300, help="Timeout per code cell, in seconds.")
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    return 0 if run(args.notebooks, args.output_dir, args.timeout) else 1


if __name__ == "__main__":
    raise SystemExit(main())
