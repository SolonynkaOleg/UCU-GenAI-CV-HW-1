"""Validate the actual independent ZIP/download cells embedded in every notebook."""

import ast
import json
import os
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import Mock, patch
import zipfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = (
    ("01_realnvp.ipynb", "hw01_realnvp", "RUN_ROOT"),
    ("02_autoencoder.ipynb", "hw02_autoencoder", "RUN_DIR"),
    ("03_vae.ipynb", "hw03_vae", "OUTPUT_ROOT"),
    ("04_gan.ipynb", "hw04_gan", "OUTPUT_DIR"),
)


def export_source(filename):
    notebook = json.loads((PROJECT_ROOT / filename).read_text(encoding="utf-8"))
    matches = [cell for cell in notebook["cells"] if cell.get("id") == "export-results"]
    if len(matches) != 1:
        raise AssertionError(f"Expected exactly one export cell: {filename}")
    return "".join(matches[0]["source"])


def helper_namespace(filename):
    tree = ast.parse(export_source(filename))
    definitions = ast.Module(body=[node for node in tree.body if isinstance(
        node, (ast.Import, ast.ImportFrom, ast.FunctionDef))], type_ignores=[])
    namespace = {"Path": Path}
    exec(compile(definitions, filename, "exec"), namespace)
    return namespace


class NotebookExportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix=".export-test-", dir=PROJECT_ROOT)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.results = self.root / "run"
        self.results.mkdir()
        (self.results / "images").mkdir()
        (self.results / "images" / "samples.png").write_bytes(b"example PNG bytes")
        (self.results / "metrics.json").write_text('{"loss": 1.25}', encoding="utf-8")
        (self.results / "best.pt").write_bytes(b"checkpoint bytes")

    def archives(self, include_checkpoints=True):
        for filename, homework, _ in NOTEBOOKS:
            with self.subTest(notebook=filename):
                namespace = helper_namespace(filename)
                archive = namespace["build_results_archive"](
                    self.results, self.root / "exports", homework_name=homework,
                    profile="smoke", include_checkpoints=include_checkpoints,
                )
                yield namespace, archive, homework

    def test_archive_round_trip_and_environment_manifest(self):
        for _, archive, homework in self.archives():
            with zipfile.ZipFile(archive) as bundle:
                self.assertIsNone(bundle.testzip())
                self.assertEqual(bundle.read("results/images/samples.png"), b"example PNG bytes")
                self.assertEqual(bundle.read("results/best.pt"), b"checkpoint bytes")
                self.assertEqual(json.loads(bundle.read("results/metrics.json")), {"loss": 1.25})
                manifest = json.loads(bundle.read("export_manifest.json"))
                self.assertEqual(manifest["homework"], homework)
                self.assertEqual(manifest["file_count"], 3)
                self.assertEqual({row["path"] for row in manifest["files"]},
                                 {"images/samples.png", "metrics.json", "best.pt"})
                self.assertIn("torch", manifest["packages"])
                self.assertTrue(manifest["python"])

    def test_checkpoint_filter_preserves_plots_and_metrics(self):
        (self.results / "last.PTH").write_bytes(b"more weights")
        for _, archive, _ in self.archives(include_checkpoints=False):
            with zipfile.ZipFile(archive) as bundle:
                self.assertEqual(set(bundle.namelist()), {
                    "results/images/samples.png", "results/metrics.json", "export_manifest.json",
                })
                self.assertFalse(json.loads(bundle.read("export_manifest.json"))["include_checkpoints"])

    def test_missing_empty_or_filtered_results_fail_clearly(self):
        empty = self.root / "empty"
        empty.mkdir()
        weights_only = self.root / "weights"
        weights_only.mkdir()
        (weights_only / "model.ckpt").write_bytes(b"weights")
        for filename, homework, _ in NOTEBOOKS:
            with self.subTest(notebook=filename):
                build = helper_namespace(filename)["build_results_archive"]
                options = {"homework_name": homework, "profile": "smoke"}
                with self.assertRaises(FileNotFoundError):
                    build(self.root / "missing", self.root / "exports", **options)
                with self.assertRaises(ValueError):
                    build(empty, self.root / "exports", **options)
                with self.assertRaises(ValueError):
                    build(weights_only, self.root / "exports", include_checkpoints=False, **options)

    def test_archive_cannot_be_created_inside_results(self):
        for filename, homework, _ in NOTEBOOKS:
            with self.subTest(notebook=filename):
                build = helper_namespace(filename)["build_results_archive"]
                for destination in (self.results, self.results / "exports"):
                    with self.assertRaises(ValueError):
                        build(self.results, destination, homework_name=homework, profile="smoke")
        self.assertFalse((self.results / "exports").exists())

    def test_repeated_exports_have_unique_names_and_exclude_old_archives(self):
        for namespace, first, homework in self.archives():
            original = first.read_bytes()
            second = namespace["build_results_archive"](
                self.results, self.root / "exports", homework_name=homework, profile="smoke",
            )
            self.assertNotEqual(first, second)
            self.assertEqual(first.read_bytes(), original)
            with zipfile.ZipFile(second) as bundle:
                self.assertEqual(len(bundle.namelist()), 4)
                self.assertFalse(any(name.endswith(".zip") for name in bundle.namelist()))

    def test_colab_download_hook_and_disabled_download(self):
        google = types.ModuleType("google")
        google.__path__ = []
        colab = types.ModuleType("google.colab")
        files = types.ModuleType("google.colab.files")
        files.download = Mock()
        colab.files = files
        google.colab = colab
        with patch.dict("sys.modules", {"google": google, "google.colab": colab,
                                       "google.colab.files": files}):
            for filename, _, _ in NOTEBOOKS:
                with self.subTest(notebook=filename):
                    download = helper_namespace(filename)["download_results_archive"]
                    files.download.reset_mock()
                    self.assertFalse(download(self.root / "result.zip", enabled=False))
                    files.download.assert_not_called()
                    self.assertTrue(download(self.root / "result.zip", enabled=True))
                    files.download.assert_called_once_with(str(self.root / "result.zip"))

    def test_full_export_cell_selects_the_configured_notebook_results(self):
        for filename, homework, variable in NOTEBOOKS:
            with self.subTest(notebook=filename):
                namespace = {"Path": Path, "os": os, "PROJECT_ROOT": self.root,
                             "PROFILE": "smoke", "SAVE_TO_DRIVE": False,
                             "DRIVE_MOUNT": self.root / "drive", variable: self.results}
                with patch.dict(os.environ, {"CV1_EXPORT_DIR": str(self.root / "exports"),
                                            "CV1_DOWNLOAD_RESULTS": "0", "CV1_EXPORT_RESULTS": "1"}):
                    exec(compile(export_source(filename), filename, "exec"), namespace)
                archive = namespace["ARCHIVE_PATH"]
                self.assertTrue(archive.is_file())
                with zipfile.ZipFile(archive) as bundle:
                    self.assertEqual(json.loads(bundle.read("export_manifest.json"))["homework"], homework)

    def test_drive_archive_defaults_to_persistent_storage(self):
        for filename, _, variable in NOTEBOOKS:
            with self.subTest(notebook=filename):
                drive = self.root / "drive"
                namespace = {"Path": Path, "os": os, "PROJECT_ROOT": self.root,
                             "PROFILE": "full", "SAVE_TO_DRIVE": True,
                             "DRIVE_MOUNT": drive, variable: self.results}
                with patch.dict(os.environ, {"CV1_DOWNLOAD_RESULTS": "0"}, clear=True):
                    exec(compile(export_source(filename), filename, "exec"), namespace)
                self.assertEqual(namespace["ARCHIVE_PATH"].parent,
                                 drive / "MyDrive" / "CV-1-results" / "exports")


if __name__ == "__main__":
    unittest.main()
