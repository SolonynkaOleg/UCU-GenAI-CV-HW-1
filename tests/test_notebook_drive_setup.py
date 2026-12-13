"""Exercise the actual notebook setup cells with a simulated Colab Drive mount."""

import ast
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch
import zipfile


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = (
    ("01_realnvp.ipynb", "hw01_realnvp", "model.py"),
    ("02_autoencoder.ipynb", "hw02_autoencoder", "model.py"),
    ("03_vae.ipynb", "hw03_vae", "models.py"),
    ("04_gan.ipynb", "hw04_gan", "models.py"),
)


def setup_source(filename):
    notebook = json.loads((ROOT / filename).read_text(encoding="utf-8"))
    return next("".join(cell["source"]) for cell in notebook["cells"]
                if cell["cell_type"] == "code" and "REPO_URL" in "".join(cell["source"]))


class DriveSetupTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix=".drive-test-", dir=ROOT)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def make_archive(self, package, model, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("CV-1/pyproject.toml", "[project]\nname = 'example'\n")
            archive.writestr(f"CV-1/{package}/{model}", "VALUE = 42\n")

    def helper(self, filename):
        tree = ast.parse(setup_source(filename))
        functions = ast.Module(body=[node for node in tree.body if isinstance(node, ast.FunctionDef)],
                               type_ignores=[])
        namespace = {"Path": Path, "ZipFile": zipfile.ZipFile}
        exec(compile(functions, filename, "exec"), namespace)
        return namespace["extract_drive_project"]

    def test_extracts_real_archive_and_preserves_code(self):
        for filename, package, model in NOTEBOOKS:
            with self.subTest(notebook=filename):
                archive = self.root / package / "source.zip"
                self.make_archive(package, model, archive)
                target = self.root / package / "runtime" / "CV-1"
                self.assertEqual(self.helper(filename)(archive, target), target)
                self.assertEqual((target / package / model).read_text(), "VALUE = 42\n")

    def test_missing_or_wrong_archive_has_actionable_error(self):
        wrong = self.root / "wrong.zip"
        with zipfile.ZipFile(wrong, "w") as archive:
            archive.writestr("unrelated.txt", "example")
        for filename, _, _ in NOTEBOOKS:
            with self.subTest(notebook=filename):
                extract = self.helper(filename)
                with self.assertRaisesRegex(FileNotFoundError, "root of My Drive"):
                    extract(self.root / "missing.zip", self.root / "CV-1")
                with self.assertRaisesRegex(ValueError, "Python source"):
                    extract(wrong, self.root / "CV-1")

    def test_rejects_paths_outside_extraction_directory(self):
        for filename, package, model in NOTEBOOKS:
            with self.subTest(notebook=filename):
                archive = self.root / (package + ".zip")
                self.make_archive(package, model, archive)
                with zipfile.ZipFile(archive, "a") as bundle:
                    bundle.writestr("../outside.txt", "must not be extracted")
                with self.assertRaisesRegex(ValueError, "outside"):
                    self.helper(filename)(archive, self.root / "runtime" / "CV-1")
        self.assertFalse((self.root / "outside.txt").exists())

    def test_colab_mount_extract_install_and_existing_checkout(self):
        for filename, package, model in NOTEBOOKS:
            with self.subTest(notebook=filename):
                drive_root = self.root / package / "drive"
                project = self.root / package / "runtime" / "CV-1"
                def mount(_):
                    self.make_archive(package, model, drive_root / "MyDrive" / "CV-1-source.zip")
                drive = types.SimpleNamespace(mount=Mock(side_effect=mount))
                google = types.ModuleType("google")
                google.__path__ = []
                colab = types.ModuleType("google.colab")
                colab.drive = drive
                google.colab = colab
                source = setup_source(filename).replace('Path("/content/drive")', f"Path({str(drive_root)!r})")
                source = source.replace('Path("/content/CV-1")', f"Path({str(project)!r})")
                namespace = {}
                with patch.dict(sys.modules, {"google": google, "google.colab": colab}), \
                     patch.dict(os.environ, {}, clear=True), \
                     patch("pathlib.Path.cwd", return_value=Path("C:/cv1-test-no-project")), \
                     patch("os.chdir") as change_directory, patch("subprocess.run") as install, \
                     patch.object(sys, "path", sys.path.copy()):
                    exec(compile(source, filename, "exec"), namespace)
                    self.assertTrue(namespace["IN_COLAB"])
                    self.assertEqual(namespace["PROJECT_ROOT"], project)
                    if "PROFILE" in namespace:
                        self.assertEqual(namespace["PROFILE"], "full")
                    drive.mount.assert_called_once_with(str(drive_root))
                    change_directory.assert_called_once_with(project)
                    install.assert_called_once_with(
                        [sys.executable, "-m", "pip", "install", "--quiet", "-e", str(project)], check=True)
                    drive.mount.reset_mock()
                    with patch("zipfile.ZipFile", side_effect=AssertionError("must reuse existing checkout")):
                        exec(compile(source, filename, "exec"), {})
                    drive.mount.assert_not_called()

    def test_all_notebooks_default_to_full_and_persistent_outputs_only_in_colab(self):
        for filename, _, _ in NOTEBOOKS:
            nb = json.loads((ROOT / filename).read_text(encoding="utf-8"))
            assignments = [node for cell in nb["cells"] if cell["cell_type"] == "code"
                           for node in ast.parse("".join(cell["source"])).body
                           if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name)
                           and t.id in {"PROFILE", "SAVE_TO_DRIVE"} for t in node.targets)]
            for in_colab in (True, False):
                with self.subTest(notebook=filename, colab=in_colab), patch.dict(os.environ, {}, clear=True):
                    namespace = {"os": os, "IN_COLAB": in_colab}
                    exec(compile(ast.Module(body=assignments, type_ignores=[]), filename, "exec"), namespace)
                    self.assertEqual(namespace["PROFILE"], "full" if in_colab else "smoke")
                    self.assertEqual(namespace["SAVE_TO_DRIVE"], in_colab)


if __name__ == "__main__":
    unittest.main()
