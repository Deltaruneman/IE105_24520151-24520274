"""Checks for the Colab-to-Render artifact transfer, without network or ML dependencies."""
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import render_deploy


class RenderBundleTests(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.root = Path(self.scratch.name)
        self.artifacts = self.root / "trained"
        self.artifacts.mkdir()
        (self.artifacts / "models.joblib").write_bytes(b"model-fixture")
        (self.artifacts / "metrics.json").write_text('{"model": "demo"}', encoding="utf-8")
        self.archive = self.root / "bundle.zip"
        self.destination = self.root / "downloaded"

    def export(self):
        with patch("render_deploy.importlib.metadata.version", return_value="1.2.3"):
            render_deploy.export_bundle(self.artifacts, self.archive)

    def test_export_and_unpack_preserve_model_metrics_and_constraints(self):
        self.export()
        render_deploy.unpack_bundle(self.archive, self.destination)
        self.assertEqual((self.destination / "models.joblib").read_bytes(), b"model-fixture")
        self.assertEqual(json.loads((self.destination / "metrics.json").read_text()), {"model": "demo"})
        expected = "".join(f"{name}==1.2.3\n" for name in render_deploy.PACKAGES)
        self.assertEqual((self.destination / "constraints.txt").read_text(), expected)

    def test_export_rejects_missing_model(self):
        (self.artifacts / "models.joblib").unlink()
        with self.assertRaisesRegex(ValueError, "Train the model first"):
            render_deploy.export_bundle(self.artifacts, self.archive)

    def test_unpack_rejects_unexpected_archive_paths(self):
        self.export()
        with zipfile.ZipFile(self.archive, "a") as bundle:
            bundle.writestr("../outside.txt", "unexpected")
        with self.assertRaisesRegex(ValueError, "Invalid bundle"):
            render_deploy.unpack_bundle(self.archive, self.destination)
        self.assertFalse(self.destination.exists())
        self.assertFalse((self.root / "outside.txt").exists())

    def test_unpack_rejects_wrong_python_version(self):
        self.export()
        with patch("render_deploy.platform.python_version", return_value="0.0.1"):
            with self.assertRaisesRegex(ValueError, "PYTHON_VERSION"):
                render_deploy.unpack_bundle(self.archive, self.destination)
        self.assertFalse(self.destination.exists())

    def test_fetch_requires_drive_link(self):
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(ValueError, "IE105_DRIVE_BUNDLE_URL"):
                render_deploy.fetch_bundle(self.destination)

    def test_fetch_downloads_and_unpacks_bundle(self):
        self.export()
        import shutil
        from types import SimpleNamespace
        def download(**kwargs):
            shutil.copyfile(self.archive, kwargs["output"])
            return kwargs["output"]
        with patch.dict("sys.modules", {"gdown": SimpleNamespace(download=download)}):
            with patch.dict("os.environ", {"IE105_DRIVE_BUNDLE_URL": "https://drive.google.com/file/d/demo/view"}):
                render_deploy.fetch_bundle(self.destination)
        self.assertEqual((self.destination / "models.joblib").read_bytes(), b"model-fixture")


if __name__ == "__main__":
    unittest.main()
