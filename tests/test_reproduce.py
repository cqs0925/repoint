"""Exercise archive installation and full-vs-prefix reference reporting without real weights."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from scripts import reproduce


class ReproductionTests(unittest.TestCase):
    def test_installs_and_checks_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "geometry.zip"
            target = root / "geometry"
            with ZipFile(source, "w") as archive:
                archive.writestr("test/records.jsonl", b"one row\n")
            reproduce.install_geometry(source, target)
            reproduce.install_geometry(source, target)
            (target / "test/records.jsonl").write_bytes(b"bad row\n")
            with self.assertRaisesRegex(ValueError, "checksum"):
                reproduce.install_geometry(source, target)

    def test_installs_selected_checkpoint_pair_and_parent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "weights.zip"
            names = ["checkpoints/behave/bridge.pt", "checkpoints/behave/regressor.pt",
                     "checkpoints/pretrain/pt015_epoch85.pt", "checkpoints/pretrain/pt004.pt"]
            files = [{"path": name, "sha256": hashlib.sha256(name.encode()).hexdigest()} for name in names]
            with ZipFile(source, "w") as archive:
                for name in names:
                    archive.writestr(name, name)
                archive.writestr("checkpoints/MANIFEST.json", json.dumps(
                    {"files": files, "archived_full_tests": {"behave": {"samples": 9179}}}))
            with patch.object(reproduce, "ROOT", root):
                self.assertEqual(reproduce.install_weights(source, "behave")["samples"], 9179)
                self.assertTrue(all((root / f).is_file() for f in names[:3]))
                self.assertFalse((root / names[3]).exists())
                (root / names[0]).write_bytes(b"another model")
                with self.assertRaisesRegex(ValueError, "different checkpoint"):
                    reproduce.install_weights(source, "behave")

    def test_partial_summary_cannot_be_reported_as_full(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "summary.json").write_text(json.dumps(
                {"status": "complete", "samples": 1, "full_test": False}))
            with self.assertRaisesRegex(ValueError, "split coverage"):
                reproduce.report(directory, directory, {"samples": 9179}, 9179)
