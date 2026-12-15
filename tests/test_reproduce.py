"""Exercise archive installation and full-vs-prefix reference reporting without real weights."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from scripts import reproduce
from scripts.checkpoint_files import OLD_PARENTS, installed_parent, same_parent_aliases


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
                     "checkpoints/pretrain/original-large.pt", "checkpoints/pretrain/original-small.pt"]
            files = [{"path": name, "sha256": hashlib.sha256(name.encode()).hexdigest()} for name in names]
            for entry, count in zip(files[2:], (1000, 300)):
                entry.update(role="transfer_initialization", num_points=count)
            with ZipFile(source, "w") as archive:
                for name in names:
                    archive.writestr(name, name)
                archive.writestr("checkpoints/MANIFEST.json", json.dumps(
                    {"files": files, "archived_full_tests": {"behave": {"samples": 9179}}}))
            with patch.object(reproduce, "ROOT", root):
                self.assertEqual(reproduce.install_weights(source, "behave")["samples"], 9179)
                self.assertTrue(all((root / f).is_file() for f in names[:2]))
                self.assertEqual((root / "checkpoints/pretrain/synthetic_1000.pt").read_text(), names[2])
                self.assertFalse((root / names[3]).exists())
                (root / names[0]).write_bytes(b"another model")
                with self.assertRaisesRegex(ValueError, "different checkpoint"):
                    reproduce.install_weights(source, "behave")

    def test_directly_extracted_parent_from_component_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoints = Path(tmp) / "checkpoints"
            metadata = checkpoints / "manifests"
            metadata.mkdir(parents=True)
            original = checkpoints / "pretrain" / "original.pt"
            original.parent.mkdir()
            original.write_bytes(b"weights")
            (metadata / "component.json").write_text(json.dumps({"files": [
                {"path": "checkpoints/pretrain/original.pt", "role": "transfer_initialization", "num_points": 300}
            ]}))
            self.assertEqual(installed_parent(original.with_name("synthetic_300.pt")), original)
            other = original.with_name("synthetic_1000.pt")
            self.assertEqual(installed_parent(other), other)

    def test_directly_installed_parent_without_manifests(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "checkpoints" / "pretrain"
            directory.mkdir(parents=True)
            historical = directory / OLD_PARENTS["synthetic_300.pt"]
            published = directory / "synthetic_300.pt"
            historical.write_bytes(b"weights")
            self.assertEqual(installed_parent(published), historical)
            self.assertTrue(same_parent_aliases(historical, published))
            self.assertFalse(same_parent_aliases(historical, published.with_name("synthetic_1000.pt")))
            self.assertFalse(same_parent_aliases(historical, published.parent.parent / published.name))

    def test_partial_summary_cannot_be_reported_as_full(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "summary.json").write_text(json.dumps(
                {"status": "complete", "samples": 1, "full_test": False}))
            with self.assertRaisesRegex(ValueError, "split coverage"):
                reproduce.report(directory, directory, {"samples": 9179}, 9179)
