"""CPU integration checks for bridge training, paired artifacts, and exact resume."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader

from repoint.models.factory import denoiser_from_checkpoint, process_type
from repoint.training import bridge as train_large
from scripts.checkpoint_files import OLD_PARENTS


def assert_same(test, left, right):
    if isinstance(left, torch.Tensor):
        test.assertTrue(torch.equal(left, right))
    elif isinstance(left, dict):
        test.assertEqual(left.keys(), right.keys())
        for key in left:
            assert_same(test, left[key], right[key])
    elif isinstance(left, (tuple, list)):
        test.assertEqual(type(left), type(right))
        test.assertEqual(len(left), len(right))
        for a, b in zip(left, right):
            assert_same(test, a, b)
    else:
        test.assertEqual(left, right)


class BridgeTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="repoint_bridge_training_")
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        rng = np.random.default_rng(47)
        self.clean = rng.normal(size=(5, 8, 3)).astype(np.float32)
        self.source = self.clean + rng.uniform(-0.05, 0.05, self.clean.shape).astype(np.float32)
        for name, array in (("train_points", self.clean), ("train_source", self.source),
                            ("test_points", self.clean[:2] + 0.7),
                            ("test_source", self.source[:2] + 0.7)):
            np.save(self.directory / f"{name}.npy", array)
        self.config = {
            "format_version": 1,
            "model_type": "schrodinger_bridge",
            "model_config": {"hidden_dim": 16, "depth": 1, "num_heads": 4,
                             "tokenizer": "linear", "dropout": 0.1},
            "bridge_config": {"interval": 16, "endpoint_frame": "source_frame_v1"},
            "data": {"train_path": "train_points.npy", "train_source_path": "train_source.npy",
                     "test_path": "test_points.npy", "test_source_path": "test_source.npy"},
            "training": {"epochs": 2, "batch_size": 2, "precision": "bf16", "num_workers": 0,
                         "lr": 0.001, "warmup_epochs": 1, "probe_samples": 2,
                         "sample_every_epochs": 2, "sample_count": 1, "sample_steps": 3,
                         "probe_times": [0.25, 0.75], "checkpoint_every_steps": 3},
        }
        metadata = {"status": "complete", "coordinate_protocol": "source_frame_v1",
                    "splits": {"train": {"points_file": "train_points.npy", "source_points_file": "train_source.npy"},
                               "test": {"points_file": "test_points.npy", "source_points_file": "test_source.npy"}}}
        (self.directory / "metadata.json").write_text(json.dumps(metadata))
        self.config_path = self.directory / "config.json"
        self.write_config()

    def write_config(self):
        self.config_path.write_text(json.dumps(self.config))

    def run_large(self, output, *extra):
        with redirect_stdout(StringIO()):
            train_large.main(["--config", str(self.config_path), "--output-dir", str(output),
                              "--device", "cpu", *extra])

    def test_renamed_parent_resume_checks_bytes_and_all_other_settings(self):
        directory = self.directory / "pretrain"
        directory.mkdir()
        current = directory / "synthetic_300.pt"
        current.write_bytes(b"released parent")
        historic = directory / OLD_PARENTS[current.name]
        original = {"checkpoint": str(historic), "weights": "ema"}
        config = {"initialization": {**original, "checkpoint": str(current)}}
        restored = {
            "training_config": {"initialization": original},
            "initialization": {"checkpoint": str(historic), "sha256": train_large.file_sha256(current)},
        }
        self.assertTrue(train_large.resume_config_matches(restored, config))
        self.assertFalse(train_large.resume_config_matches(restored, {**config, "other": 3}))
        other_weights = {**config["initialization"], "weights": "model"}
        self.assertFalse(train_large.resume_config_matches(restored, {"initialization": other_weights}))
        current.write_bytes(b"different parent")
        self.assertFalse(train_large.resume_config_matches(restored, config))
        current.unlink()
        self.assertFalse(train_large.resume_config_matches(restored, config))
        self.assertTrue(train_large.resume_config_matches(restored, restored["training_config"]))

    def test_metric_training_exports_coordinate_identity_with_finite_endpoint_probes(self):
        normalization = {"name": "source_center_fixed_metric_v1", "scale_m": 1.0, "unit": "meters"}
        path = self.directory / "metadata.json"
        metadata = json.loads(path.read_text())
        metadata["normalization"] = normalization
        path.write_text(json.dumps(metadata))
        self.config["training"].update(epochs=1, probe_times=[0.05, 0.25, 0.5, 0.75, 0.95])
        self.config["bridge_config"]["noise_scale"] = 0.1
        self.write_config()
        output = self.directory / "metric_run"
        self.run_large(output)
        ema = torch.load(output / "ema.pt", map_location="cpu", weights_only=True)
        manifest = json.loads((output / "manifest.json").read_text())
        self.assertEqual(ema["data_signature"], manifest["data_signature"])
        self.assertEqual(ema["data_signature"]["coordinate_protocol"]["normalization"], normalization)
        final = torch.load(output / "latest.pt", map_location="cpu", weights_only=True)
        self.assertTrue(np.isfinite(final["epoch_metrics"][0]["train_bridge_loss"]))
        self.assertTrue(np.isfinite(final["epoch_metrics"][0]["train_probe"]["bridge_loss"]))

    def test_bridge_resume_preserves_optimizer_ema_rng_metrics_and_paired_samples(self):
        self.config["training"]["sample_visualization"] = True
        self.write_config()
        continuous, resumed = self.directory / "continuous", self.directory / "resumed"
        self.run_large(continuous)
        with patch.object(train_large, "make_dataset", wraps=train_large.make_dataset) as loader:
            self.run_large(resumed, "--max-steps", "2")
            self.assertEqual([call.args[1] for call in loader.call_args_list], ["train"])
        partial = torch.load(resumed / "latest.pt", map_location="cpu", weights_only=True)
        self.assertFalse(partial["completed"])
        self.assertIsNone(partial["test_result"])
        self.assertFalse((resumed / "test_metrics.json").exists())
        self.assertEqual(partial["global_step"], 2)
        self.run_large(resumed, "--resume", "required")
        full = torch.load(continuous / "latest.pt", map_location="cpu", weights_only=True)
        recovered = torch.load(resumed / "latest.pt", map_location="cpu", weights_only=True)
        for key in ("model", "model_ema", "optimizer", "scheduler", "rng", "epoch_metrics",
                    "test_result", "global_step", "samples_seen", "completed"):
            assert_same(self, full[key], recovered[key])
        self.assertEqual(recovered["samples_seen"], 10)
        self.assertEqual(recovered["global_step"], 6)
        self.assertEqual(recovered["test_result"]["samples"], 2)
        self.assertEqual(recovered["test_result"]["checkpoint_selection"], "final_epoch_only")
        self.assertIn("train_bridge_loss", recovered["epoch_metrics"][0])
        self.assertIn("bridge_loss", recovered["epoch_metrics"][0]["train_probe"])
        ema = torch.load(resumed / "ema.pt", map_location="cpu", weights_only=True)
        self.assertEqual(ema["model_type"], "schrodinger_bridge")
        self.assertEqual(ema["weights_type"], "ema")
        assert_same(self, ema["model"], recovered["model_ema"])
        denoiser = denoiser_from_checkpoint(ema)
        self.assertEqual(denoiser.model_type, "schrodinger_bridge")
        manifest = json.loads((resumed / "manifest.json").read_text())
        self.assertFalse(manifest["train_probe_is_validation"])
        self.assertIn("source", manifest["data_signature"]["train"])
        self.assertEqual(ema["data_signature"], manifest["data_signature"])
        self.assertEqual(manifest["source_kind"], "paired_file")
        first = continuous / "samples" / "epoch_0002"
        second = resumed / "samples" / "epoch_0002"
        for name in ("generated.npy", "training_reference.npy", "source.npy", "reconstructed.npy"):
            a, b = np.load(first / name), np.load(second / name)
            np.testing.assert_array_equal(a, b)
            self.assertEqual(a.shape, (1, 8, 3))
        np.testing.assert_array_equal(np.load(second / "source.npy"), self.source[:1])
        self.assertTrue((second / "reconstruction.png").is_file())
        self.assertTrue(json.loads((second / "metadata.json").read_text())["paired"])

    def test_config_defaults_bridge_only_and_split_independence(self):
        resolved = train_large.read_config(self.config_path)
        self.assertEqual(resolved["training"]["sample_method"], "ddpm")
        self.assertIs(resolved["training"]["sample_visualization"], False)
        self.config["data"]["test_source_path"] = "train_source.npy"
        self.write_config()
        with self.assertRaisesRegex(ValueError, "independent"):
            train_large.read_config(self.config_path)
        self.config.pop("model_type")
        self.config.pop("bridge_config")
        self.config["data"] = {"train_path": "train_points.npy", "test_path": "test_points.npy"}
        self.write_config()
        default_bridge = train_large.read_config(self.config_path)
        self.assertEqual(default_bridge["model_type"], "schrodinger_bridge")
        self.assertNotIn("denoiser_config", default_bridge)
        self.assertEqual(default_bridge["training"]["sample_method"], "ddpm")
        self.config["model_type"] = "gaussian"
        self.write_config()
        with self.assertRaisesRegex(ValueError, "only schrodinger_bridge"):
            train_large.read_config(self.config_path)
        self.config.pop("model_type")
        self.config["denoiser_config"] = {}
        self.write_config()
        with self.assertRaisesRegex(ValueError, "only schrodinger_bridge"):
            train_large.read_config(self.config_path)

    def test_default_outputs_keep_metrics_and_final_ema_without_samples(self):
        output = self.directory / "minimal_outputs"
        self.run_large(output, "--max-steps", "1")
        self.assertTrue((output / "latest.pt").is_file())
        self.assertFalse((output / "ema.pt").exists())
        self.assertFalse((output / "training_summary.png").exists())
        self.assertFalse((output / "samples").exists())
        self.run_large(output, "--resume", "required")
        final = torch.load(output / "latest.pt", map_location="cpu", weights_only=True)
        ema = torch.load(output / "ema.pt", map_location="cpu", weights_only=True)
        self.assertTrue(final["completed"])
        self.assertTrue(ema["completed"])
        assert_same(self, final["model_ema"], ema["model"])
        self.assertFalse((output / "samples").exists())
        self.assertEqual(len((output / "metrics.jsonl").read_text().splitlines()), 2)
        self.assertTrue((output / "step_metrics.jsonl").is_file())
        self.assertTrue((output / "test_metrics.json").is_file())
        self.assertEqual({path.name for path in output.glob("*.pt")}, {"latest.pt", "ema.pt"})
        self.assertEqual({path.relative_to(output).as_posix() for path in output.rglob("*.png")},
                         {"training_summary.png"})
        self.assertFalse(any(output.rglob("*.npy")))
        self.assertFalse(any(output.rglob("*.npz")))
        from matplotlib import image as mpl_image
        summary = mpl_image.imread(output / "training_summary.png")
        self.assertGreater(summary.shape[1], summary.shape[0])
        self.assertGreater(float(summary.std()), 0.01)

    def test_completed_resume_recovers_interrupted_final_export_without_retraining(self):
        output = self.directory / "interrupted_final_export"
        with patch.object(train_large, "export_final_artifacts", side_effect=RuntimeError("export interrupted")):
            with self.assertRaisesRegex(RuntimeError, "export interrupted"):
                self.run_large(output)
        latest_bytes = (output / "latest.pt").read_bytes()
        final = torch.load(output / "latest.pt", map_location="cpu", weights_only=True)
        self.assertTrue(final["completed"])
        self.assertFalse((output / "ema.pt").exists())
        self.assertFalse((output / "training_summary.png").exists())
        (output / "test_metrics.json").unlink()
        with patch.object(train_large, "evaluate", side_effect=AssertionError("completed run evaluated")), \
                patch.object(train_large.torch.optim.AdamW, "step", side_effect=AssertionError("completed run trained")):
            self.run_large(output, "--resume", "required")
            ema_bytes = (output / "ema.pt").read_bytes()
            summary_bytes = (output / "training_summary.png").read_bytes()
            self.run_large(output, "--resume", "required")
        self.assertEqual((output / "latest.pt").read_bytes(), latest_bytes)
        self.assertEqual((output / "ema.pt").read_bytes(), ema_bytes)
        self.assertEqual((output / "training_summary.png").read_bytes(), summary_bytes)
        ema = torch.load(output / "ema.pt", map_location="cpu", weights_only=True)
        assert_same(self, ema["model"], final["model_ema"])
        self.assertEqual(json.loads((output / "test_metrics.json").read_text()), final["test_result"])
        self.assertEqual({path.name for path in output.glob("*.pt")}, {"latest.pt", "ema.pt"})
        self.assertEqual({path.relative_to(output).as_posix() for path in output.rglob("*.png")},
                         {"training_summary.png"})
        self.assertFalse((output / "samples").exists())

    def test_sample_visualization_requires_an_actual_boolean(self):
        for value in (0, 1, "false", None, [], {}):
            with self.subTest(value=value):
                self.config["training"]["sample_visualization"] = value
                self.write_config()
                with self.assertRaisesRegex(ValueError, "sample_visualization must be a boolean"):
                    train_large.read_config(self.config_path)

    def test_retained_25_epoch_checkpoints_resume_exactly_and_survive_completion(self):
        self.config["training"].update(epochs=50, batch_size=5, precision="fp32",
                                       checkpoint_every_epochs=25, sample_visualization=False)
        self.write_config()
        output = self.directory / "retained"
        self.run_large(output)
        paths = sorted((output / "checkpoints").glob("*.pt"))
        self.assertEqual([path.name for path in paths], ["epoch_0025.pt", "epoch_0050.pt"])
        self.assertTrue((output / "checkpoints" / "README.md").is_file())
        halfway = torch.load(paths[0], map_location="cpu", weights_only=True)
        self.assertEqual(halfway["epoch"], 25)
        self.assertEqual(halfway["progress"]["next_batch"], 0)
        self.assertEqual(halfway["scheduler"]["next_step"], 25)
        self.assertEqual(len(halfway["epoch_metrics"]), 25)
        self.assertFalse(halfway["completed"])
        self.assertIsNone(halfway["test_result"])
        self.assertTrue(halfway["optimizer"]["state"])
        self.assertEqual(halfway["training_config"], train_large.read_config(self.config_path))
        final = torch.load(output / "latest.pt", map_location="cpu", weights_only=True)
        retained_final = torch.load(paths[1], map_location="cpu", weights_only=True)
        assert_same(self, final, retained_final)

        recovered_output = self.directory / "retained_recovery"
        recovered_output.mkdir()
        (recovered_output / "latest.pt").write_bytes(paths[0].read_bytes())
        self.run_large(recovered_output, "--resume", "required")
        recovered = torch.load(recovered_output / "latest.pt", map_location="cpu", weights_only=True)
        for key in ("model", "model_ema", "optimizer", "scheduler", "rng", "epoch_metrics",
                    "step_metrics", "test_result", "global_step", "samples_seen", "completed"):
            assert_same(self, final[key], recovered[key])

        # Restore a missed final copy without another optimizer step or evaluation.
        paths[1].unlink()
        with patch.object(train_large.torch.optim.AdamW, "step", side_effect=AssertionError("retrained")), \
                patch.object(train_large, "evaluate", side_effect=AssertionError("reevaluated")):
            self.run_large(output, "--resume", "required")
        self.assertEqual(paths[1].read_bytes(), (output / "latest.pt").read_bytes())

    def test_epoch_checkpoint_copy_failure_preserves_existing_snapshot(self):
        output = self.directory / "copy_failure"
        directory = output / "checkpoints"
        directory.mkdir(parents=True)
        (output / "latest.pt").write_bytes(b"new full recovery state")
        target = directory / "epoch_0025.pt"
        target.write_bytes(b"previous complete snapshot")
        snapshot = {"epoch": 25, "progress": {"next_batch": 0}}
        def interrupted_copy(source, temporary):
            Path(temporary).write_bytes(b"incomplete")
            raise OSError("copy interrupted")
        with patch.object(train_large.shutil, "copyfile", side_effect=interrupted_copy):
            with self.assertRaisesRegex(OSError, "copy interrupted"):
                train_large.retain_epoch_checkpoint(output, snapshot, 25)
        self.assertEqual(target.read_bytes(), b"previous complete snapshot")
        self.assertFalse(any(directory.glob("*.tmp")))
        self.assertIsNone(train_large.retain_epoch_checkpoint(output,
            {"epoch": 25, "progress": {"next_batch": 1}}, 25))

    def test_checkpoint_epoch_interval_is_optional_and_validated(self):
        self.assertNotIn("checkpoint_every_epochs", train_large.read_config(self.config_path)["training"])
        for value in (-1, True, 1.5, "25", None):
            with self.subTest(value=value):
                self.config["training"]["checkpoint_every_epochs"] = value
                self.write_config()
                with self.assertRaisesRegex(ValueError, "checkpoint_every_epochs must be a nonnegative integer"):
                    train_large.read_config(self.config_path)
        self.config["training"]["checkpoint_every_epochs"] = 0
        self.write_config()
        self.assertEqual(train_large.read_config(self.config_path)["training"]["checkpoint_every_epochs"], 0)

    def test_synthetic_sources_are_deterministic_and_do_not_consume_training_rng(self):
        self.config["data"].pop("train_source_path")
        self.config["corruption_config"] = {"dropout": 0.4, "occlusion": 0.2}
        self.write_config()
        resolved = train_large.read_config(self.config_path)
        dataset = train_large.make_dataset(resolved, "train")
        before = torch.get_rng_state().clone()
        first = dataset[0]
        again = dataset[0]
        torch.testing.assert_close(first["source"], again["source"])
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertEqual(first["clean"].shape, first["source"].shape)
        self.assertFalse(torch.equal(first["source"], first["clean"]))
        self.assertNotIn("source", train_large.data_signature(dataset))

    def test_spawn_workers_reopen_paired_and_synthetic_memmaps(self):
        for paired in (True, False):
            if not paired:
                self.config["data"].pop("train_source_path")
                self.write_config()
            dataset = train_large.make_dataset(train_large.read_config(self.config_path), "train")
            loader = DataLoader(dataset, batch_size=2, num_workers=1,
                                multiprocessing_context="spawn")
            batches = list(loader)
            clean = torch.cat([batch["clean"] for batch in batches])
            source = torch.cat([batch["source"] for batch in batches])
            self.assertEqual(len(clean), len(dataset))
            for index in range(len(dataset)):
                torch.testing.assert_close(clean[index], dataset[index]["clean"])
                torch.testing.assert_close(source[index], dataset[index]["source"])

    def test_resume_rejects_missing_or_independent_checkpoint_coordinates(self):
        output = self.directory / "resume_coordinates"
        self.run_large(output, "--max-steps", "1")
        original = torch.load(output / "latest.pt", map_location="cpu", weights_only=True)
        for frame in (None, "independent_clean"):
            changed = dict(original, bridge_config=dict(original["bridge_config"]))
            if frame is None:
                changed["bridge_config"].pop("endpoint_frame")
            else:
                changed["bridge_config"]["endpoint_frame"] = frame
            torch.save(changed, output / "latest.pt")
            before = (output / "latest.pt").read_bytes()
            with self.subTest(frame=frame), self.assertRaisesRegex(ValueError, "source_frame_v1"):
                self.run_large(output, "--resume", "required")
            self.assertEqual((output / "latest.pt").read_bytes(), before)

    def test_training_cli_bridge_checkpoint_factory(self):
        output = self.directory / "bridge_checkpoint"
        self.run_large(output, "--max-steps", "1")
        checkpoint = torch.load(output / "latest.pt", map_location="cpu", weights_only=True)
        self.assertEqual(process_type(checkpoint), "schrodinger_bridge")
        model = denoiser_from_checkpoint(checkpoint)
        self.assertEqual(checkpoint["global_step"], 1)
        self.assertEqual(model.config.noise_scale, 0.1)
        self.assertNotIn("denoiser_config", checkpoint)


if __name__ == "__main__":
    unittest.main()
