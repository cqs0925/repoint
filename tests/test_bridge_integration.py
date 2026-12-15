"""Observed-source bridge inference and legacy-checkpoint rejection tests."""
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from repoint.models.bridge import BridgeConfig, RestorationBridge
from repoint.inference import bridge as infer
from repoint.evaluation import behave as evaluate_smplh
from repoint.evaluation.native import NativeConditionWriter
from repoint.evaluation.behave import _conditions, integrate_from_time
from repoint.models.transformer import PointDenoiser, DenoiserConfig
from repoint.models.factory import build_denoiser, denoiser_from_checkpoint, default_method, network_evaluations, process_metadata, process_type


class CleanOracle(nn.Module):
    def __init__(self, clean):
        super().__init__()
        self.register_buffer("clean", clean.clone())
        self.times, self.states = [], []

    def forward(self, state, time):
        self.times.append(time.clone())
        self.states.append(state.clone())
        return self.clean.expand_as(state)


class BridgeIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="repoint_bridge_integration_")
        self.root = Path(self.temporary.name)
        self.model_config = DenoiserConfig(hidden_dim=16, depth=1, num_heads=4)
        self.source = torch.randn(2, 7, 3, generator=torch.Generator().manual_seed(17))
        self.source[:, :2] = 0
        self.source[:, 4] += 2
        self.input_path = self.root / "source.npy"
        np.save(self.input_path, self.source.numpy())

    def tearDown(self):
        self.temporary.cleanup()

    def checkpoint(self):
        torch.manual_seed(32)
        model = PointDenoiser(self.model_config)
        # Nonzero XYZ weights make real outputs sensitive to source states.
        nn.init.normal_(model.head.weight, std=0.1)
        model.head.bias.data.copy_(torch.tensor([0.1, 0.2, -0.1]))
        process = RestorationBridge(model, BridgeConfig(noise_scale=0.1, interval=32))
        metadata = process_metadata(process)
        checkpoint = {"model_config": asdict(self.model_config), "num_points": 7,
                      "model": process.state_dict(), **metadata}
        path = self.root / "bridge.pt"
        torch.save(checkpoint, path)
        return checkpoint, path

    def test_evaluator_resumes_original_checkpoint_identity_without_rewriting_it(self):
        previous = {"examplepoint_checkpoint": "/checkpoints/bridge.pt", "examplepoint_checkpoint_sha256": "abc",
                    "samples": 32, "protocol": {"steps": 50}}
        expected = {"repoint_checkpoint": "/checkpoints/bridge.pt", "repoint_checkpoint_sha256": "abc",
                    "samples": 32, "protocol": {"steps": 50}}
        path = self.root / "evaluation_identity.json"
        original = json.dumps(previous, indent=3)
        path.write_text(original)
        digest = hashlib.sha256(json.dumps(previous, sort_keys=True).encode()).hexdigest()
        restored_digest = evaluate_smplh.evaluation_digest(path, expected)
        self.assertEqual(restored_digest, digest)
        complete = self.root / "clean"
        complete.mkdir()
        (complete / "metrics.json").write_text(json.dumps({"identity_sha256": digest, "samples": 32}))
        self.assertTrue(evaluate_smplh.ConditionWriter(self.root, "clean", 32, 4, restored_digest).completed)
        partial = NativeConditionWriter(self.root, "original_50", 32, 4, 24, digest)
        (partial.partial / "progress.json").write_text(json.dumps({"completed_samples": 3}))
        resumed = NativeConditionWriter(self.root, "original_50", 32, 4, 24, restored_digest)
        self.assertEqual(resumed.cursor, 3)
        self.assertEqual(path.read_text(), original)
        for change in ({"repoint_checkpoint": "/other.pt"}, {"repoint_checkpoint_sha256": "xyz"},
                       {"protocol": {"steps": 25}}, {"samples": 1}):
            with self.assertRaisesRegex(ValueError, "different evaluation identity"):
                evaluate_smplh.evaluation_digest(path, dict(expected, **change))
        path.unlink()
        new_digest = evaluate_smplh.evaluation_digest(path, expected)
        self.assertEqual(json.loads(path.read_text()), expected)
        self.assertNotEqual(new_digest, digest)
        mixed = {**previous, "repoint_checkpoint": "/other.pt"}
        path.write_text(json.dumps(mixed))
        with self.assertRaisesRegex(ValueError, "Conflicting Bridge checkpoint fields"):
            evaluate_smplh.evaluation_digest(path, expected)

        self.assertEqual(evaluate_smplh.evaluation_args(["--examplepoint-checkpoint=old.pt"]),
                         ["--repoint-checkpoint=old.pt"])

    def test_process_factory_rejects_legacy_and_loads_strict_bridge_weights(self):
        for legacy in ({}, {"model_type": "gaussian"}, {"model_type": "ema"}):
            with self.subTest(legacy=legacy), self.assertRaisesRegex(ValueError, "schrodinger_bridge"):
                denoiser_from_checkpoint(legacy)
        checkpoint, _ = self.checkpoint()
        self.assertEqual(checkpoint["model_type"], "schrodinger_bridge")
        loaded = denoiser_from_checkpoint(checkpoint)
        self.assertIsInstance(loaded, RestorationBridge)
        self.assertEqual(default_method(loaded), "ddpm")
        self.assertEqual(loaded.config.serialized(), checkpoint["bridge_config"])
        for key, weight in loaded.state_dict().items():
            torch.testing.assert_close(weight, checkpoint["model"][key], rtol=0, atol=0)
        for frame in (None, "independent_clean"):
            old_coordinates = dict(checkpoint, bridge_config=dict(checkpoint["bridge_config"]))
            if frame is None:
                old_coordinates["bridge_config"].pop("endpoint_frame")
            else:
                old_coordinates["bridge_config"]["endpoint_frame"] = frame
            with self.subTest(frame=frame), self.assertRaisesRegex(ValueError, "source_frame_v1"):
                denoiser_from_checkpoint(old_coordinates)
        broken = dict(checkpoint)
        broken["model"] = dict(checkpoint["model"])
        broken["model"].pop("net.head.bias")
        with self.assertRaisesRegex(RuntimeError, "Missing key"):
            denoiser_from_checkpoint(broken)
        missing = dict(checkpoint)
        missing.pop("bridge_config")
        with self.assertRaisesRegex(ValueError, "bridge_config"):
            denoiser_from_checkpoint(missing)
        with self.assertRaisesRegex(ValueError, "schrodinger_bridge"):
            process_type({"model_type": "mystery"})
        self.assertEqual(process_type({"model_type": "ema", "process_type": "schrodinger_bridge"}),
                         "schrodinger_bridge")
        self.assertIsInstance(build_denoiser(self.model_config, BridgeConfig(), "schrodinger_bridge"),
                              RestorationBridge)

    def test_cli_rejects_legacy_checkpoint_before_creating_output(self):
        checkpoint, path = self.checkpoint()
        checkpoint["model_type"] = checkpoint["process_type"] = "gaussian"
        torch.save(checkpoint, path)
        output = self.root / "rejected_result.npy"
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "schrodinger_bridge"):
            infer.main(["--checkpoint", str(path), "--output", str(output),
                        "--input", str(self.input_path), "--steps", "3", "--device", "cpu"])
        self.assertFalse(output.exists())

    def test_real_bridge_cli_passes_source_unchanged_and_repeats_seed(self):
        _, path = self.checkpoint()
        original_sample, captured = RestorationBridge.sample, []

        def observing_sample(process, source, **kwargs):
            captured.append((source.clone(), kwargs.copy()))
            return original_sample(process, source, **kwargs)

        for method in ("ddpm",):
            results = []
            for repeat in range(2):
                output = self.root / f"{method}_{repeat}.npy"
                with patch.object(RestorationBridge, "sample", observing_sample), redirect_stdout(io.StringIO()):
                    infer.main(["--checkpoint", str(path), "--output", str(output),
                                "--input", str(self.input_path), "--steps", "4", "--method", method,
                                "--seed", "14", "--device", "cpu"])
                results.append(np.load(output))
                observed, options = captured[-1]
                torch.testing.assert_close(observed, self.source, rtol=0, atol=0)
                self.assertEqual(options["start_time"], 0)
                self.assertEqual(options["method"], method)
                self.assertTrue(np.isfinite(results[-1]).all())
            np.testing.assert_array_equal(results[0], results[1])

    def test_bridge_cli_rejects_unconditional_mixing_and_flow_methods(self):
        _, path = self.checkpoint()
        basic = ["--checkpoint", str(path), "--output", str(self.root / "unused.npy"), "--device", "cpu"]
        cases = [[], ["--noise", str(self.input_path)],
                 ["--input", str(self.input_path), "--input-noise", "gaussian"],
                 ["--input", str(self.input_path), "--method", "ode"],
                 ["--input", str(self.input_path), "--method", "heun"],
                 ["--input", str(self.input_path), "--method", "euler"],
                 ["--input", str(self.input_path), "--start-time", "0.75"]]
        for extra in cases:
            with self.subTest(extra=extra), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
                infer.main(basic + extra)
            self.assertEqual(raised.exception.code, 2)
            self.assertFalse((self.root / "unused.npy").exists())

    def test_bridge_conditions_and_shared_integrator_50_evaluations(self):
        conditions = _conditions(SimpleNamespace(mode="bridge", steps=50, sampling_start_time=0.0))
        self.assertEqual(conditions, {"clean": ("clean", None), "original_input": ("original_input", None),
                                      "original_50": ("original_integrated", 0.0)})
        target = self.source + 0.1
        for method in (None, "ddpm"):
            oracle = CleanOracle(target)
            result = integrate_from_time(RestorationBridge(oracle), self.source, 0.0, 50, method=method)
            torch.testing.assert_close(result, target, rtol=0, atol=0)
            self.assertEqual(len(oracle.times), 50)
            torch.testing.assert_close(oracle.states[0], self.source, rtol=0, atol=0)
            torch.testing.assert_close(oracle.times[0], torch.zeros(2))
            self.assertTrue(all(bool((time < 1).all()) for time in oracle.times))
        self.assertEqual(network_evaluations(50, "ddpm"), 50)
        with self.assertRaisesRegex(ValueError, "ddpm"):
            network_evaluations(50, "heun")

    def test_evaluation_invalid_bridge_protocol_rejected_early(self):
        _, path = self.checkpoint()
        basic = ["--repoint-checkpoint", str(path), "--regressor-checkpoint", "unused.pt",
                 "--cache-dir", "unused_cache", "--output-dir", str(self.root / "unused_evaluation"),
                 "--device", "cpu"]
        cases = (["--mode", "direct"], ["--method", "heun"],
                 ["--sampling-start-time", "0.75"], ["--input-source", "clean"])
        for extra in cases:
            with self.subTest(extra=extra), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
                evaluate_smplh.main(basic + extra)
            self.assertEqual(raised.exception.code, 2)

    def test_index_reads_only_the_selected_frame(self):
        actual = infer._read_points(str(self.input_path), 1)
        torch.testing.assert_close(actual, self.source[1:2])
        with self.assertRaisesRegex(ValueError, "--index"):
            infer._read_points(str(self.input_path), 2)

if __name__ == "__main__":
    unittest.main()
