"""Observed-source bridge inference and legacy-checkpoint rejection tests."""
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from unipoint.models.bridge import BridgeConfig, UniPointBridge
from unipoint.inference import bridge as infer
from unipoint.evaluation import behave as evaluate_smplh
from unipoint.evaluation.behave import _conditions, integrate_from_time
from unipoint.models.transformer import UniPoint, UniPointConfig
from unipoint.models.factory import build_denoiser, denoiser_from_checkpoint, default_method, network_evaluations, process_metadata, process_type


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
        self.temporary = tempfile.TemporaryDirectory(prefix="unipoint_bridge_integration_")
        self.root = Path(self.temporary.name)
        self.model_config = UniPointConfig(hidden_dim=16, depth=1, num_heads=4)
        self.source = torch.randn(2, 7, 3, generator=torch.Generator().manual_seed(17))
        self.source[:, :2] = 0
        self.source[:, 4] += 2
        self.input_path = self.root / "source.npy"
        np.save(self.input_path, self.source.numpy())

    def tearDown(self):
        self.temporary.cleanup()

    def checkpoint(self):
        torch.manual_seed(32)
        model = UniPoint(self.model_config)
        # Nonzero XYZ weights make real outputs sensitive to source states.
        nn.init.normal_(model.head.weight, std=0.1)
        model.head.bias.data.copy_(torch.tensor([0.1, 0.2, -0.1]))
        process = UniPointBridge(model, BridgeConfig(noise_scale=0.1, interval=32))
        metadata = process_metadata(process)
        checkpoint = {"model_config": asdict(self.model_config), "num_points": 7,
                      "model": process.state_dict(), **metadata}
        path = self.root / "bridge.pt"
        torch.save(checkpoint, path)
        return checkpoint, path

    def test_process_factory_rejects_legacy_and_loads_strict_bridge_weights(self):
        for legacy in ({}, {"model_type": "gaussian"}, {"model_type": "ema"}):
            with self.subTest(legacy=legacy), self.assertRaisesRegex(ValueError, "schrodinger_bridge"):
                denoiser_from_checkpoint(legacy)
        checkpoint, _ = self.checkpoint()
        self.assertEqual(checkpoint["model_type"], "schrodinger_bridge")
        loaded = denoiser_from_checkpoint(checkpoint)
        self.assertIsInstance(loaded, UniPointBridge)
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
                              UniPointBridge)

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
        original_sample, captured = UniPointBridge.sample, []

        def observing_sample(process, source, **kwargs):
            captured.append((source.clone(), kwargs.copy()))
            return original_sample(process, source, **kwargs)

        for method in ("ddpm",):
            results = []
            for repeat in range(2):
                output = self.root / f"{method}_{repeat}.npy"
                with patch.object(UniPointBridge, "sample", observing_sample), redirect_stdout(io.StringIO()):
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
            result = integrate_from_time(UniPointBridge(oracle), self.source, 0.0, 50, method=method)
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
        basic = ["--unipoint-checkpoint", str(path), "--regressor-checkpoint", "unused.pt",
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
