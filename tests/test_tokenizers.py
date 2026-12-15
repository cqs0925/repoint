"""Synthetic correctness checks for learned tokenizers and feature propagation."""

import io
import unittest
from dataclasses import asdict
from unittest.mock import Mock, patch

import torch

from repoint.models.transformer import PointDenoiser, DenoiserConfig, model_config_for_size
from repoint.modules.tokenizers import TokenizerOutput, _farthest_point_indices, _interpolate, _try_accelerated_fps, build_tokenizer


class TokenizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(31)

    @staticmethod
    def tokenizer(kind, groups=5, neighbors=7):
        return build_tokenizer(kind, 16, num_groups=groups, group_size=neighbors, backend="torch")

    def test_shapes_restore_point_count_and_train_encoder_and_decoder(self):
        for kind in ("mlp", "pointnet_group", "fps_voronoi", "pointnet2"):
            with self.subTest(kind=kind):
                tokenizer = self.tokenizer(kind)
                points = torch.randn(2, 29, 3, requires_grad=True)
                original = points.detach().clone()
                encoding = tokenizer(points)
                count = 29 if kind == "mlp" else 5
                self.assertIsInstance(encoding, TokenizerOutput)
                self.assertEqual(encoding.tokens.shape, (2, count, 16))
                self.assertEqual(encoding.positions.shape, (2, count, 3))
                self.assertEqual(encoding.point_features.shape, (2, 29, 16))
                decoded = tokenizer.decode(encoding.tokens.sin(), encoding)
                self.assertEqual(decoded.shape, (2, 29, 16))
                self.assertTrue(torch.isfinite(decoded).all())
                (decoded * torch.randn_like(decoded)).mean().backward()
                self.assertIsNotNone(points.grad)
                self.assertTrue(torch.isfinite(points.grad).all())
                self.assertGreater(points.grad.abs().sum().item(), 0)
                for name, module in tokenizer.named_children():
                    gradients = [parameter.grad for parameter in module.parameters()]
                    self.assertTrue(all(gradient is not None and torch.isfinite(gradient).all() for gradient in gradients), name)
                    self.assertGreater(sum(gradient.abs().sum().item() for gradient in gradients), 0, name)
                torch.testing.assert_close(points, original)

    def test_geometry_and_nonzero_decoding_are_permutation_equivariant(self):
        points = torch.randn(2, 37, 3)
        order = torch.randperm(points.shape[1])
        for kind in ("mlp", "pointnet_group", "fps_voronoi", "pointnet2"):
            with self.subTest(kind=kind):
                tokenizer = self.tokenizer(kind).eval()
                with torch.no_grad():
                    original = tokenizer(points)
                    permuted = tokenizer(points[:, order])
                    # A nonzero equivariant token transform exercises decoding;
                    # zero-initialized model heads would hide ordering mistakes.
                    tokens = original.tokens.sin() + original.tokens.mean(1, keepdim=True)
                    permuted_tokens = permuted.tokens.sin() + permuted.tokens.mean(1, keepdim=True)
                    result = tokenizer.decode(tokens, original)
                    permuted_result = tokenizer.decode(permuted_tokens, permuted)
                self.assertGreater(result.abs().max().item(), 1e-4)
                torch.testing.assert_close(permuted_result, result[:, order], atol=2e-5, rtol=2e-5)
                if kind != "mlp":
                    torch.testing.assert_close(permuted.positions, original.positions, atol=2e-6, rtol=2e-6)
                    torch.testing.assert_close(permuted.tokens, original.tokens, atol=2e-5, rtol=2e-5)

    def test_repeated_training_forward_is_deterministic(self):
        points = torch.randn(2, 23, 3)
        for kind in ("mlp", "pointnet_group", "fps_voronoi", "pointnet2"):
            with self.subTest(kind=kind):
                tokenizer = self.tokenizer(kind).train()
                first = tokenizer(points)
                torch.randn(17)  # sampling must not consume the RNG
                second = tokenizer(points)
                torch.testing.assert_close(first.positions, second.positions, rtol=0, atol=0)
                torch.testing.assert_close(first.tokens, second.tokens, rtol=0, atol=0)
                torch.testing.assert_close(tokenizer.decode(first.tokens, first), tokenizer.decode(second.tokens, second), rtol=0, atol=0)

    def test_small_clouds_clip_group_and_neighbor_counts(self):
        for count in (1, 2, 3, 7):
            for kind in ("mlp", "pointnet_group", "fps_voronoi", "pointnet2"):
                with self.subTest(count=count, kind=kind):
                    tokenizer = self.tokenizer(kind, groups=12, neighbors=20)
                    points = torch.randn(1, count, 3, requires_grad=True)
                    encoding = tokenizer(points)
                    self.assertEqual(encoding.tokens.shape, (1, count, 16))
                    output = tokenizer.decode(encoding.tokens, encoding)
                    self.assertEqual(output.shape, (1, count, 16))
                    self.assertTrue(torch.isfinite(output).all())
                    output.square().mean().backward()
                    self.assertTrue(torch.isfinite(points.grad).all())

    def test_coincident_points_are_finite_and_reference_fps_has_unique_indices(self):
        points = torch.zeros(2, 6, 3)
        sampled = _farthest_point_indices(points, 6, "torch")
        for sample in sampled:
            self.assertEqual(sample.unique().numel(), 6)
        for kind in ("pointnet_group", "fps_voronoi", "pointnet2"):
            tokenizer = self.tokenizer(kind)
            encoding = tokenizer(points)
            output = tokenizer.decode(encoding.tokens, encoding)
            self.assertTrue(torch.isfinite(output).all())

    def test_fps_starts_farthest_from_centroid_rather_than_first_point(self):
        points = torch.tensor([[[0., 0., 0.], [1., 0., 0.], [4., 0., 0.], [2., 0., 0.]]])
        indices = _farthest_point_indices(points, 3, "torch")
        self.assertEqual(indices[0, 0].item(), 2)
        self.assertEqual(indices.tolist(), [[2, 0, 3]])

    def test_accelerated_fps_reorders_geometric_start_and_restores_indices(self):
        points = torch.tensor([[[2., 0., 0.], [3., 0., 0.], [6., 0., 0.], [4., 0., 0.]]])
        kernel = Mock(return_value=torch.tensor([[0, 2, 3]], dtype=torch.int32))
        indices = _try_accelerated_fps(points, torch.tensor([2]), 3, kernel)
        torch.testing.assert_close(indices, _farthest_point_indices(points, 3, "torch"))
        reordered, count = kernel.call_args.args
        torch.testing.assert_close(reordered[0, 0], points[0, 2])
        self.assertEqual(count, 3)

    def test_accelerated_fps_rejects_kernel_origin_skip_distance_cap_and_duplicates(self):
        for points in (
            torch.tensor([[[0., 0., 0.], [2., 0., 0.], [4., 0., 0.]]]),
            torch.tensor([[[2., 0., 0.], [2.e5, 0., 0.], [4.e5, 0., 0.]]]),
        ):
            kernel = Mock()
            self.assertIsNone(_try_accelerated_fps(points, torch.tensor([2]), 3, kernel))
            kernel.assert_not_called()
        points = torch.full((1, 3, 3), 2.)
        kernel = Mock(return_value=torch.tensor([[0, 0, 0]], dtype=torch.int32))
        self.assertIsNone(_try_accelerated_fps(points, torch.tensor([0]), 3, kernel))

    def test_inverse_distance_interpolation_and_single_center(self):
        centers = torch.tensor([[[0., 0., 0.], [2., 0., 0.], [4., 0., 0.]]])
        features = torch.tensor([[[0.], [2.], [8.]]], requires_grad=True)
        points = torch.tensor([[[1., 0., 0.], [2., 0., 0.]]])
        output = _interpolate(points, centers, features)
        torch.testing.assert_close(output, torch.tensor([[[2.], [2.]]]), atol=1e-6, rtol=1e-6)
        output.sum().backward()
        self.assertTrue(torch.isfinite(features.grad).all())
        self.assertTrue((features.grad > 0).all())
        single = _interpolate(points, centers[:, :1], features[:, :1])
        torch.testing.assert_close(single, features[:, :1].expand(-1, 2, -1))

    def test_fps_voronoi_assigns_every_point_once_and_retains_checkpoint_shapes(self):
        points = torch.randn(2, 29, 3, requires_grad=True)
        tokenizer = self.tokenizer("fps_voronoi", groups=5)
        positions, center_indices, assignments, relative = tokenizer._partition(points, 5)
        self.assertEqual(positions.shape, (2, 5, 3))
        self.assertEqual(assignments.shape, (2, 29))
        self.assertEqual(relative.shape, points.shape)
        for batch in range(2):
            counts = assignments[batch].bincount(minlength=5)
            self.assertEqual(counts.sum().item(), 29)
            self.assertTrue((counts > 0).all())
            self.assertEqual(assignments[batch, center_indices[batch]].tolist(), list(range(5)))
            torch.testing.assert_close(relative[batch, center_indices[batch]], torch.zeros(5, 3))
        grouped = self.tokenizer("pointnet_group", groups=5)
        tokenizer.load_state_dict(grouped.state_dict(), strict=True)
        self.assertEqual(list(tokenizer.state_dict()), list(grouped.state_dict()))
        tokenizer(points).tokens.square().sum().backward()
        self.assertTrue((points.grad.norm(dim=-1) > 0).all())

    def test_pointnet2_retains_two_abstraction_levels_and_decodes_context(self):
        tokenizer = self.tokenizer("pointnet2", groups=4)
        encoding = tokenizer(torch.randn(2, 31, 3))
        self.assertEqual(encoding.tokens.shape, (2, 4, 16))
        self.assertEqual(len(encoding.hierarchy), 1)
        positions, features = encoding.hierarchy[0]
        self.assertEqual(positions.shape, (2, 16, 3))
        self.assertEqual(features.shape, (2, 16, 16))
        with self.assertRaisesRegex(ValueError, "first-level"):
            tokenizer.decode(encoding.tokens, TokenizerOutput(encoding.tokens, encoding.positions, encoding.point_features, encoding.points))

    def test_mixed_precision_keeps_geometry_float32(self):
        points = torch.randn(2, 23, 3)
        for kind in ("pointnet_group", "fps_voronoi", "pointnet2"):
            with self.subTest(kind=kind):
                tokenizer = self.tokenizer(kind)
                with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                    encoding = tokenizer(points)
                    output = tokenizer.decode(encoding.tokens, encoding)
                self.assertEqual(encoding.positions.dtype, torch.float32)
                self.assertEqual(encoding.tokens.dtype, torch.bfloat16)
                self.assertEqual(output.dtype, torch.bfloat16)
                self.assertTrue(torch.isfinite(output).all())

    def test_auto_backend_works_without_cuda_extension_and_cuda_is_explicit(self):
        with patch("repoint.modules.tokenizers._cuda_fps", return_value=None):
            tokenizer = build_tokenizer("pointnet_group", 16, num_groups=3, group_size=4, backend="auto")
            self.assertEqual(tokenizer(torch.randn(1, 9, 3)).tokens.shape, (1, 3, 16))
            tokenizer = build_tokenizer("pointnet_group", 16, backend="cuda")
            with self.assertRaisesRegex(RuntimeError, "requires CUDA"):
                tokenizer(torch.randn(1, 9, 3))

    def test_cuda_reference_amp_and_auto_extension_fallback_when_available(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA device unavailable")
        points = torch.randn(2, 23, 3, device="cuda", requires_grad=True)
        for kind in ("pointnet_group", "fps_voronoi", "pointnet2"):
            with self.subTest(kind=kind):
                tokenizer = self.tokenizer(kind).cuda()
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    encoding = tokenizer(points)
                    output = tokenizer.decode(encoding.tokens, encoding)
                self.assertEqual(encoding.positions.dtype, torch.float32)
                self.assertEqual(output.dtype, torch.float16)
                self.assertTrue(torch.isfinite(output).all())
                output.float().square().mean().backward()
                self.assertTrue(torch.isfinite(points.grad).all())
                with patch("repoint.modules.tokenizers._cuda_fps", return_value=None):
                    auto = build_tokenizer(kind, 16, num_groups=5, group_size=7, backend="auto").cuda()
                    auto.load_state_dict(tokenizer.state_dict())
                    reference = tokenizer(points)
                    fallback = auto(points)
                    torch.testing.assert_close(fallback.tokens, reference.tokens)
                    explicit = build_tokenizer(kind, 16, backend="cuda").cuda()
                    with self.assertRaisesRegex(RuntimeError, "compiled pointnet2_ops"):
                        explicit(points)

    def test_invalid_factory_options_are_rejected(self):
        for options in (
            {"kind": "linear"}, {"kind": "unknown"}, {"dim": 0}, {"dim": True},
            {"dim": 1.5}, {"num_groups": 0}, {"num_groups": 2.5},
            {"group_size": -1}, {"group_size": False}, {"backend": "unknown"},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                build_tokenizer(**({"kind": "mlp", "dim": 16} | options))

    def test_invalid_point_inputs_and_decoder_shapes_are_rejected(self):
        invalid = (
            torch.randn(5, 3), torch.randn(2, 5, 2), torch.randn(0, 5, 3),
            torch.randn(2, 0, 3), torch.zeros(2, 5, 3, dtype=torch.int64),
            torch.full((2, 5, 3), float("nan")), torch.full((2, 5, 3), float("inf")),
        )
        for kind in ("mlp", "pointnet_group", "fps_voronoi", "pointnet2"):
            tokenizer = self.tokenizer(kind)
            for points in invalid:
                with self.subTest(kind=kind, shape=points.shape), self.assertRaises(ValueError):
                    tokenizer(points)
            encoding = tokenizer(torch.randn(2, 11, 3))
            for tokens in (encoding.tokens[:, :-1], encoding.tokens[..., :-1], encoding.tokens.long()):
                with self.subTest(kind=kind, shape=tokens.shape), self.assertRaises(ValueError):
                    tokenizer.decode(tokens, encoding)
            with self.assertRaises(ValueError):
                tokenizer.decode(encoding.tokens, None)

    def test_named_backbone_presets_and_explicit_overrides(self):
        expected = {
            "tiny": (128, 4, 4), "small": (256, 8, 8),
            "large": (512, 16, 8), "huge": (768, 24, 12),
        }
        for size, dimensions in expected.items():
            config = model_config_for_size(size)
            self.assertEqual((config.hidden_dim, config.depth, config.num_heads), dimensions)
        default = model_config_for_size()
        self.assertEqual((default.hidden_dim, default.depth, default.num_heads), expected["large"])
        config = model_config_for_size("huge", hidden_dim=32, depth=None, num_heads=4, tokenizer="pointnet_group")
        self.assertEqual((config.hidden_dim, config.depth, config.num_heads), (32, 24, 4))
        self.assertEqual(config.tokenizer, "pointnet_group")
        with self.assertRaises(ValueError):
            model_config_for_size("unknown")

    def test_reference_linear_config_and_checkpoint_keys_load_strictly(self):
        # Old configs have no tokenizer fields, and old linear checkpoints use
        # point_embed.weight/bias with no tokenizer namespace.
        reference_config = {"hidden_dim": 16, "depth": 2, "num_heads": 4, "mlp_ratio": 2., "dropout": 0.}
        model = PointDenoiser(DenoiserConfig(**reference_config)).eval()
        state = model.state_dict()
        self.assertIn("point_embed.weight", state)
        self.assertIn("point_embed.bias", state)
        self.assertFalse(any(key.startswith("tokenizer.") for key in state))
        restored = PointDenoiser(DenoiserConfig(**reference_config)).eval()
        restored.load_state_dict(state, strict=True)
        points = torch.randn(2, 11, 3)
        torch.testing.assert_close(restored(points, .4), model(points, .4), rtol=0, atol=0)

    def test_learned_model_predictions_remain_equivariant_after_strict_checkpoint_reload(self):
        points = torch.randn(2, 17, 3)
        target = torch.randn_like(points)
        time = torch.tensor([.25, .65])
        order = torch.randperm(points.shape[1])
        for kind in ("mlp", "pointnet_group", "fps_voronoi", "pointnet2"):
            with self.subTest(kind=kind):
                config = DenoiserConfig(
                    hidden_dim=16, depth=2, num_heads=4, mlp_ratio=2.,
                    tokenizer=kind, num_groups=4, group_size=6, tokenizer_backend="torch",
                )
                model = PointDenoiser(config)
                optimizer = torch.optim.Adam(model.parameters(), lr=.003)
                # Several updates open the zero-initialized output and adaLN
                # gates before checking learned dependence on token geometry.
                for _ in range(5):
                    optimizer.zero_grad(set_to_none=True)
                    loss = (model(points, time) - target).square().mean()
                    self.assertTrue(torch.isfinite(loss))
                    loss.backward()
                    optimizer.step()
                gradients = [parameter.grad for parameter in model.tokenizer.parameters()]
                self.assertTrue(all(gradient is not None and torch.isfinite(gradient).all() for gradient in gradients))
                self.assertGreater(sum(gradient.abs().sum().item() for gradient in gradients), 0)
                model.eval()
                with torch.no_grad():
                    output = model(points, time)
                    altered = model(points + .4, time)
                    permuted = model(points[:, order], time)
                self.assertGreater(output.abs().max().item(), 1e-5)
                self.assertGreater((output - altered).abs().max().item(), 1e-7)
                torch.testing.assert_close(permuted, output[:, order], atol=2e-5, rtol=2e-5)
                checkpoint = io.BytesIO()
                torch.save({"model": model.state_dict(), "model_config": asdict(config)}, checkpoint)
                checkpoint.seek(0)
                saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
                restored = PointDenoiser(DenoiserConfig(**saved["model_config"])).eval()
                restored.load_state_dict(saved["model"], strict=True)
                with torch.no_grad():
                    torch.testing.assert_close(restored(points, time), output, rtol=0, atol=0)
                incomplete = dict(saved["model"])
                del incomplete["head.weight"]
                with self.assertRaises(RuntimeError):
                    restored.load_state_dict(incomplete, strict=True)


if __name__ == "__main__":
    unittest.main()
