"""Reference equivalence, geometric invariants, and optional backbone integration."""

from dataclasses import asdict
import unittest

import torch

from repoint.models.transformer import PointDenoiser, DenoiserConfig
from repoint.modules.transformer import batch_time, modulate
from repoint.modules.point_rope import PointRotaryEmbedding


class PointRopeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(38)

    def test_64_channel_heads_preserve_tail_and_full_vector_norm(self):
        tokens = torch.randn(2, 3, 11, 64)
        positions = torch.randn(2, 11, 3) * 2.3 - .5
        rope = PointRotaryEmbedding(64)
        actual = rope(tokens, positions)
        self.assertEqual(actual.shape, tokens.shape)
        torch.testing.assert_close(actual[..., 60:], tokens[..., 60:], rtol=0, atol=0)
        torch.testing.assert_close(actual.square().sum(-1), tokens.square().sum(-1))
        # Applying the opposite position is the inverse, including negative XYZ.
        torch.testing.assert_close(rope(actual, -positions), tokens, atol=1e-6, rtol=2e-6)

    def test_fractional_negative_positions_are_not_quantized(self):
        tokens = torch.ones(1, 1, 1, 6)
        positions = torch.tensor([[[-.25, .125, -.75]]])
        result = PointRotaryEmbedding(6)(tokens, positions)
        angle = positions[:, None]
        expected = torch.stack((angle.cos() - angle.sin(), angle.cos() + angle.sin()), -1)
        torch.testing.assert_close(result, expected.flatten(-2), rtol=0, atol=0)
        different = PointRotaryEmbedding(6)(tokens, positions + .01)
        self.assertGreater(float((different - result).abs().max()), .005)

    def test_attention_logits_depend_on_relative_xyz(self):
        rope = PointRotaryEmbedding(64)
        query, key = torch.randn(2, 4, 9, 64), torch.randn(2, 4, 9, 64)
        positions = torch.randn(2, 9, 3)
        offset = torch.tensor([[[2.25, -1.3, .7]], [[-.8, .3, 1.8]]])
        logits = rope(query, positions) @ rope(key, positions).transpose(-2, -1)
        translated = rope(query, positions + offset) @ rope(key, positions + offset).transpose(-2, -1)
        torch.testing.assert_close(translated, logits, rtol=2e-5, atol=8e-6)
        self.assertGreater(float((logits - query @ key.transpose(-2, -1)).abs().max()), .1)

    def test_rotary_is_token_permutation_equivariant(self):
        rope = PointRotaryEmbedding(64)
        tokens, positions = torch.randn(2, 3, 13, 64), torch.randn(2, 13, 3)
        order = torch.randperm(13)
        torch.testing.assert_close(rope(tokens[:, :, order], positions[:, order]),
                                   rope(tokens, positions)[:, :, order], rtol=0, atol=0)

    def test_coordinates_and_tokens_receive_finite_nonzero_gradients(self):
        tokens = torch.randn(2, 3, 7, 64, requires_grad=True)
        positions = torch.randn(2, 7, 3, requires_grad=True)
        result = PointRotaryEmbedding(64)(tokens, positions)
        (result * torch.randn_like(result)).sum().backward()
        for value in (tokens, positions):
            self.assertIsNotNone(value.grad)
            self.assertTrue(torch.isfinite(value.grad).all())
            self.assertGreater(float(value.grad.abs().sum()), 0)

    @staticmethod
    def activate(model):
        # AdaLN gates and the XYZ head start at zero: exercise real attention.
        with torch.no_grad():
            model.head.weight.normal_(std=.1)
            for block in model.blocks:
                block.modulation[-1].weight.normal_(std=.1)
                block.modulation[-1].bias.normal_(std=.1)
        return model

    @staticmethod
    def reference_forward(model, points, time):
        condition = model.time_embed(batch_time(time, points))
        encoding = model.tokenizer(points) if model.tokenizer is not None else None
        tokens = encoding.tokens if encoding is not None else model.point_embed(points)
        for block in model.blocks:
            shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = block.modulation(condition).chunk(6, -1)
            query = modulate(block.norm_attention(tokens), shift_a, scale_a)
            attended = block.attention(query, query, query, need_weights=False)[0]
            tokens = tokens + gate_a[:, None] * attended
            tokens = tokens + gate_m[:, None] * block.mlp(modulate(block.norm_mlp(tokens), shift_m, scale_m))
        if encoding is not None:
            tokens = model.tokenizer.decode(tokens, encoding)
        shift, scale = model.final_modulation(condition).chunk(2, -1)
        return model.head(modulate(model.final_norm(tokens), shift, scale))

    def test_disabled_path_retains_exact_reference_mha_forward_and_checkpoint(self):
        for tokenizer in ("linear", "pointnet_group"):
            with self.subTest(tokenizer=tokenizer):
                config = DenoiserConfig(hidden_dim=32, depth=2, num_heads=4,
                                        tokenizer=tokenizer, num_groups=7, group_size=5,
                                        tokenizer_backend="torch")
                model = self.activate(PointDenoiser(config)).eval()
                points = torch.randn(2, 19, 3)
                with torch.no_grad():
                    expected = self.reference_forward(model, points, .3)
                    actual = model(points, .3)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                self.assertGreater(float(actual.abs().max()), .01)
                reference_config = asdict(config)
                for key in ("positional_encoding", "point_rope_base", "point_rope_scale"):
                    reference_config.pop(key, None)
                restored = PointDenoiser(DenoiserConfig(**reference_config)).eval()
                restored.load_state_dict(model.state_dict(), strict=True)
                with torch.no_grad():
                    torch.testing.assert_close(restored(points, .3), expected, rtol=0, atol=0)

    def test_pointrope_changes_active_attention_without_new_parameter_keys(self):
        values = dict(hidden_dim=64, depth=1, num_heads=1)
        reference = self.activate(PointDenoiser(DenoiserConfig(**values))).eval()
        rotary = PointDenoiser(DenoiserConfig(**values, positional_encoding="pointrope")).eval()
        self.assertEqual(set(reference.state_dict()), set(rotary.state_dict()))
        rotary.load_state_dict(reference.state_dict(), strict=True)
        points = torch.randn(2, 13, 3)
        with torch.no_grad():
            self.assertGreater(float((reference(points, .4) - rotary(points, .4)).abs().max()), 1e-5)

    def test_group_models_train_with_300_and_800_points_and_64_channel_heads(self):
        for count in (300, 800):
            with self.subTest(count=count):
                config = DenoiserConfig(hidden_dim=128, depth=1, num_heads=2,
                                        tokenizer="pointnet_group", num_groups=16,
                                        group_size=12, tokenizer_backend="torch",
                                        positional_encoding="pointrope")
                model = self.activate(PointDenoiser(config))
                points = torch.randn(2, count, 3, requires_grad=True)
                predicted = model(points, torch.tensor([.2, .7]))
                self.assertEqual(predicted.shape, points.shape)
                self.assertTrue(torch.isfinite(predicted).all())
                (predicted - torch.randn_like(predicted)).square().mean().backward()
                self.assertTrue(torch.isfinite(points.grad).all())
                self.assertGreater(float(points.grad.abs().sum()), 0)
                gradient = model.blocks[0].attention.in_proj_weight.grad
                for part in gradient.chunk(3, 0):
                    self.assertTrue(torch.isfinite(part).all())
                    self.assertGreater(float(part.abs().sum()), 0)

    def test_pointrope_model_remains_permutation_equivariant(self):
        config = DenoiserConfig(hidden_dim=64, depth=1, num_heads=1,
                                tokenizer="pointnet_group", num_groups=9,
                                group_size=7, tokenizer_backend="torch",
                                positional_encoding="pointrope")
        model = self.activate(PointDenoiser(config)).eval()
        points = torch.randn(2, 37, 3)
        order = torch.randperm(37)
        with torch.no_grad():
            expected, permuted = model(points, .4), model(points[:, order], .4)
        torch.testing.assert_close(permuted, expected[:, order], rtol=3e-5, atol=3e-5)

    def test_bridge_training_and_50_step_sampling_use_rotary_backbone(self):
        from repoint.models.bridge import BridgeConfig, RestorationBridge

        config = DenoiserConfig(hidden_dim=24, depth=1, num_heads=1,
                                tokenizer="pointnet_group", num_groups=8,
                                group_size=8, tokenizer_backend="torch",
                                positional_encoding="pointrope")
        model = self.activate(PointDenoiser(config))
        bridge = RestorationBridge(model, BridgeConfig(noise_scale=.1))
        source, clean = torch.randn(1, 300, 3), torch.randn(1, 300, 3)
        result = bridge.training_loss(clean, source, time=.3)
        self.assertTrue(torch.isfinite(result["loss"]))
        result["loss"].backward()
        torch.manual_seed(17)
        sampled = bridge.sample(source, steps=50, method="ddpm")
        self.assertEqual(sampled.shape, source.shape)
        self.assertTrue(torch.isfinite(sampled).all())


if __name__ == "__main__":
    unittest.main()
