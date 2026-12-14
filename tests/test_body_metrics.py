"""Geometry checks for root alignment, physical scale, and proper Procrustes."""

import unittest

import torch

from unipoint.evaluation.body_metrics import body_errors


class BodyMetricTests(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(213)
        self.joints = torch.randn(3, 24, 3, generator=generator, dtype=torch.float64)
        self.vertices = torch.randn(3, 17, 3, generator=generator, dtype=torch.float64)

    def test_exact_bodies_and_independent_root_translation(self):
        shift = torch.tensor([[1.0, 2.0, -4.0], [-3.0, 0.5, 1.0], [0.0, -2.0, 9.0]])
        errors = body_errors(
            self.vertices + shift[:, None], self.joints + shift[:, None],
            self.vertices, self.joints,
        )
        for value in errors.values():
            self.assertEqual(value.shape, (3,))
            self.assertEqual(value.dtype, torch.float64)
            self.assertLess(float(value.max()), 1e-10)

    def test_pa_recovers_proper_rotation_translation_and_positive_scale(self):
        rotation = torch.tensor(
            [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=torch.float64,
        )
        scale = torch.tensor([0.2, 2.5, 1.1], dtype=torch.float64)[:, None, None]
        shift = torch.tensor([8.0, -3.0, 5.0], dtype=torch.float64)
        errors = body_errors(
            scale * (self.vertices @ rotation) + shift,
            scale * (self.joints @ rotation) + shift,
            self.vertices, self.joints,
        )
        self.assertLess(float(errors["pa_mpjpe_mm"].max()), 1e-9)
        self.assertGreater(float(errors["mpjpe_mm"].min()), 100)
        self.assertGreater(float(errors["mve_mm"].min()), 100)

    def test_pa_forbids_reflections(self):
        reflection = torch.tensor([-1.0, 1.0, 1.0], dtype=torch.float64)
        errors = body_errors(
            self.vertices * reflection, self.joints * reflection,
            self.vertices, self.joints,
        )
        self.assertGreater(float(errors["pa_mpjpe_mm"].min()), 100)

    def test_gt_radius_restores_mm_and_mve_uses_corresponding_vertices(self):
        joints = self.joints[:1].clone()
        vertices = self.vertices[:1].clone()
        predicted_joints, predicted_vertices = joints.clone(), vertices.clone()
        predicted_joints[:, 1, 0] += 0.004
        predicted_vertices[:, 0, 1] += 0.005
        result = body_errors(
            predicted_vertices, predicted_joints, vertices, joints,
            radii_m=torch.tensor([2.5], dtype=torch.float64),
        )
        self.assertAlmostEqual(float(result["mpjpe_mm"]), 10.0 / 24, places=11)
        self.assertAlmostEqual(float(result["mve_mm"]), 12.5 / 17, places=11)
        meter_result = body_errors(
            predicted_vertices * 2.5, predicted_joints * 2.5,
            vertices * 2.5, joints * 2.5,
        )
        for key in result:
            torch.testing.assert_close(result[key], meter_result[key], atol=1e-12, rtol=1e-12)

    def test_collapsed_prediction_is_finite_and_remains_in_sample_mean(self):
        errors = body_errors(
            torch.zeros_like(self.vertices), torch.zeros_like(self.joints),
            self.vertices, self.joints,
        )
        expected_pa = torch.linalg.vector_norm(
            self.joints - self.joints.mean(dim=1, keepdim=True), dim=-1
        ).mean(dim=1) * 1000
        torch.testing.assert_close(errors["pa_mpjpe_mm"], expected_pa)
        for value in errors.values():
            self.assertTrue(bool(torch.isfinite(value).all()))
            self.assertGreater(float(value.min()), 0)

    def test_pa_handles_extremely_small_but_noncollapsed_prediction(self):
        errors = body_errors(
            self.vertices * 1e-150, self.joints * 1e-150,
            self.vertices, self.joints,
        )
        self.assertLess(float(errors["pa_mpjpe_mm"].max()), 1e-9)

    def test_per_sample_results_do_not_depend_on_batch_composition(self):
        pred_joints, pred_vertices = self.joints.square(), self.vertices.square()
        batched = body_errors(pred_vertices, pred_joints, self.vertices, self.joints,
                              radii_m=torch.tensor([0.8, 1.1, 1.4]))
        individual = [body_errors(pred_vertices[i:i + 1], pred_joints[i:i + 1],
                                  self.vertices[i:i + 1], self.joints[i:i + 1],
                                  radii_m=torch.tensor([radius]))
                      for i, radius in enumerate((0.8, 1.1, 1.4))]
        for key in batched:
            torch.testing.assert_close(batched[key], torch.cat([row[key] for row in individual]))

    def test_invalid_geometry_and_radii_raise(self):
        valid = (self.vertices, self.joints, self.vertices, self.joints)
        invalid = [
            (self.vertices, self.joints[:, :23], self.vertices, self.joints[:, :23]),
            (self.vertices[:, :5], self.joints, self.vertices, self.joints),
            (self.vertices[:1], self.joints, self.vertices[:1], self.joints),
            (self.vertices[:, :0], self.joints, self.vertices[:, :0], self.joints),
            (self.vertices[:0], self.joints[:0], self.vertices[:0], self.joints[:0]),
            (self.vertices.long(), self.joints, self.vertices.long(), self.joints),
            (self.vertices * float("nan"), self.joints, self.vertices, self.joints),
        ]
        for args in invalid:
            with self.subTest(shapes=[value.shape for value in args]):
                with self.assertRaises(ValueError):
                    body_errors(*args)
        for radius in (torch.ones(2), torch.ones(3, 1), torch.zeros(3),
                       -torch.ones(3), torch.full((3,), float("nan"))):
            with self.subTest(radius=radius):
                with self.assertRaises(ValueError):
                    body_errors(*valid, radii_m=radius)


if __name__ == "__main__":
    unittest.main()
