"""Physical-scale regressions for shared source-frame endpoint evaluation."""
import unittest

import torch

from unipoint.evaluation.body_metrics import body_errors
from unipoint.modules.geometry import body_from_cloud, prepare_regressor_cloud, bridge_endpoint_frame, SOURCE_FRAME_V1


class EndpointGeometryTests(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(5123)
        self.vertices = torch.randn(2, 31, 3, generator=generator, dtype=torch.float64)
        self.joints = torch.randn(2, 24, 3, generator=generator, dtype=torch.float64)
        self.ids = torch.tensor([0, 2, 5, 8, 14, 16, 20, 21, 24, 28])
        self.decoded = {"raw_vertices": self.vertices, "raw_joints": self.joints}

    def test_exact_subset_restores_real_size_across_arbitrary_source_frames(self):
        # Full mesh and fixed subset have different means and radii. A correct
        # endpoint must recover size without replacing either with GT metadata.
        source_radii = torch.tensor([0.6, 1.9], dtype=torch.float64)
        source_centers = torch.tensor([[5., -2., 3.], [-3., 1., 2.]], dtype=torch.float64)
        sampled = self.vertices[:, self.ids]
        endpoint = (sampled - source_centers[:, None]) / source_radii[:, None, None]
        permutation = torch.randperm(len(self.ids), generator=torch.Generator().manual_seed(2))
        reconstructed = body_from_cloud(self.decoded, endpoint[:, permutation], source_radii,
                                        self.ids, source_centers)
        torch.testing.assert_close(reconstructed["vertices"], self.vertices, atol=1e-14, rtol=1e-14)
        torch.testing.assert_close(reconstructed["joints"], self.joints, atol=1e-14, rtol=1e-14)
        for error in body_errors(reconstructed["vertices"], reconstructed["joints"],
                                 self.vertices, self.joints).values():
            self.assertLess(float(error.max()), 1e-10)

    def test_shrinking_bridge_is_penalized_even_with_perfect_body_parameters(self):
        radii = torch.tensor([0.9, 1.6], dtype=torch.float64)
        cloud = self.vertices[:, self.ids] / radii[:, None, None]
        # Regressor sees identical own-canonical clouds, so perfect frozen body
        # parameters cannot conceal this endpoint's 50 percent scale error.
        torch.testing.assert_close(prepare_regressor_cloud(cloud)[0],
                                   prepare_regressor_cloud(cloud * 0.5)[0])
        half = body_from_cloud(self.decoded, cloud * 0.5, radii, self.ids)
        errors = body_errors(half["vertices"], half["joints"], self.vertices, self.joints)
        expected_joint = torch.linalg.vector_norm(self.joints - self.joints[:, :1], dim=-1).mean(1) * 500
        expected_vertex = torch.linalg.vector_norm(self.vertices - self.joints[:, :1], dim=-1).mean(1) * 500
        torch.testing.assert_close(errors["mpjpe_mm"], expected_joint)
        torch.testing.assert_close(errors["mve_mm"], expected_vertex)
        self.assertGreater(float(errors["mpjpe_mm"].min()), 100)
        self.assertLess(float(errors["pa_mpjpe_mm"].max()), 1e-9)

    def test_output_geometry_uses_only_cloud_and_predicted_subset_not_gt_radius(self):
        cloud = self.vertices[:, self.ids]
        physical = body_from_cloud(self.decoded, cloud, torch.ones(2), self.ids)
        twice_meters = body_from_cloud(self.decoded, cloud, torch.full((2,), 2.), self.ids)
        torch.testing.assert_close(twice_meters["vertices"], physical["vertices"] * 2)
        # Decoder native template units are canceled by the same subset size;
        # only its shape/pose and the restored point-cloud size set the result.
        alternative = {key: value * 3 for key, value in self.decoded.items()}
        alt = body_from_cloud(alternative, cloud, torch.ones(2), self.ids)
        torch.testing.assert_close(alt["vertices"], physical["vertices"])
        torch.testing.assert_close(alt["joints"], physical["joints"])

    def test_collapsed_prediction_remains_finite_and_counts_as_error(self):
        cloud = torch.full((2, len(self.ids), 3), 7., dtype=torch.float64)
        canonical, _, radius = prepare_regressor_cloud(cloud)
        self.assertTrue(bool((canonical == 0).all()))
        self.assertTrue(bool((radius == 0).all()))
        reconstructed = body_from_cloud(self.decoded, cloud, torch.ones(2), self.ids)
        errors = body_errors(reconstructed["vertices"], reconstructed["joints"], self.vertices, self.joints)
        for error in errors.values():
            self.assertTrue(bool(torch.isfinite(error).all()))
            self.assertGreater(float(error.min()), 0)

    def test_checkpoint_requires_explicit_source_frame_coordinate_protocol(self):
        self.assertEqual(bridge_endpoint_frame({"bridge_config": {"endpoint_frame": SOURCE_FRAME_V1}}), SOURCE_FRAME_V1)
        for checkpoint in ({}, {"bridge_config": {}}, {"bridge_config": None},
                           {"bridge_config": {"endpoint_frame": "independent_clean"}},
                           {"bridge_config": {"endpoint_frame": "unknown"}}):
            with self.subTest(checkpoint=checkpoint), self.assertRaisesRegex(ValueError, "source_frame_v1"):
                bridge_endpoint_frame(checkpoint)

    def test_invalid_cloud_sizes_radii_and_subset_ids_are_rejected(self):
        cloud = self.vertices[:, self.ids]
        for value in (cloud[:, :0], cloud * float("nan"), cloud.long()):
            with self.assertRaises(ValueError):
                prepare_regressor_cloud(value)
        for radii in (torch.zeros(2), torch.full((2,), float("inf")), torch.ones(3)):
            with self.assertRaises(ValueError):
                body_from_cloud(self.decoded, cloud, radii, self.ids)
        for ids in (self.ids[:1], torch.zeros_like(self.ids), self.ids + 100):
            with self.assertRaises(ValueError):
                body_from_cloud(self.decoded, cloud, torch.ones(2), ids)


if __name__ == "__main__":
    unittest.main()
