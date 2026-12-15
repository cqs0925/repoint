"""The portable fit labels and ragged observations reproduce the BEHAVE test input."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from unipoint.datasets.behave import load_fit_records
from unipoint.datasets.paired import sensor_endpoint
from unipoint.evaluation.behave import load_test_cache, original_sensor_cloud, parameter_digest, sha256_file
from unipoint.training.body_regressor import CleanSMPLHTrainingDataset


class Stage1BehaveTests(unittest.TestCase):
    def test_numeric_fits_and_historical_sensor_subset(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            poses = np.arange(312, dtype=np.float64).reshape(2, 156)
            shapes = np.zeros((2, 10), dtype=np.float32)
            translations = np.zeros((2, 3), dtype=np.float64)
            labels = root / "fits.npz"
            np.savez(labels, gt_pose=poses, gt_shape=shapes, camLoc=translations, gender=[0, 1])
            fits = load_fit_records(labels)
            mapping = [dict(cache_index=i, source_index=i, gender=gender,
                            parameter_sha256=parameter_digest(
                                dict(gt_pose=poses[i], gt_shape=shapes[i], camLoc=translations[i], gender=gender)))
                       for i, gender in enumerate(("male", "female"))]
            self.assertEqual([parameter_digest(f) for f in fits], [m["parameter_sha256"] for m in mapping])
            (root / "mapping.json").write_text(json.dumps(mapping))
            xyz = np.arange(27, dtype=np.float32).reshape(9, 3) + 1
            offsets = [0, 2, 9]
            np.save(root / "xyz.npy", xyz)
            np.save(root / "offsets.npy", np.array(offsets, dtype=np.int64))
            np.save(root / "points.npy", np.zeros((2, 4, 3), dtype=np.float32))
            np.save(root / "radii.npy", np.ones(2))
            np.save(root / "indices.npy", [0, 1])
            np.save(root / "vertices.npy", np.arange(4))
            split = dict(count=2, source_file="fits.npz", source_sha256=sha256_file(labels),
                         points_file="points.npy", points_shape=[2, 4, 3], radii_file="radii.npy",
                         source_indices_file="indices.npy", record_mapping_file="mapping.json",
                         stage1_observations=dict(xyz_file="xyz.npy", offsets_file="offsets.npy"))
            meta = dict(status="complete", dataset="BEHAVE", num_points=4, splits=dict(train=split, test=split),
                        sampling=dict(vertex_indices_file="vertices.npy", vertex_indices=list(range(4))))
            (root / "metadata.json").write_text(json.dumps(meta))
            cache = load_test_cache(root)
            train = CleanSMPLHTrainingDataset(root)
            for i in range(2):
                np.testing.assert_array_equal(train[i]["pose"].numpy(), poses[i])
                direct = sensor_endpoint({"point_cloud": xyz[offsets[i]:offsets[i + 1]]}, ".", i, 4, 23)
                got = original_sensor_cloud(cache, i, 23)
                for left, right in zip(got[:3], direct[:3]):
                    np.testing.assert_array_equal(left, right)
                self.assertTrue(got[3]["stage1_observation"])


if __name__ == "__main__":
    unittest.main()
