from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.prepare import behave, geometry_pairs, sloper4d
from repoint.datasets.paired import PairedPointCloudDataset
from repoint.modules.body_sampling import sample_input_indices


class GeometryPairsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.geometry = self.root / "geometry"
        self.split = self.geometry / "train"
        self.split.mkdir(parents=True)
        self.rng = np.random.default_rng(4)
        self.cloud = self.rng.normal(size=(17, 3)).astype(np.float32)
        self.point_sets = (self.cloud, self.cloud[:9] + 2)
        np.save(self.split / "source_xyz.npy", np.concatenate(self.point_sets))
        np.save(self.split / "source_offsets.npy", np.array([0, 17, 26], np.int64))
        self.vertices = self.rng.normal(size=(2, 6890, 3)).astype(np.float32)
        np.save(self.split / "vertices.npy", self.vertices)
        np.save(self.geometry / "faces.npy", np.array([[0, 1, 2]], dtype=np.int32))
        self.ids = np.array([2, 7, 9, 12, 41], dtype=np.int64)
        np.save(self.root / "ids.npy", self.ids)
        (self.geometry / "metadata.json").write_text(json.dumps({
            "format": "repoint-observation-mesh-v1", "dataset": "m4human",
            "units": "m", "splits": {"train": {"count": 2}}}))
        (self.split / "records.jsonl").write_text('{"source_index":4}\n{"source_index":9}\n')

    def convert(self, name, *extra):
        out = self.root / name
        geometry_pairs.main(["--input", str(self.geometry), "--output", str(out),
                             "--vertex-indices", str(self.root / "ids.npy"), "--num-points", "5", *extra])
        return out

    def test_hungarian_and_ablation_caches_work_in_bridge_loader(self):
        hun = self.convert("hungarian")
        pair = PairedPointCloudDataset(hun / "train_points.npy", hun / "train_source.npy")
        self.assertEqual(len(pair), 2)
        source = pair[1]["source"].numpy()
        metric = self.point_sets[1].astype(np.float64)
        center = metric.mean(0)
        radius = np.linalg.norm(metric - center, axis=1).max()
        normalized = (metric - center) / radius
        selected = sample_input_indices(normalized, 5, method="body_uniform", seed=23, source_index=9)
        np.testing.assert_array_equal(source, normalized[selected].astype(np.float32))
        target = ((self.vertices[1, self.ids].astype(np.float64) - center) / radius).astype(np.float32)
        order = np.load(hun / "train_target_permutations.npy")[1]
        np.testing.assert_array_equal(np.sort(order), np.arange(5))
        np.testing.assert_array_equal(pair[1]["clean"], target[order])
        for mode in ("random_permutation", "sinkhorn_ot"):
            out = self.convert(mode, "--matching", mode)
            np.testing.assert_array_equal(np.load(out / "train_source.npy")[1], source)
            self.assertEqual((out / "train_target_permutations.npy").exists(), mode == "random_permutation")
            got = np.load(out / "train_points.npy")[1]
            if mode == "random_permutation":
                expected = geometry_pairs.random_target_permutation(5, geometry_pairs.RANDOM_SEED + 1)
                np.testing.assert_array_equal(got, target[expected])
            else:
                self.assertTrue(np.isfinite(got).all())
        random_input = self.convert("random-input", "--input-sampling", "random")
        self.assertFalse(np.array_equal(source, np.load(random_input / "train_source.npy")[1]))

    def test_worker_count_preserves_pairs_and_per_record_random_seeds(self):
        for mode in ("hungarian", "random_permutation", "sinkhorn_ot"):
            with self.subTest(matching=mode):
                serial = self.convert(mode + "-serial", "--matching", mode, "--workers", "1")
                parallel = self.convert(mode + "-parallel", "--matching", mode, "--workers", "2")
                self.assertEqual(sorted(p.name for p in serial.iterdir()), sorted(p.name for p in parallel.iterdir()))
                for path in serial.iterdir():
                    self.assertEqual(path.read_bytes(), (parallel / path.name).read_bytes(), path.name)

    def test_reference_dataset_observation_rules(self):
        cloud = self.rng.normal(size=(1079, 3)).astype(np.float32)
        for xyz in (cloud, cloud[:4]):
            with self.subTest(length=len(xyz)):
                behave_result = behave.measured({"point_cloud": xyz}, ".", 8, 5)
                sloper_result = sloper4d.measured(xyz, 8, 5)
                for dataset, expected in (("behave", behave_result), ("sloper4d", sloper_result)):
                    got = geometry_pairs.sample_observation(xyz, dataset, 8, 5, "body_uniform")
                    for part, reference in zip(got, expected):
                        np.testing.assert_array_equal(part, reference)

    def test_sloper_float64_observations_retain_reference_fps_order(self):
        meta = json.loads((self.geometry / "metadata.json").read_text())
        meta["dataset"] = "sloper4d"
        (self.geometry / "metadata.json").write_text(json.dumps(meta))
        clouds, expected = [], []
        for source_index in (4, 9):
            # Both x-extremes are 1 m from the start after a float32 cast.
            # The original double-precision observation has a unique farthest point.
            count = 5
            start = np.random.default_rng(np.random.SeedSequence([23, source_index])).integers(count)
            cloud = np.tile([1024., 1024., 0.], (count, 1))
            left, right, above, below = np.delete(np.arange(count), start)
            cloud[left, 0] -= 1.
            cloud[right, 0] += 1. + 1e-6
            cloud[above, 1] += 0.125
            cloud[below, 1] -= 0.125
            clouds.append(cloud)
            # Historical SS-HMR rows are padded to 1,024. The geometry archive drops the padding.
            saved_row = np.zeros((1024, 3), dtype=np.float64)
            saved_row[:count] = cloud
            reference = sloper4d.measured(saved_row, source_index, count)
            rounded = sloper4d.measured(saved_row.astype(np.float32), source_index, count)
            self.assertNotEqual(reference[3][1], rounded[3][1])
            expected.append(reference)
        np.save(self.split / "source_xyz.npy", np.concatenate(clouds))
        np.save(self.split / "source_offsets.npy", np.array([0, 5, 10], dtype=np.int64))
        out = self.convert("sloper-f64", "--dataset", "sloper4d")
        self.assertEqual(np.load(out / "train_source.npy").dtype, np.float32)
        self.assertEqual(np.load(out / "train_points.npy").dtype, np.float32)
        for field, position in (("source", 0), ("sensor_centers", 1), ("sensor_radii", 2)):
            np.testing.assert_array_equal(np.load(out / f"train_{field}.npy"),
                                          np.stack([row[position] for row in expected]))

    def test_random_target_vertices_use_the_shared_template_mask_once(self):
        template = self.rng.normal(size=(6890, 3)).astype(np.float32)
        weights = np.zeros((6890, 24), dtype=np.float32)
        weights[:, 22] = 1
        weights[::3, 22] = 0
        weights[::3, 0] = 1
        neutral = self.root / "synthetic-template.npz"
        np.savez(neutral, v_template=template, weights=weights, f=np.array([[0, 1, 2]], np.int32))
        expected = np.random.default_rng(17).permutation(np.arange(0, 6890, 3))[:5]
        out = self.root / "random-template"
        geometry_pairs.main(["--input", str(self.geometry), "--output", str(out), "--num-points", "5",
                             "--neutral-smpl", str(neutral), "--target-sampling", "random"])
        np.testing.assert_array_equal(np.load(out / "vertex_indices.npy"), expected)
        sampling = json.loads((out / "metadata.json").read_text())["sampling"]
        self.assertEqual((sampling["method"], sampling["seed"]), ("random", 17))
        permutations = np.load(out / "train_target_permutations.npy")
        for row, source in enumerate(self.point_sets):
            metric = source.astype(np.float64)
            center = metric.mean(0)
            radius = np.linalg.norm(metric - center, axis=1).max()
            target = ((self.vertices[row, expected].astype(np.float64) - center) / radius).astype(np.float32)
            np.testing.assert_array_equal(np.load(out / "train_points.npy")[row], target[permutations[row]])
        message = io.StringIO()
        with redirect_stderr(message), self.assertRaises(SystemExit):
            self.convert("conflict", "--target-sampling", "random")
        self.assertIn("--target-sampling random requires --neutral-smpl", message.getvalue())

    def test_mismatched_sampling_template_does_not_create_pairs(self):
        template = self.rng.normal(size=(6890, 3)).astype(np.float32)
        weights = np.ones((6890, 1), dtype=np.float32)
        neutral = self.root / "other-topology.npz"
        np.savez(neutral, v_template=template, weights=weights, f=np.array([[2, 0, 1]], np.int32))
        destination = self.root / "mismatched"
        with self.assertRaisesRegex(ValueError, "ordered mesh topology"):
            geometry_pairs.main(["--input", str(self.geometry), "--output", str(destination),
                                 "--neutral-smpl", str(neutral), "--num-points", "5"])
        self.assertFalse(destination.exists())

    def test_invalid_geometry_does_not_publish_partial_output(self):
        self.convert("first")
        with self.assertRaises(FileExistsError):
            self.convert("first")
        with self.assertRaisesRegex(ValueError, "differs from"):
            self.convert("wrong", "--dataset", "behave")
        (self.split / "records.jsonl").write_text('{"source_index":4}\n')
        with self.assertRaisesRegex(ValueError, "ends at row"):
            self.convert("incomplete")
        self.assertFalse((self.root / "incomplete").exists())


if __name__ == "__main__":
    unittest.main()
