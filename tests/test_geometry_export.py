import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.prepare.geometry_export import write_split


class GeometryExportTest(unittest.TestCase):
    def test_observations_keep_order_precision_and_independent_lengths(self):
        cloud = np.array([[1.0, 2.0, 3.0], [1.0 + 1e-10, 2.0, 3.0], [4.0, 5.0, 6.0]])
        clouds = [cloud, cloud[[2, 0]]]
        vertices = np.arange(2 * 6890 * 3, dtype=np.float32).reshape(2, 6890, 3)
        with tempfile.TemporaryDirectory() as tmp:
            for dataset in ("behave", "sloper4d", "m4human"):
                with self.subTest(dataset=dataset):
                    dest = Path(tmp) / dataset
                    args = SimpleNamespace(dataset=dataset, batch_size=1)
                    desc = write_split(dest, None, {}, args, [7, 19],
                                       lambda row: (clouds[row], {}),
                                       lambda start, end: vertices[start:end], None)
                    self.assertEqual(desc["count"], 2)
                    self.assertEqual({p.name for p in dest.iterdir()},
                                     {"source_offsets.npy", "source_xyz.npy", "vertices.npy", "records.jsonl"})
                    np.testing.assert_array_equal(np.load(dest / "source_offsets.npy"), [0, 3, 5])
                    xyz = np.load(dest / "source_xyz.npy")
                    dtype = np.float32 if dataset == "behave" else np.float64
                    self.assertEqual(xyz.dtype, dtype)
                    np.testing.assert_array_equal(xyz, np.concatenate(clouds).astype(dtype))
                    np.testing.assert_array_equal(np.load(dest / "vertices.npy"), vertices)
                    ids = [json.loads(row)["source_index"] for row in (dest / "records.jsonl").read_text().splitlines()]
                    self.assertEqual(ids, [7, 19])
