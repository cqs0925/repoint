"""Match released regressors to an independently prepared copy of their data."""

import json
from pathlib import Path

import numpy as np

from repoint.datasets.native import sha256_file


def validate_regressor_cache(regressor, cache):
    metadata = cache.metadata
    if not np.array_equal(regressor["vertex_indices"], cache.vertex_indices):
        raise ValueError("Regressor and cache have different body vertex IDs")
    release = regressor.get("release_cache_identity")
    if release is None:
        train = regressor["train_data_signature"]
        if (train["cache_metadata_sha256"] != cache.identity["cache_metadata_sha256"]
                or train["source_sha256"] != metadata["splits"]["train"]["source_sha256"]):
            raise ValueError("The regressor requires its original preparation cache")
        return

    if (release["dataset"] != metadata["dataset"] or release["num_points"] != metadata["num_points"]
            or set(release["splits"]) != set(metadata["splits"])):
        raise ValueError("Dataset, point budget or split set differs from this released regressor")
    body = metadata["body_model"]
    if (body["type"] != release["body_model"]["type"]
            or {k: v["sha256"] for k, v in body["assets"].items()} != release["body_model"]["assets"]):
        raise ValueError("Body assets differ from those used to train the regressor")
    source_projection = body.get("sampling_projection", {}).get("source_sha256")
    if source_projection != release["body_model"].get("projection_source_sha256"):
        raise ValueError("Sampling topology transfer differs from the training cache")
    benchmark = None
    if "benchmark_reference" in metadata:
        refs_path = Path(__file__).resolve().parents[2] / "scripts/prepare/reference_benchmarks.json"
        benchmark = json.loads(refs_path.read_text())[metadata["dataset"].lower()]
        expected_identity = {
            "format": "repoint-benchmark-v1",
            "labels_sha256": benchmark["labels_sha256"],
            "geometry_metadata_sha256": benchmark["geometry_files"]["metadata.json"],
        }
        if any(metadata["benchmark_reference"].get(k) != v for k, v in expected_identity.items()):
            raise ValueError("geometry package or fit annotations differ from the released benchmark")
    m4 = metadata["dataset"] == "M4Human"
    if m4:
        split, fusion = metadata["split_protocol"], metadata["temporal_fusion"]
        if (metadata["source_manifest"]["index_file"]["sha256"] != release["index_sha256"]
                or split["scale"] != "p1" or split["scheme"] != "s2"
                or split["action_ids"] != list(range(36, 51))
                or fusion["offsets"] != [-1, 0, 1] or fusion["center_stride"] != 2):
            raise ValueError("Expected the released P3/S2 temporal3 stride2 protocol")
    for name, expected in release["splits"].items():
        info = metadata["splits"][name]
        if expected["count"] != info["count"]:
            raise ValueError(f"Unexpected {name} split size")
        if benchmark is not None:
            original_sha = benchmark["source_sha256"][name]
            if (original_sha != expected["source_sha256"]
                    or original_sha != info["reference_source_sha256"]):
                raise ValueError(f"Unexpected original {name} split for the released benchmark")
            if metadata["dataset"] == "BEHAVE":
                # The numeric annotations contain the original fitted parameters without the
                # machine-specific SS-HMR pickle paths, so their file hash intentionally changes.
                fits = cache.root / info["source_file"]
                if (sha256_file(fits) != benchmark["label_files"][name + "_fits.npz"]
                        or info["source_sha256"] != benchmark["label_files"][name + "_fits.npz"]):
                    raise ValueError(f"Unexpected {name} BEHAVE body fits")
                if name == "test":
                    for key, member in (("stage1_observations_sha256", "source_xyz.npy"),
                                        ("stage1_offsets_sha256", "source_offsets.npy")):
                        if cache.identity[key] != benchmark["geometry_files"][f"{name}/{member}"]:
                            raise ValueError("Unexpected BEHAVE benchmark test observations")
            elif name == cache.split:
                for field in ("pose", "betas", "genders", "centers", "radii"):
                    if cache.identity[field + "_sha256"] != benchmark["label_files"][f"{name}_{field}.npy"]:
                        raise ValueError(f"Unexpected {name} {field} for the native body benchmark")
        # M4Human's historical source hash incorporates absolute LMDB paths and mtimes.
        elif not m4 and expected["source_sha256"] != info["source_sha256"]:
            from scripts.prepare.split_identity import verify_reference_split
            if not verify_reference_split(cache, name, expected["source_sha256"]):
                raise ValueError(f"Unexpected {name} source data")
        for field in ("source_indices", "indicators", "temporal_window_frame_ids"):
            digest = expected.get(field + "_sha256")
            if digest and sha256_file(Path(cache.root) / info[field + "_file"]) != digest:
                raise ValueError(f"Unexpected {name} {field} sequence")


def validate_native_body(regressor_body, body):
    # Asset paths belong to the local preparation. Coordinate conventions and
    # the sampled topology belong to the checkpoint and must agree globally.
    for field in ("type", "joint_indices", "joint_definition", "target_frame_transform",
                  "pose_joint_count", "vertex_count", "genders", "pose_representation"):
        if regressor_body.get(field) != body.get(field):
            raise ValueError(f"Native body convention differs for {field}")
    for field in ("input_vertex_count", "output_vertex_count", "source_sha256"):
        if regressor_body.get("sampling_projection", {}).get(field) != body.get("sampling_projection", {}).get(field):
            raise ValueError(f"Native sampling projection differs for {field}")
