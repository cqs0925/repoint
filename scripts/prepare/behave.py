"""Prepare UniPoint BEHAVE inputs from the saved SS-HMR train/test records."""
from .cache import asset, open_split, parser_for, publish
from .source_frame import atomic_json

import numpy as np
from pathlib import Path

from unipoint.datasets.paired import sensor_endpoint
from unipoint.modules.body_sampling import native_body_fps, sample_input_indices
from .behave_records import create_vertex_reconstructor, inspect_records, normalize_vertices, read_records

COUNTS = {"train": 22838, "test": 9179}


def measured(record, path, row, count):
    # The released training cache sampled from a 1,024-point measured support.
    # Reproduce both steps even when the final point budget is larger.
    support, radius, center, _ = sensor_endpoint(record, path, row, 1024, seed=23)
    ids = sample_input_indices(support, count, method="body_uniform", seed=23, source_index=row)
    return support[ids], center, radius, ids


def build(root, args, sources, body, sampling, selected):
    reconstruct = create_vertex_reconstructor(body["root"], args.device)
    np.save(root / "vertex_indices.npy", selected, allow_pickle=False)
    meta = dict(format_version=4, dataset="BEHAVE", num_points=len(selected), body_model=body,
                sampling=sampling, full_vertex_count=6890, splits={},
                source_sampling={"training": "sample 1024 raw observations then apply measured FPS",
                                 "reference_test": "sample num_points directly from raw observations",
                                 "source_seed": 23})
    for split, desc in sources.items():
        path = Path(desc["path"])
        records = read_records(path)
        if len(records) != COUNTS[split]:
            raise ValueError(f"Expected {COUNTS[split]} saved {split} records, found {len(records)}")
        summary, mapping = inspect_records(records, path)
        info, arrays = open_split(root, split, len(records), len(selected))
        info.update(summary)
        arrays["source_indices"][:] = np.arange(len(records))
        for first in range(0, len(records), args.batch_size):
            last = min(first + args.batch_size, len(records))
            points, centers, radii = normalize_vertices(reconstruct(records[first:last]), selected)
            arrays["points"][first:last] = points
            arrays["centers"][first:last] = centers
            arrays["radii"][first:last] = radii
            for row in range(first, last):
                sensor = measured(records[row], path, row, len(selected))
                for key, value in zip(("sensor_points", "sensor_centers", "sensor_radii", "sensor_input_indices"), sensor):
                    arrays[key][row] = value
        atomic_json(root / info["record_mapping_file"], mapping)
        meta["splits"][split] = info
    return meta


def main(argv=None):
    parser = parser_for("behave", 1000, __doc__)
    parser.add_argument("--body-model-root", required=True, type=Path, help="Directory of SMPLH_male.pkl and SMPLH_female.pkl")
    args = parser.parse_args(argv)
    model_root = args.body_model_root.expanduser().resolve()
    body = dict(type="SMPL-H", root=str(model_root), num_betas=10, use_pca=False, flat_hand_mean=True,
                assets={g: asset(model_root / f"SMPLH_{g}.pkl") for g in ("male", "female")})
    selected, _, _, sampling = native_body_fps(body, args.num_points, neutral_asset=args.neutral_smpl)
    sources = {s: asset(args.input / f"{s}_data.npy") for s in COUNTS}
    identity = dict(sources=sources, body=body, sampling=sampling, measured_support=1024)
    publish(args, identity, lambda root: build(root, args, sources, body, sampling, selected))


if __name__ == "__main__":
    main()
