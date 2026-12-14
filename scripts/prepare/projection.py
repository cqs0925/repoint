"""Convert a trusted local SMPL-X to SMPL transfer matrix to numeric weights."""
import argparse
import json
from pathlib import Path
import pickle
import tempfile

import numpy as np

from unipoint.modules.body_sampling import sha256_file


def convert(source, output, mask=None):
    source = Path(source).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Select a new output directory: {output}")
    with source.open("rb") as stream:
        value = pickle.load(stream, encoding="latin1")
    matrix = np.asarray(value["matrix"], dtype=np.float64)
    if (matrix.shape != (6890, 10475) or not np.isfinite(matrix).all()
            or matrix.min() < -1e-10 or not np.allclose(matrix.sum(1), 1, atol=1e-12, rtol=0)):
        raise ValueError("Expected an affine 6890 x 10475 SMPL-X to SMPL matrix")
    support = np.count_nonzero(matrix, axis=1)
    if support.min() < 1 or support.max() > 3:
        raise ValueError("Expected at most three barycentric support vertices per SMPL vertex")
    indices = np.zeros((6890, 3), np.int64)
    weights = np.zeros((6890, 3), np.float64)
    for i, row in enumerate(matrix):
        columns = np.flatnonzero(row)
        indices[i, :len(columns)], weights[i, :len(columns)] = columns, row[columns]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix="transfer-") as tmp:
        stage = Path(tmp) / "transfer"
        stage.mkdir()
        name = "smplx_to_smpl_numeric.npz"
        np.savez_compressed(stage / name, indices=indices, weights=weights)
        metadata = dict(path=str(output / name), sha256=sha256_file(stage / name),
                        input_vertex_count=10475, output_vertex_count=6890,
                        input_model="SMPL-X", output_model="SMPL",
                        method="fixed affine vertex correspondences", source_path=str(source),
                        source_sha256=sha256_file(source),
                        max_row_sum_error=float(abs(matrix.sum(1) - 1).max()))
        if mask is not None:
            mask = Path(mask).expanduser().resolve()
            valid = np.load(mask, allow_pickle=False)
            if valid.ndim != 1 or not valid.size or valid.dtype.kind not in "iu" or valid.min() < 0 or valid.max() >= 10475:
                raise ValueError("Invalid SMPL-X transfer mask")
            np.save(stage / "smplx_mask_ids.npy", valid)
            metadata.update(mask_path=str(mask), mask_sha256=sha256_file(mask),
                            mask_role="transfer reference only")
        (stage / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        stage.rename(output)
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--mask", type=Path, help="Optional vertex mask to retain with the transfer provenance")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    metadata = convert(args.source, args.output_dir, args.mask)
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
