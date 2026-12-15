"""Package fitted-body benchmark labels from a trusted original clean cache."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

import numpy as np

from .behave_records import parameter_digest, read_records
from .source_frame import atomic_json, sha256_file


def verify_behave_fits(rows, mapping):
    for i, (row, record) in enumerate(zip(rows, mapping)):
        if i != record["source_index"] or parameter_digest(row) != record["parameter_sha256"]:
            raise ValueError(f"BEHAVE row {i} differs from its original fitted parameters")


def write_labels(cache, stage):
    meta = json.loads((cache / "metadata.json").read_text())
    if meta["status"] != "complete" or meta.get("full_dataset", True) is not True:
        raise ValueError("A complete reference clean cache is required")
    dataset = meta["dataset"].lower()
    body = dict(meta["body_model"])
    body.pop("root")
    body["assets"] = {gender: {"name": Path(info["path"]).name, "sha256": info["sha256"]}
                      for gender, info in body["assets"].items()}
    if "sampling_projection" in body:
        body["sampling_projection"] = {k: v for k, v in body["sampling_projection"].items()
                                       if k in ("sha256", "source_sha256", "input_vertex_count", "output_vertex_count")}
    desc = {"format": "repoint-benchmark-v1", "dataset": meta["dataset"], "num_points": meta["num_points"],
            "body_model": body, "splits": {}}
    if dataset == "m4human":
        protocol = meta["split_protocol"]
        desc.update(split_protocol={k: protocol[k] for k in ("scale", "scheme", "action_ids")},
                    temporal_fusion={k: meta["temporal_fusion"][k] for k in ("offsets", "center_stride")},
                    source_manifest={"index_file": {"sha256": meta["source_manifest"]["index_file"]["sha256"]}})
    if dataset == "sloper4d":
        desc["split_protocol"] = {k: meta["split_protocol"][k] for k in ("protocol_id", "sequence_disjoint")}
    shutil.copyfile(cache / meta["sampling"]["vertex_indices_file"], stage / "vertex_indices.npy")
    for split, original in meta["splits"].items():
        info = {"count": original["count"], "reference_source_sha256": original["source_sha256"]}
        fields = ["centers", "radii", "source_indices"]
        if dataset != "behave":
            fields += ["pose", "betas", "genders", "trans" if dataset == "sloper4d" else "translations"]
        if dataset == "m4human":
            fields += ["indicators", "temporal_window_frame_ids"]
        for field in fields:
            filename = f"{split}_{field}.npy"
            shutil.copyfile(cache / original[field + "_file"], stage / filename)
            info[field + "_file"] = filename
        mapping = json.loads((cache / original["record_mapping_file"]).read_text())
        if len(mapping) != info["count"]:
            raise ValueError(f"{split}: row count differs from original mapping")
        if dataset == "behave":
            path = Path(original["source_file"])
            if sha256_file(path) != original["source_sha256"]:
                raise ValueError(f"{path}: source parameter file changed")
            rows = read_records(path)
            if len(rows) != len(mapping):
                raise ValueError(f"{path}: fit count differs from row mapping")
            verify_behave_fits(rows, mapping)
            fit_file = f"{split}_fits.npz"
            labels = {key: np.stack([r[key] for r in rows]) for key in ("gt_pose", "gt_shape", "camLoc")}
            labels["gender"] = np.array([r["gender"] == "female" for r in rows], np.uint8)
            np.savez(stage / fit_file, **labels)
            info["fits_file"] = fit_file
            for record in mapping:
                record["source_data_dir"] = "/".join(Path(record["source_data_dir"]).parts[-3:])
        elif dataset == "sloper4d":
            for record in mapping:
                record.pop("source_file", None)
        map_file = f"{split}_records.json"
        (stage / map_file).write_text(json.dumps(mapping, separators=(",", ":")) + "\n")
        info["record_mapping_file"] = map_file
        desc["splits"][split] = info
    atomic_json(stage / "descriptor.json", desc)
    return desc


def export(cache, geometry_zip, output, reference_file):
    if output.exists() or reference_file.exists():
        raise FileExistsError("Choose fresh labels ZIP and reference manifest paths")
    output.parent.mkdir(parents=True, exist_ok=True)
    reference_file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        tmp = Path(tmp)
        stage = tmp / "labels"
        stage.mkdir()
        desc = write_labels(cache, stage)
        geometry_files = {}
        with zipfile.ZipFile(geometry_zip) as z:
            if json.loads(z.read("metadata.json"))["dataset"] != desc["dataset"].lower():
                raise ValueError("Geometry and benchmark dataset disagree")
            for filename in z.namelist():
                h = hashlib.sha256()
                with z.open(filename) as f:
                    for block in iter(lambda: f.read(2**20), b""):
                        h.update(block)
                geometry_files[filename] = h.hexdigest()
        archive = tmp / "labels.zip"
        label_files = {}
        with zipfile.ZipFile(archive, "w") as z:
            for path in sorted(stage.iterdir()):
                label_files[path.name] = sha256_file(path)
                member = zipfile.ZipInfo(path.name)
                member.compress_type = zipfile.ZIP_DEFLATED
                with path.open("rb") as src, z.open(member, "w") as dst:
                    shutil.copyfileobj(src, dst)
        reference = {"labels_sha256": sha256_file(archive), "geometry_files": geometry_files,
                     "label_files": label_files,
                     "source_sha256": {s: i["reference_source_sha256"] for s, i in desc["splits"].items()}}
        archive.rename(output)
        atomic_json(reference_file, reference)
        print(f"{desc['dataset']}: {output.stat().st_size} bytes, SHA-256 {reference['labels_sha256']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "geometry-zip", "output", "reference-file"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    export(args.cache, args.geometry_zip, args.output, args.reference_file)
