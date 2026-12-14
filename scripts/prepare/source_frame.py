"""Convert fitted points to the measured frame and match each observed row.

Chunk markers record progress and support restart after interruption.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import copy
import fcntl
import hashlib
import json
import multiprocessing
from pathlib import Path
import shutil
import signal
import time

import numpy as np


COORDINATE_PROTOCOL = "source_frame_v1"
_STOP_SIGNAL = None
_WORKER_INPUTS = None


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _request_stop(signum, _frame):
    global _STOP_SIGNAL
    _STOP_SIGNAL = signal.Signals(signum).name


def _checkpoint_stop():
    if _STOP_SIGNAL:
        print(json.dumps({"event": "source_frame_checkpointed_signal", "signal": _STOP_SIGNAL}), flush=True)
        raise SystemExit(75)


def _relative_file(root, name):
    """Only cache-local names may become files in the new cache."""
    name = Path(name)
    if name.is_absolute() or ".." in name.parts or not name.parts:
        raise ValueError(f"Expected a cache-local filename, got {name}")
    path = Path(root) / name
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def source_frame_target(clean_points, clean_radius, clean_center, sensor_radius, sensor_center):
    """Convert fitted points to the independently constructed measured frame."""
    clean = np.asarray(clean_points, dtype=np.float64)
    clean_r = np.asarray(clean_radius, dtype=np.float64)
    sensor_r = np.asarray(sensor_radius, dtype=np.float64)
    clean_c = np.asarray(clean_center, dtype=np.float64)
    sensor_c = np.asarray(sensor_center, dtype=np.float64)
    if clean.ndim not in (2, 3) or clean.shape[-1] != 3:
        raise ValueError("Expected clean [N,3] or [B,N,3] coordinates")
    scalar_shape = clean.shape[:-2]
    if (clean_r.shape != scalar_shape or sensor_r.shape != scalar_shape
            or clean_c.shape != scalar_shape + (3,) or sensor_c.shape != scalar_shape + (3,)):
        raise ValueError("Clean/sensor normalization frames disagree with the point batch")
    if (not all(np.isfinite(value).all() for value in (clean, clean_r, sensor_r, clean_c, sensor_c))
            or np.any(clean_r <= 0) or np.any(sensor_r <= 0)):
        raise ValueError("Normalization frames and points must be finite with positive radii")
    physical = clean * clean_r[..., None, None] + clean_c[..., None, :]
    target = ((physical - sensor_c[..., None, :]) / sensor_r[..., None, None]).astype(np.float32)
    if not np.isfinite(target).all():
        raise ValueError("Source-frame target overflowed float32")
    return target


def _load_inputs(clean_cache, paired_cache, *, allow_debug=False):
    clean_root, paired_root = (Path(path).expanduser().resolve() for path in (clean_cache, paired_cache))
    clean = json.loads((clean_root / "metadata.json").read_text())
    paired = json.loads((paired_root / "metadata.json").read_text())
    if clean.get("status") != "complete" or paired.get("status") != "complete":
        raise ValueError("Source-frame conversion requires complete clean and paired caches")
    if clean.get("model_family") == "schrodinger_bridge":
        raise ValueError("--clean-cache must contain the original unpermuted fitted points")
    if paired.get("model_family") != "schrodinger_bridge":
        raise ValueError("--paired-cache must contain measured bridge endpoints")
    if clean.get("dataset") != paired.get("dataset") or clean["num_points"] != paired["num_points"]:
        raise ValueError("Clean and paired dataset/point counts disagree")
    if set(clean["splits"]) != set(paired["splits"]):
        raise ValueError("All original splits must be preserved")
    if not allow_debug and (clean.get("full_dataset", True) is not True or paired.get("full_dataset") is not True
            or clean.get("debug_max_samples_per_split") is not None
            or paired.get("debug_max_samples_per_split") is not None):
        raise ValueError("Source-frame production caches cannot use debug/truncated inputs")
    if clean.get("body_model") != paired.get("body_model"):
        raise ValueError("Clean and paired native body definitions disagree")
    clean_sha = sha256_file(clean_root / "metadata.json")
    if paired.get("source_clean_metadata_sha256") != clean_sha:
        raise ValueError("Paired cache does not refer to this authoritative clean cache")
    arrays, files, auxiliary = {}, {}, {}
    points_count = clean["num_points"]
    for split, clean_info in clean["splits"].items():
        paired_info = paired["splits"][split]
        count = clean_info["count"]
        if paired_info["count"] != count:
            raise ValueError(f"{split}: paired cache removed original records")
        source_field = "source_points_file" if "source_points_file" in paired_info else "sensor_points_file"
        specs = {
            "clean": (clean_root, clean_info["points_file"], (count, points_count, 3)),
            "clean_radii": (clean_root, clean_info["radii_file"], (count,)),
            "clean_centers": (clean_root, clean_info["centers_file"], (count, 3)),
            "source": (paired_root, paired_info[source_field], (count, points_count, 3)),
            "sensor_radii": (paired_root, paired_info["sensor_radii_file"], (count,)),
            "sensor_centers": (paired_root, paired_info["sensor_centers_file"], (count, 3)),
        }
        arrays[split] = {}
        files[split] = {}
        for name, (root, filename, shape) in specs.items():
            path = _relative_file(root, filename)
            value = np.load(path, mmap_mode="r", allow_pickle=False)
            if value.shape != shape or value.dtype.kind != "f":
                raise ValueError(f"{split}/{name}: numeric shape or dtype disagrees")
            if name in ("clean", "source") and value.dtype != np.float32:
                raise ValueError("Bridge point endpoints must be float32")
            if name.endswith("radii") and (not np.isfinite(value).all() or np.any(value <= 0)):
                raise ValueError(f"{split}/{name}: invalid radius")
            arrays[split][name] = value
            files[split][name] = str(path)
        for field in ("source_indices_file", "record_mapping_file", "centers_file", "radii_file"):
            clean_path = _relative_file(clean_root, clean_info[field])
            paired_path = _relative_file(paired_root, paired_info[field])
            if sha256_file(clean_path) != sha256_file(paired_path):
                raise ValueError(f"{split}: paired {field} differs from the original clean reference")
        indices = np.load(_relative_file(clean_root, clean_info["source_indices_file"]), allow_pickle=False)
        protocol = clean.get('split_protocol', {})
        filtered_official = (clean.get('dataset') == 'M4Human'
                             and protocol.get('scale') == 'p1' and protocol.get('scheme') == 's2'
                             and protocol.get('action_ids') == list(range(36, 51)))
        if filtered_official:
            if (indices.shape != (count,) or indices.dtype.kind not in 'iu'
                    or np.any(indices < 0) or np.any(np.diff(indices.astype(np.int64)) <= 0)):
                raise ValueError(f'{split}: preserve increasing unique original p1/s2 row positions')
        elif not np.array_equal(indices, np.arange(count)):
            raise ValueError(f"{split}: authoritative row order was changed")
        if "sensor_points_file" in clean_info:
            original_sensor = np.load(_relative_file(clean_root, clean_info["sensor_points_file"]), mmap_mode="r", allow_pickle=False)
            if original_sensor.shape != arrays[split]["source"].shape:
                raise ValueError(f"{split}: original sensor point shape disagrees")
            for first in range(0, count, 256):
                if not np.array_equal(original_sensor[first:first + 256], arrays[split]["source"][first:first + 256]):
                    raise ValueError(f"{split}: measured rows changed since independent sensor preparation")
        excluded_fields = {"points_file", "source_points_file", "target_permutations_file", "source_file"}
        for field, filename in paired_info.items():
            if field.endswith("_file") and field not in excluded_fields:
                auxiliary[filename] = str(_relative_file(paired_root, filename))
        auxiliary[paired_info[source_field]] = files[split]["source"]
    vertex_filename = paired["sampling"]["vertex_indices_file"]
    auxiliary[vertex_filename] = str(_relative_file(paired_root, vertex_filename))
    if sha256_file(auxiliary[vertex_filename]) != sha256_file(_relative_file(clean_root, clean["sampling"]["vertex_indices_file"])):
        raise ValueError("Original clean vertex identities differ from the paired cache")
    if "source_manifest_file" in paired:
        auxiliary[paired["source_manifest_file"]] = str(_relative_file(paired_root, paired["source_manifest_file"]))
    used_files = sorted({path for item in files.values() for path in item.values()} | set(auxiliary.values()))
    identity = {
        "coordinate_protocol": COORDINATE_PROTOCOL,
        "clean_cache": str(clean_root), "paired_cache": str(paired_root),
        "clean_metadata_sha256": clean_sha,
        "paired_metadata_sha256": sha256_file(paired_root / "metadata.json"),
        "input_file_sha256": {path: sha256_file(path) for path in used_files},
        "converter_sha256": sha256_file(__file__),
    }
    return clean, paired, arrays, files, auxiliary, identity


def _metadata_for(paired, identity, chunk_size):
    metadata = copy.deepcopy(paired)
    metadata.update({
        "format_version": max(4, paired.get("format_version", 1) + 1),
        "status": "preparing", "coordinate_protocol": COORDINATE_PROTOCOL,
        "source_clean_cache": identity["clean_cache"],
        "source_clean_metadata_sha256": identity["clean_metadata_sha256"],
        "source_paired_cache": identity["paired_cache"],
        "source_paired_metadata_sha256": identity["paired_metadata_sha256"],
        "source_frame_conversion": identity,
        "preparation_fingerprint": _json_digest(identity),
        "chunk_size": chunk_size,
        "target_definition": "Original fitted clean point set restored to meters, then expressed in the measured source frame and bijectively permuted",
        "normalization": {
            "coordinate_protocol": COORDINATE_PROTOCOL,
            "center": "independently computed measured sensor center",
            "radius": "independently computed measured sensor max-radius",
            "source_formula": "(measured_xyz_m - sensor_center_m) / sensor_radius_m",
            "target_formula": "(clean_normalized * clean_radius_m + clean_center_m - sensor_center_m) / sensor_radius_m",
            "prediction_to_meters": "prediction * sensor_radius_m + sensor_center_m",
            "gt_used_to_construct_sensor": False,
            "reference_files": "centers_file/radii_file retain original fitted clean reference; use sensor_centers_file/sensor_radii_file for bridge outputs",
            "inference_rule": "Only measured source center/radius restore bridge predictions; no fitted target frame is available or used at inference",
        },
        "paired_endpoint_normalization": {
            "coordinate_protocol": COORDINATE_PROTOCOL,
            "source": "original measured normalized rows unchanged bitwise",
            "target": "fitted XYZ in meters normalized with the source center/radius",
            "clean_reference": copy.deepcopy(paired.get("normalization", {})),
        },
        "target_matching": {
            "method": "scipy.optimize.linear_sum_assignment",
            "cost": "squared XYZ distance in the common measured source coordinate frame",
            "recomputed_after_frame_conversion": True,
            "source_changed_using_target": False,
            "target_transform": "common measured frame conversion, then permutation only; every fitted point occurs exactly once",
            "inference_matching": False,
            "held_out_matching": "stored target bookkeeping only; never input construction or model selection",
        },
    })
    for split, info in metadata["splits"].items():
        info["points_file"] = f"{split}_points.npy"
        info["target_permutations_file"] = f"{split}_target_permutations.npy"
        info["source_points_file"] = info.get("source_points_file", info.get("sensor_points_file"))
        info["coordinate_protocol"] = COORDINATE_PROTOCOL
    return metadata


def _worker_init(files):
    global _WORKER_INPUTS
    signal.signal(signal.SIGUSR1, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    _WORKER_INPUTS = {name: np.load(path, mmap_mode="r", allow_pickle=False) for name, path in files.items()}


def _match_row(index, arrays=None):
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist

    item = _WORKER_INPUTS if arrays is None else arrays
    target = source_frame_target(item["clean"][index], item["clean_radii"][index], item["clean_centers"][index],
                                 item["sensor_radii"][index], item["sensor_centers"][index])
    source = item["source"][index]
    if not np.isfinite(source).all():
        raise ValueError(f"Measured source contains nonfinite coordinates at row {index}")
    rows, columns = linear_sum_assignment(cdist(source, target, metric="sqeuclidean"))
    permutation = np.empty(len(rows), dtype=np.int64)
    permutation[rows] = columns
    return index, target[permutation], permutation


def _open_output(path, shape, dtype):
    if path.exists():
        value = np.load(path, mmap_mode="r+", allow_pickle=False)
        if value.shape != shape or value.dtype != np.dtype(dtype):
            raise ValueError(f"Partial output schema differs: {path}")
        return value
    return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)


def _chunk_digest(target, permutations, first, last):
    digest = hashlib.sha256()
    for array in (target, permutations):
        digest.update(np.ascontiguousarray(array[first:last]).tobytes())
    return digest.hexdigest()


def _validate_chunk(item, target, permutations, first, last):
    perm = permutations[first:last]
    expected_indices = np.broadcast_to(np.arange(target.shape[1]), perm.shape)
    if not np.array_equal(np.sort(perm, axis=1), expected_indices):
        raise ValueError("Source-frame target permutation must preserve every fitted point exactly once")
    canonical_target = source_frame_target(item["clean"][first:last], item["clean_radii"][first:last], item["clean_centers"][first:last],
                                           item["sensor_radii"][first:last], item["sensor_centers"][first:last])
    expected_target = np.take_along_axis(canonical_target, perm[..., None], axis=1)
    if not np.array_equal(target[first:last], expected_target):
        raise ValueError("Source-frame targets differ from fitted XYZ transformed by the measured frame")
    physical = target[first:last].astype(np.float64) * item["sensor_radii"][first:last, None, None] + item["sensor_centers"][first:last, None, :]
    fitted = item["clean"][first:last].astype(np.float64) * item["clean_radii"][first:last, None, None] + item["clean_centers"][first:last, None, :]
    expected_physical = np.take_along_axis(fitted, perm[..., None], axis=1)
    return float(np.max(np.abs(physical - expected_physical)))


def _audit_loaded(output, arrays, auxiliary, metadata, identity, *, chunk_size, require_complete):
    if metadata.get("coordinate_protocol") != COORDINATE_PROTOCOL:
        raise ValueError("Expected source_frame_v1 bridge coordinates")
    relocation = _audit_preparation_identity(metadata, identity, require_complete=require_complete)
    if require_complete and metadata.get("status") != "complete":
        raise ValueError("Source-frame cache is incomplete")
    report = {"status": "passed", "coordinate_protocol": COORDINATE_PROTOCOL,
              "clean_metadata_sha256": identity["clean_metadata_sha256"],
              "original_paired_metadata_sha256": identity["paired_metadata_sha256"], "splits": {}}
    for filename, original in auxiliary.items():
        if sha256_file(_relative_file(output, filename)) != identity["input_file_sha256"][original]:
            raise ValueError(f"Copied source/reference file changed: {filename}")
    for split, item in arrays.items():
        info = metadata["splits"][split]
        target = np.load(output / info["points_file"], mmap_mode="r", allow_pickle=False)
        source = np.load(output / info["source_points_file"], mmap_mode="r", allow_pickle=False)
        permutations = np.load(output / info["target_permutations_file"], mmap_mode="r", allow_pickle=False)
        count, points_count = item["clean"].shape[:2]
        if (info["count"] != count or target.shape != item["clean"].shape or source.shape != target.shape
                or target.dtype != np.float32 or source.dtype != np.float32
                or permutations.shape != (count, points_count) or permutations.dtype != np.int64):
            raise ValueError(f"{split}: converted source/target/permutation schema differs")
        max_error = 0.0
        for first in range(0, count, chunk_size):
            last = min(first + chunk_size, count)
            if not np.array_equal(source[first:last], item["source"][first:last]):
                raise ValueError(f"{split}: measured source rows were changed by target construction")
            if not np.isfinite(source[first:last]).all():
                raise ValueError(f"{split}: measured source contains nonfinite points")
            max_error = max(max_error, _validate_chunk(item, target, permutations, first, last))
        report["splits"][split] = {
            "count": count, "num_points": points_count, "every_record_preserved": True,
            "measured_source_bitwise_unchanged": True, "every_target_bijective": True,
            "physical_target_preserved": True, "target_roundtrip_max_abs_error_m": max_error,
            "target_sha256": sha256_file(output / info["points_file"]),
            "permutations_sha256": sha256_file(output / info["target_permutations_file"]),
            "source_sha256": sha256_file(output / info["source_points_file"]),
        }
    if relocation is not None:
        report["relocation"] = relocation
    return report


def validate_source_frame_cache(clean_cache, paired_cache, output_dir, *, chunk_size=128, require_complete=True, allow_debug=False):
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    _clean, _paired, arrays, _files, auxiliary, identity = _load_inputs(clean_cache, paired_cache, allow_debug=allow_debug)
    output = Path(output_dir).expanduser().resolve()
    metadata = json.loads((output / "metadata.json").read_text())
    return _audit_loaded(output, arrays, auxiliary, metadata, identity, chunk_size=chunk_size, require_complete=require_complete)


def prepare_source_frame_cache(clean_cache, paired_cache, output_dir, *, workers=1, chunk_size=256, allow_debug=False):
    if workers <= 0 or chunk_size <= 0:
        raise ValueError("workers and chunk_size must be positive")
    output = Path(output_dir).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output in (Path(clean_cache).expanduser().resolve(), Path(paired_cache).expanduser().resolve()):
        raise ValueError("Use a new output cache; original inputs cannot be overwritten")
    with output.with_name(output.name + ".conversion.lock").open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another process is converting this source-frame cache") from error
        clean, paired, arrays, files, auxiliary, identity = _load_inputs(clean_cache, paired_cache, allow_debug=allow_debug)
        metadata = _metadata_for(paired, identity, chunk_size)
        if output.exists():
            existing = json.loads((output / "metadata.json").read_text())
            proof = _audit_loaded(output, arrays, auxiliary, existing, identity, chunk_size=chunk_size, require_complete=True)
            atomic_json(output / "validation.json", proof)
            print(json.dumps({"event": "source_frame_already_complete", "output_dir": str(output)}), flush=True)
            return existing
        temporary = output.with_name(output.name + ".partial.tmp")
        if temporary.exists():
            existing = json.loads((temporary / "metadata.json").read_text())
            if existing.get("preparation_fingerprint") != metadata["preparation_fingerprint"]:
                raise ValueError("Partial source-frame cache input identity differs; refusing overwrite")
            if existing.get("chunk_size") != chunk_size:
                raise ValueError("Resume must retain the original chunk size")
        else:
            temporary.mkdir()
            (temporary / "chunks").mkdir()
            atomic_json(temporary / "metadata.json", metadata)
        for filename, original in auxiliary.items():
            destination = temporary / filename
            if destination.exists():
                if sha256_file(destination) != identity["input_file_sha256"][original]:
                    raise ValueError(f"Partial copied source/reference file differs: {filename}")
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            copying = destination.with_name(destination.name + ".copy.tmp")
            shutil.copyfile(original, copying)
            if sha256_file(copying) != identity["input_file_sha256"][original]:
                raise ValueError(f"Input file changed while copying: {original}")
            copying.replace(destination)
        start = time.monotonic()
        proof_chunks = {}
        for split, item in arrays.items():
            count, points_count = item["clean"].shape[:2]
            info = metadata["splits"][split]
            target = _open_output(temporary / info["points_file"], (count, points_count, 3), np.float32)
            permutations = _open_output(temporary / info["target_permutations_file"], (count, points_count), np.int64)
            executor = None
            if workers > 1:
                executor = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                               initializer=_worker_init, initargs=(files[split],))
            markers = []
            try:
                for first in range(0, count, chunk_size):
                    last = min(first + chunk_size, count)
                    marker_path = temporary / "chunks" / f"{split}_{first:09d}_{last:09d}.json"
                    if marker_path.exists():
                        marker = json.loads(marker_path.read_text())
                        if (marker.get("preparation_fingerprint") != metadata["preparation_fingerprint"]
                                or marker.get("first") != first or marker.get("last") != last
                                or marker.get("sha256") != _chunk_digest(target, permutations, first, last)):
                            raise ValueError(f"Committed chunk changed; refusing to silently reuse it: {marker_path}")
                        _validate_chunk(item, target, permutations, first, last)
                    else:
                        rows = (executor.map(_match_row, range(first, last), chunksize=4) if executor is not None
                                else (_match_row(index, item) for index in range(first, last)))
                        for index, row_target, row_permutation in rows:
                            target[index], permutations[index] = row_target, row_permutation
                        target.flush()
                        permutations.flush()
                        max_error = _validate_chunk(item, target, permutations, first, last)
                        marker = {"first": first, "last": last, "split": split,
                                  "preparation_fingerprint": metadata["preparation_fingerprint"],
                                  "sha256": _chunk_digest(target, permutations, first, last),
                                  "target_roundtrip_max_abs_error_m": max_error}
                        atomic_json(marker_path, marker)
                    markers.append(marker)
                    atomic_json(temporary / "progress.json", {"split": split, "written": last, "count": count})
                    print(json.dumps({"event": "prepare_source_frame_bridge", "split": split,
                                      "written": last, "count": count,
                                      "elapsed_seconds": round(time.monotonic() - start, 2)}), flush=True)
                    _checkpoint_stop()
            finally:
                if executor is not None:
                    executor.shutdown(wait=True, cancel_futures=True)
            proof_chunks[split] = {"count": count, "chunks": len(markers), "chunk_manifest_sha256": _json_digest(markers)}
        validation = _audit_loaded(temporary, arrays, auxiliary, metadata, identity, chunk_size=chunk_size, require_complete=False)
        metadata.update(status="complete", elapsed_seconds=round(time.monotonic() - start, 3),
                        completed_chunks=proof_chunks, validation_file="validation.json")
        atomic_json(temporary / "validation.json", validation)
        atomic_json(temporary / "metadata.json", metadata)
        _checkpoint_stop()
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite output that appeared during conversion: {output}")
        temporary.rename(output)
        print(json.dumps({"event": "source_frame_complete", "output_dir": str(output),
                          "counts": {split: info["count"] for split, info in metadata["splits"].items()},
                          "elapsed_seconds": metadata["elapsed_seconds"]}), flush=True)
        return metadata


def _audit_preparation_identity(metadata, identity, *, require_complete):
    """Permit relocation only while auditing an already complete cache."""
    fingerprint = metadata.get("preparation_fingerprint")
    if fingerprint == _json_digest(identity):
        return None
    previous = metadata.get("source_frame_conversion")
    if (not require_complete or metadata.get("status") != "complete"
            or not isinstance(previous, dict)
            or fingerprint != _json_digest(previous)):
        raise ValueError("Source-frame cache input identity differs")

    def content_identity(value):
        result = {key: item for key, item in value.items()
                  if key not in {"clean_cache", "paired_cache", "converter_sha256", "input_file_sha256"}}
        files = {}
        for filename, digest in value["input_file_sha256"].items():
            for role in ("clean", "paired"):
                try:
                    relative = Path(filename).relative_to(Path(value[role + "_cache"]))
                except ValueError:
                    continue
                key = role + "/" + relative.as_posix()
                if key in files:
                    raise ValueError("Duplicate source-frame input identity")
                files[key] = digest
                break
            else:
                raise ValueError("Source-frame input lies outside its recorded cache roots")
        result["input_file_sha256"] = files
        return result

    if content_identity(previous) != content_identity(identity):
        raise ValueError("Source-frame cache input identity differs")
    return {key: {"recorded": previous.get(key), "current": identity.get(key)}
            for key in ("clean_cache", "paired_cache", "converter_sha256")
            if previous.get(key) != identity.get(key)}
