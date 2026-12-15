"""Immutable native GT selection; reads JSON and index arrays, never meshes."""
from __future__ import annotations

from repoint.formats import format_name
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile

import numpy as np

FORMAT = "repoint-prepared-gt-index-v1"
POLICY_VERSION = "native-groups-20261009-v1"
DATASET_NAMES = ("3DPW", "EMDB", "RICH", "H36M", "AMASS")
SPLIT_NAMES = ("train", "val", "test")
ROW_DTYPE = np.dtype([("dataset", "<u2"), ("shard", "<u4"),
                      ("source_row", "<u4"), ("sequence_index", "<u4"),
                      ("frame_id", "<i8"), ("split", "u1")])
_INDEX_FILES = ("valid", "sequence_index", "frame_id")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _safe_child(root, relative):
    relative = PurePosixPath(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe relative source path: {relative}")
    path = (Path(root) / relative).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError(f"Source path escapes dataset root: {relative}")
    return path


def hash_split(group_id, seed=20261009):
    """Stable group-level 90/5/5 partition; proportions are not frame quotas."""
    bucket = int(hashlib.sha256(f"{POLICY_VERSION}|{seed}|{group_id}".encode()).hexdigest()[:16], 16) % 10000
    return "train" if bucket < 9000 else "val" if bucket < 9500 else "test"


def _amass_group(source_key, source_split):
    p = PurePosixPath(source_key).parts
    prefixes = {"smplhg_raw", "smplxg_raw", "smplxn_raw", "moyo_smplxn"}
    if len(p) < 6 or p[:2] != ("inputs", "smplx_amass") or p[2] not in prefixes or not p[-1].endswith(".npz"):
        raise ValueError(f"Unrecognized AMASS source key: {source_key}")
    corpus = p[3]
    if corpus == "YOGI_2_latest_smplx_neutral":
        if len(p) != 6 or p[2] != "moyo_smplxn" or p[4] not in {"train", "val"} or p[4] != source_split:
            raise ValueError(f"Unexpected YOGI official split path: {source_key}")
        motion = re.sub(r"_-[a-z]_stageii\.npz$", "", p[-1])
        if motion == p[-1]:
            motion = re.sub(r"_stageii\.npz$", "", p[-1])
        return f"AMASS/YOGI/{motion}", "official_motion"
    if source_split != "unspecified":
        raise ValueError(f"Unexpected official AMASS split for {corpus}: {source_split}")
    expected_parent = "Eyes_Japan_Dataset" if corpus == "EyesJapanDataset" else corpus
    if corpus == "BMLrub":
        if len(p) != 6 or re.fullmatch(r"rub\d+", p[4]) is None:
            raise ValueError(f"Unexpected BMLrub path: {source_key}")
        subject = p[4]
    else:
        if len(p) != 7 or p[4] != expected_parent:
            raise ValueError(f"Unrecognized AMASS corpus/subject layout: {source_key}")
        subject = p[5]
    patterns = {
        "BMLhandball": r"S\d+_(?:Expert|Novice)", "BMLmovi": r"Subject_\d+_[FM]_MoSh",
        "BMLrub": r"rub\d+", "CMU": r"\d+", "CNRS": r"\d+", "DFaust": r"\d+",
        "EKUT": r"\d+", "EyesJapanDataset": r"[A-Za-z]+", "GRAB": r"s\d+",
        "HDM05": r"(?:bk|dg|mm|tr)", "HumanEva": r"S\d+", "KIT": r"\d+",
        "MoSh": r"\d+", "PosePrior": r"\d+", "SFU": r"\d+",
        "SOMA": r"soma_subject\d+", "TotalCapture": r"s\d+", "WEIZMANN": r"\d+",
        "TCDHands": r"ExperimentDatabase", "Transitions": r"mazen_c3d",
    }
    if corpus == "ACCAD":
        match = re.fullmatch(r"((?:Female|Male)\d+)[A-Za-z]+_c3d", subject)
        if match is None and subject not in {"MartialArtsWalksTurns_c3d", "s001", "s007", "s008", "s009", "s011"}:
            raise ValueError(f"Unrecognized ACCAD subject: {subject}")
        return "AMASS/ACCAD/all", "conservative_corpus_group"
    elif corpus == "DanceDB":
        match = re.fullmatch(r"\d{8}_([A-Za-z]+)", subject)
        if match is None:
            raise ValueError(f"Unrecognized DanceDB subject: {subject}")
        subject = match[1].casefold()
    elif corpus == "HUMAN4D":
        aliases = {"Subject1_2_Aude": "1_2", "Subject1_2_Karim": "1_2",
                   "Subject1_Karim": "1_2", "Subject2_Aude": "1_2",
                   "Subject3_4_Carine": "3_4", "Subject3_4_Medhi": "3_4",
                   "Subject3_Medhi": "3_4", "Subject4_Carine": "3_4"}
        if subject not in aliases:
            raise ValueError(f"Unrecognized HUMAN4D interaction subject: {subject}")
        subject = aliases[subject]
    elif corpus == "SSM":
        match = re.fullmatch(r"\d{8}_(\d+)", subject)
        if match is None:
            raise ValueError(f"Unrecognized SSM subject: {subject}")
        subject = match[1]
    elif corpus not in patterns or re.fullmatch(patterns[corpus], subject) is None:
        raise ValueError(f"Unrecognized AMASS subject layout: {source_key}")
    # Conservatively bind overlapping numeric identity namespaces in these sets.
    if corpus in {"MoSh", "DFaust", "SSM"}:
        return f"AMASS/mosh_subject/{int(subject)}", "conservative_subject_alias"
    if corpus == "BMLmovi":
        subject = re.fullmatch(r"Subject_(\d+)_[FM]_MoSh", subject)[1]
    if corpus == "BMLhandball":
        subject = subject.split("_")[0]
    kind = "corpus_group" if corpus in {"TCDHands", "Transitions"} else "source_subject_group"
    return f"AMASS/{corpus}/{subject}", kind


def classify_sequence(dataset, sequence, seed=20261009):
    """Return explicit group identity, selected split and provenance for native GT."""
    if sequence.get("variant") != "native":
        raise ValueError("Only native variants may be selected")
    key, original = sequence["source_key"], sequence["split"]
    if dataset == "3DPW":
        match = re.fullmatch(r"(.+)_\d+", key)
        if match is None or original not in {"train", "val", "test"}:
            raise ValueError(f"Unrecognized 3DPW sequence/split: {key}, {original}")
        group, kind, split = "3DPW/" + match[1], "official_motion", original
    elif dataset == "RICH":
        p = PurePosixPath(key).parts
        if original != "test" or len(p) != 3 or p[0] != "test" or not re.fullmatch(r"cam_\d+", p[2]):
            raise ValueError(f"RICH must remain official test: {key}")
        group, kind, split = "RICH/" + p[1], "official_motion_all_cameras", "test"
    elif dataset == "H36M":
        match = re.fullmatch(r"(S\d+)@([^@]+)@(\d+)", key)
        if original != "unspecified" or match is None or match[1] not in {"S1", "S5", "S6", "S7", "S8"}:
            raise ValueError(f"Unexpected H36M subject or official split: {key}")
        group, kind = "H36M/" + match[1], "custom_subject_all_actions_cameras"
        split = "val" if match[1] == "S8" else "train"
    elif dataset == "EMDB":
        match = re.fullmatch(r"(P[0-9])_\d+_.+", key)
        if original != "unspecified" or match is None:
            raise ValueError(f"Unexpected EMDB subject or official split: {key}")
        group, kind = "EMDB/" + match[1], "custom_subject"
        split = {"P9": "val", "P8": "test"}.get(match[1], "train")
    elif dataset == "AMASS":
        group, kind = _amass_group(key, original)
        split = original if original in {"train", "val"} else hash_split(group, seed)
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")
    return {"group_id": group, "group_kind": kind, "selected_split": split}


def _load_sources(prepared_root, datasets, seed):
    sources, sequences, groups = [], [], {}
    for name in datasets:
        root = (Path(prepared_root) / name).resolve()
        manifest = _json(root / "manifest.json")
        records = _json(root / "sequences.json")
        if manifest.get("format") != "sshmr-native-gt-v1" or manifest.get("status") != "complete" or manifest.get("dataset") != name:
            raise ValueError(f"Incomplete or unsupported prepared GT: {root}")
        selected = []
        for seq in records:
            record = dict(seq)
            if seq.get("variant") == "native":
                record.update(classify_sequence(name, seq, seed))
                group = record["group_id"]
                if group in groups and groups[group]["split"] != record["selected_split"]:
                    raise ValueError(f"Group crosses train/val/test: {group}")
                groups[group] = {"split": record["selected_split"], "kind": record["group_kind"]}
            selected.append(record)
        sources.append({"name": name, "root": str(root),
                        "manifest_sha256": sha256_file(root / "manifest.json"),
                        "sequences_sha256": sha256_file(root / "sequences.json"),
                        "shards": manifest["shards"]})
        sequences.append(selected)
    return sources, sequences, groups


def _selected_shard(source, shard, sequences, frame_stride, selected_positions=None):
    root = _safe_child(source["root"], shard["path"])
    arrays = {name: np.load(root / f"{name}.npy", mmap_mode="r", allow_pickle=False) for name in _INDEX_FILES}
    size = shard["frames"]
    if any(a.shape != (size,) for a in arrays.values()) or arrays["valid"].dtype != np.bool_:
        raise ValueError(f"Invalid index-array shape/type: {root}")
    if any(arrays[name].dtype.kind not in "iu" for name in ("frame_id", "sequence_index")):
        raise ValueError(f"Noninteger frame/sequence index: {root}")
    mask = np.zeros(size, dtype=np.bool_)
    covered = np.zeros(size, dtype=np.bool_)
    splits = np.empty(size, dtype=np.uint8)
    for span in shard["spans"]:
        start, count, seq_id, offset = (int(span[k]) for k in ("shard_start", "count", "sequence_index", "source_start"))
        stop = start + count
        if start < 0 or count <= 0 or stop > size or offset < 0 or seq_id < 0 or seq_id >= len(sequences) or covered[start:stop].any():
            raise ValueError(f"Invalid/overlapping sequence span: {root}")
        seq = sequences[seq_id]
        if seq.get("variant") != "native" or seq["model_type"] != shard["model_type"] or seq["gender"] != shard["gender"] or seq["split"] != shard["split"] or offset + count > seq["frames"]:
            raise ValueError(f"Shard and sequence metadata disagree: {root}")
        if not np.all(arrays["sequence_index"][start:stop] == seq_id):
            raise ValueError(f"Sequence index disagrees with source span: {root}")
        covered[start:stop] = True
        if selected_positions is None:
            mask[start:stop] = (np.arange(offset, offset + count, dtype=np.int64) % frame_stride == 0)
        else:
            chosen = selected_positions[seq_id]
            first, last = np.searchsorted(chosen, [offset, offset + count])
            mask[start + chosen[first:last] - offset] = True
        splits[start:stop] = SPLIT_NAMES.index(seq["selected_split"])
    if not covered.all():
        raise ValueError(f"Incomplete source spans: {root}")
    rows = np.flatnonzero(mask & arrays["valid"])
    return rows, arrays, splits



def _sequence_positions(source, sequences, frame_window=None, frame_seed=None):
    """Validate sequence coverage and choose one valid row per nonoverlapping window."""
    valid = {i: np.zeros(int(seq["frames"]), dtype=np.bool_) for i, seq in enumerate(sequences)
             if seq.get("variant") == "native"}
    covered = {i: np.zeros_like(values) for i, values in valid.items()}
    for shard in source["shards"]:
        if shard["variant"] != "native":
            continue
        _, arrays, _ = _selected_shard(source, shard, sequences, 1)
        for span in shard["spans"]:
            start, count, seq_id, offset = (int(span[k]) for k in
                ("shard_start", "count", "sequence_index", "source_start"))
            if covered[seq_id][offset:offset + count].any():
                raise ValueError(f"Overlapping sequence coverage across shards: {source['name']}/{seq_id}")
            covered[seq_id][offset:offset + count] = True
            valid[seq_id][offset:offset + count] = arrays["valid"][start:start + count]
    chosen = {}
    for seq_id, values in valid.items():
        if not covered[seq_id].all():
            raise ValueError(f"Incomplete sequence coverage across shards: {source['name']}/{seq_id}")
        if frame_window is None:
            continue
        positions = np.flatnonzero(values)
        if not len(positions):
            chosen[seq_id] = positions
            continue
        window_ids = positions // frame_window
        first = np.r_[0, np.flatnonzero(np.diff(window_ids)) + 1]
        lengths = np.diff(np.r_[first, len(positions)])
        identity = f"random-valid-window-v1|{frame_seed}|{source['name']}|{sequences[seq_id]['sequence_id']}"
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(identity.encode()).digest()[:16], "little"))
        chosen[seq_id] = positions[first + rng.integers(lengths)]
    return chosen if frame_window is not None else None


def verify_source_files(manifest):
    for source in manifest["datasets"]:
        root = Path(source["root"])
        for filename in ("manifest", "sequences"):
            if sha256_file(root / f"{filename}.json") != source[f"{filename}_sha256"]:
                raise ValueError(f"Source {filename} changed: {root}")
        for shard in source["shards"]:
            for record in shard.get("index_files", {}).values():
                path = _safe_child(root, record["path"])
                if path.stat().st_size != record["size_bytes"] or sha256_file(path) != record["sha256"]:
                    raise ValueError(f"Source index array changed: {path}")


def build_selection(prepared_root, output_dir, datasets=None, frame_stride=1, seed=20261009,
                    frame_window=None, frame_seed=None, split_seed=None):
    """Write immutable rows.npy and auditable metadata, or verify matching output."""
    if isinstance(frame_stride, bool) or not isinstance(frame_stride, int) or frame_stride < 1:
        raise ValueError("frame_stride must be a positive integer")
    if split_seed is not None:
        seed = int(split_seed)
    if frame_window is not None:
        if isinstance(frame_window, bool) or not isinstance(frame_window, int) or frame_window < 1:
            raise ValueError("frame_window must be a positive integer")
        if frame_stride != 1 or frame_seed is None:
            raise ValueError("Random window selection requires frame_stride=1 and an explicit frame_seed")
    elif frame_seed is not None:
        raise ValueError("frame_seed requires frame_window")
    names = tuple(DATASET_NAMES if datasets is None else datasets)
    if not names or len(names) != len(set(names)) or not set(names) <= set(DATASET_NAMES):
        raise ValueError("datasets must be a nonempty unique subset of supported datasets")
    settings = {"prepared_root": str(Path(prepared_root).resolve()), "datasets": list(names),
                "frame_stride": frame_stride, "seed": int(seed), "policy_version": POLICY_VERSION}
    if frame_window is not None:
        settings.update(frame_selection="uniform_valid_per_source_window", frame_window=frame_window,
                        frame_seed=int(frame_seed), split_seed=int(seed))
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        existing = PreparedGTIndex(output_dir)
        if existing.manifest["settings"] != settings:
            raise ValueError("Existing immutable selection has different settings")
        return existing.manifest
    sources, sequences, groups = _load_sources(prepared_root, names, seed)
    selections = [_sequence_positions(source, sequences[i], frame_window, frame_seed)
                  for i, source in enumerate(sources)]
    total, counts = 0, Counter()
    for ds_id, source in enumerate(sources):
        for shard in source["shards"]:
            if shard["variant"] != "native":
                continue
            rows, arrays, splits = _selected_shard(source, shard, sequences[ds_id], frame_stride, selections[ds_id])
            total += len(rows)
            for split_id, split in enumerate(SPLIT_NAMES):
                counts[f"{source['name']}/{split}/{shard['model_type']}"] += int((splits[rows] == split_id).sum())
            shard["index_files"] = {}
            for name in _INDEX_FILES:
                relative = f"{shard['path']}/{name}.npy"
                path = _safe_child(source["root"], relative)
                shard["index_files"][name] = {"path": relative, "size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.building-", dir=output_dir.parent))
    try:
        rows_out = np.lib.format.open_memmap(temporary / "rows.npy", mode="w+", dtype=ROW_DTYPE, shape=(total,))
        cursor = 0
        for ds_id, source in enumerate(sources):
            for shard_id, shard in enumerate(source["shards"]):
                if shard["variant"] != "native":
                    continue
                rows, arrays, splits = _selected_shard(source, shard, sequences[ds_id], frame_stride, selections[ds_id])
                block = rows_out[cursor:cursor + len(rows)]
                block["dataset"], block["shard"], block["source_row"] = ds_id, shard_id, rows
                block["sequence_index"] = arrays["sequence_index"][rows]
                block["frame_id"] = arrays["frame_id"][rows]
                block["split"] = splits[rows]
                cursor += len(rows)
        if cursor != total:
            raise ValueError("Source selection changed while building index")
        rows_out.flush()
        del rows_out
        _write_json(temporary / "sequences.json", sequences)
        manifest = {"format": FORMAT, "status": "complete", "settings": settings,
                    "datasets": sources, "groups": groups, "count": total,
                    "counts": dict(counts), "split_names": list(SPLIT_NAMES),
                    "rows_file": "rows.npy", "rows_sha256": sha256_file(temporary / "rows.npy"),
                    "sequences_file": "sequences.json", "frozen_sequences_sha256": sha256_file(temporary / "sequences.json"),
                    "policy": {"native_only": True, "valid_only": True,
                               "amass_unspecified_group_fractions": [0.90, 0.05, 0.05],
                               "h36m_custom_val_subjects": ["S8"], "h36m_official_test_available": False,
                               "emdb_custom_val_subjects": ["P9"], "emdb_custom_test_subjects": ["P8"],
                               "rich_training_frames": 0, "global_subject_disjoint_claim": False,
                               "cross_corpus_identity_note": "Known MoSh/DFaust/SSM numeric IDs conservatively grouped; remaining global identities are unverified.",
                               "yogi_note": "Official train/val preserved; shared subjects are possible.",
                               "frame_stride_basis": "source sequence row before validity filtering"}}
        if frame_window is not None:
            manifest["policy"].update(frame_window_basis="source sequence row before validity filtering",
                frame_window_selection="one uniformly random valid row per nonempty window, including tail",
                frame_selection_seed_independent_of_split=True)
        verify_source_files(manifest)
        _write_json(temporary / "selection_manifest.json", manifest)
        temporary.rename(output_dir)
        return manifest
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


class PreparedGTIndex:
    """Read a frozen selection; ``rows`` supports efficient vectorized filtering."""
    def __init__(self, root, verify_sources=True):
        self.root = Path(root).resolve()
        self.manifest = _json(self.root / "selection_manifest.json")
        if format_name(self.manifest.get("format")) != FORMAT or self.manifest.get("status") != "complete":
            raise ValueError("Incomplete/unsupported prepared GT index")
        for filename, key in (("rows.npy", "rows_sha256"), ("sequences.json", "frozen_sequences_sha256")):
            if sha256_file(self.root / filename) != self.manifest[key]:
                raise ValueError(f"Frozen selection changed: {filename}")
        if verify_sources:
            verify_source_files(self.manifest)
        self.rows = np.load(self.root / "rows.npy", mmap_mode="r", allow_pickle=False)
        if self.rows.dtype != ROW_DTYPE or self.rows.shape != (self.manifest["count"],):
            raise ValueError("Malformed frozen rows array")
        self.sequences = _json(self.root / "sequences.json")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        ds_id, shard_id, seq_id = (int(row[k]) for k in ("dataset", "shard", "sequence_index"))
        source = self.manifest["datasets"][ds_id]
        shard, seq = source["shards"][shard_id], self.sequences[ds_id][seq_id]
        return {"index_id": int(index), "dataset": source["name"], "model_type": shard["model_type"],
                "gender": shard["gender"], "split": SPLIT_NAMES[int(row["split"])],
                "shard_index": shard_id, "shard_path": str(_safe_child(source["root"], shard["path"])),
                "source_row": int(row["source_row"]), "sequence_index": seq_id,
                "sequence_id": seq["sequence_id"], "source_key": seq["source_key"],
                "frame_id": int(row["frame_id"]), "group_id": seq["group_id"],
                "coordinate_frame": seq["coordinate_frame"], "variant": "native"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--datasets", nargs="+", choices=DATASET_NAMES)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261009, help="Seed for group partitioning")
    parser.add_argument("--split-seed", type=int)
    parser.add_argument("--frame-window", type=int)
    parser.add_argument("--frame-seed", type=int)
    args = parser.parse_args()
    result = build_selection(**vars(args))
    print(json.dumps({"count": result["count"], "counts": result["counts"], "output_dir": args.output_dir}, indent=2))


if __name__ == "__main__":
    main()
