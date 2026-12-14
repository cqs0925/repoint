"""Read M4Human's native stores and decode calibrated SMPL-X annotations."""
import gzip
import json
import pickle
import pickletools
import struct
from pathlib import Path

import numpy as np

from .source_frame import sha256_file

PROTOCOL = json.loads(Path(__file__).with_name("m4human_protocol.json").read_text())
SPLITS = ("train", "val", "test")
ACTION_IDS = tuple(PROTOCOL["action_ids"])
FEMALE_SUBJECTS = (1, 3, 4, 7, 8, 10, 13, 15)
GENDERS = ("male", "female", "neutral")


class NumericIndicesUnpickler(pickle.Unpickler):
    """The official index writer emits only builtin dict/list/int/string data.

    Resolve no globals, constructors or persistent objects. A preceding
    opcode audit also rejects object-building instructions even if a future
    index file happens to contain them. No upstream dataset code is imported.
    """

    def find_class(self, module, name):
        raise pickle.UnpicklingError("Index globals are forbidden")

    def persistent_load(self, pid):
        raise pickle.UnpicklingError("Persistent index objects are forbidden")


def read_official_indices(path, *, return_source_indices=False):
    """Select P3 from the saved S2 split, preserving original row positions."""
    import io

    if (PROTOCOL.get("protocol_id") != "paper_p3_only_s2"
            or ACTION_IDS != tuple(range(36, 51))
            or PROTOCOL["source_index"]["code_scale_key"] != "p1"
            or PROTOCOL["source_index"]["code_split_key"] != "s2"):
        raise ValueError("Expected the recorded paper P3-only / p1/s2 protocol")
    if sha256_file(path) != PROTOCOL["source_index"]["sha256"]:
        raise ValueError("Official source index SHA256 differs from the recorded P3/S2 protocol")
    with gzip.open(path, "rb") as stream:
        data = stream.read()
    forbidden = {"GLOBAL", "STACK_GLOBAL", "REDUCE", "BUILD", "OBJ", "INST",
                 "NEWOBJ", "NEWOBJ_EX", "EXT1", "EXT2", "EXT4", "PERSID", "BINPERSID"}
    for opcode, _, _ in pickletools.genops(data):
        if opcode.name in forbidden:
            raise pickle.UnpicklingError(f"Executable index opcode {opcode.name} is forbidden")
    value = NumericIndicesUnpickler(io.BytesIO(data)).load()
    if not isinstance(value, dict) or not isinstance(value.get("p1"), dict):
        raise ValueError("Expected the official numeric p1 index dictionary")
    scheme = value["p1"].get("s2")
    if not isinstance(scheme, dict) or any(key not in scheme for key in SPLITS):
        raise ValueError("The official p1/s2 train/val/test split is missing")
    result, audit, source_indices = {}, {}, {}
    for split in SPLITS:
        rows = scheme[split]
        if (not isinstance(rows, list) or any(not isinstance(row, (list, tuple)) or len(row) != 3
                or any(type(item) is not int for item in row) for row in rows)):
            raise ValueError(f"{split}: indices must be builtin integer triples")
        array = np.asarray(rows, dtype=np.int64)
        if (array.ndim != 2 or array.shape[1] != 3 or len(array) == 0
                or np.any((array[:, 0] < 1) | (array[:, 0] > 20))
                or np.any(array[:, 2] < 0)
                or set(array[:, 1].tolist()) != set(range(1, 51))
                or set(array[:, 0].tolist()) != set(PROTOCOL["subjects"][split])):
            raise ValueError(f"{split}: saved indices violate official p1/s2 subjects/actions")
        if len(np.unique(array, axis=0)) != len(array):
            raise ValueError(f"{split}: duplicate authoritative records")
        selected = np.isin(array[:, 1], ACTION_IDS)
        invalid = {tuple(row) for row in PROTOCOL["excluded_indicators"][split]}
        excluded = selected & np.asarray([tuple(row) in invalid for row in rows], dtype=bool)
        if {tuple(row) for row in array[excluded]} != invalid:
            raise ValueError(f"{split}: the recorded invalid P3 indicators are missing")
        keep = selected & ~excluded
        result[split] = np.ascontiguousarray(array[keep])
        source_indices[split] = np.flatnonzero(keep).astype(np.int64)
        if (len(result[split]) != PROTOCOL["expected_valid_frames"][split]
                or set(result[split][:, 1].tolist()) != set(ACTION_IDS)
                or set(result[split][:, 0].tolist()) != set(PROTOCOL["subjects"][split])):
            raise ValueError(f"{split}: P3/S2 count, subjects or actions differ from the recorded protocol")
        audit[split] = {"stored_count": len(array), "count": int(keep.sum()),
            "action_filtered_count": int(selected.sum()),
            "non_p3_records_removed": int((~selected).sum()),
            "official_invalid_count": int(excluded.sum()),
            "official_invalid_indicators": array[excluded].tolist(),
            "subjects": sorted(set(result[split][:, 0].tolist())),
            "actions": sorted(set(result[split][:, 1].tolist()))}
    subject_sets = [set(result[split][:, 0].tolist()) for split in SPLITS]
    if any(subject_sets[i] & subject_sets[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("P3/S2 train/validation/test subjects overlap")
    if return_source_indices:
        return result, audit, source_indices
    return result, audit


def unpack_ndarray(data):
    if data is None:
        raise KeyError("Missing radar record in the read-only LMDB")
    ndim = struct.unpack_from("=I", data, 0)[0]
    if ndim < 1 or ndim > 4:
        raise ValueError("Invalid numeric LMDB array header")
    shape = struct.unpack_from("=" + "I" * ndim, data, 4)
    return np.frombuffer(data, dtype=np.float32, offset=4 + 4 * ndim).reshape(shape)


def unpack_dict_np(data):
    import msgpack

    if data is None:
        raise KeyError("Missing parameter/calibration record in the read-only LMDB")

    def decode(value):
        if isinstance(value, dict) and value.get("__nd__") is True:
            dtype = np.dtype(value["dtype"])
            if dtype.kind not in "fiub":
                raise ValueError("LMDB arrays must have numeric, non-object dtypes")
            return np.frombuffer(value["data"], dtype=dtype).reshape(tuple(value["shape"]))
        if isinstance(value, dict):
            return {key: decode(item) for key, item in value.items()}
        if isinstance(value, list):
            return [decode(item) for item in value]
        return value

    return decode(msgpack.unpackb(data, raw=False))


class M4Source:
    """Read original stores without importing code that might rebuild them."""

    def __init__(self, root):
        import lmdb

        self.root = Path(root).expanduser().resolve()
        self.envs = {}
        try:
            for name in ("radar_pc", "params", "calib", "indicator"):
                path = self.root / f"{name}.lmdb"
                if not path.is_file():
                    raise FileNotFoundError(path)
                self.envs[name] = lmdb.open(str(path), subdir=False, readonly=True,
                    lock=False, readahead=False, max_readers=4096)
        except BaseException:
            self.close()
            raise

    def close(self):
        for environment in self.envs.values():
            environment.close()
        self.envs.clear()

    def manifest(self):
        identity = {}
        for name, environment in self.envs.items():
            path = self.root / f"{name}.lmdb"
            stat = path.stat()
            identity[name] = {"path": str(path), "size": stat.st_size,
                              "mtime_ns": stat.st_mtime_ns, "entries": environment.stat()["entries"]}
        if len({item["entries"] for item in identity.values()}) != 1:
            raise ValueError("The source LMDB record counts disagree")
        return identity

    def read(self, indicator):
        key = str([int(item) for item in indicator]).encode()
        values = {}
        for name in ("radar_pc", "params", "calib"):
            with self.envs[name].begin(write=False) as transaction:
                data = transaction.get(key)
                values[name] = unpack_ndarray(data) if name == "radar_pc" else unpack_dict_np(data)
        return values["radar_pc"], values["params"], values["calib"]


def rodrigues(vector):
    vector = np.asarray(vector, dtype=np.float64).reshape(3)
    angle = np.linalg.norm(vector)
    if angle < 1e-8:
        return np.eye(3)
    x, y, z = vector / angle
    skew = np.asarray([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)


def calibrate_parameters(parameters, calibration):
    """Official m4human_dataset calibration, without import-time log writes.

    Vicon translation is millimetres; radar-to-camera translation is already
    metres. The native translation formula intentionally uses the annotated
    pelvis offset, rather than simply rotating the SMPL-X translation.
    """
    from scipy.spatial.transform import Rotation

    rv = np.asarray(calibration["vicon_to_cam_rotmatrix"], dtype=np.float64).reshape(3, 3)
    rr = np.asarray(calibration["radar_to_cam_rotmatrix"], dtype=np.float64).reshape(3, 3)
    pelvis = np.asarray(parameters["joints"], dtype=np.float64).reshape(55, 3)[0]
    root_rotation = np.linalg.inv(rr) @ rv @ rodrigues(parameters["root_orient"])
    root = Rotation.from_matrix(root_rotation).as_rotvec()
    t_camera = rv @ pelvis + np.asarray(calibration["vicon_to_cam_tvec"], dtype=np.float64).reshape(3) / 1000
    t_radar = np.linalg.inv(rr) @ (t_camera - np.asarray(calibration["radar_to_cam_tvec"], dtype=np.float64).reshape(3))
    translation = t_radar + (np.asarray(parameters["trans"], dtype=np.float64).reshape(3) - pelvis)
    translation[2] -= 1.5
    body = np.asarray(parameters["pose_body"], dtype=np.float32).reshape(21, 3)
    betas = np.asarray(parameters["betas"], dtype=np.float32).reshape(10)
    if not all(np.isfinite(item).all() for item in (root, translation, body, betas)):
        raise ValueError("Nonfinite calibrated native body parameters")
    return root.astype(np.float32), body, betas, translation


def body_manifest(root):
    root = Path(root).expanduser().resolve()
    assets = {}
    for gender in GENDERS:
        path = root / f"SMPLX_{gender.upper()}.npz"
        if not path.is_file():
            raise FileNotFoundError(path)
        assets[gender] = {"path": str(path), "sha256": sha256_file(path)}
    return {"type": "smplx", "root": str(root), "assets": assets, "genders": list(GENDERS),
            "pose_joint_count": 55, "vertex_count": 10475, "joint_indices": list(range(22)),
            "joint_definition": "posed_vertex_regressor", "target_frame_transform": np.eye(3).tolist(),
            "pose_representation": "effective_axis_angle", "flat_hand_mean": False,
            "pose_order": "root/body21/jaw/left_eye/right_eye/left_hand15/right_hand15",
            "unmeasured_defaults": "hand axis angles are each gender asset's fixed non-flat mean; jaw, eyes and expression are zero; these are model defaults rather than measured labels"}


class BodyReconstructor:
    """Effective AA agrees with the common NativeBodyDecoder without means twice."""

    def __init__(self, body_config, device="cuda"):
        import torch
        from unipoint.models.native_body import NativeBodyDecoder

        self.torch, self.device = torch, torch.device(device)
        self.decoder = NativeBodyDecoder(body_config).to(self.device).eval()
        self.means = {}
        for gender, asset in body_config["assets"].items():
            with np.load(asset["path"], allow_pickle=False) as source:
                self.means[gender] = (np.array(source["hands_meanl"], dtype=np.float32).reshape(15, 3),
                                      np.array(source["hands_meanr"], dtype=np.float32).reshape(15, 3))

    def effective_pose(self, root, body, gender):
        pose = np.zeros((55, 3), dtype=np.float32)
        pose[0], pose[1:22] = root, body
        pose[25:40], pose[40:55] = self.means[GENDERS[gender]]
        return pose

    def reconstruct(self, pose, betas, genders, translations, vertex_indices):
        torch = self.torch
        from unipoint.models.smplh_regressor import axis_angle_to_matrix

        pose_t = torch.as_tensor(pose, device=self.device)
        betas_t = torch.as_tensor(betas, device=self.device)
        genders_t = torch.as_tensor(genders, dtype=torch.long, device=self.device)
        rotations = axis_angle_to_matrix(pose_t)
        vertices = np.empty((len(pose), 10475, 3), dtype=np.float32)
        # Use the decoder's frozen layers and the same explicit effective pose.
        with torch.inference_mode():
            for label, gender in enumerate(GENDERS):
                ids = torch.nonzero(genders_t == label, as_tuple=False).flatten()
                if not len(ids):
                    continue
                p = rotations[ids]
                output = self.decoder.models[gender](global_orient=p[:, :1], body_pose=p[:, 1:22],
                    jaw_pose=p[:, 22:23], leye_pose=p[:, 23:24], reye_pose=p[:, 24:25],
                    left_hand_pose=p[:, 25:40], right_hand_pose=p[:, 40:55],
                    expression=betas_t.new_zeros(len(ids), 10), betas=betas_t[ids], return_verts=True)
                vertices[ids.cpu().numpy()] = output.vertices.cpu().numpy()
        physical = vertices.astype(np.float64) + np.asarray(translations)[:, None, :]
        centers = physical.mean(axis=1)
        radii = np.linalg.norm(physical - centers[:, None, :], axis=2).max(axis=1)
        if not np.isfinite(physical).all() or np.any(radii <= 0):
            raise ValueError("Invalid reconstructed native vertices")
        points = ((physical[:, vertex_indices] - centers[:, None, :]) / radii[:, None, None]).astype(np.float32)
        return points, centers, radii
