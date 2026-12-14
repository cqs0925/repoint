"""Fixed neutral-template sampling and GT-free measured-input subsampling.

Budgets use deterministic order prefixes. Body FPS excludes hand-dominated
neutral SMPL vertices, retains wrists and the whole head, and reduces facial
density through spatial sampling; it does not remove a labelled face region.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import pickle

import numpy as np

from unipoint.paths import SSHMR_ROOT

SAMPLING_PROTOCOL = "neutral_smpl_nested_sampling_v1"
METHODS = ("uniform_vertex", "uniform_spatial", "body_uniform")
VERTEX_COUNT = 6890
DEFAULT_NEUTRAL_ASSET = (SSHMR_ROOT / "model/smpl/pytorch/models"
                         / "basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_sha256(value):
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii") + b"\0")
    digest.update(json.dumps(array.shape).encode("ascii") + b"\0")
    digest.update(array.tobytes())
    return digest.hexdigest()


def _points(value):
    array = np.asarray(value)
    if (array.ndim != 2 or array.shape[1] != 3 or not len(array)
            or array.dtype.kind not in "fiu" or not np.isfinite(array).all()):
        raise ValueError("Points must be finite numeric [N,3] with N > 0")
    return array.astype(np.float64, copy=False)


def _count(value, maximum):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
            or not 1 <= int(value) <= maximum):
        raise ValueError(f"Point count must be an integer in [1, {maximum}]")
    return int(value)


def farthest_point_order(points, count, *, candidate_indices=None, seed=17):
    """Exact Euclidean FPS with seeded start and smallest-ID tie breaks.

    A smaller budget returns the same prefix. No index repeats, even for
    duplicate coordinates. Selection uses only the supplied point array.
    """
    xyz = _points(points)
    if candidate_indices is None:
        candidates = np.arange(len(xyz), dtype=np.int64)
    else:
        candidates = np.asarray(candidate_indices)
        if (candidates.ndim != 1 or not len(candidates) or candidates.dtype.kind not in "iu"
                or candidates.min() < 0 or candidates.max() >= len(xyz)
                or len(np.unique(candidates)) != len(candidates)):
            raise ValueError("FPS candidates must be distinct valid integer point indices")
        candidates = np.sort(candidates.astype(np.int64, copy=False))
    count = _count(count, len(candidates))
    candidate_xyz = xyz[candidates]
    remaining_distance = np.full(len(candidates), np.inf, dtype=np.float64)
    selected = int(np.random.default_rng(seed).integers(len(candidates)))
    order = np.empty(count, dtype=np.int64)
    chosen = np.zeros(len(candidates), dtype=bool)
    for index in range(count):
        order[index] = candidates[selected]
        chosen[selected] = True
        delta = candidate_xyz - candidate_xyz[selected]
        np.minimum(remaining_distance, np.einsum("ij,ij->i", delta, delta),
                   out=remaining_distance)
        remaining_distance[chosen] = -np.inf
        if index + 1 < count:
            selected = int(np.argmax(remaining_distance))
    return order


def native_body_fps(body_model, count=300, *, seed=17, neutral_asset=DEFAULT_NEUTRAL_ASSET):
    """Select fixed body-only vertices on the neutral native template.

    SMPL-H shares SMPL's topology. SMPL-X must use its own neutral template;
    its vertex IDs cannot be borrowed from SMPL. The mask retains joints 0..21
    (including wrists and head), excluding hand/finger and SMPL-X facial joints.
    """
    kind = body_model["type"].lower().replace("-", "")
    if kind not in ("smpl", "smplh", "smplx"):
        raise ValueError(f"Unsupported native body: {kind}")
    asset = (Path(body_model["root"]) / "SMPLX_NEUTRAL.npz"
             if kind == "smplx" else Path(neutral_asset)).resolve()

    def geometry(path):
        if path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as source:
                return tuple(np.array(source[k]) for k in ("v_template", "weights", "f"))
        with path.open("rb") as handle:
            source = pickle.load(handle, encoding="latin1")
        return tuple(np.asarray(source[k]) for k in ("v_template", "weights", "f"))

    template, weights, faces = geometry(asset)
    expected = 10475 if kind == "smplx" else 6890
    template = _points(template)
    if template.shape != (expected, 3) or weights.shape[0] != expected:
        raise ValueError("Native sampling template has the wrong vertex topology")
    if (weights.ndim != 2 or not np.isfinite(weights).all() or np.any(weights < 0)
            or not np.allclose(weights.sum(1), 1, atol=1e-5)):
        raise ValueError("Invalid neutral-template skinning weights")
    verified = {}
    for gender, descriptor in body_model["assets"].items():
        path = Path(descriptor["path"]).resolve()
        digest = sha256_file(path)
        if digest != descriptor["sha256"]:
            raise ValueError(f"Native body asset changed: {path}")
        vertices, _, topology = geometry(path)
        if vertices.shape != template.shape or not np.array_equal(topology, faces):
            raise ValueError(f"Neutral and {gender} target vertex topology differs")
        verified[gender] = digest
    labels = weights.argmax(1)
    eligible = labels < 22
    selected = farthest_point_order(template, count, candidate_indices=np.flatnonzero(eligible), seed=seed)
    provenance = {
        "protocol": "neutral_native_body_fps_v1", "method": "body_uniform",
        "sampling_policy": "body_uniform", "seed": seed,
        "template_model": "SMPL-X" if kind == "smplx" else "SMPL",
        "template_asset": str(asset), "template_asset_sha256": sha256_file(asset),
        "template_coordinates_sha256": _array_sha256(template),
        "topology_sha256": _array_sha256(faces.astype(np.int64)),
        "skinning_weights_sha256": _array_sha256(weights.astype(np.float64)),
        "sampling_code_sha256": sha256_file(__file__),
        "verified_target_assets": verified, "full_vertex_count": expected,
        "eligible_vertex_count": int(eligible.sum()),
        "mask_rule": "largest neutral-template skinning weight belongs to joints 0..21; retain wrists/head",
        "algorithm": "Euclidean FPS in float64; seeded first eligible vertex; smallest vertex ID breaks ties",
        "same_indices_for_every_record": True, "dataset_dependent_selection": False,
        "vertex_indices_file": "vertex_indices.npy", "vertex_indices": selected.tolist(),
        "excluded_region_points_selected": int((~eligible[selected]).sum()),
        "head_points_selected": int((labels[selected] == 15).sum()),
        "wrist_points_selected": int(np.isin(labels[selected], [20, 21]).sum()),
    }
    return selected, template, eligible, provenance


def sample_input_indices(points, num_points, *, method, seed=17, source_index=0):
    """Sample observations without GT; normalize all valid points separately.

    The two spatial methods share input FPS; anatomical filtering applies
    only to clean template endpoints. Short clouds repeat observed indices
    cyclically and never synthesize fitted-body points as missing input.
    """
    xyz = _points(points)
    if (isinstance(num_points, (bool, np.bool_)) or not isinstance(num_points, (int, np.integer))
            or num_points < 1):
        raise ValueError("num_points must be a positive integer")
    if method not in METHODS:
        raise ValueError(f"Unknown sampling method: {method}")
    if (isinstance(source_index, (bool, np.bool_))
            or not isinstance(source_index, (int, np.integer)) or source_index < 0):
        raise ValueError("source_index must be a nonnegative integer")
    random_seed = np.random.SeedSequence([int(seed), int(source_index)])
    if method == "uniform_vertex":
        order = np.random.default_rng(random_seed).permutation(len(xyz)).astype(np.int64)
    else:
        order = farthest_point_order(xyz, min(len(xyz), int(num_points)), seed=random_seed)
    return np.resize(order, int(num_points)).astype(np.int64, copy=False)


def build_template_sampling(template_vertices, skinning_weights, *, max_points=1024, seed=17):
    """Build three orderings and a hand-exclusion mask from template data."""
    template = _points(template_vertices)
    weights = np.asarray(skinning_weights)
    if (weights.shape != (len(template), 24) or weights.dtype.kind not in "fiu"
            or not np.isfinite(weights).all() or np.any(weights < 0)
            or not np.allclose(weights.sum(axis=1), 1.0, atol=1e-5)):
        raise ValueError("Neutral SMPL weights must be finite normalized [N,24]")
    labels = weights.argmax(axis=1).astype(np.int64)
    eligible = ~np.isin(labels, [22, 23])
    count = _count(max_points, int(eligible.sum()))
    orders = {
        "uniform_vertex": np.random.default_rng(seed).permutation(len(template))[:count].astype(np.int64),
        "uniform_spatial": farthest_point_order(template, count, seed=seed),
        "body_uniform": farthest_point_order(template, count, candidate_indices=np.flatnonzero(eligible), seed=seed),
    }
    return {"vertex_orders": orders, "body_eligible_mask": eligible, "joint_region_labels": labels}


def _region_counts(labels, indices):
    ids, counts = np.unique(labels[indices], return_counts=True)
    return {str(int(key)): int(value) for key, value in zip(ids, counts)}


def _official_parts(path, vertex_count):
    if path is None:
        return None
    with Path(path).open("rb") as handle:
        parts = pickle.load(handle, encoding="latin1")
    seen = np.zeros(vertex_count, dtype=np.int64)
    if not isinstance(parts, dict) or not parts:
        raise ValueError("Anatomical segmentation must map region names to vertex IDs")
    result = {}
    for region, ids in parts.items():
        array = np.asarray(ids)
        if (array.ndim != 1 or not len(array) or array.dtype.kind not in "iu"
                or array.min() < 0 or array.max() >= vertex_count
                or len(np.unique(array)) != len(array)):
            raise ValueError(f"Invalid anatomical region IDs: {region}")
        result[str(region)] = array.astype(np.int64)
        seen[array] += 1
    if not np.all(seen == 1):
        raise ValueError("Anatomical segmentation must partition the full topology")
    return result


def _file_descriptor(path, array):
    return {"filename": Path(path).name, "sha256": sha256_file(path),
            "dtype": array.dtype.str, "shape": list(array.shape)}


def generate_body_sampling_assets(output_dir, neutral_smpl_asset=DEFAULT_NEUTRAL_ASSET, *,
                                 seed=17, max_points=1024, anatomical_segmentation_path=None):
    """Publish fixed neutral SMPL sampling plans without reading any dataset.

    The same 6,890-vertex IDs apply to SMPL and SMPL-H across genders. Reuse
    verifies both inputs and every saved array; conflicting existing assets
    fail rather than silently changing a running experiment's point subset.
    """
    asset = Path(neutral_smpl_asset).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    segmentation = (Path(anatomical_segmentation_path).expanduser().resolve()
                    if anatomical_segmentation_path is not None else None)
    identity = {
        "protocol": SAMPLING_PROTOCOL, "seed": int(seed), "max_points": int(max_points),
        "template_asset": {"path": str(asset), "sha256": sha256_file(asset)},
        "sampling_code_sha256": sha256_file(__file__),
        "anatomical_segmentation": ({"path": str(segmentation), "sha256": sha256_file(segmentation)}
                                    if segmentation is not None else None),
    }
    if output.exists():
        metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
        if metadata.get("status") != "completed" or any(metadata.get(k) != v for k, v in identity.items()):
            raise ValueError("Existing sampling asset identity differs from requested template/code/config")
        for descriptor in metadata["files"].values():
            path = output / descriptor["filename"]
            array = np.load(path, allow_pickle=False)
            if (sha256_file(path) != descriptor["sha256"] or array.dtype.str != descriptor["dtype"]
                    or list(array.shape) != descriptor["shape"]):
                raise ValueError(f"Sampling asset integrity mismatch: {path}")
        return metadata
    temporary = output.with_name(output.name + ".partial.tmp")
    if temporary.exists():
        raise FileExistsError(f"Incomplete sampling assets already exist: {temporary}")
    with asset.open("rb") as handle:
        body = pickle.load(handle, encoding="latin1")
    template = np.asarray(body["v_template"], dtype=np.float64)
    weights = np.asarray(body["weights"], dtype=np.float64)
    faces = np.asarray(body["f"], dtype=np.int64)
    if template.shape != (VERTEX_COUNT, 3) or faces.shape != (13776, 3):
        raise ValueError("Expected the native 6,890-vertex neutral SMPL topology")
    if faces.min() < 0 or faces.max() >= VERTEX_COUNT:
        raise ValueError("Template faces contain invalid vertex IDs")
    plan = build_template_sampling(template, weights, max_points=max_points, seed=seed)
    parts = _official_parts(segmentation, VERTEX_COUNT)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary.mkdir()
    arrays = {f"{method}_vertex_order": ids for method, ids in plan["vertex_orders"].items()}
    arrays.update(body_eligible_mask=plan["body_eligible_mask"], neutral_template=template,
                  joint_region_labels=plan["joint_region_labels"])
    files = {}
    for name, array in arrays.items():
        path = temporary / f"{name}.npy"
        np.save(path, array, allow_pickle=False)
        files[name] = _file_descriptor(path, array)
    methods = {}
    labels, eligible = plan["joint_region_labels"], plan["body_eligible_mask"]
    for method, ids in plan["vertex_orders"].items():
        budgets = {}
        for count in sorted({min(300, max_points), min(800, max_points), max_points}):
            prefix = ids[:count]
            budgets[str(count)] = {
                "selected_counts_by_joint": _region_counts(labels, prefix),
                "excluded_hand_region_points_selected": int((~eligible[prefix]).sum()),
                "head_points_selected": int((labels[prefix] == 15).sum()),
                "wrist_points_selected": int(np.isin(labels[prefix], [20, 21]).sum()),
            }
            if parts is not None:
                budgets[str(count)]["selected_counts_by_official_region"] = {
                    region: int(np.isin(prefix, region_ids).sum()) for region, region_ids in parts.items()}
        methods[method] = {
            "vertex_order_file": files[f"{method}_vertex_order"]["filename"],
            "vertex_order_sha256": files[f"{method}_vertex_order"]["sha256"],
            "budgets": budgets,
            "input_sampling": "seeded measured-point permutation" if method == "uniform_vertex"
                              else "seeded measured-point Euclidean FPS, without GT anatomical filtering",
        }
    metadata = dict(identity, status="completed", vertex_count=VERTEX_COUNT,
                    topology_sha256=_array_sha256(faces), template_coordinates_sha256=_array_sha256(template),
                    skinning_weights_sha256=_array_sha256(weights),
                    eligible_vertex_count=int(eligible.sum()), excluded_hand_vertex_count=int((~eligible).sum()),
                    mask_rule="Exclude vertices whose largest neutral SMPL skinning weight is joint 22 or 23; retain wrist joints 20/21",
                    face_policy="Whole head remains eligible. Euclidean FPS reduces mesh-density bias; no hard facial-interior exclusion.",
                    nesting="Every budget is a prefix of the same method-specific vertex ordering",
                    dataset_dependency="None: neutral template, fixed topology and optional official anatomical labels only",
                    input_normalization="Center and radius from all valid measured observations, unchanged across budgets and policies",
                    methods=methods, files=files)
    (temporary / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.rename(output)
    return metadata
