"""Compute three 3,000-point trajectories from synthetic observations and fitted Bridges.

The observations illustrate sensor geometry. They are not a calibrated hardware
simulator or samples from the three training datasets. The mesh and trajectories
returned for rendering share the original SMPL coordinate system and metres.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import smplx
import torch

from repoint.models.factory import denoiser_from_checkpoint


POINTS = 3000
STEPS = 50
SEED = 23
DATASETS = {"depth": "behave", "lidar": "sloper4d", "radar": "m4human"}
TRAINING_POINTS = {"depth": 1000, "lidar": 2000, "radar": 500}


def pose_body(path):
    model = smplx.SMPL(str(path), gender="neutral")
    rotations = np.zeros((24, 3), dtype=np.float32)
    # Hand-authored mid-stride pose. Joint indices follow the SMPL kinematic tree.
    for joint, angles in {
        1: (-23, 4, -8), 2: (18, -4, 8), 3: (1, 5, 0), 4: (22, 0, 0),
        5: (12, 0, 0), 6: (-3, 5, 0), 7: (-2, 0, 0), 8: (-12, 0, 0),
        12: (0, -8, 0), 16: (5, -15, -48), 17: (-8, 10, 54),
        18: (0, -42, -7), 19: (0, 67, 10),
    }.items():
        rotations[joint] = np.deg2rad(angles)
    with torch.no_grad():
        body = model(body_pose=torch.from_numpy(rotations[1:].reshape(1, 69)))
    return body.vertices[0].numpy(), np.asarray(model.faces)


def surface_samples(vertices, faces, rng):
    triangles = vertices[faces]
    areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                    triangles[:, 2] - triangles[:, 0]), axis=1)
    triangles = triangles[rng.choice(len(triangles), 320_000, p=areas / areas.sum())]
    u, v = rng.uniform(size=(2, len(triangles), 1))
    root = np.sqrt(u)
    return (1 - root) * triangles[:, 0] + root * (1 - v) * triangles[:, 1] + root * v * triangles[:, 2]


def first_returns(points, coordinates, resolution, distance):
    bins = np.floor(coordinates / resolution).astype(np.int64)
    bins -= bins.min(axis=0)
    cell = bins[:, 1] * (bins[:, 0].max() + 1) + bins[:, 0]
    order = np.argsort(distance)
    _, index = np.unique(cell[order], return_index=True)
    return points[order[index]]


def observe(modality, vertices, faces):
    rng = np.random.default_rng(SEED)
    surface = surface_samples(vertices, faces, rng)
    azimuth = np.deg2rad(48)
    right = np.array([np.cos(azimuth), 0., -np.sin(azimuth)])
    forward = np.array([-np.sin(azimuth), 0., -np.cos(azimuth)])
    up = np.array([0., 1., 0.])
    origin = (vertices.max(axis=0) + vertices.min(axis=0)) / 2 - 3.0 * forward
    local = (surface - origin) @ np.stack((right, up, forward)).T
    distance = np.linalg.norm(local, axis=1)
    extra = {}
    if modality == "depth":
        # Pinhole pixels and z-buffer. A front surface occludes points behind it.
        pixels = local[:, :2] / local[:, 2:3]
        visible = first_returns(surface, pixels, 0.003, local[:, 2])
        chosen = visible[rng.choice(len(visible), POINTS, replace=False)]
        cloud = chosen + rng.normal(0, .004, (POINTS, 1)) * forward
        extra["occupied_pixels"] = len(visible)
    else:
        angles = np.rad2deg(np.column_stack((
            np.arctan2(local[:, 0], local[:, 2]),
            np.arctan2(local[:, 1], np.hypot(local[:, 0], local[:, 2])),
        )))
        if modality == "lidar":
            # Narrow elevation rings and azimuth bins of a rotating laser scan.
            grid = np.array([.075, .55])
            offsets = np.array([.50, .50])
            centers = np.floor(angles / grid) * grid + offsets * grid
            valid = np.all(np.abs(angles - centers) <= grid * [.48, .13], axis=1)
            beams = first_returns(surface[valid], angles[valid], grid, distance[valid])
            chosen = beams[rng.choice(len(beams), POINTS, replace=False)]
            ray = chosen - origin
            ray /= np.linalg.norm(ray, axis=1, keepdims=True)
            cloud = chosen + rng.normal(0, .006, (POINTS, 1)) * ray
            extra["occupied_beams"] = len(beams)
        elif modality == "radar":
            # Across three sweeps, draw noisy detections around a small number of
            # visible scattering cells. Range is better resolved than cross-range.
            grid = np.array([1.3, 2.5])
            centers = first_returns(surface, angles, grid, distance)
            returns = []
            support = min(44, len(centers))
            used = []
            for _ in range(3):
                active = rng.choice(len(centers), support, replace=False)
                selected = rng.choice(active, POINTS // 3,
                                      p=rng.dirichlet(np.full(support, 1.3)))
                chosen = centers[selected]
                used.append(np.unique(selected))
                ray = chosen - origin
                ray /= np.linalg.norm(ray, axis=1, keepdims=True)
                horizontal = np.cross(up, ray)
                horizontal /= np.linalg.norm(horizontal, axis=1, keepdims=True)
                vertical = np.cross(ray, horizontal)
                n = len(chosen)
                returns.append(chosen + ray * rng.normal(0, .025, (n, 1))
                               + horizontal * rng.normal(0, .031, (n, 1))
                               + vertical * rng.normal(0, .045, (n, 1)))
            cloud = np.vstack(returns)
            extra.update(scattering_cells=len(np.unique(np.concatenate(used))),
                         sweeps=3, returns_per_sweep=POINTS // 3)
        else:
            raise ValueError(f"Unknown sensor modality: {modality}")
    rng.shuffle(cloud, axis=0)
    if np.unique(cloud.astype(np.float32), axis=0).shape[0] != POINTS:
        raise ValueError(f"{modality}: the simulated point cloud contains duplicate XYZs")
    return cloud.astype(np.float32), extra


def compute_modality(modality, checkpoint_path, vertices, faces, device):
    train_points = TRAINING_POINTS[modality]
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if int(checkpoint["num_points"]) != train_points:
        raise ValueError(f"{modality} needs its {train_points}-point {DATASETS[modality]} Bridge")
    bridge = denoiser_from_checkpoint(checkpoint).eval().to(device)
    del checkpoint
    cloud, sensor = observe(modality, vertices, faces)
    # BEHAVE and SLOPER4D use Y-up. M4Human radar uses Z-up.
    rotation = (np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float32)
                if modality == "radar" else np.eye(3, dtype=np.float32))
    native_cloud = cloud @ rotation
    center = native_cloud.mean(axis=0)
    radius = np.linalg.norm(native_cloud - center, axis=1).max()
    source = (native_cloud - center) / radius
    trace = []

    def capture(_module, inputs):
        trace.append(inputs[0][0].detach().cpu().numpy().copy())

    hook = bridge.net.register_forward_pre_hook(capture)
    try:
        with torch.inference_mode():
            final = bridge.sample(torch.from_numpy(source[None]).to(device),
                                  steps=STEPS, method="ddpm", noise_seeds=[SEED])
    finally:
        hook.remove()
    trace.append(final[0].detach().cpu().numpy().copy())
    normalized = np.stack(trace)
    if (normalized.shape != (STEPS + 1, POINTS, 3) or not np.array_equal(normalized[0], source)
            or not np.isfinite(normalized).all()
            or np.any(np.max(np.abs(np.diff(normalized, axis=0)), axis=(1, 2)) == 0)):
        raise ValueError(f"{modality}: incomplete reverse-diffusion trajectory")
    states = (normalized * radius + center) @ rotation.T
    counts = [len(np.unique(frame, axis=0)) for frame in states]
    if not np.allclose(states[0], cloud, rtol=0, atol=2e-6) or min(counts) != POINTS:
        raise ValueError(f"{modality}: invalid point count or failed coordinate round trip")
    details = dict(modality=modality, dataset=DATASETS[modality], simulated=True,
                   training_points=train_points, input_points=POINTS, unique_returns=POINTS,
                   min_unique_state_points=min(counts), steps=STEPS, seed=SEED, **sensor)
    return states, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smpl", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    vertices, faces = pose_body(args.smpl)
    args.output.mkdir(parents=True, exist_ok=True)
    for modality, dataset in DATASETS.items():
        weights = args.checkpoints / dataset / "bridge.pt"
        states, details = compute_modality(modality, weights, vertices, faces, args.device)
        np.savez(args.output / (modality + ".npz"), states=states, mesh=vertices,
                 faces=faces, details=json.dumps(details))
        print(json.dumps(details), flush=True)


if __name__ == "__main__":
    main()
