"""Render the README animation and all slider frames from one trained Bridge.

Run from the repository root:
    python -m demo.make_diffusion_demo --smpl /path/to/neutral.pkl \
        --checkpoint checkpoints/behave/bridge.pt --output docs/demo
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import smplx
import torch

from repoint.models.factory import denoiser_from_checkpoint


SIZE = (720, 480)
STEPS = 50
SEED = 23
BACKGROUND = (246, 249, 250)


def pose_body(path):
    model = smplx.SMPL(str(path), gender="neutral")
    # A hand-authored mid-stride pose. Joint numbers follow the SMPL kinematic tree.
    rotations = np.zeros((24, 3), dtype=np.float32)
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


def observe(vertices, faces, count):
    """Orthographic depth camera. Keep the nearest surface sample in each pixel."""
    rng = np.random.default_rng(SEED)
    tri = vertices[faces]
    areas = np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1)
    sampled = tri[rng.choice(len(tri), 240_000, p=areas / areas.sum())]
    u, v = rng.uniform(size=(2, len(sampled), 1))
    root = np.sqrt(u)
    surface = (1-root)*sampled[:, 0] + root*(1-v)*sampled[:, 1] + root*v*sampled[:, 2]
    angle = np.deg2rad(57)
    right = np.array([np.cos(angle), 0, -np.sin(angle)])
    toward_camera = np.array([np.sin(angle), 0, np.cos(angle)])
    xy = np.column_stack((surface @ right, surface[:, 1]))
    pixels = np.floor((xy-xy.min(axis=0)) / .014).astype(int)
    pixel_ids = pixels[:, 1]*(pixels[:, 0].max()+1) + pixels[:, 0]
    order = np.argsort(-(surface @ toward_camera))
    _, front = np.unique(pixel_ids[order], return_index=True)
    seen = surface[order[front]]
    chosen = seen[rng.choice(len(seen), count, replace=False)]
    measured = chosen + rng.normal(scale=.010, size=chosen.shape)
    center = measured.mean(axis=0)
    radius = np.linalg.norm(measured-center, axis=1).max()
    return ((measured-center)/radius).astype(np.float32), (vertices-center)/radius


def trajectory(checkpoint_path, vertices, faces, device):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    cloud, mesh = observe(vertices, faces, int(ckpt["num_points"]))
    model = denoiser_from_checkpoint(ckpt).eval().to(device)
    source = torch.tensor(cloud[None], device=device)
    trace = []
    def record_state(module, inputs):
        trace.append(inputs[0][0].detach().cpu().numpy().copy())
    hook = model.net.register_forward_pre_hook(record_state)
    try:
        with torch.inference_mode():
            final = model.sample(source, steps=STEPS, method="ddpm", noise_seeds=[SEED])
    finally:
        hook.remove()
    trace.append(final[0].detach().cpu().numpy())
    trace = np.stack(trace)
    if (trace.shape != (STEPS + 1, len(cloud), 3)
            or not np.array_equal(trace[0], cloud) or not np.isfinite(trace).all()
            or np.any(np.max(np.abs(np.diff(trace, axis=0)), axis=(1, 2)) == 0)):
        raise ValueError("Incomplete reverse-diffusion trajectory")
    return mesh, trace


def project(points):
    az, el = np.deg2rad([-19, 4])
    right = [np.cos(az), 0, -np.sin(az)]
    up = [-np.sin(az)*np.sin(el), np.cos(el), -np.cos(az)*np.sin(el)]
    depth = [np.sin(az)*np.cos(el), np.sin(el), np.cos(az)*np.cos(el)]
    return points @ np.stack([right, up, depth]).T


def render_setup(mesh, trace, faces):
    camera = project(mesh)
    states = project(trace)
    bounds = np.concatenate([camera[:, :2], states[:, :, :2].reshape(-1, 2)])
    low, high = bounds.min(axis=0), bounds.max(axis=0)
    upscale = 2
    width, height = (v*upscale for v in SIZE)
    scale = min((width-54*upscale)/(high[0]-low[0]), (height-34*upscale)/(high[1]-low[1]))
    def screen(points):
        xy = (points[..., :2]-(low+high)/2) * [scale, -scale]
        return np.rint(xy + [width/2, height/2]).astype(int)
    xy = screen(camera)
    corners = camera[faces]
    normal = np.cross(corners[:, 1]-corners[:, 0], corners[:, 2]-corners[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    intensity = np.clip(normal @ [-.45, .45, .72], 0., 1.)
    shade = (np.array([159, 182, 198]) + intensity[:, None]*np.array([58, 48, 41])).astype(int)
    backing = Image.new("RGB", (width, height), BACKGROUND)
    mesh_layer = backing.copy()
    draw = ImageDraw.Draw(mesh_layer)
    for i in np.argsort(corners[:, :, 2].mean(axis=1)):
        draw.polygon([tuple(pair) for pair in xy[faces[i]]], fill=tuple(shade[i]))
    softened = mesh_layer.filter(ImageFilter.GaussianBlur(1.8*upscale))
    fog = Image.blend(mesh_layer, softened, .68)
    fog = Image.blend(backing, fog, .82)
    return fog, screen(states), states[:, :, 2]


def paint_frame(base, xy, depth):
    frame = base.copy()
    draw = ImageDraw.Draw(frame)
    depth_range = np.clip((depth + .38) / .78, 0, 1)
    distant = np.array([115, 160, 178])
    near = np.array([12, 68, 103])
    for i in np.argsort(depth):
        x, y = xy[i]
        q = depth_range[i]
        radius = 2.25 + 1.1*q
        color = tuple((distant + q*(near-distant)).astype(int))
        draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=color)
    return frame.resize(SIZE, Image.Resampling.LANCZOS)


def animation_frame(frame, step):
    preview = Image.new("RGB", (SIZE[0], SIZE[1]+48), BACKGROUND)
    preview.paste(frame)
    draw = ImageDraw.Draw(preview)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 14)
    except OSError:
        font = ImageFont.load_default()
    y = SIZE[1]+19
    draw.text((22, y), f"Diffusion step   {step:02d} / {STEPS}", fill=(25, 62, 84),
              font=font, anchor="lm")
    left, right = 208, SIZE[0]-28
    x = round(left+(right-left)*step/STEPS)
    draw.line((left, y, right, y), fill=(205, 218, 224), width=3)
    draw.line((left, y, x, y), fill=(50, 104, 131), width=3)
    draw.ellipse((x-5, y-5, x+5, y+5), fill=(22, 79, 108))
    return preview


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smpl", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    vertices, faces = pose_body(args.smpl)
    mesh, states = trajectory(args.checkpoint, vertices, faces, args.device)
    backing, xy, depth = render_setup(mesh, states, faces)
    directory = args.output / "frames"
    directory.mkdir(parents=True, exist_ok=True)
    preview, frames = [], []
    for step, (coords, z) in enumerate(zip(xy, depth)):
        frame = paint_frame(backing, coords, z)
        name = f"step-{step:03d}.webp"
        frame.save(directory / name, format="WEBP", quality=91, method=5)
        frames.append({"step": step, "file": name})
        preview.append(animation_frame(frame, step))
    timing = [800] + [85]*(len(preview)-2) + [1100]
    preview[0].save(args.output / "preview.gif", save_all=True, append_images=preview[1:],
                    loop=0, duration=timing, optimize=True, disposal=1)
    manifest = {"steps": STEPS, "width": SIZE[0], "height": SIZE[1], "frames": frames}
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    movement = np.linalg.norm(states[-1]-states[0], axis=1)
    print(f"Captured {len(frames)} actual states; median point displacement: {np.median(movement):.4f} normalized units.")


if __name__ == "__main__":
    main()
