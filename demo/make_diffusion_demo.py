"""Render two views of each simulated sensor at diffusion steps 0 through 50.

From the repository root:
    python -m demo.make_diffusion_demo --smpl /path/to/neutral.pkl \
        --checkpoints checkpoints --output runs/synthetic-demo
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


MODALITIES = {
    "depth": ("Depth camera", "behave"),
    "lidar": ("LiDAR", "sloper4d"),
    "radar": ("mmWave radar", "m4human"),
}
VIEWS = {"front": "Front", "side": "Side"}
SIZE = (360, 440)
POINTS = 3000
STEPS = 50
SUPERSAMPLE = 2
PAPER = (246, 249, 250)
INK = (25, 52, 73)
RULE = (211, 221, 227)


def read_traces(args):
    # All displayed coordinates are in the same SMPL reference frame, in meters.
    if args.traces_dir is None:
        import torch
        from demo.trajectory import compute_modality, pose_body
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        mesh, faces = pose_body(args.smpl)
    clouds, metadata = {}, {}
    reference = None
    for mode, (_, dataset) in MODALITIES.items():
        if args.traces_dir is not None:
            with np.load(args.traces_dir / (mode + ".npz"), allow_pickle=False) as recording:
                mesh, faces = recording["mesh"], recording["faces"]
                states = recording["states"]
                details = json.loads(recording["details"].item())
        else:
            checkpoint = args.checkpoints / dataset / "bridge.pt"
            states, details = compute_modality(mode, checkpoint, mesh, faces, device)
        if states.shape != (STEPS + 1, POINTS, 3) or not np.isfinite(states).all():
            raise ValueError(f"Invalid 3000-point trajectory for {mode}")
        if reference is None:
            reference = mesh, faces
        elif not np.array_equal(reference[0], mesh) or not np.array_equal(reference[1], faces):
            raise ValueError("The three sensors must observe the same posed reference mesh")
        if not (0 < details["unique_returns"] <= POINTS and details["training_points"] > 0):
            raise ValueError(f"Missing observation or checkpoint provenance for {mode}")
        clouds[mode] = states
        metadata[mode] = {key: int(details[key]) for key in ("unique_returns", "training_points")}
        if "scattering_cells" in details:
            metadata[mode]["scattering_cells"] = int(details["scattering_cells"])
    return reference[0], reference[1], clouds, metadata


def camera_coordinates(points, view):
    if view == "front":
        return points
    # Rotate exactly 90 degrees about SMPL's vertical (+Y) axis.
    return np.stack((-points[..., 2], points[..., 1], points[..., 0]), axis=-1)


def framing(mesh, clouds):
    low, high = mesh.min(axis=0), mesh.max(axis=0)
    center = (low + high) / 2
    extent = np.maximum(center - low, high - center)
    for states in clouds.values():
        extent = np.maximum(extent, np.max(np.abs(states - center), axis=(0, 1)))
    # Both cameras share one orthographic scale across all six panels and all steps.
    scale = min((SIZE[0] / 2 - 12) / max(extent[0], extent[2]),
                (SIZE[1] / 2 - 13) / extent[1])
    return center, scale


def screen(points, scale):
    xy = points[..., :2] * [scale, -scale] + np.array(SIZE) / 2
    return np.rint(xy * SUPERSAMPLE).astype(np.int32)


def mesh_backdrop(vertices, faces, scale):
    size = tuple(side * SUPERSAMPLE for side in SIZE)
    xy = screen(vertices, scale)
    corners = vertices[faces]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    light = np.clip(normals @ [-.42, .48, .74], 0., 1.)
    shade = np.rint([153, 178, 195] + light[:, None] * [55, 49, 45]).astype(np.uint8)
    canvas = Image.new("RGB", size, PAPER)
    surface = canvas.copy()
    draw = ImageDraw.Draw(surface)
    for i in np.argsort(corners[:, :, 2].mean(axis=1)):
        draw.polygon([tuple(v) for v in xy[faces[i]]], fill=tuple(shade[i]))
    mist = surface.filter(ImageFilter.GaussianBlur(1.7 * SUPERSAMPLE))
    return Image.blend(canvas, Image.blend(surface, mist, .72), .78)


def paint_points(backdrop, points, scale, depth_range):
    xy = screen(points, scale)
    near = np.clip((points[:, 2] - depth_range[0]) / (depth_range[1] - depth_range[0]), 0., 1.)
    # Points on the far side remain legible through the soft reference surface.
    colors = np.rint([119, 162, 182] + near[:, None] * [-107, -99, -84]).astype(np.uint8)
    radius = (.70 + .40 * near) * SUPERSAMPLE
    picture = backdrop.copy()
    draw = ImageDraw.Draw(picture)
    for i in np.argsort(points[:, 2]):
        x, y = xy[i]
        r = radius[i]
        draw.ellipse((x-r, y-r, x+r, y+r), fill=tuple(colors[i]))
    return picture.resize(SIZE, Image.Resampling.LANCZOS)


def render_frames(output, mesh, faces, clouds, metadata):
    center, scale = framing(mesh, clouds)
    entries = {}
    for mode, (label, _) in MODALITIES.items():
        entries[mode] = {"id": mode, "label": label, **metadata[mode],
                         "frames": [{"step": step} for step in range(STEPS + 1)]}
    for view in VIEWS:
        vertices = camera_coordinates(mesh - center, view)
        base = mesh_backdrop(vertices, faces, scale)
        depth_range = (vertices[:, 2].min(), vertices[:, 2].max())
        for mode, states in clouds.items():
            folder = output / mode / view
            folder.mkdir(parents=True, exist_ok=True)
            camera = camera_coordinates(states - center, view)
            for step, points in enumerate(camera):
                picture = paint_points(base, points, scale, depth_range)
                target = folder / f"step-{step:03}.webp"
                picture.save(target, format="WEBP", quality=89, method=4)
                entries[mode]["frames"][step][view] = target.relative_to(output).as_posix()
    return {"steps": STEPS, "points": POINTS, "width": SIZE[0], "height": SIZE[1],
            "views": [{"id": key, "label": label} for key, label in VIEWS.items()],
            "modalities": list(entries.values())}


def font(size, bold=False):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def contact_sheet(output, step, *, video=False):
    # The synthetic contact sheet shares row and column labels across views.
    width, left, col, row = 860, 67, 254, 263
    top = 100 if video else 46
    footer = top + 2 * row + 9
    # A native control bar can cover 40 CSS pixels even on a 320-pixel phone.
    bottom = 117 if video else 49
    canvas = Image.new("RGB", (width, footer + bottom), PAPER)
    draw = ImageDraw.Draw(canvas)
    heading = font(24 if video else 18, True)
    row_label = font(18 if video else 14, True)
    heading_y = top - 23 if video else top/2
    step_y = 29 if video else footer + 23
    step_label = font(35 if video else 15, True)
    for c, (mode, (label, _)) in enumerate(MODALITIES.items()):
        x = left + c * col
        draw.text((x + col/2, heading_y), label, fill=INK, font=heading, anchor="mm")
        for r, (view, angle) in enumerate(VIEWS.items()):
            with Image.open(output / "frames" / mode / view / f"step-{step:03}.webp") as frame:
                small = frame.resize((214, 262), Image.Resampling.LANCZOS)
                canvas.paste(small, (x + (col - small.width)//2, top + row*r))
            if c == 0:
                draw.text((left - 10, top + row*(r+.5)), angle,
                          fill=(66, 86, 99), font=row_label, anchor="rm")
    draw.line((left, top-1, width-24, top-1), fill=RULE)
    draw.line((left, top+row, width-24, top+row), fill=RULE)
    draw.line((24, footer, width-24, footer), fill=RULE)
    draw.text((width / 2, step_y), f"Diffusion step  {step:02} / {STEPS}",
              fill=INK, font=step_label, anchor="mm")
    return canvas


def render_previews(output):
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    header = []
    for step in range(STEPS + 1):
        sheet = contact_sheet(output, step)
        sheet.save(checkpoints / f"step-{step:03}.webp", format="WEBP", quality=91, method=5)
        if step == 0:
            palette = sheet.quantize(colors=128, method=Image.Quantize.MEDIANCUT)
        header.append(sheet.quantize(palette=palette, dither=Image.Dither.NONE))
    durations = [900] + [95] * (STEPS - 1) + [1200]
    header[0].save(output / "preview.gif", save_all=True, append_images=header[1:],
                   loop=0, duration=durations, optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--smpl", type=Path, help="Neutral SMPL model for the synthetic pose")
    inputs.add_argument("--traces-dir", type=Path, help="Local recordings from python -m demo.trajectory")
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--output", type=Path, default=Path("runs/synthetic-demo"))
    parser.add_argument("--device", help="Inference device; defaults to CUDA when available, otherwise CPU")
    args = parser.parse_args()
    mesh, faces, clouds, metadata = read_traces(args)
    manifest = render_frames(args.output / "frames", mesh, faces, clouds, metadata)
    render_previews(args.output)
    (args.output / "frames" / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
