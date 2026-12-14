"""Restore an observed point cloud with a trained paired Schrödinger bridge."""
import argparse
from pathlib import Path

import numpy as np
import torch

from unipoint.models.factory import denoiser_from_checkpoint, network_evaluations


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True,
                        help="Observed .npy [N,3] or [B,N,3], normalized to the checkpoint's source coordinates")
    parser.add_argument("--index", type=int, help="Read one row of a memory-mapped [B,N,3] input")
    parser.add_argument("--output", required=True, help="Output .npy [B,N,3]")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--method", choices=("ddpm",), default="ddpm")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--input-noise", choices=("none",), default="none",
                        help="Bridge input is the measured endpoint and receives no extra mixing noise")
    parser.add_argument("--start-time", type=float, choices=(0.0,), default=0.0)
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output file")
    return parser


def _read_points(path: str, index: int | None = None) -> torch.Tensor:
    array = np.load(path, allow_pickle=False, mmap_mode="r")
    if not isinstance(array, np.ndarray) or array.dtype.kind not in "fiu":
        raise ValueError(f"{path}: expected a numeric .npy array")
    if index is not None:
        if array.ndim != 3 or not 0 <= index < len(array):
            raise ValueError(f"{path}: --index requires a valid row of a [B,N,3] array")
        array = array[index]
    if array.ndim == 2:
        array = array[None]
    if array.ndim != 3 or array.shape[-1] != 3 or array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(f"{path}: expected [N,3] or [B,N,3] with B, N > 0; got {array.shape}")
    points = np.array(array, dtype=np.float32, copy=True)
    if not np.isfinite(points).all():
        raise ValueError(f"{path}: points must contain finite float32 values")
    return torch.from_numpy(points)


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.steps <= 0:
        parser.error("--steps must be positive")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    output_path = Path(args.output).expanduser()
    if output_path.suffix != ".npy":
        parser.error("--output must end in .npy")
    if output_path.exists() and not args.overwrite:
        parser.error(f"{output_path}: already exists; choose another output or pass --overwrite")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    denoiser = denoiser_from_checkpoint(checkpoint)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    denoiser.to(device).eval()
    initial_points = _read_points(args.input, args.index).to(device)
    trained_points = checkpoint.get("num_points")
    if trained_points is not None and initial_points.shape[1] != trained_points:
        parser.error(f"checkpoint expects {trained_points} points per frame, got {initial_points.shape[1]}")
    with torch.inference_mode():
        points = denoiser.sample(
            initial_points, steps=args.steps, method=args.method, start_time=0.0,
            noise_seeds=[args.seed + row for row in range(len(initial_points))],
        )
    if not torch.isfinite(points).all():
        raise RuntimeError("Inference produced non-finite coordinates")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, points.cpu().numpy())
    print(f"Saved {output_path}: shape={tuple(points.shape)}, steps={args.steps}, "
          f"method={args.method}, start_time=0, NFE={network_evaluations(args.steps, args.method)}")


if __name__ == "__main__":
    main()
