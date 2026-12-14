"""Save a side-by-side point-cloud comparison as a headless PNG."""

import argparse
from pathlib import Path

import numpy as np


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", required=True, help="Point-cloud .npy files, each [N,3] or [B,N,3]")
    parser.add_argument("--titles", nargs="+", help="One title per input; defaults to file stems")
    parser.add_argument("--output", required=True, help="Output PNG file")
    parser.add_argument("--index", type=int, default=0, help="Sample index for batched [B,N,3] inputs")
    parser.add_argument("--up-axis", choices=("y", "z"), default="y")
    parser.add_argument("--max-points", type=int, default=2048, help="Maximum displayed points per panel")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing PNG")
    return parser


def load_points(path: str | Path, index: int = 0) -> np.ndarray:
    """Read one cloud while preserving coordinate values and point order."""
    path = Path(path)
    if index < 0:
        raise ValueError("index must be nonnegative")
    array = np.load(path, allow_pickle=False)
    if not isinstance(array, np.ndarray) or array.dtype.kind not in "fiu":
        raise ValueError(f"{path}: expected a numeric .npy array")
    if array.ndim == 3:
        if index >= array.shape[0]:
            raise ValueError(f"{path}: index {index} exceeds batch size {array.shape[0]}")
        array = array[index]
    if array.ndim != 2 or array.shape[1] != 3 or array.shape[0] == 0:
        raise ValueError(f"{path}: expected [N,3] or [B,N,3] with N > 0; got {array.shape}")
    points = np.asarray(array, dtype=np.float64)
    if not np.isfinite(points).all():
        raise ValueError(f"{path}: coordinates must be finite")
    return points


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.index < 0:
        parser.error("--index must be nonnegative")
    if args.max_points <= 0:
        parser.error("--max-points must be positive")
    if args.titles is not None and len(args.titles) != len(args.inputs):
        parser.error("--titles must provide exactly one title per --inputs file")
    output = Path(args.output)
    if output.suffix.lower() != ".png":
        parser.error("--output must end in .png")
    if output.exists() and not args.overwrite:
        parser.error(f"{output}: already exists; choose another output or pass --overwrite")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        parser.error(f"plotting requires the optional matplotlib dependency: {error}")

    clouds = [load_points(path, args.index) for path in args.inputs]
    titles = args.titles or [Path(path).stem for path in args.inputs]
    lower = np.min(np.stack([points.min(axis=0) for points in clouds]), axis=0)
    upper = np.max(np.stack([points.max(axis=0) for points in clouds]), axis=0)
    center = (lower + upper) / 2
    # All coordinates use one cube width and all panels use the same cube.
    half_span = float(np.max(upper - lower)) * 0.55
    if half_span == 0:
        half_span = 1.0
    limits = [(float(value - half_span), float(value + half_span)) for value in center]
    figure = plt.figure(figsize=(5 * len(clouds), 5), layout="constrained")
    try:
        for column, (points, title) in enumerate(zip(clouds, titles), start=1):
            shown = points
            if len(points) > args.max_points:
                indices = np.linspace(0, len(points) - 1, args.max_points, dtype=np.int64)
                shown = points[indices]
            axes = figure.add_subplot(1, len(clouds), column, projection="3d")
            axes.scatter(shown[:, 0], shown[:, 1], shown[:, 2], s=2, alpha=0.8, color="#2474b5")
            axes.set_title(f"{title}\nN={len(points)} (shown={len(shown)})")
            axes.set_xlabel("X")
            axes.set_ylabel("Y")
            axes.set_zlabel("Z")
            axes.set_xlim(*limits[0])
            axes.set_ylim(*limits[1])
            axes.set_zlim(*limits[2])
            axes.set_box_aspect((1, 1, 1))
            axes.view_init(elev=20, azim=35, vertical_axis=args.up_axis)
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, dpi=160)
    finally:
        plt.close(figure)
    print(f"Saved {output}: panels={len(clouds)}, up_axis={args.up_axis}, sample_index={args.index}")


if __name__ == "__main__":
    main()
