"""Save a side-by-side view of one test sample as an image."""
import argparse
from pathlib import Path

import numpy as np


def load_points(path, index):
    points = np.load(path, mmap_mode="r", allow_pickle=False)
    if points.ndim not in (2, 3) or points.shape[-1] != 3:
        raise ValueError(f"{path} must have shape (N, 3) or (B, N, 3), got {points.shape}")
    count = points.shape[0] if points.ndim == 3 else 1
    if not 0 <= index < count:
        raise ValueError(f"Index {index} outside the {count} sample(s) in {path}")
    sample = points[index] if points.ndim == 3 else points
    if not len(sample) or not np.isfinite(sample).all():
        raise ValueError(f"Empty or non-finite point cloud in {path} at index {index}")
    return sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction", type=Path, required=True, help="Restored XYZ .npy file")
    parser.add_argument("--index", type=int, default=0, help="Zero-based row in the test output")
    parser.add_argument("--input", type=Path, help="Measured XYZ in the prediction coordinate frame")
    parser.add_argument("--ground-truth", type=Path, help="GT XYZ in the same frame and sample order")
    parser.add_argument("--up-axis", choices=("y", "z"), default="y", help="Vertical source coordinate")
    parser.add_argument("--output", type=Path, default=Path("points.png"))
    args = parser.parse_args()

    observation = args.input
    if observation is None and args.prediction.parent.name.startswith("original_"):
        candidate = args.prediction.parent.parent / "original_input" / "predicted_points.npy"
        if candidate.is_file():
            observation = candidate
    files = [("Measured input", observation, "#437da6"),
             ("Restored points", args.prediction, "#c07239"),
             ("Ground truth", args.ground_truth, "#428a70")]
    try:
        clouds = [(title, load_points(path, args.index), color)
                  for title, path, color in files if path is not None]
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # One shared XYZ bounding cube keeps all panels at the same scale.
    low = np.min([points.min(axis=0) for _, points, _ in clouds], axis=0)
    high = np.max([points.max(axis=0) for _, points, _ in clouds], axis=0)
    center = (high + low) / 2
    radius = max(float(np.max(high - low)) * 0.53, 1e-5)
    fig = plt.figure(figsize=(3.6 * len(clouds), 4.0), constrained_layout=True)
    for col, (title, points, color) in enumerate(clouds, start=1):
        ax = fig.add_subplot(1, len(clouds), col, projection="3d")
        ax.scatter(*points.T, s=3, c=color, linewidths=0, alpha=0.85)
        ax.set(xlim=(center[0]-radius, center[0]+radius),
               ylim=(center[1]-radius, center[1]+radius),
               zlim=(center[2]-radius, center[2]+radius), title=title)
        ax.view_init(elev=10, azim=-75 if args.up_axis == "z" else 20, vertical_axis=args.up_axis)
        ax.set_box_aspect((1, 1, 1), zoom=1.2)
        ax.set_axis_off()
    fig.suptitle(f"Test sample {args.index}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
