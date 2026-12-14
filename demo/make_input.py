"""Generate the artificial 1,000-point observation used by the quick start."""
from pathlib import Path

import numpy as np


def main():
    rng = np.random.default_rng(23)
    # Center XYZ, ellipsoid radii and point count for each visible body segment.
    parts = [
        ((0, 1.62, 0), (.105, .14, .11), 110),
        ((0, 1.23, 0), (.20, .31, .13), 300),
        ((0, .92, 0), (.18, .15, .12), 110),
    ]
    for side in (-1, 1):
        parts.extend([
            ((side * .245, 1.23, 0), (.065, .21, .075), 60),
            ((side * .29, .96, .035), (.048, .16, .06), 45),
            ((side * .11, .65, 0), (.085, .24, .095), 70),
            ((side * .115, .24, .015), (.065, .21, .065), 65),
        ])
    observations = []
    for center, radii, count in parts:
        directions = rng.standard_normal((count, 3))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        directions[:, 2] = abs(directions[:, 2])
        observations.append(center + directions * radii + rng.normal(0, .014, (count, 3)))
    points = rng.permutation(np.concatenate(observations))
    points -= points.mean(axis=0)
    points /= np.linalg.norm(points, axis=1).max()
    np.save(Path(__file__).with_name("observed.npy"), points.astype(np.float32), allow_pickle=False)


if __name__ == "__main__":
    main()
