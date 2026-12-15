"""Read BEHAVE body fits from the SS-HMR source or portable numeric annotations."""
from pathlib import Path

import numpy as np


def load_fit_records(path):
    path = Path(path)
    if path.suffix != ".npz":
        # The original SS-HMR index is a trusted object array of dictionaries.
        return np.load(path, allow_pickle=True)
    with np.load(path, allow_pickle=False) as arrays:
        poses, shapes = arrays["gt_pose"], arrays["gt_shape"]
        translations, genders = arrays["camLoc"], arrays["gender"]
    count = len(genders)
    if (genders.shape != (count,) or genders.dtype.kind not in "iu"
            or np.any((genders < 0) | (genders > 1))):
        raise ValueError("BEHAVE fits require one male (0) or female (1) label per row")
    for array, width in ((poses, 156), (shapes, 10), (translations, 3)):
        if (array.shape != (count, width) or array.dtype.kind not in "fiu"
                or not np.isfinite(array).all()):
            raise ValueError(f"Invalid BEHAVE numeric fit array; expected [{count},{width}]")
    names = ("male", "female")
    return np.asarray([dict(gt_pose=pose, gt_shape=shape, camLoc=translation, gender=names[int(gender)])
                       for pose, shape, translation, gender in zip(poses, shapes, translations, genders)],
                      dtype=object)
