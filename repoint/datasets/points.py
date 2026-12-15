"""Minimal fixed-size point-cloud data loading, without coordinate transforms."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def _load_array(path: Path, *, mmap: bool = False) -> np.ndarray:
    array = np.load(path, allow_pickle=False, mmap_mode="r" if mmap else None)
    if not isinstance(array, np.ndarray) or array.dtype.kind not in "fiu":
        raise ValueError(f"{path}: expected a numeric .npy array")
    return array


class PointCloudDataset(Dataset):
    """Read a [S, N, 3] .npy file or a directory of [N, 3] .npy files.

    Points must already use the coordinate scale desired for training. No
    centering, normalization, resampling, or permutation is performed here.
    Every cloud in a dataset must contain the same number of points.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.files: list[Path] = []
        self.array: np.ndarray | None = None
        if self.path.is_dir():
            self.files = sorted(self.path.glob("*.npy"))
            if not self.files:
                raise ValueError(f"{self.path}: no .npy point-cloud files found")
            first_shape = None
            for file in self.files:
                array = _load_array(file, mmap=True)
                if array.ndim != 2 or array.shape[1] != 3 or array.shape[0] == 0:
                    raise ValueError(f"{file}: expected [N, 3] with N > 0; got {array.shape}")
                if first_shape is None:
                    first_shape = array.shape
                elif array.shape != first_shape:
                    raise ValueError(
                        f"{file}: all clouds must have shape {first_shape}; got {array.shape}"
                    )
            self.num_points = first_shape[0]
        elif self.path.is_file() and self.path.suffix == ".npy":
            self.array = _load_array(self.path, mmap=True)
            if (
                self.array.ndim != 3
                or self.array.shape[2] != 3
                or self.array.shape[0] == 0
                or self.array.shape[1] == 0
            ):
                raise ValueError(
                    f"{self.path}: expected [S, N, 3] with S, N > 0; got {self.array.shape}"
                )
            self.num_points = self.array.shape[1]
        else:
            raise ValueError(f"{self.path}: expected a .npy file or a directory")

    def __len__(self) -> int:
        return len(self.files) if self.files else len(self.array)

    def __getitem__(self, index: int) -> torch.Tensor:
        array = _load_array(self.files[index]) if self.files else self.array[index]
        # Copy the memory-mapped input before creating a writable tensor.
        points = np.array(array, dtype=np.float32, copy=True)
        if not np.isfinite(points).all():
            source = self.files[index] if self.files else f"{self.path}[{index}]"
            raise ValueError(f"{source}: coordinates must be finite float32 values")
        return torch.from_numpy(points)
