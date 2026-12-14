"""Measured radar fusion with explicit frame identity and per-sequence stride."""
from dataclasses import dataclass

import numpy as np


def temporal_window_plan(indicators, *, radius=1, stride=2):
    """Select center frames by frame number, then look up native adjacent frames.

    Each subject/action starts at its first valid frame. Missing/invalid frames
    keep their temporal holes; they never shift the stride or borrow a frame
    from another sequence. A -1 window entry means an unavailable observation.
    """
    ind = np.asarray(indicators)
    if ind.ndim != 2 or ind.shape[1] != 3 or ind.dtype.kind not in "iu":
        raise ValueError("Expected integer [subject, action, frame] indicators")
    if (isinstance(radius, bool) or not isinstance(radius, int) or radius < 0
            or isinstance(stride, bool) or not isinstance(stride, int) or stride < 1):
        raise ValueError("Require nonnegative integer radius and positive integer stride")
    lookup, starts = {}, {}
    for row, record in enumerate(ind):
        key = tuple(int(x) for x in record)
        if key in lookup:
            raise ValueError(f"Duplicate temporal indicator: {key}")
        lookup[key] = row
        starts[key[:2]] = min(starts.get(key[:2], key[2]), key[2])
    centers = np.asarray([row for row, (s, a, t) in enumerate(ind)
                          if (int(t)-starts[(int(s), int(a))]) % stride == 0], dtype=np.int64)
    windows = np.full((len(centers), 2*radius+1), -1, dtype=np.int64)
    for row, (s, a, t) in enumerate(ind[centers]):
        windows[row] = [lookup.get((int(s), int(a), int(t)+d), -1)
                        for d in range(-radius, radius+1)]
    return centers, windows


@dataclass(frozen=True)
class FusedObservation:
    points: np.ndarray
    frame_ids: np.ndarray
    raw_indices: np.ndarray
    raw_count: int


def fuse_measured_frames(frames):
    """Concatenate (frame_id, native radar array) in one calibrated metric frame.

    Removes nonfinite/all-zero XYZ before applying the fixed radar height offset.
    No pose alignment, interpolation, repeated boundary frames or GT is used.
    Duplicate positions are left to the density filter so it can record them.
    """
    points, frame_ids, raw_indices = [], [], []
    raw_count = 0
    for frame_id, radar in frames:
        raw = np.asarray(radar)
        if raw.ndim != 2 or raw.shape[1] < 3:
            raise ValueError("Native radar frame must have XYZ columns")
        xyz = np.asarray(raw[:, :3], dtype=np.float64)
        valid = np.isfinite(xyz).all(1) & np.any(xyz != 0, axis=1)
        rows = np.flatnonzero(valid)
        xyz = xyz[valid].copy()
        xyz[:, 2] -= 1.5
        points.append(xyz)
        frame_ids.append(np.full(len(rows), frame_id, dtype=np.int64))
        raw_indices.append(rows)
        raw_count += len(raw)
    if not points:
        raise ValueError("No available native frames in the temporal window")
    return FusedObservation(np.concatenate(points), np.concatenate(frame_ids),
                            np.concatenate(raw_indices), raw_count)
