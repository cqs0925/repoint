"""Neighbor and robust-center filtering on unique measured points in meters."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class FilteredObservation:
    unique_points: np.ndarray
    unique_input_indices: np.ndarray
    dense_mask: np.ndarray
    keep_mask: np.ndarray
    kth_neighbor_distance_m: np.ndarray
    filter_center_m: np.ndarray
    normalization_center_m: np.ndarray
    normalization_radius_m: float

    @property
    def points(self):
        return self.unique_points[self.keep_mask]


def filter_measured_points(points, *, neighbor_radius_m=0.2, min_neighbors=5,
                           body_radius_m=1.3):
    """Filter observations before padding/FPS, without body or GT information.

    Neighbors are distinct positions, exclude the query point, and must lie
    strictly within neighbor_radius_m. The body gate is a sphere around the
    coordinate-wise median of locally dense measured points. Final normalization
    uses the mean and max radius of retained unique observations.
    """
    xyz = np.asarray(points, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("Expected finite measured XYZ in meters")
    if (isinstance(min_neighbors, bool) or not isinstance(min_neighbors, (int, np.integer))
            or min_neighbors < 1 or not np.isfinite(neighbor_radius_m)
            or not np.isfinite(body_radius_m) or neighbor_radius_m <= 0 or body_radius_m <= 0):
        raise ValueError("Positive radii and a positive integer neighbor count are required")
    # Preserve acquisition order and trace each unique point to an original row.
    _, first = np.unique(xyz, axis=0, return_index=True)
    first = np.sort(first)
    unique = xyz[first]
    if len(unique) <= min_neighbors:
        raise ValueError("Too few distinct observations for the requested neighborhood")
    nearest = cKDTree(unique).query(unique, k=min_neighbors + 1, workers=1)[0][:, -1]
    dense = nearest < neighbor_radius_m
    if dense.sum() < 2:
        raise ValueError("Fewer than two observations pass the local density filter")
    median = np.median(unique[dense], axis=0)
    keep = dense & (np.linalg.norm(unique - median, axis=1) < body_radius_m)
    if keep.sum() < 2:
        raise ValueError("Fewer than two observations pass both filters")
    center = unique[keep].mean(axis=0)
    radius = float(np.linalg.norm(unique[keep] - center, axis=1).max())
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Filtered observations have an invalid normalization radius")
    return FilteredObservation(unique, first, dense, keep, nearest, median, center, radius)


def filter_with_sparse_fallback(points, *, minimum_retained=30, neighbor_radius_m=0.2,
                                fallback_radius_m=0.25, min_neighbors=5, body_radius_m=1.3):
    """Use the larger local radius only when primary filtering retains too few.

    Returns the filtered observation, actual neighborhood radius and primary
    retained count. GT and final FPS padding never influence this decision.
    """
    if (isinstance(minimum_retained, bool) or not isinstance(minimum_retained, int)
            or minimum_retained < 2 or fallback_radius_m <= neighbor_radius_m):
        raise ValueError("Need at least two retained points and a larger fallback radius")
    primary_count = 0
    try:
        primary = filter_measured_points(points, neighbor_radius_m=neighbor_radius_m,
                                         min_neighbors=min_neighbors, body_radius_m=body_radius_m)
        primary_count = len(primary.points)
        if primary_count >= minimum_retained:
            return primary, neighbor_radius_m, primary_count
    except ValueError:
        pass
    fallback = filter_measured_points(points, neighbor_radius_m=fallback_radius_m,
                                      min_neighbors=min_neighbors, body_radius_m=body_radius_m)
    if len(fallback.points) < minimum_retained:
        raise ValueError(f"Fewer than {minimum_retained} observations after fallback filtering")
    return fallback, fallback_radius_m, primary_count
