# Quick-start observation

`observed.npy` contains 1,000 normalized XYZ points from a procedurally constructed upright figure. The generator samples the visible halves of ellipsoids, adds deterministic noise and normalizes by the observed centroid and maximum radius. It uses no dataset records or parametric body assets. Use the file to check inference. Evaluate research performance using the dataset commands in the main README.

Rebuild the input with `python demo/make_input.py` from the repository root.
