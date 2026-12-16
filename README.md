# RePoint

[![Front and side views of depth, LiDAR and mmWave point clouds over 50 diffusion steps](docs/demo/trajectory.gif?v=metric-v1)](https://cqs0925.github.io/repoint/demo/?v=metric-v1)

Each front/side pair follows the observed points to their reconstruction over the gray ground-truth body. The 0.5 m scale bar applies to all six views. From left to right, the inputs are depth (2,000 points), LiDAR (1,000) and mmWave radar (500). [Select an exact diffusion step](https://cqs0925.github.io/repoint/demo/?v=metric-v1).

## 1. Overview

RePoint **unifies** 3D human body reconstruction from depth, LiDAR or mmWave point clouds with varying levels of sparsity, incompleteness and noise.

## 2. Environments

On Linux with Python 3.10, CUDA 12.6 and a BF16-capable NVIDIA GPU, run `python -m pip install -r requirements.txt` to install PyTorch 2.6 and the core dependencies. Install Chumpy to read legacy SMPL files and Open3D if you generate synthetic pretraining data.

## 3. Datasets

We evaluate RePoint on BEHAVE, SLOPER4D and M4Human. See the [data guide](docs/data.md) for dataset statistics, preprocessing and checkpoint results.

## 4. Train and Eval

```bash
# Evaluate the supplied checkpoints on the full test set.
python run.py reproduce behave --bundle /data/repoint-reproduction

# Compare the observed and restored point clouds in runs/behave/points.png.
python run.py visualize behave
```

To train your own models, run the following commands.

```bash
# Sample points from each observation and its mesh, then match them for training.
python run.py reproduce behave --bundle /data/repoint-reproduction --prepare-training

# Train the point-cloud restoration model.
python run.py train behave

# Train the body regressor.
python run.py regressor behave
```
