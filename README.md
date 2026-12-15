# repoint

[![A point cloud reconstructed over 50 diffusion steps, with its SMPL reference shown underneath.](docs/demo/preview.gif)](https://cqs0925.github.io/repoint/demo/)

[Drag the slider through all 50 diffusion steps](https://cqs0925.github.io/repoint/demo/). The blue points show the model’s current state over the translucent SMPL body used to generate the observation.

## 1. Overview

repoint reconstructs the surface of a human body from a sparse depth-camera, LiDAR or mmWave radar point cloud. A body regressor estimates the mesh and joints from the restored points.

## 2. Environment

On Linux with Python 3.10, CUDA 12.6 and a BF16-capable NVIDIA GPU, run `python -m pip install -r requirements.txt` to install PyTorch 2.6 and the core dependencies. Install Chumpy to read legacy SMPL files and Open3D if you generate synthetic pretraining data.

## 3. Body models and checkpoints

Download the body model for each dataset from its official model website. The table shows full-test errors for each dataset’s paired `bridge.pt` and `regressor.pt` checkpoints, in millimetres.

| Dataset | Ground truth for evaluation | MPJPE / PA-MPJPE / PVE | After refinement (same order) |
| --- | --- | --- | --- |
| BEHAVE | SMPL-H (male and female) | 58.27 / 48.91 / 73.20 | 45.74 / 38.61 / 57.11 |
| SLOPER4D | SMPL v1.1 (male) | 20.41 / 16.96 / 24.70 | 15.62 / 13.55 / 19.45 |
| M4Human | Native SMPL-X (male, female, neutral) | 97.96 / 66.48 / 123.29 | 97.27 / 65.99 / 122.99 |

## 4. Data and usage

Each example pairs an observed point cloud with its ground-truth mesh. For the file layout, dataset statistics and sampling and matching procedure, see the [data guide](docs/data.md).

The examples use BEHAVE. Substitute `sloper4d` or `m4human` for the other datasets, and replace `/data/repoint-reproduction` with the directory containing your data, labels, body models and checkpoints.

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
