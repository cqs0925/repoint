# repoint

[简体中文](README.zh-CN.md)

## 1. Overview

repoint restores human body-surface points from sparse depth-camera, LiDAR or mmWave radar observations. The UniPoint Bridge outputs a point cloud. Its paired regressor and body model can also recover a mesh and joints. The entry point is `python run.py`. [Training, testing and ablations](docs/workflows.md) · [MIT source license](LICENSE)

**New server:** clone this repository and copy the private `repoint-reproduction/` bundle. One command runs the released checkpoint and compares the full test metrics. [Reproduce the reference results](docs/reproduce.md) · [File guide (中文)](docs/files.zh-CN.md)

## 2. Runtime and dependencies

The reference setup is Linux, Python 3.10.21, PyTorch 2.6.0 and CUDA 12.6. The default Bridge training recipes use a BF16-capable NVIDIA GPU. For point-cloud inference on CPU, replace `cu126` with `cpu` below. [PyTorch builds](https://pytorch.org/get-started/previous-versions/#v260)

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --no-deps torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p 'test_bridge.py'
```

Point inference requires only PyTorch and NumPy 1.23.5. The requirements file also pins SciPy, Matplotlib, smplx, and the LMDB and MessagePack libraries used by M4Human. Legacy SMPL pickles need Chumpy 0.70. Synthetic data generation needs Open3D 0.18.0. [Requirements](requirements.txt) · [Install Chumpy](docs/data.md#runtime-for-body-models) · [Install Open3D](docs/pretraining.md#inputs)

## 3. Required assets

**Body models.** The reference recipes decode dataset fits using the files below. They use a neutral SMPL v1.1 template to choose target vertex IDs for training. An already prepared example contains the posed mesh itself. [SMPL](https://smpl.is.tue.mpg.de/) · [SMPL-H](https://mano.is.tue.mpg.de/) · [SMPL-X](https://smpl-x.is.tue.mpg.de/)

| Dataset or task | Files |
| --- | --- |
| BEHAVE | Male and female SMPL-H |
| SLOPER4D | Male SMPL v1.1 |
| M4Human | Male, female and neutral SMPL-X, plus the SMPL-X → SMPL vertex correspondence matrix |
| Optional mesh refinement | Eight-component pose prior, `gmm_08.pkl` |

**Trained weights.** Each downstream dataset has a ZIP of about 0.98 GiB containing `bridge.pt` and `regressor.pt`. To retrain, BEHAVE also needs PT-015 epoch 85 and SLOPER4D needs the final PT-004 weights. M4Human trains from scratch. The combined ZIP contains all eight checkpoints (4.89 GiB). A public download is currently unavailable. [Weight inventory and SHA-256](docs/distribution.md#trained-checkpoints) · [Run the BEHAVE demo](demo/README.md)

## 4. Dataset and training preprocessing

**The dataset ZIPs contain Stage 1 geometry only.** BEHAVE and SLOPER4D retain their SS-HMR observations, including upstream human filtering, point limits and any temporal processing. M4Human uses its three-frame radar fusion and outlier filtering. Each record stores **all available XYZ observations before repoint sampling** and the **complete GT body mesh** in the same metric frame. Records retain their split and sample identity. Triangle faces are shared across meshes with the same topology. The archives are packaged locally. Readers with authorized upstream data can build them with `export-geometry`.

| Dataset | Train / val / test examples | Observed points per record | Full GT mesh | Stage 1 ZIP |
| --- | --- | ---: | --- | ---: |
| BEHAVE | 22,838 / — / 9,179 | 177–1,024 | SMPL-H, 6,890 vertices | 2.57 GiB |
| SLOPER4D | 22,840 / — / 9,788 | 98–1,024 | SMPL, 6,890 vertices | 2.34 GiB |
| M4Human | 74,140 / 5,104 / 19,938 | 30–1,275 | Center-frame SMPL-X mapped to SMPL, 6,890 vertices | 7.15 GiB |

**Stage 2 is part of the repoint method.** Sample `N` points independently from the observation and its GT mesh. Normalize both using the observation's center and radius, then reorder the sampled targets with Hungarian matching. The default `N` is 1,000 for BEHAVE, 2,000 for SLOPER4D and 500 for M4Human. Generate these training pairs locally. The same Stage 1 package supports ablations of input sampling, GT sampling, point count and matching.

```bash
unzip repoint-stage1-behave.zip -d data/behave/geometry
python run.py sample-pairs behave --neutral-smpl /path/to/SMPL_NEUTRAL.pkl
```

[Preprocessing and ablation commands](docs/data.md) · [Sampling and matching code](scripts/prepare/geometry_pairs.py) · [Archive inventory, sizes and distribution terms](docs/distribution.md)
