# repoint

[简体中文](README.zh-CN.md)

## 1. Overview

repoint restores human body-surface points from sparse depth-camera, LiDAR or mmWave radar observations. The UniPoint Bridge outputs a point cloud. Its paired regressor and body model can also recover a mesh and joints. The entry point is `python run.py`. [Training, testing and ablations](docs/workflows.md) · [MIT source license](LICENSE)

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

**Body models.** All three preparation recipes use neutral SMPL v1.1 to select fixed surface points. Obtain the additional files below for your task. [SMPL](https://smpl.is.tue.mpg.de/) · [SMPL-H](https://mano.is.tue.mpg.de/) · [SMPL-X](https://smpl-x.is.tue.mpg.de/)

| Dataset or task | Files |
| --- | --- |
| BEHAVE | Male and female SMPL-H |
| SLOPER4D | Male SMPL v1.1 |
| M4Human | Male, female and neutral SMPL-X, plus the SMPL-X → SMPL vertex correspondence matrix |
| Optional mesh refinement | Eight-component pose prior, `gmm_08.pkl` |

**Trained weights.** Each downstream dataset has a ZIP of about 0.98 GiB containing `bridge.pt` and `regressor.pt`. To retrain, BEHAVE also needs PT-015 epoch 85 and SLOPER4D needs the final PT-004 weights. M4Human trains from scratch. The combined ZIP contains all eight checkpoints (4.89 GiB). A public download is currently unavailable. [Weight inventory and SHA-256](docs/distribution.md#trained-checkpoints) · [Run the BEHAVE demo](demo/README.md)

## 4. Dataset format, size and splits

`bridge/<split>_source.npy` holds observations and `bridge/<split>_points.npy` holds matched targets in the same coordinate frame. Both are `float32 [frames, points, 3]`. The `clean/` directory contains data for body training and evaluation. Sizes sum the uncompressed files in these two directories. A dash means there is no separate validation split.

| Dataset | Points/frame | Train frames | Val frames | Test frames | Cache size |
| --- | ---: | ---: | ---: | ---: | ---: |
| BEHAVE | 1,000 | 22,838 | — | 9,179 | 2.17 GiB |
| SLOPER4D | 2,000 | 22,840 | — | 9,788 | 4.45 GiB |
| M4Human | 500 | 74,140 | 5,104 | 19,938 | 4.27 GiB |

M4Human uses P3 actions 36–50, S2 cross-subject splits, three radar frames per observation and center-frame stride two. Its 300-point variant has the same splits (2.64 GiB). The checkpoint uses 500 points. Optional PT-004 and PT-015 pretraining caches occupy 124.90 and 826.88 GiB, respectively.

The three downstream caches total **10.88 GiB**, or **3.28 GiB** for paired points and manifests alone. The weights fit on Hugging Face once publication terms are established. Prepare dataset caches locally using authorized upstream data. [Downstream preprocessing](docs/data.md) · [Pretraining data preparation](docs/pretraining.md) · [Packaging and distribution assessment](docs/distribution.md)
