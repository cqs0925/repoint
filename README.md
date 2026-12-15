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

**Body models.** The reference recipes decode dataset fits using the files below. They use a neutral SMPL v1.1 template to choose target vertex IDs for training. An already prepared example contains the posed mesh itself. [SMPL](https://smpl.is.tue.mpg.de/) · [SMPL-H](https://mano.is.tue.mpg.de/) · [SMPL-X](https://smpl-x.is.tue.mpg.de/)

| Dataset or task | Files |
| --- | --- |
| BEHAVE | Male and female SMPL-H |
| SLOPER4D | Male SMPL v1.1 |
| M4Human | Male, female and neutral SMPL-X, plus the SMPL-X → SMPL vertex correspondence matrix |
| Optional mesh refinement | Eight-component pose prior, `gmm_08.pkl` |

**Trained weights.** Each downstream dataset has a ZIP of about 0.98 GiB containing `bridge.pt` and `regressor.pt`. To retrain, BEHAVE also needs PT-015 epoch 85 and SLOPER4D needs the final PT-004 weights. M4Human trains from scratch. The combined ZIP contains all eight checkpoints (4.89 GiB). A public download is currently unavailable. [Weight inventory and SHA-256](docs/distribution.md#trained-checkpoints) · [Run the BEHAVE demo](demo/README.md)

## 4. Dataset format, size and splits

**Stage 1 · The dataset.** One example pairs the measured human point cloud before fixed-count sampling (`[Mᵢ, 3]`) with its complete ground-truth body mesh (ordered vertices and triangle faces). Both are in metres in the same coordinate frame. For a radar window, use the mesh at the center frame. Store the sample ID and split with each pair. Faces can be shared by meshes of the same topology.

| Dataset | Train / val / test examples | Available input points per example | Full GT mesh | Estimated XYZ size |
| --- | --- | ---: | --- | ---: |
| BEHAVE | 22,838 / — / 9,179 | 177–1,024 | SMPL-H, 6,890 vertices | 2.83 GiB |
| SLOPER4D | 22,840 / — / 9,788 | 98–1,024 | SMPL, 6,890 vertices | 2.79 GiB |
| M4Human | 74,140 / 5,104 / 19,938 | 30–1,275 | SMPL-X mapped to 6,890 SMPL vertices | 8.26 GiB |

These counts describe the reference inputs before **repoint** sampling. SS-HMR already limits BEHAVE and SLOPER4D observations to 1,024 points. BEHAVE counts camera views. M4Human counts three-frame radar windows at stride two on P3/S2. Across 163,827 examples, storing all available input points and one complete 6,890-vertex mesh per example would take **13.89 GiB** of uncompressed float32 XYZ, before faces and metadata. This estimates a proposed export. A complete Stage 1 ZIP is currently unavailable. Keeping native 10,475-vertex SMPL-X for M4Human brings the total to **17.86 GiB**.

**Stage 2 · Prepare for training.** Sample the observation and GT mesh separately to the same `N` (BEHAVE 1,000, SLOPER4D 2,000, M4Human 500). Put both in the observation's normalized frame, then use Hungarian matching to assign one sampled GT point to each input point. Training uses these two ordered `[N, 3]` arrays. Inference only needs the observed points. The measured **3.28 GiB** covers these sampled pairs and manifests across splits. [Preprocessing commands and upstream inputs](docs/data.md) · [Sizes and distribution permissions](docs/distribution.md) · [Synthetic pretraining](docs/pretraining.md)
