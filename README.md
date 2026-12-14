# repoint

[简体中文](README.zh-CN.md)

This repository contains the UniPoint models and training code for restoring a sparse human point cloud from measured XYZ. A time-conditioned Transformer predicts clean points along a Brownian bridge. A separate PointNet regressor turns the restored cloud into body parameters. Use the Bridge alone for point-cloud restoration, or add the regressor and body assets to evaluate meshes and joints.

## Quick start

Use Python 3.10 on Linux. The reference environment uses PyTorch 2.6.0 with CUDA 12.6. Install the PyTorch build for your machine, then run the following in the repository root.

```bash
python -m pip install -r requirements.txt
python run.py --help
```

Unzip the BEHAVE weights into the repository. A small synthetic observation is included so you can run the first example without downloading a dataset or body model.

```bash
unzip /path/to/UniPoint-behave.zip
sha256sum -c checkpoints/manifests/behave.SHA256SUMS
python run.py infer behave --input demo/observed.npy --output runs/demo/restored.npy --device cuda
```

To use your own input, replace `demo/observed.npy` with a float array shaped `[N,3]` or `[B,N,3]`, preprocessed in the checkpoint’s measured-source frame. The output has shape `[B,N,3]` in that same frame. For your own scan, use the dataset’s measured-input filtering, center, radius and point selection before inference. Convert the output back to metres with `xyz_m = restored * source_radius_m + source_center_m`. Standalone point restoration requires only NumPy, PyTorch and the Bridge checkpoint.

With a prepared cache, the first row of the test split illustrates the Bridge training input format. This command reads a single row and runs 50 DDPM steps.

```bash
python run.py infer behave --input data/behave/bridge/test_source.npy --index 0 \
  --output runs/behave/example.npy --steps 50 --device cuda
```

The historical BEHAVE body benchmark draws 1,000 measured points directly from the underlying record. Its Bridge training cache uses a 1,024-point support followed by FPS. Use `test behave` to reproduce the benchmark sampling.

## Train and evaluate

For dataset preparation and body evaluation, install Chumpy to read the original SMPL v1.1 pickles. Use the pinned NumPy on Python 3.10. Synthetic pretraining cache generation also uses Open3D 0.18.0.

```bash
python -m pip install "setuptools<81" wheel
python -m pip install --no-build-isolation chumpy==0.70
```

Start with the [data guide](docs/data.md) for the exact input filenames, body assets and commands. Preparation creates a `bridge/` cache of paired point clouds for training and a `clean/` cache of observed points, body labels and frame metadata for evaluation. On Slurm, run numerical commands inside your allocation with `srun`.

```bash
python run.py prepare behave --input /path/to/behave-records \
  --body-model-root /path/to/smplh --neutral-smpl /path/to/SMPL_NEUTRAL.pkl

# Evaluate the released Bridge and its paired regressor
python run.py test behave
python run.py refine behave --pose-prior /path/to/gmm_08.pkl

# Train your own pair, then evaluate those exact files
python run.py train behave
python run.py regressor behave
python run.py test behave --unipoint-checkpoint runs/behave/train/ema.pt \
  --regressor-checkpoint runs/behave/regressor/final.pt --output-dir runs/behave/test-retrained
```

BEHAVE training also requires `UniPoint-pt015_epoch85.zip`. SLOPER4D training uses `UniPoint-pt004.zip`. The M4Human Bridge trains from scratch. Each dataset weight ZIP contains everything learned that its test command needs. The combined `UniPoint-weights.zip` contains all five sets.

Use `--max-samples 1` on `test` for a small check. Full evaluation writes `runs/<dataset>/test/summary.json`; a one-frame check writes `test/debug_first_000001/summary.json`. In that file, `original_input` uses measured points and `original_50` uses the restored points. The `refine` command fits the decoded body to the saved restored cloud. [Training, pretraining and refinement options](docs/workflows.md)

## Released checkpoints

Historical full-test results from the selected 100-epoch downstream runs. MPJPE and PVE (named `mve_mm` in the output) are in millimetres. Each pair shows **before → after** point-to-mesh refinement, with 50 Bridge steps and 500 fitting iterations. The weight manifest records the source runs, tensor hashes and metrics.

| Dataset | Run | Input points | Test frames | Bridge initialization | MPJPE ↓ | PVE ↓ |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| BEHAVE | BH-091 | 1,000 | 9,179 | PT-015, epoch 85 | 58.27 → 45.74 | 73.20 → 57.11 |
| SLOPER4D | S4-062 | 2,000 | 9,788 | PT-004, final EMA | 20.41 → 15.62 | 24.70 → 19.45 |
| M4Human | M4-033 | 500 | 19,938 | Scratch | 97.96 → 97.27 | 123.29 → 122.99 |

M4-033 uses actions 36–50 in all three S2 cross-subject splits, radar frames `t−1,t,t+1`, and center-frame stride 2. Its train/validation/test counts are **74,140 / 5,104 / 19,938**. This released run uses the 500-point variant of the project's 300-point preprocessing protocol.

## Ablations and code map

```bash
python run.py ablate --help
python run.py ablate behave_fps_voronoi
python run.py ablate sloper4d_noise_001
python run.py ablate m4human_lr_0008
```

The two BEHAVE target-matching recipes have an additional cache preparation step. The data and workflow guides give the commands for random permutation and Sinkhorn barycentric targets. To run the synthetic pretraining recipes, start with the [pretraining data guide](docs/pretraining.md).

| To follow | Start here |
| --- | --- |
| CLI and dataset defaults | [run.py](run.py) |
| Point sampling, grouping, encoding and interpolation | [tokenizers.py](unipoint/modules/tokenizers.py) |
| Transformer and clean XYZ output | [transformer.py](unipoint/models/transformer.py) |
| Bridge loss and DDPM posterior | [bridge.py](unipoint/models/bridge.py) |
| Dataset preparation and training pairs | [scripts/prepare](scripts/prepare), [datasets](unipoint/datasets) |
| Bridge and regressor training | [training](unipoint/training), [configs](configs) |
| Inference, metrics and refinement | [inference](unipoint/inference), [evaluation](unipoint/evaluation) |
| Core numerical and integration tests | [tests](tests) · `python -m unittest discover -s tests` |

UniPoint’s original code is released under the [MIT License](LICENSE). Data, body assets and distributed weights have separate terms. [Attribution and external assets](THIRD_PARTY.md)
