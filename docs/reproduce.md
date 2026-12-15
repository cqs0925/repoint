# Reproduce the released results on a new server

[简体中文](reproduce.zh-CN.md)

Use the GitHub checkout and the private `repoint-reproduction/` directory. The directory contains the Stage 1 datasets, benchmark labels, trained checkpoints and body assets for the owner's authorized machines. On the source machine, copy the **whole directory** to the destination, e.g. `rsync -aP repoint-reproduction/ user@server:/data/repoint-reproduction/`. Public availability and source-specific terms are listed in the [distribution guide](distribution.md). [File guide (中文)](files.zh-CN.md)

## Install

On the destination, use Linux, Python 3.10 and a CUDA GPU with BF16 support. The reference environment uses Python 3.10.21, PyTorch 2.6.0 and CUDA 12.6. Run from a fresh checkout. Change the bundle path below to match your server.

```bash
export BUNDLE=/data/repoint-reproduction
(cd "$BUNDLE" && sha256sum -c SHA256SUMS)
git clone https://github.com/cqs0925/repoint.git
cd repoint
git checkout --detach "$(cat "$BUNDLE/SOURCE_COMMIT")"

python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --no-deps torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -m pip install 'setuptools<81' wheel
python -m pip install --no-build-isolation chumpy==0.70
python -m pip check
```

## Run a benchmark

```bash
python run.py reproduce behave --bundle "$BUNDLE" --max-samples 1
python run.py reproduce behave --bundle "$BUNDLE"
```

Use `sloper4d` or `m4human` in place of `behave` for the other benchmarks. On a Slurm cluster, run numerical commands through `srun` in a CPU/GPU allocation. For long runs, submit a batch script that activates this environment and calls `srun python run.py reproduce ...`.

The first command checks one held-out frame, including the full 50-step sampler and 500-step refinement. The second runs the complete test split, using the released Bridge and regressor, seed 23 and batch size 32. Both use the per-frame native fits for measuring joint and vertex errors. BEHAVE applies the original test-time observation sampling rule. M4Human evaluates on the native 10,475-vertex SMPL-X body.

Full-run metrics are in `runs/<dataset>/test/summary.json` and `runs/<dataset>/refine/summary.json`. For a prefix, look under `debug_first_000001/` in each output directory. At the end of a full run, the command prints each measured error alongside its archived value and difference in millimetres. The raw prediction is the `original_50` condition. Hardware and library differences can affect the last digits.

| Dataset | Test frames | Raw MPJPE / PA-MPJPE / PVE (mm) | Refined MPJPE / PA-MPJPE / PVE (mm) |
| --- | ---: | --- | --- |
| BEHAVE · BH-091 | 9,179 | 58.27 / 48.91 / 73.20 | 45.74 / 38.61 / 57.11 |
| SLOPER4D · S4-062 | 9,788 | 20.41 / 16.96 / 24.70 | 15.62 / 13.55 / 19.45 |
| M4Human · M4-033 | 19,938 | 97.96 / 66.48 / 123.29 | 97.27 / 65.99 / 122.99 |

In an isolated checkout, the first 32 held-out observations of each dataset reproduced the archived full run’s restored points and all three raw per-frame metrics exactly. After 500 fitting steps, the largest absolute difference in the three batch means was 0.02211 mm (BEHAVE), 0.01016 mm (SLOPER4D) and below 0.000001 mm (M4Human). The table above gives the archived full-test results.

## Retrain from Stage 1

```bash
python run.py reproduce behave --bundle "$BUNDLE" --prepare-training
python run.py train behave
python run.py regressor behave
python run.py test behave --unipoint-checkpoint runs/behave/train/ema.pt \
  --regressor-checkpoint runs/behave/regressor/final.pt --output-dir runs/behave/retrained-test
```

The preparation step creates both `data/<dataset>/bridge/` (sampled, normalized, matched pairs) and `data/<dataset>/clean/` (regressor training data). The BEHAVE and SLOPER4D training recipes load their released pretraining parents. M4Human trains from scratch on P3 actions 36–50, S2, three-frame fusion and stride 2. Stage 1 stores mesh vertices in float32. A near tie can produce a different Hungarian assignment at the same numerical cost. Retraining also has stochastic variation. To change the input sampling, target sampling, point budget or assignment, start from the same Stage 1 archive. [Sampling and ablation commands](data.md#sampling-ablations)

## Contents of the transfer directory

| Path | Role |
| --- | --- |
| `stage1/repoint-stage1-<dataset>.zip` | Processed observation before RePoint sampling and complete GT mesh |
| `labels/repoint-labels-<dataset>.zip` | Ordered native fits, benchmark scale and split identity used by the body metrics |
| `weights/UniPoint-weights.zip` | Three Bridge/regressor pairs, two pretraining parents and historical full-test metrics |
| `assets/{smpl,smplh,smplx,transfer}/`, `assets/gmm_08.pkl` | Licensed body decoders, neutral sampling template, numeric topology transfer and refinement prior |
| `SOURCE_COMMIT`, `SHA256SUMS` | Matching Git version and transfer checksums |

Keep the bundle available at the same path after setup. The checkout holds the extracted geometry, checkpoints, locally derived caches and results. The benchmark reads the body assets from the bundle. Its test-only cache is `data/<dataset>/benchmark-test/`. [Stage 1 format and provenance](data.md) · [Model, training and evaluation protocols](workflows.md)
