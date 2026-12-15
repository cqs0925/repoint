# Model and experiment guide

To reproduce the archived raw and refined results in a fresh checkout, use the transfer bundle and the dataset-specific `reproduce` command. [New-server instructions](reproduce.md)

## Follow one sample

1. Start with a saved geometry archive containing the observation before repoint sampling and its complete fitted body mesh. Run `python run.py sample-pairs <dataset> --neutral-smpl /path/to/SMPL_NEUTRAL.pkl` after extracting it to `data/<dataset>/geometry/`. For Bridge training, sample the observation and the mesh separately, normalize both in the measured frame, then reorder the sampled GT to the input with Hungarian matching. Body regression also uses the native fit parameters and vertex IDs. [Data preparation](data.md)
2. At inference the Bridge takes the measured source at time 0. The three released models use a PointNet group tokenizer with 128 farthest-point centers and 32 neighbors per center, then a 24-block Transformer with width 768 and 12 heads. The decoder returns one clean XYZ prediction per input point. The DDPM sampler repeatedly updates points towards the time-1 endpoint. The M4Human recipe uses the zero-noise limit.
3. A separate PointNet takes the restored cloud after subtracting its own mean and dividing by its maximum radius. The body head combines pooled features with known gender and predicts 6D joint rotations and ten shape coefficients. The body decoder and fixed vertex subset recover physical scale from the observed input and predicted cloud. Training the regressor uses clean training bodies. Test-time regression uses frozen weights.
4. Testing records the clean-input reference, measured-input baseline and restored-cloud condition. MPJPE and vertex error subtract each body's own pelvis. PA-MPJPE also aligns rotation and uniform scale. All three are in millimeters. Optional refinement optimizes pose, shape, scale and translation against the restored points, starting from the saved regressor parameters.

| Code | Responsibility |
| --- | --- |
| `repoint/modules/tokenizers.py`, `repoint/models/transformer.py` | Point grouping, token encoding, time-conditioned network and XYZ decoding |
| `repoint/models/bridge.py` | Brownian bridge marginal, training loss and DDPM posterior |
| `repoint/training/bridge.py` | Paired training, validation, EMA, recovery and optional pretrained initialization |
| `repoint/training/body_regressor.py` | Training regressors from dataset-specific clean points and body parameters |
| `repoint/models/smplh_regressor.py`, `repoint/models/native_body.py` | BEHAVE SMPL-H, SLOPER4D SMPL and M4Human SMPL-X |
| `repoint/evaluation/behave.py`, `repoint/evaluation/native.py` | Held-out predictions, frame conversion, pose and vertex metrics |
| `repoint/evaluation/refine.py`, `repoint/modules/chamfer_fitting.py` | Offline regressor-initialized, one-way point-to-mesh-vertices Chamfer fitting |

## Train or rerun a test

From the repository root, example commands for SLOPER4D are below. Prepare the dataset first. Place the weight archive’s `checkpoints/` directory next to `run.py`.

```bash
python run.py train sloper4d
python run.py regressor sloper4d
python run.py test sloper4d \
  --repoint-checkpoint runs/sloper4d/train/ema.pt \
  --regressor-checkpoint runs/sloper4d/regressor/final.pt \
  --output-dir runs/sloper4d/retrained-test
```

Running `python run.py test sloper4d` without overrides uses the released Bridge and its matched regressor. The same commands accept `behave` and `m4human`. Each dataset has `configs/<dataset>/bridge.json` and `regressor.json`. Data paths in JSON resolve relative to that JSON file. The three downstream recipes use 100 Bridge epochs, global batch 32, and 60 independent regressor epochs.

| Data | Bridge initialization | Points | Bridge LR | Bridge noise scale | Regressor output |
| --- | --- | ---: | ---: | ---: | --- |
| BEHAVE | 1,000-point pretrained EMA, full fine-tune | 1,000 | 0.00002 | 0.05 | 52 SMPL-H rotations |
| SLOPER4D | Final 300-point pretrained EMA, full fine-tune | 2,000 | 0.0004 | 0.025 | 24 SMPL rotations |
| M4Human | Scratch | 500 | 0.0002 | 0 | 55 SMPL-X rotations |

The 300-point recipe uses Random XYZ observations. The 1,000-point recipe mixes Random XYZ and Pose Array observations. Install the corresponding cache before running a pretraining recipe. [Pretraining guide](pretraining.md)

```bash
python run.py pretrain synthetic_300
```

## Evaluate saved predictions

Use `python run.py visualize behave` to compare the measured and restored points for a test sample. The image is saved at `runs/behave/points.png`. Use `--index` to select another row. An optional `--ground-truth FILE.npy` must have the same sample order and use the observation’s normalized coordinate frame.

`summary.json` gives aggregated metrics. For a 50-step test, `original_50/predicted_points.npy` stores the restored source-frame points. `pred_pose6d.npy` and `pred_betas.npy` in that folder store the body-head predictions. BEHAVE reconstructs the original sensor input from its saved observation or its SS-HMR source record, using the historical evaluator's seed and subset rule. Each evaluation writes its checkpoint and data identity. Use a new output folder when changing the checkpoint, seed or number of steps. Prefix-only tests (`--max-samples N`) live under `debug_first_NNNNNN/`.

```bash
python run.py test behave --steps 8 --output-dir runs/behave/test-ddpm8
python run.py refine behave --evaluation-dir runs/behave/test-ddpm8 \
  --pose-prior assets/gmm_08.pkl --output-dir runs/behave/refine-ddpm8
```

The fitter reads the restored condition directly from the test directory. Supply a locally obtained 69-dimensional SMPL eight-component GMM prior. It runs 500 Adam steps with one-way point-to-vertex distance and dataset learning rates of 0.0005 (BEHAVE), 0.0002 (SLOPER4D) and 0.0001 (M4Human). The refinement summary reports the original and fitted metrics. Batch files hold fitted parameters, similarity transforms and source row IDs. Repeating the same refinement command resumes completed batches.

## Reference full-test results

The recorded metrics below use 50 Bridge sampling steps. The two columns for each metric give the errors before and after 500 refinement steps, in millimetres. PVE is stored as `mve_mm` in the evaluation output.

| Dataset | Test frames | MPJPE before | MPJPE after | PVE before | PVE after |
| --- | ---: | ---: | ---: | ---: | ---: |
| BEHAVE | 9,179 | 58.27 | 45.74 | 73.20 | 57.11 |
| SLOPER4D | 9,788 | 20.41 | 15.62 | 24.70 | 19.45 |
| M4Human | 19,938 | 97.96 | 97.27 | 123.29 | 122.99 |

## Ablations

For data-preprocessing ablations, `sample-pairs` can vary the input sampling, template vertex sampling, point count and matching independently using the same geometry archive. Keep the other settings fixed and write each derived cache to a separate path. [Sampling controls](data.md#sampling-ablations) · [中文采样与匹配说明](sampling.zh-CN.md)

| Recipe after `python run.py ablate` | Change to the corresponding dataset recipe |
| --- | --- |
| `behave_fps_voronoi` | Use nearest-center Voronoi pooling. |
| `behave_random_permutation` | Randomize GT point order. |
| `behave_sinkhorn_ot` | Use soft Sinkhorn matching. |
| `sloper4d_noise_001` | Lower the Bridge noise scale to 0.01. |
| `m4human_lr_0008` | Set the learning rate to 0.0008 with its recorded scheduler. |

The two matching variants require separate paired training caches. The default Hungarian cache supplies the measured sources and ground-truth endpoints. Each variant uses its own output path.

```bash
python -m scripts.prepare.matching --parent data/behave/bridge \
  --mode random_permutation --output data/behave/bridge-random
python -m scripts.prepare.matching --parent data/behave/bridge \
  --mode sinkhorn_ot --output data/behave/bridge-sinkhorn
python run.py ablate behave_random_permutation
python run.py test behave \
  --repoint-checkpoint runs/behave/ablations/behave_random_permutation/ema.pt \
  --output-dir runs/behave/test-random
```

Use the same test cache, released regressor, number of sampling steps, seed and fitting parameters for both members of a comparison.
