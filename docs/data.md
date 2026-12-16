# Prepare the datasets

## BEHAVE

1. Download the dated sequence archives with human fits, the calibration files and the Kinect configuration. Follow the BEHAVE toolkit’s directory layout. [Official downloads](https://virtualhumans.mpi-inf.mpg.de/behave/license.html) · [BEHAVE toolkit](https://github.com/xiexh20/behave-dataset)
2. Run the SS-HMR generator from the toolkit’s `tools/` directory with your local data and model paths. It filters each depth view separately. Keep `train_data.npy`, `test_data.npy` and the referenced `<sequence>/<timestamp>/<view>.pkl` files together under `data/upstream/BEHAVE/processed/`. [SS-HMR instructions](https://github.com/suchang-99/SS-HMR#data-processing) · [BEHAVE generator](https://github.com/suchang-99/SS-HMR/blob/main/dataloader/SSHMR_BEHAVE_Generate.py)
3. Export each depth view and its fitted SMPL-H mesh to `data/behave/geometry/`.

```bash
python run.py export-geometry behave --input data/upstream/BEHAVE/processed \
  --body-model-root assets/smplh --neutral-smpl assets/smpl/basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl
```

## SLOPER4D

1. Use the authors’ **Dataset** link to download the sequence label files (`seq*/seq*_labels.pkl`) listed in the SS-HMR generator. They contain the human LiDAR points and body fits. [Official dataset repository](https://github.com/climbingdaily/SLOPER4D) · [Download portal](http://www.lidarhumanmotion.net/data-sloper4d/)
2. Run the SS-HMR generator with your local sequence and model paths. It filters sparse returns and combines neighboring frames. Place its outputs, `ntrain_data.npy` and `ntest_data.npy`, in `data/upstream/SLOPER4D/`. [SLOPER4D generator](https://github.com/suchang-99/SS-HMR/blob/main/dataloader/SLOPER4D_Generate.py)
3. Export the valid LiDAR points and corresponding SMPL mesh to `data/sloper4d/geometry/`.

```bash
python run.py export-geometry sloper4d --input data/upstream/SLOPER4D \
  --body-model-root assets/smpl --neutral-smpl assets/smpl/basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl
```

## M4Human

1. Choose the authors’ **processed radar** download (about 50 GB). Extract it to `data/upstream/M4Human/rf3dpose_all/` so that `indeces.pkl.gz`, `radar_pc.lmdb`, `params.lmdb`, `calib.lmdb` and `indicator.lmdb` sit directly inside. [Dataset project](https://fanjunqiao.github.io/M4Human-site/) · [Official downloads](https://github.com/FanJunqiao/M4Human#clickrun-step-2-download-datasets)
2. Run RePoint’s radar preprocessing. We use P3 actions 36–50 and the S2 cross-subject split. At stride 2, we merge the available radar returns at `t−1, t, t+1`, filter outliers, and use the calibrated SMPL-X fit at `t`.
3. For point sampling, the exporter uses a fixed correspondence to map the posed surface to 6,890 SMPL vertex IDs and saves it in `data/m4human/geometry/`. For evaluation, we decode the original SMPL-X fits and compare 22 joints and all 10,475 vertices. [Native fit files](files.md#fitted-labels)

```bash
python run.py export-geometry m4human --input data/upstream/M4Human/rf3dpose_all \
  --body-model-root assets/smplx --neutral-smpl assets/smpl/basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl \
  --projection assets/transfer/smplx_to_smpl_numeric.npz
```

## Body models

| Used for | Local files | Source |
| --- | --- | --- |
| Neutral template for choosing training point IDs across datasets | `assets/smpl/basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl` | [SMPL v1.1](https://smpl.is.tue.mpg.de/) |
| BEHAVE evaluation GT (male or female SMPL-H) | `assets/smplh/SMPLH_male.pkl` and `SMPLH_female.pkl` in the same folder | [SMPL-H](https://mano.is.tue.mpg.de/) |
| SLOPER4D evaluation GT (male SMPL) | `assets/smpl/basicmodel_m_lbs_10_207_0_v1.1.0.pkl` | [SMPL v1.1](https://smpl.is.tue.mpg.de/) |
| M4Human evaluation GT (SMPL-X) | `assets/smplx/SMPLX_{MALE,FEMALE,NEUTRAL}.npz` | [SMPL-X](https://smpl-x.is.tue.mpg.de/) |

For the M4Human export, copy `assets/transfer/` from the [reproduction bundle](reproduce.md#contents-of-the-transfer-directory), including `smplx_to_smpl_numeric.npz` and `metadata.json`. To build this directory from the original correspondence matrix, run `python -m scripts.prepare.projection --source /path/to/smplx_to_smpl.pkl --output-dir assets/transfer` before creating the directory.

## Build training pairs

All three datasets use the same procedure on the saved geometry.

1. **Input.** Use farthest-point sampling (FPS) to select the observed points. Repeat observed points when fewer than the requested number are available.
2. **Target.** Independently use FPS on the neutral template to select the same number of body vertices. Read those IDs from each posed mesh. SMPL-H and SMPL share the vertex ordering. For SMPL-X, the exporter supplies the corresponding surface locations.
3. **Match.** Normalize both clouds with the observation’s center and maximum radius. Hungarian matching minimizes total squared XYZ distance and reorders the target so that each input point has one corresponding target.

```bash
dataset=behave  # or sloper4d or m4human
python run.py sample-pairs "$dataset" --neutral-smpl assets/smpl/basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl
```

The command reads `data/<dataset>/geometry/` and writes `data/<dataset>/bridge/`. In each split, `<split>_source.npy` holds the inputs and `<split>_points.npy` holds the matched targets. Both have shape `[records, points, 3]`.

For ablations, change `--num-points`, `--input-sampling`, `--target-sampling` or `--matching` and give the run a fresh `--output` directory. [Pair-building code](../scripts/prepare/geometry_pairs.py) · [Training and ablations](workflows.md#ablations) · [File formats and archive sizes](distribution.md)
