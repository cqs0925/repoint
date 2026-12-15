# Prepare the data

Start with the row files or LMDB stores below. UniPoint uses a saved split for each dataset. Keep the original records, order and fitted-body assets so the matching regressor can verify the data. A regenerated split with a different byte representation can be verified against ordered row contents, the measured point arrays and their metric frames. Regenerating the upstream split may give a different measurement or record order. The released weights are tied to the recorded splits. [Reference split fingerprints](../scripts/prepare/reference_splits.json) Run the commands from the repository root. On Slurm, run them using `srun` inside an allocation. CUDA is the default body-decoding device. Pass `--device cpu` for CPU preparation or reduce `--batch-size` for smaller GPUs.

| Dataset and recipe | Input files | Train / validation / test | Default points per cloud |
| --- | --- | --- | ---: |
| BEHAVE · BH-091 | SS-HMR saved rows and their depth point files | 22,838 / — / 9,179 | 1,000 |
| SLOPER4D · S4-062 | SS-HMR saved LiDAR rows | 22,840 / — / 9,788 | 2,000 |
| M4Human · M4-033 | Official radar, calibrated fits and P3/S2 index | 74,140 / 5,104 / 19,938 | 500 |

All three recipes fix the target vertex IDs on a neutral SMPL v1.1 template, with seed 17. Farthest point sampling (FPS) selects vertices whose dominant skinning joint is one of joints 0–21. Every frame uses the same ordered IDs for its point budget. Use a licensed neutral SMPL model, body model files with the same topology as the fits, and only trusted upstream pickle/NPY records. [SMPL](https://smpl.is.tue.mpg.de/) · [SMPL-H](https://mano.is.tue.mpg.de/) · [SMPL-X](https://smpl-x.is.tue.mpg.de/)

## Runtime for body models

Use the Python 3.10 environment from the README and install the repository requirements first. Original SMPL v1.1 pickle files reference Chumpy 0.70. Install its build tools and build it with the active environment so the installer can import pip and NumPy.

```bash
python -m pip install "setuptools<81" wheel
python -m pip install --no-build-isolation chumpy==0.70
```

Point-cloud inference on a prepared observation uses PyTorch, NumPy and the Bridge checkpoint. The optional mesh refinement also requires the eight-component pose prior from SMPLify. [SMPLify](https://smplify.is.tue.mpg.de/)

## BEHAVE

Prepare the BEHAVE dataset with the SS-HMR BEHAVE generator. Keep `train_data.npy`, `test_data.npy` and the referenced sensor pickles together under the processed data directory. Each row contains `gender`, `gt_pose[156]`, `gt_shape[10]`, `camLoc[3]` and either an embedded `point_cloud` or a `data_dir` pointing to it. The body directory contains `SMPLH_male.pkl` and `SMPLH_female.pkl`. [BEHAVE dataset and tools](https://github.com/xiexh20/behave-dataset) · [SS-HMR preprocessing](https://github.com/suchang-99/SS-HMR#data-processing)

```bash
python run.py prepare behave \
  --input /data/BEHAVE/processed \
  --body-model-root /models/smplh \
  --neutral-smpl /models/smpl/basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl
```

For **training**, the adapter normalizes all valid, nonzero observed XYZ using their own mean and maximum radius, reproduces the recorded 1,024-point measured support, then applies input-only FPS with seed 23 and the source row. GT comes from the full translated, gender-specific SMPL-H fit.

For the **reported BH-091 test**, the evaluator selects 1,000 points directly from the valid raw measurement using seed `23 + source_index` and the same full-observation normalization. It repeats the measurement cyclically when the support is short. Preserve both the source rows and their referenced sensor pickles after preparation. To extract the exact benchmark input for row 0 on a compute node, run the following snippet.

```python
from pathlib import Path
import numpy as np
from unipoint.evaluation.behave import load_test_cache, original_sensor_cloud

cache = load_test_cache(Path("data/behave/clean"))
observed, radius_m, center_m, _ = original_sensor_cloud(cache, index=0, seed=23)
np.save("behave_row0.npy", observed)
```

`python run.py infer behave --input behave_row0.npy --output restored_row0.npy --seed 23` runs that input through the standalone sampler. `python run.py test behave` applies the benchmark input selection and evaluation settings over the full split.

## SLOPER4D

Use the SS-HMR SLOPER4D preprocessing to create `ntrain_data.npy` and `ntest_data.npy` from the sequence labels. Each saved row has a zero-padded `point_cloud[1024,3]`, `gt_pose[72]`, `gt_shape[10]`, `camLoc[3]` and `gt_joints3d[24,3]`. The adapter preserves the existing record-level split and upstream time fusion. It checks the decoded male SMPL joints against the saved labels. [SLOPER4D dataset](https://github.com/climbingdaily/SLOPER4D) · [SS-HMR preprocessing](https://github.com/suchang-99/SS-HMR#data-processing)

```bash
python run.py prepare sloper4d \
  --input /data/SLOPER4D \
  --male-smpl /models/smpl/basicmodel_m_lbs_10_207_0_v1.1.0.pkl \
  --neutral-smpl /models/smpl/basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl
```

The adapter excludes zero padding, computes the observation center/radius from valid points, and applies FPS. The 2,000-point recipe repeats the sampled measurement indices cyclically when the saved support is shorter. It uses 2,000 distinct template vertices for GT.

## M4Human

Use the official preprocessed `rf3dpose_all` directory containing `indeces.pkl.gz`, `radar_pc.lmdb`, `params.lmdb`, `calib.lmdb` and `indicator.lmdb`. The spelling of the index is part of the upstream layout. The SMPL-X model directory contains `SMPLX_MALE.npz`, `SMPLX_FEMALE.npz` and `SMPLX_NEUTRAL.npz`. Supply the licensed SMPL-X-to-SMPL correspondence matrix with 6,890 rows and 10,475 columns, and optionally its accompanying vertex mask. The conversion command saves a numeric NPZ and its provenance sidecar. Keep them together. [M4Human data and setup](https://github.com/FanJunqiao/M4Human) · [SMPL-X downloads](https://smpl-x.is.tue.mpg.de/)

```bash
python -m scripts.prepare.projection \
  --source /models/transfer/smplx_to_smpl.pkl \
  --output-dir assets/transfer

python run.py prepare m4human \
  --input /data/M4Human/rf3dpose_all \
  --body-model-root /models/smplx \
  --neutral-smpl /models/smpl/basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl \
  --projection assets/transfer/smplx_to_smpl_numeric.npz
```

The recipe selects paper P3 actions 36–50 from the official full `p1/s2` cross-subject index in every split. It excludes the six recorded invalid frames and selects center frames every two original frame numbers within each subject/action. The adapter merges the available measurements at `t-1, t, t+1`, removes invalid points, applies the radar height offset and retains points with at least five neighbors inside 20 cm and within 1.3 m of the dense-point median. A sparse frame retries at 25 cm. The center-frame calibrated SMPL-X mesh supplies GT via the fixed SMPL topology transfer. The 300-point preprocessing variant and the released 500-point model use the same split and temporal selection. [Recorded protocol and index identity](../scripts/prepare/m4human_protocol.json)

## Cache outputs

Each command writes `data/<dataset>/clean/` and `data/<dataset>/bridge/`. The small `paired/` staging descriptor shares clean array files through hard links on the same filesystem. Choose a separate `--output` when changing the point count or assets. Keep upstream inputs accessible for cache provenance and body decoding.

| File | Meaning |
| --- | --- |
| `clean/vertex_indices.npy` | Ordered template IDs for sampled GT |
| `clean/<split>_points.npy` | Fitted target points in the full mesh's own normalized frame |
| `clean/<split>_sensor_points.npy` | Observed points in the measured frame |
| `bridge/<split>_source.npy` | Measured input sent to the Bridge, shaped `[rows, points, 3]` |
| `bridge/<split>_points.npy` | Target in the measured frame, matched to input rows with Hungarian assignment |
| `bridge/<split>_target_permutations.npy` | Target vertex position assigned to each source row |
| `bridge/metadata.json`, `bridge/validation.json` | File names and hashes, split counts and coordinate round-trip checks |

Recover metric coordinates using `xyz_m = xyz_normalized * sensor_radius_m + sensor_center_m`. At inference, both quantities come from the observed cloud. Refinement and body regression also require the corresponding body-model assets.

## Matching ablations

Build the standard BEHAVE cache before deriving either alternative. Each command writes a new cache with the same measured inputs and a different supervised target. Random permutation uses seed 170023 plus the row and split offset. Soft Sinkhorn uses 32 log-domain iterations, squared XYZ costs and epsilon 0.05, then computes a target barycenter per source row.

```bash
python run.py prepare-matching --parent data/behave/bridge --mode random_permutation --output data/behave/bridge-random
python run.py prepare-matching --parent data/behave/bridge --mode sinkhorn_ot --output data/behave/bridge-sinkhorn
```

The synthetic pretraining data path is documented separately. [Pretraining](pretraining.md)
