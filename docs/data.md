# Prepare the data

## Stage 1 · Pair an observation with its full GT mesh

One downstream example pairs **all available human XYZ observations before repoint samples a fixed number** with **the full fitted body mesh at that time**. Both use the same physical coordinate system in metres. A depth camera view is one observation even when another camera sees the same body at the same time. For a temporal radar window, the middle frame supplies the mesh.

| Field in a prepared example | Contents |
| --- | --- |
| Sample identity and split | Stable upstream row or frame ID and train/val/test assignment. Preserve the saved view index or temporal window IDs where available. For depth reconstruction, keep the physical camera ID and its calibration separately. |
| Observation | A variable-length `[M_i, 3]` array of measured XYZ in metres. Keep the available valid points in their original order, before fixed-count sampling, padding or normalization by repoint. |
| GT mesh | All posed, translated vertices `[V, 3]` in the observation frame, in the model's vertex order. Store triangle indices `[T, 3]` once per topology and identify that topology. |

This describes the geometry to exchange when it has already been prepared. The published `python run.py prepare <dataset>` commands read the dataset-specific inputs below. They decode meshes from fits in memory and write Stage 2 caches; they do not currently accept a generic point-cloud/mesh file pair. The paired geometry suffices as supervision for the Bridge. The body regressor and the original body benchmarks use additional fit parameters and evaluation metadata.

| Dataset | Stage 1 observation | GT mesh from the same record |
| --- | --- | --- |
| BEHAVE | Valid points from one saved SS-HMR depth view. SS-HMR already reduced the view to at most 1,024 points. | Gender-specific SMPL-H, 6,890 vertices, with the recorded pose, shape and translation. |
| SLOPER4D | Non-padding points from an SS-HMR fused LiDAR row. The stored row has 1,024 slots after upstream truncation or padding. | Male SMPL, 6,890 vertices, aligned to the saved measurement frame. |
| M4Human | Retained radar points after merging the available neighbors at `t−1, t, t+1` and applying the observation-only filter. | Calibrated center-frame SMPL-X, 10,475 native vertices. Applying the full SMPL-X → SMPL map gives a complete mesh on the shared 6,890-vertex topology. |

For BEHAVE and SLOPER4D, “before sampling” in the reference size table refers to repoint's input. To prepare a dataset from earlier measurements, preserve a separate description of the source. For BEHAVE this would use the original per-camera depth and person mask, camera calibration and a fit in the same frame. A saved SS-HMR view index can differ from a physical camera ID if an empty view was skipped. For SLOPER4D the original segmented LiDAR cloud at the center frame is also available for each reference record. It has 101–7,191 valid points across these records. Using single-frame observations changes the temporal fusion used by the reference recipe. [Source inventory and size estimates](distribution.md)

For M4Human, the reference implementation projects just the required rows of the topology map when building training targets. A full 6,890-vertex export would apply every row.

## Stage 2 · Sample both endpoints and match them

1. Sample `N` input points from the observation using the dataset recipe below. The input's center and radius come from the available observation before fixed-count selection.
2. Independently select `N` target vertices on the posed GT mesh. The reference recipes use FPS once on a neutral SMPL v1.1 template with seed 17, restricted to vertices dominated by joints 0–21. The same ordered vertex IDs apply to all frames at that point budget.
3. Express both point sets using the observation's center and radius. Within each example, solve the one-to-one Hungarian assignment minimizing the sum of squared XYZ distances. Keep the input order and reorder the target points. The resulting training pair is two `float32 [N, 3]` arrays. At inference, only the sampled observation is needed.

| Reference recipe | Train / validation / test examples | Training points per endpoint |
| --- | --- | ---: |
| BEHAVE · BH-091 | 22,838 / — / 9,179 | 1,000 |
| SLOPER4D · S4-062 | 22,840 / — / 9,788 | 2,000 |
| M4Human · M4-033 | 74,140 / 5,104 / 19,938 | 500 |

To reproduce a reference split, keep the upstream row order, measurements and fitted-body assets. Regenerating an upstream split can change its measurements or row order. Run the commands below from the repository root. On Slurm, use `srun` inside an allocation. CUDA is the default body-decoding device. Use `--device cpu` for CPU preparation. [Reference split fingerprints](../scripts/prepare/reference_splits.json) · [Sizes and packaging](distribution.md) · [SMPL](https://smpl.is.tue.mpg.de/) · [SMPL-H](https://mano.is.tue.mpg.de/) · [SMPL-X](https://smpl-x.is.tue.mpg.de/)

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

## Stage 2 cache outputs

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
