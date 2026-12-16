# Prepare the data

Each record pairs the observed point cloud before sampling with the full ground-truth body mesh in meters. `source_xyz.npy` and `source_offsets.npy` store variable-length point clouds, `vertices.npy` stores 6,890 vertices per record, and `faces.npy` stores the shared mesh topology.

| Dataset | Train / validation / test | Observed points per record | ZIP bytes |
| --- | --- | --- | ---: |
| BEHAVE | 22,838 / — / 9,179 | 177–1,024 | 2,757,197,648 |
| SLOPER4D | 22,840 / — / 9,788 | 98–1,024 | 2,508,293,899 |
| M4Human | 74,140 / 5,104 / 19,938 | 30–1,275 | 7,673,239,009 |

The three ZIPs total 12.05 GiB. See [archive sizes and checksums](distribution.md) and [setup and directory layout](reproduce.md).

## Body models and checkpoint results

Download the body model for each dataset from its official model website. The table reports full-test errors in millimetres for each released `bridge.pt` and `regressor.pt` pair. M4Human uses the native 10,475-vertex SMPL-X mesh for evaluation and the mapped 6,890-vertex mesh for sampling training points.

| Dataset | Body model used for evaluation | Test frames | Raw MPJPE / PA-MPJPE / PVE (mm) | Refined MPJPE / PA-MPJPE / PVE (mm) |
| --- | --- | ---: | --- | --- |
| BEHAVE | SMPL-H (male and female) | 9,179 | 58.27 / 48.91 / 73.20 | 45.74 / 38.61 / 57.11 |
| SLOPER4D | SMPL v1.1 (male) | 9,788 | 20.41 / 16.96 / 24.70 | 15.62 / 13.55 / 19.45 |
| M4Human | SMPL-X (male, female, neutral) | 19,938 | 97.96 / 66.48 / 123.29 | 97.27 / 65.99 / 122.99 |

The README commands use `behave`. For the other datasets, substitute `sloper4d` or `m4human`. Replace `/data/repoint-reproduction` with the directory containing your data, labels, body models and checkpoints. See the [reproduction guide](reproduce.md#run-a-benchmark) for the evaluation procedure.

## Package the observation and the complete mesh

Each record contains a variable-length cloud of observed XYZ points and the complete ground-truth mesh in the same coordinate frame, in metres. For BEHAVE and SLOPER4D the input is the saved SS-HMR observation, before repoint's fixed-count sampling. M4Human uses the fused, filtered radar observation for its center frame. Every packaged mesh has 6,890 vertices in SMPL order.

| Dataset | Packaged observation | Packaged GT mesh |
| --- | --- | --- |
| BEHAVE | Valid points from one saved SS-HMR depth view, up to 1,024 points. Each camera observation counts as one record. | Translated, gender-specific SMPL-H fit for that observation. |
| SLOPER4D | Valid points from the saved SS-HMR fused LiDAR row, with zero padding removed. A row has up to 1,024 valid points. | Male SMPL fit aligned to the saved observation frame. |
| M4Human | Available radar measurements at `t−1, t, t+1` after temporal fusion and the observation-only body filter. | Calibrated SMPL-X fit at `t`, mapped with the complete SMPL-X → SMPL transfer matrix. |

A dataset directory has `metadata.json` and `faces.npy` at its root. It has one directory per available split (`train/`, `test/`, and `val/` for M4Human). The split directory stores the following files, where `F` is the number of records and `R` is the total number of observed points in that split.

| File | Shape or contents |
| --- | --- |
| `source_xyz.npy` | `[R, 3]`, observed points concatenated in record order. BEHAVE uses float32. SLOPER4D and M4Human preserve float64 coordinates for sampling. |
| `source_offsets.npy` | `int64 [F+1]`, start and end offsets into `source_xyz.npy` |
| `vertices.npy` | `float32 [F, 6890, 3]`, complete posed mesh for each record |
| `records.jsonl` | One identity record per row, including the upstream `source_index` |

To read record `i`, take `source_xyz[offsets[i]:offsets[i+1]]` and `vertices[i]`. Use the root `faces.npy` (`int32 [triangles, 3]`) for all meshes. The dataset can be reused with different point budgets or matching rules. The Bridge only needs paired geometry for supervision. The body-regression and mesh benchmarks use the fitted-body labels and evaluation metadata in the separate benchmark label ZIP. The private transfer bundle combines these inputs with the geometry, licensed assets and checkpoints. [New-server setup](reproduce.md)

If you have an authorized geometry ZIP, unpack it directly to the dataset's geometry directory. The ZIP contains the root files and split directories at its top level. Use `repoint-stage1-sloper4d.zip` or `repoint-stage1-m4human.zip` with the corresponding dataset directory for the other benchmarks.

```bash
unzip repoint-stage1-behave.zip -d data/behave/geometry
```

To create a geometry directory directly from the processed records, use the commands for your dataset below. Run from the repository root and choose a new output directory. `--neutral-smpl` supplies the common mesh topology. `--body-model-root` supplies the body models that decode each dataset's fitted parameters. On Slurm, run each numerical command with `srun` inside an allocation.

```bash
neutral_smpl=/models/smpl/basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl

python run.py export-geometry behave --input /data/BEHAVE/processed \
  --body-model-root /models/smplh --neutral-smpl "$neutral_smpl" \
  --output data/behave/geometry --device cuda

python run.py export-geometry sloper4d --input /data/SLOPER4D \
  --body-model-root /models/smpl --neutral-smpl "$neutral_smpl" \
  --output data/sloper4d/geometry --device cuda

python run.py export-geometry m4human --input /data/M4Human/rf3dpose_all \
  --body-model-root /models/smplx --neutral-smpl "$neutral_smpl" \
  --projection assets/transfer/smplx_to_smpl_numeric.npz \
  --output data/m4human/geometry --device cuda
```

The exporter defaults to CPU. To generate geometry and validate it against an existing reference `clean/` cache, supply `--cache-dir` instead. This mode also requires access to its recorded observations, fits and licensed body assets. For example:

```bash
python run.py export-geometry behave --cache-dir data/behave/clean \
  --output data/behave/geometry-checked --device cuda
```

The dataset sections below identify the required input files and show how to build the reference caches for body training and evaluation. [Geometry exporter](../scripts/prepare/geometry_export.py) · [M4Human projection setup](#m4human) · [Sizes and distribution](distribution.md)

## Sample both endpoints and match them

1. Compute the center and maximum radius of the available observation. Select `N` input points according to the dataset recipe. BEHAVE first forms the reference 1,024-point support. Short observations repeat points as needed.
2. Independently select `N` target vertices from the complete mesh. The reference recipes run farthest-point sampling (FPS) on a neutral SMPL v1.1 template with seed 17, restricted to vertices dominated by joints 0–21. Reuse the selected vertex IDs across all records of that point budget.
3. Express both endpoints using the observation's center and radius. Hungarian matching minimizes the sum of squared XYZ distances and reorders just the target. This produces two aligned `float32 [N, 3]` arrays per training example. Inference requires only the sampled observation.

| Reference recipe | Train / validation / test records | Points per endpoint |
| --- | --- | ---: |
| BEHAVE | 22,838 / — / 9,179 | 1,000 |
| SLOPER4D | 22,840 / — / 9,788 | 2,000 |
| M4Human | 74,140 / 5,104 / 19,938 | 500 |

For example, after unpacking the BEHAVE geometry archive into a fresh checkout, build the paired cache at the location used by the BEHAVE training recipe. Its reference training run also needs the 1,000-point pretraining epoch-85 initialization described in the README. If you already have a legacy `data/behave/bridge/`, use that for the reference run or pass a fresh output path and configure the trainer to read it.

```bash
python run.py sample-pairs behave --input data/behave/geometry \
  --output data/behave/bridge --neutral-smpl /models/smpl/SMPL_NEUTRAL.pkl \
  --num-points 1000 --input-sampling fps --target-sampling fps --matching hungarian
python run.py train behave
```

The default input is `data/<dataset>/geometry/`. Supply either the licensed neutral SMPL file via `--neutral-smpl` or the ordered template vertex IDs via `--vertex-indices` (exactly `N` distinct 0-based vertex IDs in a one-dimensional integer NPY file, such as `data/behave/clean/vertex_indices.npy` for the reference BEHAVE budget). The point budgets above are the dataset defaults. Choose a different `--num-points` to prepare a new experiment. When training at a new point budget, check the model configuration and checkpoint initialization policy. In particular, the BEHAVE reference configuration requires an initialization with the same point count. The export preserves the input precision used by the reference sampler. This matters for SLOPER4D in particular, where rounding metric coordinates before FPS can change the selection order. Use the same geometry and sampler for both sides of a matching ablation. [Pair builder](../scripts/prepare/geometry_pairs.py) · [Reference training configurations](../configs) · [Training and evaluation](workflows.md)

For the reference point budgets and Hungarian matching, three records from each of the seven splits were checked against the historical training cache (21 records total). The source arrays matched element for element. For every selected GT vertex, the assigned measured XYZ also matched exactly in those records. Repeated input coordinates in SLOPER4D and M4Human can exchange row positions in an equally valid assignment.

## Runtime for body models

Use the Python 3.10 environment from the README and install the repository requirements first. Original SMPL v1.1 pickle files reference Chumpy 0.70. Install its build tools and build it with the active environment so the installer can import pip and NumPy.

```bash
python -m pip install "setuptools<81" wheel
python -m pip install --no-build-isolation chumpy==0.70
```

Point-cloud inference on a prepared observation uses PyTorch, NumPy and the Bridge checkpoint. The optional mesh refinement also requires the eight-component pose prior from SMPLify. [SMPLify](https://smplify.is.tue.mpg.de/)

## BEHAVE

Start with the processed SS-HMR BEHAVE records. Keep `train_data.npy`, `test_data.npy` and the referenced sensor pickles together under the processed data directory. Each row contains `gender`, `gt_pose[156]`, `gt_shape[10]`, `camLoc[3]` and either an embedded `point_cloud` or a `data_dir` pointing to it. The body directory contains `SMPLH_male.pkl` and `SMPLH_female.pkl`. [BEHAVE dataset and tools](https://github.com/xiexh20/behave-dataset) · [SS-HMR preprocessing](https://github.com/suchang-99/SS-HMR#data-processing)

```bash
python run.py prepare behave \
  --input /data/BEHAVE/processed \
  --body-model-root /models/smplh \
  --neutral-smpl /models/smpl/basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl
```

For **training**, the adapter normalizes all valid, nonzero observed XYZ using their own mean and maximum radius, reproduces the recorded 1,024-point measured support, then applies input-only FPS with seed 23 and the source row. GT comes from the full translated, gender-specific SMPL-H fit.

For the **released BEHAVE test**, the evaluator selects 1,000 points directly from the valid saved SS-HMR measurement using seed `23 + source_index` and the same full-observation normalization. It repeats the measurement cyclically when the support is short. Preserve both the source rows and their referenced sensor pickles after preparation. To extract the exact benchmark input for row 0 on a compute node, run the following snippet.

```python
from pathlib import Path
import numpy as np
from repoint.evaluation.behave import load_test_cache, original_sensor_cloud

cache = load_test_cache(Path("data/behave/clean"))
observed, radius_m, center_m, _ = original_sensor_cloud(cache, index=0, seed=23)
np.save("behave_row0.npy", observed)
```

`python run.py infer behave --input behave_row0.npy --output restored_row0.npy --seed 23` runs that input through the standalone sampler. `python run.py test behave` applies the benchmark input selection and evaluation settings over the full split.

## SLOPER4D

Start with the processed SS-HMR SLOPER4D records `ntrain_data.npy` and `ntest_data.npy`. Each saved row has a zero-padded `point_cloud[1024,3]`, `gt_pose[72]`, `gt_shape[10]`, `camLoc[3]` and `gt_joints3d[24,3]`. The adapter preserves the existing record-level split and upstream time fusion. It checks the decoded male SMPL joints against the saved labels. [SLOPER4D dataset](https://github.com/climbingdaily/SLOPER4D) · [SS-HMR preprocessing](https://github.com/suchang-99/SS-HMR#data-processing)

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

## Training cache outputs

The dataset-specific `prepare` commands above write `data/<dataset>/clean/` and `data/<dataset>/bridge/`. The geometry-only `sample-pairs` command writes paired training data to the chosen output directory. The small `paired/` staging descriptor shares clean array files through hard links on the same filesystem. Choose a separate `--output` when changing the point count or assets. Keep upstream inputs accessible for cache provenance and body decoding.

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

## Sampling ablations

Use the same geometry archive and saved split throughout a comparison. The paired cache builder exposes four separate controls.

| What to vary | Option | What stays fixed |
| --- | --- | --- |
| Input sampling | `--input-sampling fps\|random` | Change the selection of measured points. Keep the target vertex IDs, `N` and matching rule. |
| Target sampling | `--target-sampling fps\|random` with `--neutral-smpl` | Select `N` mesh vertex IDs from the same eligible body region on the neutral template with seed 17. Reuse the selected IDs for every record. Keep source sampling and matching fixed. For a custom target set, supply its exact ordered IDs with `--vertex-indices`. |
| Matching | `--matching hungarian\|random_permutation\|sinkhorn_ot` | Keep both endpoint selections and `N` fixed. Hungarian and random permutation pair each sampled target vertex once. Soft Sinkhorn assigns a weighted target barycenter to each input. |
| Point budget | `--num-points N` | Change the input and target point count together. Keep both sampling methods, the matching algorithm, records, splits and training settings fixed. Check checkpoint compatibility with the new `N`. |

Run `sample-pairs` again with the chosen option and a new `--output`. For an input- or target-sampling experiment, copy `configs/behave/bridge.json` alongside the original and update `data.train_path` and `data.train_source_path` to the new arrays. Pass the copy to `python run.py train behave --config <config> --output-dir <run-dir>`. Use the same initialization, seed, optimizer and evaluation protocol when comparing sampling or matching.

## Matching ablations

The following writes the two BEHAVE variants to the paths used by the recorded ablation recipes. Each starts from the same saved geometry as the standard Hungarian command above.

```bash
python run.py sample-pairs behave --input data/behave/geometry \
  --neutral-smpl /models/smpl/SMPL_NEUTRAL.pkl --num-points 1000 \
  --matching random_permutation --output data/behave/bridge-random
python run.py sample-pairs behave --input data/behave/geometry \
  --neutral-smpl /models/smpl/SMPL_NEUTRAL.pkl --num-points 1000 \
  --matching sinkhorn_ot --output data/behave/bridge-sinkhorn
python run.py ablate behave_random_permutation
python run.py ablate behave_sinkhorn_ot
```

If you have the historical BEHAVE `prepare` cache, `prepare-matching` can derive both alternative targets from its standard Hungarian permutation. The other recorded ablations change model grouping, Bridge noise or learning rate and can reuse the standard paired training cache. [Target-matching methods](../repoint/datasets/target_matching.py) · [Recorded experiments](workflows.md#ablations)

The synthetic pretraining data path is documented separately. [Pretraining](pretraining.md)
