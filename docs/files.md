# Data and model file reference

Use this guide to inspect a sample or find the arrays behind an experiment. For the commands that build them, see [data preparation](data.md) and [reproduction](reproduce.md). The [source index](source-files.md) links the implementation.

## Geometry archives

Each `stage1/repoint-stage1-<dataset>.zip` stores observations before repoint sampling and the corresponding full fitted mesh in meters. BEHAVE uses an SS-HMR depth view and a gender-specific SMPL-H fit. SLOPER4D uses SS-HMR LiDAR and male SMPL. M4Human uses filtered three-frame radar and the center frame's SMPL-X fit mapped to SMPL topology. See the [dataset guide](data.md) for preparation and [storage details](distribution.md) for record counts, point ranges and archive sizes.

Let `F` be the number of records in a split and `R` the total number of observed points in it.

| Archive path | Contents and use |
| --- | --- |
| `metadata.json` | Dataset, preprocessing, units, coordinate frame, topology, and per-split sample and point counts. |
| `faces.npy` | Shared triangle indices, `int32 [13776,3]`, indexing each record's vertices from zero. |
| `<split>/records.jsonl` | One JSON object per observation. Use `source_index` to look up its upstream record. BEHAVE also records the sequence, time and camera. M4Human records the subject, action and contributing frames. |
| `<split>/source_xyz.npy` | Concatenated observed XYZ, shaped `[R,3]`. BEHAVE stores float32. SLOPER4D and M4Human store float64. |
| `<split>/source_offsets.npy` | Cumulative boundaries, `int64 [F+1]`. Use adjacent offsets to slice one cloud. |
| `<split>/vertices.npy` | Posed surfaces for point sampling, `float32 [F,6890,3]`, in the observation frame. For M4Human these contain the mapped SMPL-X surface. The [fitted labels](#fitted-labels) reproduce the 10,475-vertex evaluation mesh. |

Read one sample from an extracted BEHAVE archive:

```python
from itertools import islice
from pathlib import Path
import json
import numpy as np

geometry = Path("data/behave/geometry")
split = geometry / "test"
i = 0
xyz = np.load(split / "source_xyz.npy", mmap_mode="r")
offsets = np.load(split / "source_offsets.npy", mmap_mode="r")
observed = xyz[offsets[i]:offsets[i + 1]]
vertices = np.load(split / "vertices.npy", mmap_mode="r")[i]
faces = np.load(geometry / "faces.npy")
with (split / "records.jsonl").open() as stream:
    record = json.loads(next(islice(stream, i, None)))
print(record["source_index"], observed.shape, vertices.shape, faces.shape)
```

For test row 0 the observed clouds have 1,024 points in BEHAVE, 412 in SLOPER4D and 630 in M4Human. Point-to-point correspondence is constructed when the training pairs are sampled.

## Fitted labels

`labels/repoint-labels-<dataset>.zip` supplies native body parameters for regression and evaluation. Filenames are relative to the archive root. All arrays for a split share its row order.

| File | Contents and use |
| --- | --- |
| `descriptor.json` | Lists split lengths, filenames, model type, reference point budget and asset fingerprints. |
| `vertex_indices.npy` | Fixed GT vertex IDs on the common mesh. BEHAVE uses 1,000, SLOPER4D 2,000 and M4Human 500. |
| `<split>_source_indices.npy`, `<split>_records.json` | Upstream row numbers and per-record identities. The M4Human indices address the official `p1/s2` data. |
| `<split>_centers.npy`, `<split>_radii.npy` | Native full-mesh centroid `[F,3]` and maximum radius `[F]` in meters. For M4Human these describe the native 10,475-vertex mesh. |
| `<split>_fits.npz` | BEHAVE SMPL-H. Contains axis-angle `gt_pose [F,156]`, `gt_shape [F,10]`, translation `camLoc [F,3]` and `gender [F]` (male 0, female 1). |
| `<split>_pose.npy`, `<split>_betas.npy`, `<split>_genders.npy` | SLOPER4D and M4Human. Pose is axis-angle with 24 or 55 joints respectively. Each row has ten shape coefficients and a model selector. M4Human uses male 0, female 1 and neutral 2. |
| `<split>_trans.npy` | SLOPER4D fitted translation in meters, converted from its upstream camera-coordinate convention when preparing the data. |
| `<split>_translations.npy`, `<split>_indicators.npy`, `<split>_temporal_window_frame_ids.npy` | M4Human calibrated translation, subject/action/center-frame IDs, and the three source radar frame IDs. An unavailable neighbor is marked `-1`. |

## Checkpoints and body assets

| Path | Used for |
| --- | --- |
| `checkpoints/<dataset>/bridge.pt` | Predict restored surface points from observations. |
| `checkpoints/<dataset>/regressor.pt` | Predict body pose and shape from a point cloud. |
| `checkpoints/pretrain/synthetic_1000.pt`, `synthetic_300.pt` | Initialize BEHAVE from 1,000-point pretraining and SLOPER4D from 300-point pretraining. M4Human trains from scratch. |
| `assets/smpl/basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl` | Neutral SMPL template for selecting fixed target vertices. |
| `assets/smpl/basicmodel_m_lbs_10_207_0_v1.1.0.pkl` | Male SMPL v1.1 decoder for SLOPER4D. |
| `assets/smplh/SMPLH_male.pkl`, `SMPLH_female.pkl` | BEHAVE SMPL-H body decoders. |
| `assets/smplx/SMPLX_MALE.npz`, `SMPLX_FEMALE.npz`, `SMPLX_NEUTRAL.npz` | M4Human SMPL-X body decoders. |
| `assets/transfer/smplx_to_smpl_numeric.npz`, `metadata.json` | Sparse vertex indices and weights mapping SMPL-X to the shared 6,890-vertex topology, with dimensions and checksums. |
| `assets/gmm_08.pkl` | Eight-component SMPLify pose prior used during mesh refinement. |

## Generated training and evaluation caches

`data/<dataset>/bridge/` holds the fixed-size point pairs for Bridge training. Both endpoints use the observed center and radius.

| File | Meaning |
| --- | --- |
| `<split>_source.npy`, `<split>_points.npy` | Normalized observations and their matched GT targets, each `float32 [F,N,3]`. |
| `vertex_indices.npy`, `<split>_target_permutations.npy` | Sampled GT vertex IDs and their order for each observation. For a hard assignment, input point `j` matches mesh vertex `vertex_indices[permutations[i,j]]`. Soft Sinkhorn stores barycentric target coordinates. |
| `<split>_sensor_centers.npy`, `<split>_sensor_radii.npy` | Recover metric points with `xyz_m = normalized * radius + center`. |
| `metadata.json`, `validation.json` | Files and sampling/matching settings, followed by per-split consistency checks and hashes. |

`data/<dataset>/clean/` holds regressor inputs for all requested splits. `benchmark-test/` holds the test-only reconstruction. Both include fitted labels and `metadata.json` tying them to the local geometry and body assets. Here `<split>_points.npy` stores selected GT vertices normalized by the GT body's own center and radius. `<split>_sensor_centers.npy` and `<split>_sensor_radii.npy` retain the observation's scale. SLOPER4D and M4Human also store fixed-size observations in `<split>_sensor_points.npy`. BEHAVE draws its test inputs from the ragged observations with the benchmark seed.

## Run outputs

Paths below are relative to `runs/<dataset>/`.

| File or directory | What to read |
| --- | --- |
| `train/ema.pt`, `regressor/final.pt` | Trained models. `latest.pt` supports resuming, while `config.json`, `status.json` and `metrics.jsonl` record settings, progress and metrics. |
| `test/evaluation_identity.json`, `test/status_bridge.json`, `test/summary.json` | Evaluation identity, progress and aggregate metrics. Check `full_test` and `samples` for test coverage. |
| `test/source_indices.npy`, `test/sensor_centers.npy`, `test/sensor_radii.npy` | Data-row mapping and physical scale for each observation. |
| `test/clean/`, `test/original_input/`, `test/original_50/` | Clean GT, measured inputs and restored points after 50 updates. Conditions store `metrics.json`, `per_sample_metrics.npy` (MPJPE, PA-MPJPE and PVE in mm), `pred_pose6d.npy`, `pred_betas.npy` and `identity.json`. |
| `test/original_50/predicted_points.npy`, `test/original_input/predicted_points.npy` | Normalized restored and measured points. Compare them with `python run.py visualize behave --index 0`, substituting the dataset as needed. |
| `test/metrics_bridge.json`, `test/sensor_input_manifest.json` | BEHAVE's Bridge metrics and input provenance. Individual conditions use `progress.json` for recovery. |
| `refine/identity.json`, `refine/batches/*.npz`, `refine/summary.json` | Refinement inputs and settings, fitted parameters and errors per batch, and mean errors before and after fitting. |

A one-sample check (`--max-samples 1`) writes to `test/debug_first_000001/` and `refine/debug_first_000001/`. Full-run summaries live directly in `test/` and `refine/`.
