# Repository guide

Run commands from the repository root with [run.py](../run.py). Start with [data preparation](data.md) or [checkpoint evaluation](reproduce.md). For arrays in the transfer bundle and results directories, use the [data and model file reference](files.md).

## Entry points and documentation

| File | Purpose |
| --- | --- |
| [README.md](../README.md) | Project overview, synchronized demo, environment and commands. |
| [run.py](../run.py) | Dispatch preparation, training, inference, evaluation, refinement and visualization. |
| [requirements.txt](../requirements.txt) | Install the pinned Python dependencies. |
| [.gitignore](../.gitignore) | Keep data, trained checkpoints, runs and local environments outside the source repository. |
| [LICENSE](../LICENSE), [THIRD_PARTY.md](../THIRD_PARTY.md) | Source license, third-party notices, references and external asset terms. |
| [data.md](data.md), [files.md](files.md) | Geometry format, sampling and matching, cache contents, and a sample reader. |
| [distribution.md](distribution.md), [reproduce.md](reproduce.md) | Archive contents, sizes and checksums, and how to run the release on a new server. |
| [pretraining.md](pretraining.md), [workflows.md](workflows.md) | Synthetic pretraining, downstream training, testing, fitting and ablations. |
| [demo/README.md](../demo/README.md), [make_input.py](../demo/make_input.py), [observed.npy](../demo/observed.npy) | Run the inference example or regenerate its 1,000-point synthetic observation. |
| [trajectory.py](../demo/trajectory.py), [make_diffusion_demo.py](../demo/make_diffusion_demo.py) | Simulate the three sensors, record each model state and render front and side views against the original SMPL body. |
| [index.html](demo/index.html), [viewer.js](demo/viewer.js), [viewer.css](demo/viewer.css) | Layout, step and playback controls, and styling for the interactive diffusion viewer. |
| [encode_readme_video.py](../demo/encode_readme_video.py), [trajectory.mp4](demo/trajectory.mp4), [checkpoints/](demo/checkpoints/), [preview.gif](demo/preview.gif), [frames/manifest.json](demo/frames/manifest.json), [frames/](demo/frames/) | Scrubbable six-view video, six-panel source images, animated preview and per-view frames indexed by diffusion step. |

## Configuration files

| Files in `configs/` | Purpose |
| --- | --- |
| [BEHAVE](../configs/behave/bridge.json), [SLOPER4D](../configs/sloper4d/bridge.json) and [M4Human](../configs/m4human/bridge.json) `bridge.json` | Training pairs, architecture, noise and optimizer settings for the point restoration model. |
| [BEHAVE](../configs/behave/regressor.json), [SLOPER4D](../configs/sloper4d/regressor.json) and [M4Human](../configs/m4human/regressor.json) `regressor.json` | Training data, point normalization, body models, losses and optimizer settings for the downstream regressor. |
| [behave_fps_voronoi.json](../configs/ablations/behave_fps_voronoi.json) | Group points around FPS centers using Voronoi assignment. |
| [behave_random_permutation.json](../configs/ablations/behave_random_permutation.json), [behave_sinkhorn_ot.json](../configs/ablations/behave_sinkhorn_ot.json) | Train against randomly permuted GT or soft transport targets. |
| [sloper4d_noise_001.json](../configs/ablations/sloper4d_noise_001.json), [m4human_lr_0008.json](../configs/ablations/m4human_lr_0008.json) | Change SLOPER4D Bridge noise or the M4Human learning rate and corresponding schedule. |
| [synthetic_300.json](../configs/pretrain/synthetic_300.json), [synthetic_1000.json](../configs/pretrain/synthetic_1000.json) | Training recipes for the 300-point and 1,000-point synthetic parent models. |
| [random_xyz.json](../configs/pretrain/random_xyz.json), [pose_array.json](../configs/pretrain/pose_array.json) | Configure random-view observation corruption and the pose-dependent sparse lattice for synthetic data. |


## Reproduction and plotting

| File in `scripts/` | Purpose |
| --- | --- |
| [__init__.py](../scripts/__init__.py) | Dataset preparation commands for repoint. |
| [checkpoint_files.py](../scripts/checkpoint_files.py) | Locate the released initialization by role and point count in its ZIP manifest. |
| [reproduce.py](../scripts/reproduce.py) | Reproduce the released checkpoint benchmark from the private transfer bundle. |
| [visualize.py](../scripts/visualize.py) | Save a side-by-side view of one test sample as an image. |

## Data preparation

| File in `scripts/prepare/` | Purpose |
| --- | --- |
| [README.md](../scripts/prepare/README.md) | Commands for exporting geometry and preparing the reference caches. |
| [__init__.py](../scripts/prepare/__init__.py) | Build dataset caches for repoint. |
| [behave.py](../scripts/prepare/behave.py) | Prepare repoint BEHAVE inputs from the saved SS-HMR train/test records. |
| [behave_records.py](../scripts/prepare/behave_records.py) | Read SS-HMR BEHAVE fits and recover full translated SMPL-H meshes. |
| [benchmark.py](../scripts/prepare/benchmark.py) | Rebuild the released regressor/evaluation cache from packaged geometry and fitted-body labels. |
| [benchmark_labels.py](../scripts/prepare/benchmark_labels.py) | Package fitted-body benchmark labels from a trusted original clean cache. |
| [cache.py](../scripts/prepare/cache.py) | Write clean caches and publish verified source-frame Bridge caches. |
| [geometry_export.py](../scripts/prepare/geometry_export.py) | Export metric pre-sampling observations and complete fitted meshes from trusted local assets. |
| [geometry_pairs.py](../scripts/prepare/geometry_pairs.py) | Sample metric observations and complete SMPL meshes into paired Bridge training arrays. |
| [m4human.py](../scripts/prepare/m4human.py) | Prepare temporally fused M4Human P3/S2 radar and center-frame body targets. |
| [m4human_protocol.json](../scripts/prepare/m4human_protocol.json) | M4Human P3 action selection, S2 subject split and official index identity. |
| [matching.py](../scripts/prepare/matching.py) | Build the BEHAVE random-permutation or soft Sinkhorn target ablation. |
| [pretrain.py](../scripts/prepare/pretrain.py) | Build 300- and 1,000-point compact training caches from split, decoded SMPL sequences. |
| [projection.py](../scripts/prepare/projection.py) | Convert a trusted local SMPL-X to SMPL transfer matrix to numeric weights. |
| [radar_records.py](../scripts/prepare/radar_records.py) | Read M4Human's native stores and decode calibrated SMPL-X annotations. |
| [reference_benchmarks.json](../scripts/prepare/reference_benchmarks.json) | Hashes of geometry and labels used by the reference evaluation. |
| [reference_splits.json](../scripts/prepare/reference_splits.json) | Reference split order and identities for checking rebuilt data. |
| [sloper4d.py](../scripts/prepare/sloper4d.py) | Prepare SLOPER4D from the SS-HMR saved split and its male SMPL fits. |
| [source_frame.py](../scripts/prepare/source_frame.py) | Convert fitted points to the measured frame and match each observed row. |
| [split_identity.py](../scripts/prepare/split_identity.py) | Recognize identical benchmark data rebuilt under different file paths. |

## Package interface

| File in `repoint/` | Purpose |
| --- | --- |
| [__init__.py](../repoint/__init__.py) | Expose the point-cloud Transformer, Bridge, configurations and marginal-distribution helpers. |
| [formats.py](../repoint/formats.py) | Read project-namespaced identifiers in checkpoints, caches and saved evaluations. |
| [paths.py](../repoint/paths.py) | Default locations for optional, locally supplied body assets. |

## Data loaders and target matching

| File in `repoint/datasets/` | Purpose |
| --- | --- |
| [__init__.py](../repoint/datasets/__init__.py) | Dataset readers and paired point clouds. |
| [behave.py](../repoint/datasets/behave.py) | Read BEHAVE body fits from the SS-HMR source or portable numeric annotations. |
| [cached_views.py](../repoint/datasets/cached_views.py) | Read one synthetic view per physical frame according to the training epoch. |
| [mixed_cached_views.py](../repoint/datasets/mixed_cached_views.py) | Mix views from two frame-aligned synthetic caches. |
| [native.py](../repoint/datasets/native.py) | Numeric, provenance checked clean/sensor caches for dataset-native bodies. |
| [p2p_matching.py](../repoint/datasets/p2p_matching.py) | Offline greedy P2P matching for the target points. |
| [paired.py](../repoint/datasets/paired.py) | Paired clean/measured endpoints for point-cloud Schrödinger bridges. |
| [points.py](../repoint/datasets/points.py) | Minimal fixed-size point-cloud data loading, without coordinate transforms. |
| [prepared_gt_index.py](../repoint/datasets/prepared_gt_index.py) | Immutable native GT selection; reads JSON and index arrays, never meshes. |
| [sensor_simulation.py](../repoint/datasets/sensor_simulation.py) | Full-mesh visibility followed by synthetic depth/LiDAR/radar augmentation. |
| [target_matching.py](../repoint/datasets/target_matching.py) | Alternative supervised endpoint matching for controlled bridge ablations. |

## Network and body models

| File in `repoint/models/` | Purpose |
| --- | --- |
| [__init__.py](../repoint/models/__init__.py) | Bridge and body-regression models. |
| [bridge.py](../repoint/models/bridge.py) | Paired point-cloud Schrödinger bridge inspired by I2SB. |
| [factory.py](../repoint/models/factory.py) | Construct and restore paired Schrödinger bridge models. |
| [local_body_regressor.py](../repoint/models/local_body_regressor.py) | Local attention encoder and learned iterative pose/shape updates. |
| [native_body.py](../repoint/models/native_body.py) | Dataset-native SMPL/SMPL-X clean-cloud regressors and frozen body decoders. |
| [smplh_regressor.py](../repoint/models/smplh_regressor.py) | A small clean-point-cloud to SMPL-H regressor and differentiable decoder. |
| [transformer.py](../repoint/models/transformer.py) | Predict clean XYZ from point tokens with a time-conditioned Transformer. |

## Sampling, geometry and network components

| File in `repoint/modules/` | Purpose |
| --- | --- |
| [__init__.py](../repoint/modules/__init__.py) | Shared geometry, sampling and network components. |
| [body_fps_observation.py](../repoint/modules/body_fps_observation.py) | Preview candidate-first observations without changing the published cache recipe. |
| [body_regression.py](../repoint/modules/body_regression.py) | Local point neighborhoods and attention for frozen body regression. |
| [body_sampling.py](../repoint/modules/body_sampling.py) | Select fixed target vertex IDs on the neutral template and sample the observation independently. |
| [chamfer.py](../repoint/modules/chamfer.py) | Differentiable, point-count-independent Chamfer distance for body training. |
| [chamfer_fitting.py](../repoint/modules/chamfer_fitting.py) | Optimize predicted pose and shape against the restored cloud with a mesh distance and body priors. |
| [distributed_diagnostics.py](../repoint/modules/distributed_diagnostics.py) | Parallel fixed-noise diagnostics, preserving the original logical batches. |
| [geometry.py](../repoint/modules/geometry.py) | Inference-only coordinate conversion for source-frame bridge endpoints. |
| [gradient_accumulation.py](../repoint/modules/gradient_accumulation.py) | Sample-weighted Bridge microbatches within one atomic global optimizer step. |
| [point_count_pair_storage.py](../repoint/modules/point_count_pair_storage.py) | Store compact multiview training pairs at custom point counts. |
| [point_rope.py](../repoint/modules/point_rope.py) | Continuous-coordinate PointROPE, adapted from LitePT's axial rotation. |
| [pointcloud_degradation.py](../repoint/modules/pointcloud_degradation.py) | Specified offline observation corruption in physical metres. |
| [pose_array_degradation.py](../repoint/modules/pose_array_degradation.py) | Pose-following sparse lattices, independent of the existing sensor recipe. |
| [safeguarded_fitting.py](../repoint/modules/safeguarded_fitting.py) | Trust-region unordered fitting initialized by an archived regressor. |
| [sampling_projection.py](../repoint/modules/sampling_projection.py) | Validated sparse vertex correspondences for a different sampling topology. |
| [sensor_filtering.py](../repoint/modules/sensor_filtering.py) | Neighbor and robust-center filtering on unique measured points in meters. |
| [smpl_gt_sampling.py](../repoint/modules/smpl_gt_sampling.py) | Metric SMPL-topology GT sampling with the existing full-native-mesh frame. |
| [synthetic_pair_storage.py](../repoint/modules/synthetic_pair_storage.py) | Compact, memory-mappable synthetic pairs: one structured array per dataset. |
| [synthetic_sensor_preview.py](../repoint/modules/synthetic_sensor_preview.py) | Metric camera visibility, contiguous occlusion and explicit Gaussian errors. |
| [temporal_points.py](../repoint/modules/temporal_points.py) | Measured radar fusion with explicit frame identity and per-sequence stride. |
| [tokenizers.py](../repoint/modules/tokenizers.py) | Point encoders and decoders for the repoint transformer. |
| [transformer.py](../repoint/modules/transformer.py) | Reusable time embedding, point checks, and conditioned Transformer blocks. |
| [unordered_fitting.py](../repoint/modules/unordered_fitting.py) | Regressor-free articulated fitting for unordered body point sets. |

## Training

| File in `repoint/training/` | Purpose |
| --- | --- |
| [__init__.py](../repoint/training/__init__.py) | Training and checkpoint recovery. |
| [body_regressor.py](../repoint/training/body_regressor.py) | Train a body regressor on clean points using the SMPL-H or native body decoder for the dataset. |
| [bridge.py](../repoint/training/bridge.py) | Train the Bridge, maintain EMA weights and resume saved training state. |
| [distributed.py](../repoint/training/distributed.py) | DDP with deterministic global batches and coordinated single/multi-node I/O. |
| [joint_regressor.py](../repoint/training/joint_regressor.py) | Differentiable train-only body supervision for the Bridge trainer. |
| [native_joint_regressor.py](../repoint/training/native_joint_regressor.py) | Joint body supervision with each dataset's native model and sampling map. |
| [transfer.py](../repoint/training/transfer.py) | Explicit downstream adaptation of the pretrained clean-XYZ Bridge. |

## Inference

| File in `repoint/inference/` | Purpose |
| --- | --- |
| [__init__.py](../repoint/inference/__init__.py) | Restore measured point clouds with a trained Bridge. |
| [bridge.py](../repoint/inference/bridge.py) | Restore an observed point cloud with a trained paired Schrödinger bridge. |

## Evaluation and mesh refinement

| File in `repoint/evaluation/` | Purpose |
| --- | --- |
| [__init__.py](../repoint/evaluation/__init__.py) | Evaluation and mesh refinement. |
| [archived_bridge.py](../repoint/evaluation/archived_bridge.py) | Verify and reuse completed native Bridge predictions for a new frozen regressor. |
| [behave.py](../repoint/evaluation/behave.py) | Evaluate paired BEHAVE bridge restoration through a frozen SMPL-H regressor. |
| [body_metrics.py](../repoint/evaluation/body_metrics.py) | Paired SMPL-H body errors for the normalized BEHAVE evaluation. |
| [cache_identity.py](../repoint/evaluation/cache_identity.py) | Match released regressors to an independently prepared copy of their data. |
| [native.py](../repoint/evaluation/native.py) | Evaluate SLOPER4D or M4Human restoration and body regression using its native body model. |
| [refine.py](../repoint/evaluation/refine.py) | Fit a body to each restored cloud saved by the public test command. |

## Rendering and diagnostics

| File in `repoint/visualization/` | Purpose |
| --- | --- |
| [__init__.py](../repoint/visualization/__init__.py) | Rendering and training summaries. |
| [pointcloud.py](../repoint/visualization/pointcloud.py) | Save a side-by-side point-cloud comparison as a headless PNG. |
| [summary.py](../repoint/visualization/summary.py) | One compact loss curve and full-test metric table, rendered without Torch. |
| [video.py](../repoint/visualization/video.py) | Encode trajectory PNG frames as a verified browser-compatible MP4. |

## Tests

| File in `tests/` | Purpose |
| --- | --- |
| [README.md](../tests/README.md) | Run the test suite from the repository root. |
| [test_behave_stage1.py](../tests/test_behave_stage1.py) | The portable fit labels and ragged observations reproduce the BEHAVE test input. |
| [test_body_metrics.py](../tests/test_body_metrics.py) | Geometry checks for root alignment, physical scale, and proper Procrustes. |
| [test_bridge.py](../tests/test_bridge.py) | Analytic bridge/posterior and CPU backbone integration checks. |
| [test_bridge_integration.py](../tests/test_bridge_integration.py) | Observed-source bridge inference and legacy-checkpoint rejection tests. |
| [test_bridge_training.py](../tests/test_bridge_training.py) | CPU integration checks for bridge training, paired artifacts, and exact resume. |
| [test_endpoint_geometry.py](../tests/test_endpoint_geometry.py) | Physical-scale regressions for shared source-frame endpoint evaluation. |
| [test_entrypoint.py](../tests/test_entrypoint.py) | Keep public commands paired with the released artifacts and runnable recipes. |
| [test_geometry_export.py](../tests/test_geometry_export.py) | Check variable-length observations, full fitted meshes, and row identities during export. |
| [test_geometry_pairs.py](../tests/test_geometry_pairs.py) | Check sampling, coordinate normalization, target matching and training-loader compatibility. |
| [test_point_rope.py](../tests/test_point_rope.py) | Reference equivalence, geometric invariants, and optional backbone integration. |
| [test_reproduce.py](../tests/test_reproduce.py) | Exercise archive installation and full-vs-prefix reference reporting without real weights. |
| [test_target_matching.py](../tests/test_target_matching.py) | Check seeded random permutations and soft Sinkhorn targets. |
| [test_tokenizers.py](../tests/test_tokenizers.py) | Synthetic correctness checks for learned tokenizers and feature propagation. |
