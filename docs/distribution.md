# Data and checkpoint distribution

The public repository contains preparation code, configurations, split fingerprints and a synthetic point-cloud example. The reference checkpoints and the three downstream geometry datasets are packaged separately. The inventory below documents those packages and the upstream terms for a future data or model release on Hugging Face. Sizes use decimal MB and GB unless marked GiB. [Synthetic example](../demo/README.md) · [Third-party materials](../THIRD_PARTY.md)

## Private server transfer

The owner’s `repoint-reproduction/` directory holds the three Stage 1 ZIPs, three small native-fit label ZIPs (45,092,200 bytes combined), the combined checkpoint ZIP, and the licensed body assets used by the benchmarks. The Git checkout supplies the regeneration and evaluation code. Sampling and matching are performed on the destination machine when preparing training data. [Portable setup and bundle layout](reproduce.md)

## Trained checkpoints

Each downstream ZIP contains `checkpoints/<dataset>/bridge.pt` (epoch 100) and `regressor.pt` (epoch 60). The two pretraining ZIPs each contain one initialization under `checkpoints/pretrain/`. The five ZIPs together contain eight learned checkpoints. They occupy 5,254,548,407 bytes packaged and 5,254,537,686 bytes as extracted checkpoint files.

| Prepared ZIP | Source and role | Bytes | SHA-256 of ZIP |
| --- | --- | ---: | --- |
| `UniPoint-behave.zip` | BH-091, 1,000 points, initialized from PT-015 epoch 85 | 1,052,147,747 | `4cff11fb1749939116776d4ced3d5f6a0630cf840e750c52f4b9fe1015f0b7a7` |
| `UniPoint-sloper4d.zip` | S4-062, 2,000 points, initialized from PT-004 | 1,051,813,375 | `95a86294d12d047e372a38854459aab5b2615b37ebcaa46c8af3842afb61e8ef` |
| `UniPoint-m4human.zip` | M4-033, 500 points, trained from scratch | 1,052,188,019 | `ce80ba9d1a77715dd598ebb1b3951d707f0d57a50c76b978bc2ee86c3fa6cd68` |
| `UniPoint-pt004.zip` | PT-004, 300 points, final EMA at epoch 100, `pt004.pt` | 1,049,189,547 | `7b25572c5a30ca6363030b306d2445caaaef7df785e6a9f7fa456d957c1bd496` |
| `UniPoint-pt015_epoch85.zip` | PT-015, 1,000 points, EMA snapshot at epoch 85, `pt015_epoch85.pt` | 1,049,209,719 | `5df7860513f7089332a580034ad744e911383f90a2f2bc61ce571f93ec836169` |

The alternative combined archive, `UniPoint-weights.zip`, contains the same eight checkpoint files. It is 5,254,559,209 bytes (4.89 GiB), with SHA-256 `d203491b5d77707373f078468895c813d8f67df8757ac8f79940988c9cfe9acd`. All six archive hashes were checked against their manifests. SHA-256 was also recomputed for each of the eight extracted checkpoint files and matched its manifest. The ZIP member CRCs agree across the two layouts.

With a supplied component ZIP and its `SHA256SUMS`, verify the archive, extract it from the repository root, then verify the installed checkpoints. A Linux example for BEHAVE follows.

```bash
sha256sum --ignore-missing -c SHA256SUMS
unzip UniPoint-behave.zip
sha256sum -c checkpoints/manifests/behave.SHA256SUMS
```

For a future model release, host one copy of each checkpoint with its checksum, training-data provenance and explicit weight terms. Review BEHAVE and SLOPER4D together with their respective pretraining sources. M4-033 has no pretraining parent. The project's MIT grant covers its original code. The current checkpoint packages carry no separate redistribution license. [Reference training recipes](workflows.md) · [Third-party materials](../THIRD_PARTY.md)

## Stage 1 · Observations and complete ground-truth meshes

Each prepared Stage 1 dataset contains one observation and one complete, fitted mesh per record, in metres and in the same coordinate frame. BEHAVE and SLOPER4D use the processed SS-HMR observations at the input to repoint. M4Human uses the reference temporal fusion and observation-only filter. The export stores all retained points before repoint's fixed-count sampling. All three datasets use the 6,890-vertex SMPL topology.

The three geometry archives are named `repoint-stage1-behave.zip`, `repoint-stage1-sloper4d.zip` and `repoint-stage1-m4human.zip`. To use the BEHAVE archive, run `unzip repoint-stage1-behave.zip -d data/behave/geometry` from the repository root. Each dataset directory contains `metadata.json`, `faces.npy` and a directory per split. Each split stores the concatenated observed coordinates (`source_xyz.npy`), record offsets (`source_offsets.npy`), complete meshes (`vertices.npy`) and row identities (`records.jsonl`). This geometry can be reused to sample endpoints and compare matching methods without decoding the mesh again. [File format and export command](data.md) · [Geometry exporter](../scripts/prepare/geometry_export.py) · [Pair builder](../scripts/prepare/geometry_pairs.py)

| Dataset | Input at the export boundary | GT for the same observation | Upstream files used by the reference preparation |
| --- | --- | --- | --- |
| BEHAVE | Valid points from one processed SS-HMR depth view, up to 1,024 points | Full translated, gender-specific SMPL-H fit | Two record files (43.03 MB) and 32,017 referenced sensor files (406.36 MB) |
| SLOPER4D | Valid points from one fused SS-HMR LiDAR row, up to 1,024 points after removing zero padding | Full male SMPL fit aligned to this observation | Two SS-HMR record files with embedded observations (832.21 MB) |
| M4Human | The available radar measurements at `t−1, t, t+1`, fused and body-filtered before FPS, using stride two and the P3/S2 splits | Full calibrated SMPL-X fit at `t`, mapped to 6,890 vertices using the complete SMPL-X-to-SMPL map | Four LMDB stores and the split index (about 9.89 GB) covering the upstream collection |

The following counts cover all records in the saved splits. One BEHAVE record is one camera observation. A body seen by several cameras contributes a record for each observed view. One M4Human record corresponds to one retained center frame.

| Dataset | Records | Valid input points per record (min–max) | Total valid input points | Estimated coordinate bytes, full 6,890-vertex GT per record | GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| BEHAVE | 32,017 | 177–1,024 | 32,783,068 | 3,040,562,376 | 2.83 |
| SLOPER4D | 32,628 | 98–1,024 | 24,813,819 | 3,293,214,696 | 3.07 |
| M4Human | 99,182 | 30–1,275 | 56,129,700 | 9,547,480,560 | 8.89 |
| **Total** | **163,827** | **30–1,275** | **113,726,587** | **15,881,257,632** | **14.79** |

The point and record counts were measured. Every complete mesh uses float32 XYZ. The observation uses float32 XYZ for BEHAVE and float64 XYZ for SLOPER4D and M4Human to preserve sampling precision. Coordinate bytes equal `12 × 6,890 × records + bytes_per_observed_point × valid_input_points`, with 12 or 24 bytes per observed point, respectively. Faces, record identifiers, offsets and file headers add storage. [Dataset-specific preparation](data.md) · [Upstream permissions](#upstream-permissions-by-artifact)

The three local ZIPs contain only Stage 1 data. Each archive was read back and the SHA-256 of every member was checked against the exported file. The archives also have the following file-level checksums.

| Local archive | ZIP bytes | Uncompressed file bytes | SHA-256 of ZIP |
| --- | ---: | ---: | --- |
| `repoint-stage1-behave.zip` | 2,757,197,648 | 3,044,247,740 | `ff8c068c386e16272bd3225b97acb56e002e4dc04b006126a4e6bad318954128` |
| `repoint-stage1-sloper4d.zip` | 2,508,293,899 | 3,294,371,329 | `aa222b8f3531fd2e5e5b7a8572fa9c4c65783add43c46f6b5d5467d0a342fa92` |
| `repoint-stage1-m4human.zip` | 7,673,239,009 | 9,557,617,940 | `86c0d0203241d2f84e6168f21a36d5165ad878bc90486f9a3b65bb3d94e51f07` |

Together the three ZIPs occupy 12,938,730,556 bytes (12.05 GiB). Keep `SHA256SUMS` beside the ZIPs and run `sha256sum -c SHA256SUMS` before unpacking.

## Stage 2 · Sampled training caches

To build an experiment from a Stage 1 directory, run `python run.py sample-pairs` with the dataset name, its geometry directory, the neutral template and an output directory. The reference method samples the observed cloud to the selected point budget and selects the same number of target vertices from the fitted body using the recipe's fixed template indices. Express both endpoints in the observed cloud's normalized coordinate frame, then match the target to the input with a one-to-one Hungarian assignment on squared XYZ distance. Only the target rows change order. The pair builder lets you vary input sampling, template vertex sampling, matching, or the point budget independently. Give each variant its own output directory. A matching ablation holds the observations and sampled target vertices fixed. [Controls for sampling and matching](data.md#sampling-ablations) · [BEHAVE matching commands](data.md#matching-ablations)

The reference `clean/` and `bridge/` sizes below measure **derived training and evaluation files**. In `bridge/`, `<split>_source.npy` and `<split>_points.npy` are the sampled source and matched target, both `float32 [records, points, 3]`. The pair columns also include `bridge/metadata.json`. Figures are logical uncompressed **GB**, rounded to three decimals.

| Dataset | Points | Train / validation / test records | Train pair + manifest | All split pairs + manifest | Full clean | Full bridge | Clean + bridge | Unique bytes across both, GB |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BEHAVE | 1,000 | 22,838 / — / 9,179 | 0.548 | 0.768 | 1.037 | 1.293 | 2.330 | 1.678 |
| SLOPER4D | 2,000 | 22,840 / — / 9,788 | 1.096 | 1.566 | 2.126 | 2.648 | 4.774 | 3.431 |
| M4Human | 500 | 74,140 / 5,104 / 19,938 | 0.890 | 1.190 | 2.093 | 2.490 | 4.583 | 3.085 |
| **Three checkpoint configurations** | | | **2.534** | **3.525** | **5.256** | **6.431** | **11.687** | **8.194** |
| M4Human preprocessing variant | 300 | 74,140 / 5,104 / 19,938 | 0.534 | 0.714 | 1.300 | 1.538 | 2.837 | 1.895 |

For the three checkpoint configurations, the train arrays alone occupy 2,534,112,768 bytes. The released Bridge training recipes read 3,304,590,727 bytes of paired data and manifests, including the configured evaluation splits for SLOPER4D and M4Human. The sampled point pairs and manifests for every split occupy 3,524,886,983 bytes (3.28 GiB). The body regressor and benchmark evaluation also use labels, metric-coordinate transforms, source records and licensed body assets. All split pairs and complete clean caches occupy 8.781 GB. The full clean-plus-bridge layout occupies 11,687,136,630 bytes (10.88 GiB), of which 3,493,562,821 bytes are duplicate file contents. [File formats and dataset-specific inputs](data.md)

The BEHAVE random-permutation and Sinkhorn matching ablations each retain 22,838 training and 9,179 test records at 1,000 points. Together with their archived diagnostics, they add 1,025,151,794 unique bytes (0.955 GiB) beyond the standard cache. Both variants can be rebuilt from authorized local pairs. [Matching ablations](data.md#matching-ablations)

**Body evaluation on another machine.** The historical clean metadata contains absolute paths to upstream records and body assets. Zipping those directories alone leaves evaluation looking for files on the machine that prepared them. The private transfer workflow derives fresh caches from the Stage 1 ZIP and numeric labels. Alternatively, rebuild the caches with the upstream preparation commands, or relocate each external reference to the licensed local copy and verify the upstream hashes, split identities and asset hashes. Run one real benchmark frame on the target machine before using a relocated cache for full evaluation. [Portable preparation](data.md) · [Evaluation commands](workflows.md)

**Publishing example frames.** A first-row preview, a short prefix of either split or a normalized source/target pair still carries the underlying person's measurements or fitted geometry. Retain these examples locally under the applicable dataset terms. The repository demo uses independently generated coordinates. For an authorized Stage 1 release, preserve the saved row order, identifiers, metric transforms and split fingerprints so released regressors can verify their inputs. [Demo provenance](../demo/README.md) · [Split fingerprints](../scripts/prepare/reference_splits.json)

## Body-model assets

Standalone point restoration uses the Bridge checkpoint and an observed cloud. Training the Bridge on existing endpoint pairs also works without a body model. Decoding the upstream fits to full meshes uses the corresponding body models. The reference training-pair recipe uses a neutral template to select target vertices. The body regressor and mesh evaluation also use licensed body assets. The sizes refer to the specific source formats used for the reference runs.

| Asset | Size | Used by |
| --- | ---: | --- |
| Neutral SMPL template, 6,890 vertices | 247.19 MB | Fixed sampling indices for all three datasets and synthetic pretraining |
| SMPL+H male and female PKLs | 88.41 MB each | BEHAVE native decoding |
| SMPL male PKL | 247.10 MB | SLOPER4D native decoding |
| SMPL-X male / female / neutral NPZs | 108.75 / 108.79 / 108.75 MB | M4Human native decoding |
| Original SMPL-X-to-SMPL transfer map | 578.02 MB | M4Human projection conversion |
| Optional transfer mask | 71,176 bytes | Records the conversion input where supplied |
| Locally converted projection / metadata | 64,187 / 956 bytes | M4Human sampling and projection provenance |
| SMPLify eight-component pose prior | 839,127 bytes | Optional mesh refinement |

BEHAVE preparation uses 424.01 MB of body assets and SLOPER4D uses 494.29 MB. M4Human uses 573.55 MB after projection conversion, or 1,151,505,128 bytes of source assets when starting with the original transfer. The optional mask adds 71,176 bytes. Across all three datasets and synthetic pretraining, the distinct templates and original transfer total 1,575,425,361 bytes. Adding the pose prior brings this to 1,576,264,488 bytes, or 1,576,335,664 bytes if the optional mask is also retained. Obtain the model files and prior from their providers and generate the numerical projection locally. [Model setup](data.md) · [Official topology-transfer files](https://github.com/vchoutas/smplx/tree/main/transfer_model#data)

## Pretraining caches and large-file hosting

The historical caches use 18,086 AMASS sequences and 600 Human3.6M sequences. Keeping even-numbered original frame IDs **within each sequence** retains 3,561,506 of 7,114,038 AMASS frames and 390,280 of 780,260 Human3.6M frames. Each component covers the same 3,951,786 physical frames, split into 3,568,038 train, 163,791 validation and 219,957 test frames. A stored row contains four views. Each training epoch selects one view per physical frame. PT-015 also selects one of its two components per training frame, while validation and test visit both components. [Pretraining inputs and schedule](pretraining.md)

| Recipe | Stored component rows | Stored views across splits | Effective train / validation / test rows | Uncompressed reference size |
| --- | ---: | ---: | --- | ---: |
| PT-004, 300 points, random XYZ | 3,951,786 | 15,807,144 | 3,568,038 / 163,791 / 219,957 | 134,107,838,371 B |
| PT-015, 1,000 points, random XYZ and pose-array components | 7,903,572 | 31,614,288 | 3,568,038 / 327,582 / 439,914 | 887,855,694,470 B |

Together these caches occupy **1,021,963,532,841 bytes (951.78 GiB)** before transport packaging. The historical AMASS shard alone occupies 400.06 GB in *each* PT-015 component. The public preparation script instead emits a complete memory-mappable NPY per sequence and component. The longest audited sequence has 4,394 retained frames, about 494 MB for one 1,000-point component. Local preparation from authorized motions is the supported route. [Preparation code](../scripts/prepare/pretrain.py)

If permission is obtained to host the caches, use dataset-specific shards and a separate model repository for weights. Hugging Face recommends files below 200 GB, fewer than 100,000 files per repository and fewer than 10,000 entries per folder. The single-file limit is 500 GB. Group the 18,686 sequence shards into subdirectories and arrange storage for the terabyte-scale total. For an exact copy, reassemble byte-split files before loading and verify hashes and metadata timestamps. For native NPY shards, record relative component paths, row offsets, split order and per-shard checksums, then verify the mixed view loader against both components. [Hub storage limits](https://huggingface.co/docs/hub/storage-limits) · [Large-folder uploads](https://huggingface.co/docs/huggingface_hub/guides/upload)

## Upstream permissions by artifact

| Source | What the provider documents | Distribution approach |
| --- | --- | --- |
| BEHAVE | Research use is noncommercial. The license requires prior written permission from Max Planck for reproduction, modification or making data available to third parties. | Link to the provider and the preparation recipe. Obtain written permission covering the intended measured/ground-truth cache or illustrative frames before rehosting. [BEHAVE data license](https://virtualhumans.mpi-inf.mpg.de/behave/license.html) |
| SS-HMR | The authors document how to obtain and process the upstream datasets. These instructions do not establish a separate right to republish the underlying records and sensor points. | Share the adapter and fingerprints. Obtain archived or regenerated records under the upstream dataset terms. [SS-HMR data processing](https://github.com/suchang-99/SS-HMR#data-processing) |
| SLOPER4D | The official README applies CC BY-NC-SA 4.0 to the codebase. It describes participant consent for release of research data. | Use the official data channel. Confirm the scope of any data-specific redistribution grant before uploading LiDAR rows or derived paired endpoints. [SLOPER4D release and license](https://github.com/climbingdaily/SLOPER4D#license) |
| M4Human | The authors publish raw and processed radar downloads. Their ethics statement says volunteers were informed that de-identified data would be public for research. | Link to the authors' downloads. Third-party redistribution of derived radar/fit archives needs a grant covering that use. [Official dataset downloads](https://github.com/FanJunqiao/M4Human#clickrun-step-2-download-datasets) · [Ethics statement, section 1](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Fan_M4Human_A_Large-Scale_CVPR_2026_supplemental.pdf#page=1) |
| AMASS | The terms limit purposes, restrict distribution to third parties and address commercial neural-network training. | Provision locally and check applicable constituent collection terms. Seek permission before mirroring source motion, decoded sequences or synthetic caches made from those sequences. [AMASS license](https://amass.is.tue.mpg.de/license.html) |
| Human3.6M | The academic license is personal and nontransferable and prohibits lending, sublicensing or transferring the dataset. | Use authorized local inputs for PT-004 and PT-015. Seek an appropriate grant to distribute motion-derived rows. [Human3.6M agreement](https://vision.imar.ro/human3.6m/eula.php) |
| SMPL, SMPL+H and SMPL-X | The model parameters are covered by provider-specific licenses. The separate SMPL and SMPL-X CC BY 4.0 Body licenses describe defined generated bodies and exclude shape blendshapes and tools for generating them. | Obtain templates, parameter files and transfer inputs from the respective providers. A body license alone does not establish rights in the benchmark participant data, motion or sensor measurements. [SMPL model](https://smpl.is.tue.mpg.de/modellicense.html) · [SMPL+H / MANO](https://mano.is.tue.mpg.de/license.html) · [SMPL-X model](https://smpl-x.is.tue.mpg.de/modellicense.html) · [SMPL Body](https://smpl.is.tue.mpg.de/bodylicense.html) · [SMPL-X Body](https://smpl-x.is.tue.mpg.de/bodylicense.html) |
| SMPLify | The research license covers its software and associated data, with a personal, nontransferable grant. | Obtain the extra pose prior from SMPLify for refinement. [SMPLify license](https://smplify.is.tue.mpg.de/license.html) |

A Hugging Face gate manages access. The uploader still needs permission to host and distribute the specific files. Published recipes, aggregate counts, checksums and the independent synthetic demo let readers prepare the real caches at the source of their authorized data. [Hugging Face terms](https://huggingface.co/terms-of-service)
