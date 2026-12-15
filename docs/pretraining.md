# Prepare pretraining point clouds

The 300-point recipe uses synthetic Random XYZ observations. The 1,000-point recipe alternates Random XYZ and Pose Array observations. Both use the same four-view generation and vertex sampling rules as their released checkpoints. The supplied weights also let you start directly at downstream training.

## Inputs

Prepare your licensed motion data as **posed vertices in meters, in the original source frame**. Each sequence needs one float NumPy array of shape `[F,6890,3]` in standard SMPL vertex order and one `[F,3]` array with the global root orientation in axis-angle radians. SMPL-H shares this vertex topology. Convert SMPL-X meshes to the same topology before running this command. The original pipeline used a fixed SMPL-X → SMPL vertex correspondence. Preserve sequence IDs, frame IDs and coordinate conventions when reproducing previously generated observations.

Supply a trusted neutral **SMPL** model pickle with `v_template`, `f`, `weights` and `J_regressor`. The generator computes body joints using the neutral joint regressor on each posed mesh. Root rotations set the body-facing direction for the virtual sensor. The historical environment used Open3D 0.18.0 for CPU triangle ray casting. Install it for this stage from the repository root with `python -m pip install -c requirements.txt open3d==0.18.0` to keep NumPy and SciPy at the reference versions. Some older body-model pickles also need the Python packages used to serialize them.

Create a JSON manifest. Paths are relative to that file. Each record describes a whole sequence, which belongs to a single split.

```json
{
  "sequences": [
    {"sequence_id":"walk01","group_id":"subject_A","split":"train","vertices":"walk01/vertices.npy","root_orient":"walk01/root_orient.npy"},
    {"sequence_id":"walk02","group_id":"subject_B","split":"val","vertices":"walk02/vertices.npy","root_orient":"walk02/root_orient.npy"},
    {"sequence_id":"walk03","group_id":"subject_C","split":"test","vertices":"walk03/vertices.npy","root_orient":"walk03/root_orient.npy","frame_ids":"walk03/frame_ids.npy"}
  ]
}
```

The order of this list determines the frame order within each split. Keep every subject or source group in its assigned split. Use the same `group_id` for all sequences from a protected group. The builder uses your assignments. To replicate the released checkpoints, use the original AMASS/H36M inputs and splits. The historical numbers below can help you audit your data. New sequences and split assignments produce a new pretraining corpus.

Frame IDs default to `0 … F-1`. Supply a strictly increasing integer `[F]` array under `frame_ids` when numbering differs. The generator selects **even original frame IDs**. For previously subsampled input, supply the original IDs to preserve the stride. 1,000-point pretraining needs an even number of selected training frames for its exact 50/50 schedule.

## Build a cache

From the repository root, run:

```bash
python run.py prepare-pretrain synthetic_300 --manifest /data/motion/sequences.json --neutral-smpl /data/models/neutral.pkl --workers 4
python run.py prepare-pretrain synthetic_1000 --manifest /data/motion/sequences.json --neutral-smpl /data/models/neutral.pkl --workers 4
```

The defaults write `data/pretrain/synthetic_300/metadata.json` and `data/pretrain/synthetic_1000/metadata.json`, where the training recipes look. Use `--output DIR` to select another destination. On Slurm, prefix each command with `srun` inside a compute allocation. Workers generate separate sequences. Limit `OMP_NUM_THREADS` and `OPENBLAS_NUM_THREADS` to one per worker to avoid CPU oversubscription. Rerunning the same command reuses completed sequences from the adjacent working directory. A completed cache is verified before reuse. Its `scope: full` field covers the sequences in your manifest. The archived dataset counts below describe the original corpus. Use a new output directory when changing inputs. The compact arrays are large; 1,000-point pretraining stores four views for each of two components per retained frame.

## What each recipe constructs

1. Use seeded farthest-point sampling on neutral SMPL vertices whose dominant skinning joint lies between 0 and 21. The same nested sequence of **2048 candidate IDs** applies to every pose. The first 300 or 1000 IDs define the clean body target.
2. For Random XYZ, ray cast against the full posed mesh, intersect visibility with the candidate set and generate a noisy, optionally occluded observation. Select 300 measured rows without replacement. For Pose Array, generate a local 3D lattice around torso and limb segments, retain 300–500 synthetic observations, and select the 300-row prefix.
3. For 1,000-point pretraining, preserve the original 300 selected rows and continue with a deterministic permutation of remaining observations. If fewer than 1000 are available, cycle through that observed ordering. Reuse the 300-point observation's center and radius for both endpoints, and solve a new 1000-by-1000 squared-distance Hungarian assignment. The Pose Array extension uses the same float32 raw-point precision as the archived sidecar.
4. The loader selects a cached training view using the frame index and epoch. 1,000-point pretraining alternates degradation per frame and epoch, visiting all eight observations over eight epochs. Validation and test enumerate both components at view zero.

| Recipe | Train examples per epoch | Validation examples | Test examples |
| --- | ---: | ---: | ---: |
| 300-point pretraining | 3,568,038 | 163,791 | 219,957 |
| 1,000-point pretraining | 3,568,038 | 327,582 | 439,914 |

The checkpoint used to initialize BEHAVE is the 1,000-point pretraining EMA from step 226,000 at epoch counter 85. SLOPER4D uses the final 300-point pretraining EMA at step 265,500. See [training workflows](workflows.md) for downstream recipes.
