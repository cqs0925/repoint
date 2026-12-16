# Diffusion animation

The README animation shows three measured test observations. Each pair of panels shows the same sample from the front and side, with its fitted ground-truth body in gray. Step 0 shows the measured points. Steps 1–50 show the successive states from the corresponding trained model. [Select an exact diffusion step](https://cqs0925.github.io/repoint/demo/?v=metric-v1)

| Sensor | Dataset and test row | Points | Observation |
| --- | --- | ---: | --- |
| Depth camera | BEHAVE 44 | 2,000 | Uniform sampling without replacement from 113,920 person-masked Kinect depth pixels |
| LiDAR | SLOPER4D 6,870 | 1,000 | Farthest-point sampling from 1,024 recorded LiDAR points |
| mmWave radar | M4Human 14,912 | 500 | Distinct radar returns from frames 1–3 of subject 8, action 36 |

All six orthographic views share one metric scale and a common floor line. Each point cloud and its paired mesh use the same camera throughout the 50 steps.

The depth example uses the BH-055 evaluator’s seeded uniform sampling rule on the dense Kinect observation to obtain 2,000 distinct points. The archived benchmark uses the smaller SS-HMR observation for this frame. The final LiDAR and radar states match their archived model predictions point for point.

## Quick-start observation

`observed.npy` contains 1,000 normalized XYZ points from a procedurally constructed upright figure. The generator samples the visible halves of ellipsoids, adds deterministic noise and normalizes by the observed centroid and maximum radius. It uses no dataset records or parametric body assets. Use the file to check inference. For evaluation on real measurements, use the dataset commands in the [training and evaluation guide](../docs/workflows.md).

From the repository root, replace the ZIP path below with your BEHAVE weights archive and run one sampling step on CPU. The expected output is a `float32` array of shape `[1, 1000, 3]`. Omit `--steps 1` to use the default 50-step sampler.

```bash
unzip /path/to/behave-weights.zip 'checkpoints/behave/bridge.pt'
python run.py infer behave --input demo/observed.npy --output runs/demo/restored.npy --device cpu --steps 1
```

Rebuild the input with `python demo/make_input.py` from the repository root.

## Optional synthetic example

To experiment with the effect of sensor geometry on one pose, the simulator generates 3,000 points per sensor from a shared SMPL body and runs 50 diffusion steps. Provide the neutral SMPL model, the three released bridge checkpoints in `checkpoints/{behave,sloper4d,m4human}/bridge.pt`, Pillow with WebP support, and FFmpeg.

```bash
python -m demo.make_diffusion_demo --smpl /path/to/neutral.pkl --checkpoints checkpoints
python -m demo.encode_readme_video
```

Open `runs/synthetic-demo/trajectory.mp4` to view this run. The same directory contains the per-view frames, six-panel images and animated preview.
