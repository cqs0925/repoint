# Quick-start observation

`observed.npy` contains 1,000 normalized XYZ points from a procedurally constructed upright figure. The generator samples the visible halves of ellipsoids, adds deterministic noise and normalizes by the observed centroid and maximum radius. It uses no dataset records or parametric body assets. Use the file to check inference. For evaluation on real measurements, use the dataset commands in the [training and evaluation guide](../docs/workflows.md).

From the repository root, replace the ZIP path below with your BEHAVE weights archive and run one sampling step on CPU. The expected output is a `float32` array of shape `[1, 1000, 3]`. Omit `--steps 1` to use the default 50-step sampler.

```bash
unzip /path/to/behave-weights.zip 'checkpoints/behave/bridge.pt'
python run.py infer behave --input demo/observed.npy --output runs/demo/restored.npy --device cpu --steps 1
```

Rebuild the input with `python demo/make_input.py` from the repository root.

## Rebuild the diffusion viewer

The viewer uses a depth observation simulated from an original SMPL pose. Its 51 frames show that observation, followed by each update of the released BEHAVE Bridge with seed 23. The model and mesh share one normalization and camera view. The renderer uses Pillow with WebP support.

From the repository root, supply your neutral SMPL model and the trained checkpoint.

```bash
python -m demo.make_diffusion_demo --smpl /path/to/neutral.pkl \
  --checkpoint checkpoints/behave/bridge.pt --output docs/demo
python -m http.server 8000 --directory docs
```

Open [the local viewer](http://localhost:8000/demo/) to scrub through the generated frames.
