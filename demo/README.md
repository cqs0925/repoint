# Quick-start observation

`observed.npy` contains 1,000 normalized XYZ points from a procedurally constructed upright figure. The generator samples the visible halves of ellipsoids, adds deterministic noise and normalizes by the observed centroid and maximum radius. It uses no dataset records or parametric body assets. Use the file to check inference. For evaluation on real measurements, use the dataset commands in the [training and evaluation guide](../docs/workflows.md).

From the repository root, replace the ZIP path below with your BEHAVE weights archive and run one sampling step on CPU. The expected output is a `float32` array of shape `[1, 1000, 3]`. Omit `--steps 1` to use the default 50-step sampler.

```bash
unzip /path/to/behave-weights.zip 'checkpoints/behave/bridge.pt'
python run.py infer behave --input demo/observed.npy --output runs/demo/restored.npy --device cpu --steps 1
```

Rebuild the input with `python demo/make_input.py` from the repository root.

## Rebuild the diffusion viewer

The three sensors observe the same synthetic SMPL pose. Each model receives 3,000 XYZ points. Step 0 is the simulated observation and steps 1–50 are the actual reverse-diffusion states (DDPM, seed 23). The front and side views project the same state with fixed cameras and a shared spatial scale.

| Sensor | Simulated observation | Bridge checkpoint | Training point count |
| --- | --- | --- | ---: |
| Depth camera | One noisy surface return from each of 3,000 occupied depth pixels | BEHAVE | 1,000 |
| LiDAR | One noisy surface return from each of 3,000 occupied scan beams | SLOPER4D | 2,000 |
| mmWave radar | 3,000 noisy XYZ returns over three sweeps across 84 occupied angular cells | M4Human | 500 |

The demo runs inference at 3,000 points. The benchmark errors in the project README use each checkpoint’s original evaluation settings.

From the repository root, provide the neutral SMPL model and place the three trained weights at `checkpoints/{behave,sloper4d,m4human}/bridge.pt`. The renderer uses Pillow with WebP support.

```bash
python -m demo.make_diffusion_demo --smpl /path/to/neutral.pkl \
  --checkpoints checkpoints --output docs/demo
python -m http.server 8000 --directory docs
```

Open [the local viewer](http://localhost:8000/demo/) to select a sensor and scrub both views. The `frames/` directory holds the per-view WebPs and manifest. The `checkpoints/` subdirectory of `docs/demo/` contains the six-panel images displayed in the GitHub README.
