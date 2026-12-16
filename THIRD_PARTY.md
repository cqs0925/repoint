# Attribution and external assets

The continuous-coordinate rotary embedding adapts the LitePT implementation by the Photogrammetry and Remote Sensing Lab. Its MIT notice is retained in [point_rope.py](repoint/modules/point_rope.py).

The Brownian bridge adapts the paired diffusion formulation of Liu et al. to clean XYZ prediction. [I²SB paper](https://proceedings.mlr.press/v202/liu23ai.html)

repoint's original source code is distributed under the [MIT License](LICENSE). Dataset records, fitted body parameters, SMPL-family model files and topology transfer assets are obtained separately under their providers’ terms. The MIT grant here covers the source code. The weight archives document checkpoint provenance and do not specify a separate redistribution license. See the [data guide](docs/data.md) for the required inputs.

## Diffusion animation

The animation shows measured point clouds from BEHAVE, SLOPER4D and M4Human. Each sample is paired with its fitted ground-truth body, rendered in gray. The SMPL family of body models is courtesy of the Max Planck Institute for Intelligent Systems, © Max Planck Society. The dataset and body model providers retain their respective rights. [Animation samples](demo/README.md) · [Dataset sources](docs/data.md) · [Loper et al., *SMPL: A Skinned Multi-Person Linear Model* (2015)](https://smpl.is.tuebingen.mpg.de/)

The optional synthetic example renders a posed SMPL-Body with simulated sensor observations. The SMPL-Body rendering in that example is licensed under CC BY 4.0. [SMPL-Body license](https://smpl.is.tuebingen.mpg.de/license.html) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
