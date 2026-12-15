# Data preparation

From the repository root, use `python run.py export-geometry <dataset> --help` to build a portable dataset of pre-sampling observations and complete fitted meshes. Use `python run.py sample-pairs <dataset> --help` to choose input and GT sampling, a point count and a matching method. This second step writes local Bridge training arrays.

The original `prepare` commands also build the body-regression and evaluation caches for the reference experiments. [Dataset formats and commands](../../docs/data.md) · [中文采样与匹配说明](../../docs/sampling.zh-CN.md)
