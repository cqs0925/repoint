# repoint

[English](README.md)

## 1. 简介

repoint 把深度相机、激光雷达或毫米波雷达测得的稀疏人体点云恢复为身体表面点。UniPoint Bridge 输出点云，配套回归器和人体模型可进一步输出网格与关节。统一入口是 `python run.py`。[训练、测试和消融](docs/workflows.md) · [源码 MIT 许可](LICENSE)

## 2. 运行环境

参考环境为 Linux、Python 3.10.21、PyTorch 2.6.0 和 CUDA 12.6。默认 Bridge 训练需要支持 BF16 的 NVIDIA GPU。点云推理也可用 CPU，把下面的 `cu126` 换成 `cpu` 即可。[PyTorch 安装选项](https://pytorch.org/get-started/previous-versions/#v260)

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --no-deps torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p 'test_bridge.py'
```

点云推理只需 PyTorch 和 NumPy 1.23.5。其余核心依赖已在 `requirements.txt` 中固定版本，包括 SciPy、Matplotlib、smplx，以及读取 M4Human 的 LMDB 和 MessagePack。旧版 SMPL pickle 另需 Chumpy 0.70，生成合成数据另需 Open3D 0.18.0。[依赖清单](requirements.txt) · [Chumpy 安装](docs/data.md#runtime-for-body-models) · [Open3D 安装](docs/pretraining.md#inputs)

## 3. 必要文件

**人体模型。** 三套数据预处理都需要中性 SMPL v1.1 来选取固定的表面点。下表列出各任务另需的官方文件。[SMPL](https://smpl.is.tue.mpg.de/) · [SMPL-H](https://mano.is.tue.mpg.de/) · [SMPL-X](https://smpl-x.is.tue.mpg.de/)

| 数据或任务 | 需要的文件 |
| --- | --- |
| BEHAVE | 男、女 SMPL-H |
| SLOPER4D | 男性 SMPL v1.1 |
| M4Human | 男、女、中性 SMPL-X，以及 SMPL-X → SMPL 顶点对应矩阵 |
| 可选的网格细化 | 额外提供八分量姿态先验 `gmm_08.pkl` |

**训练权重。** 每个下游数据集有一个约 0.98 GiB 的分包，内含 `bridge.pt` 和 `regressor.pt`。复现 BEHAVE 训练需另用 PT-015 第 85 轮，SLOPER4D 需 PT-004 最终权重，M4Human 从零训练。共 8 个权重，合包 4.89 GiB，尚无公开下载地址。[权重清单与 SHA-256](docs/distribution.md#trained-checkpoints) · [用 BEHAVE 权重运行示例](demo/README.md)

## 4. 数据集格式、大小与统计

`bridge/<split>_source.npy` 是观测点，`bridge/<split>_points.npy` 是同一坐标系中匹配好的目标点，均为 `float32 [帧数, 点数, 3]`。`clean/` 保存人体训练与评测用的数据。下表统计两个目录的未压缩文件大小；横线表示没有独立验证集。

| 数据集 | 点/帧 | 训练帧 | 验证帧 | 测试帧 | 缓存大小 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BEHAVE | 1,000 | 22,838 | — | 9,179 | 2.17 GiB |
| SLOPER4D | 2,000 | 22,840 | — | 9,788 | 4.45 GiB |
| M4Human | 500 | 74,140 | 5,104 | 19,938 | 4.27 GiB |

M4Human 使用 P3 动作 36–50、S2 跨受试者划分、三帧雷达融合和中心帧步长 2。另有相同划分的 300 点缓存（2.64 GiB），发布权重使用 500 点。可选的 PT-004、PT-015 预训练缓存分别为 124.90、826.88 GiB。

三套下游缓存合计 **10.88 GiB**，只保留配对点云与清单为 **3.28 GiB**。权重体积适合 Hugging Face，公开前需明确权重许可。数据请按上游授权在本地预处理。[下游预处理步骤](docs/data.md) · [预训练数据准备](docs/pretraining.md) · [打包统计与发布评估](docs/distribution.md)
