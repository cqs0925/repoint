# repoint

[English](README.md)

## 1. 简介

repoint 把深度相机、激光雷达或毫米波雷达测得的稀疏人体点云恢复为身体表面点。UniPoint Bridge 输出点云，配套回归器和人体模型可进一步输出网格与关节。统一入口是 `python run.py`。[训练、测试和消融](docs/workflows.md) · [源码 MIT 许可](LICENSE)

**换服务器复现：** 克隆本仓库，复制私有迁移目录 `repoint-reproduction/`，一条命令即可用已有权重复算测试指标。[新服务器复现步骤](docs/reproduce.zh-CN.md) · [数据和模型逐文件说明](docs/files.zh-CN.md)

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

**人体模型。** 从上游拟合参数解码网格时，需要下表中的模型。参考训练配方另用中性 SMPL v1.1 选取目标顶点编号。已经准备好的样本直接保存该帧的网格。[SMPL](https://smpl.is.tue.mpg.de/) · [SMPL-H](https://mano.is.tue.mpg.de/) · [SMPL-X](https://smpl-x.is.tue.mpg.de/)

| 数据或任务 | 需要的文件 |
| --- | --- |
| BEHAVE | 男、女 SMPL-H |
| SLOPER4D | 男性 SMPL v1.1 |
| M4Human | 男、女、中性 SMPL-X，以及 SMPL-X → SMPL 顶点对应矩阵 |
| 可选的网格细化 | 额外提供八分量姿态先验 `gmm_08.pkl` |

**训练权重。** 每个下游数据集有一个约 0.98 GiB 的分包，内含 `bridge.pt` 和 `regressor.pt`。复现 BEHAVE 训练需另用 PT-015 第 85 轮，SLOPER4D 需 PT-004 最终权重，M4Human 从零训练。共 8 个权重，合包 4.89 GiB，尚无公开下载地址。[权重清单与 SHA-256](docs/distribution.md#trained-checkpoints) · [用 BEHAVE 权重运行示例](demo/README.md)

## 4. 数据集与训练预处理

**数据包只保存第一阶段。** BEHAVE 和 SLOPER4D 沿用 SS-HMR 已处理的观测，保留上游的人体筛选、点数限制和相应的时序处理。M4Human 沿用其三帧雷达融合和离群点过滤。每条样本保存 **repoint 采样前的全部有效 XYZ** 和同一坐标系下的**完整 GT 人体网格**（米）。样本索引保留原划分，同一拓扑的三角面只存一次。三份 ZIP 已在本地生成。持有相应数据授权的读者可用 `export-geometry` 自建。

| 数据集 | 训练 / 验证 / 测试样本 | 每条观测的点数 | 完整 GT 网格 | 第一阶段 ZIP |
| --- | --- | ---: | --- | ---: |
| BEHAVE | 22,838 / — / 9,179 | 177–1,024 | SMPL-H，6,890 顶点 | 2.57 GiB |
| SLOPER4D | 22,840 / — / 9,788 | 98–1,024 | SMPL，6,890 顶点 | 2.34 GiB |
| M4Human | 74,140 / 5,104 / 19,938 | 30–1,275 | 中心帧 SMPL-X 映射到 SMPL，6,890 顶点 | 7.15 GiB |

**第二阶段属于 repoint 方法。** 从同一条观测和它的 GT 网格分别取 `N` 个点，两端共用观测中心和半径归一化，再用 Hungarian matching 将目标点按输入顺序排列。默认每端点数为 BEHAVE 1,000、SLOPER4D 2,000、M4Human 500。训练点对由本地命令生成，改变输入采样、GT 采样、点数或 matching 都可以使用同一个第一阶段包。

```bash
unzip repoint-stage1-behave.zip -d data/behave/geometry
python run.py sample-pairs behave --neutral-smpl /path/to/SMPL_NEUTRAL.pkl
```

[第二阶段采样、匹配与消融说明](docs/sampling.zh-CN.md) · [第一阶段格式与导出](docs/data.md) · [采样和匹配代码](scripts/prepare/geometry_pairs.py) · [文件清单、大小与分发许可](docs/distribution.md)
