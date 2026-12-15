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

**人体模型。** 从上游拟合参数解码网格时，需要下表中的模型。参考训练配方另用中性 SMPL v1.1 选取目标顶点编号。已经准备好的样本直接保存该帧的网格。[SMPL](https://smpl.is.tue.mpg.de/) · [SMPL-H](https://mano.is.tue.mpg.de/) · [SMPL-X](https://smpl-x.is.tue.mpg.de/)

| 数据或任务 | 需要的文件 |
| --- | --- |
| BEHAVE | 男、女 SMPL-H |
| SLOPER4D | 男性 SMPL v1.1 |
| M4Human | 男、女、中性 SMPL-X，以及 SMPL-X → SMPL 顶点对应矩阵 |
| 可选的网格细化 | 额外提供八分量姿态先验 `gmm_08.pkl` |

**训练权重。** 每个下游数据集有一个约 0.98 GiB 的分包，内含 `bridge.pt` 和 `regressor.pt`。复现 BEHAVE 训练需另用 PT-015 第 85 轮，SLOPER4D 需 PT-004 最终权重，M4Human 从零训练。共 8 个权重，合包 4.89 GiB，尚无公开下载地址。[权重清单与 SHA-256](docs/distribution.md#trained-checkpoints) · [用 BEHAVE 权重运行示例](demo/README.md)

## 4. 数据集格式、大小与统计

**第一阶段：准备数据集。** 一条样本包含一份固定点数采样前的人体观测点云 `[Mᵢ, 3]`，以及对应的完整 GT 人体网格（有序顶点和三角面）。两者在同一坐标系中，以米为单位。雷达多帧输入对应中心帧的 GT。每条记录保留样本编号和划分，同一拓扑的三角面只需存一份。

| 数据集 | 训练 / 验证 / 测试样本 | 每条观测的有效点数 | 完整 GT 网格 | XYZ 预计大小 |
| --- | --- | ---: | --- | ---: |
| BEHAVE | 22,838 / — / 9,179 | 177–1,024 | SMPL-H，6,890 顶点 | 2.83 GiB |
| SLOPER4D | 22,840 / — / 9,788 | 98–1,024 | SMPL，6,890 顶点 | 2.79 GiB |
| M4Human | 74,140 / 5,104 / 19,938 | 30–1,275 | SMPL-X 映射到 SMPL 的 6,890 顶点 | 8.26 GiB |

表中点数统计在 **repoint 采样前**。BEHAVE 和 SLOPER4D 的历史 SS-HMR 输入在上游已限制为最多 1,024 点。BEHAVE 按相机视角计样本。M4Human 使用 P3/S2、三帧雷达窗口和中心帧步长 2。按每条观测保存一次完整的 6,890 顶点网格，163,827 条样本的未压缩 float32 XYZ 共约 **13.89 GiB**，另计面片和元数据。这是导出估算，目前没有这三套数据的完整成对 ZIP。若 M4Human 保留原生 10,475 顶点，三套合计约 **17.86 GiB**。

**第二阶段：为训练采样和匹配。** 分别从观测点云和 GT 网格取 `N` 个点（BEHAVE 1,000、SLOPER4D 2,000、M4Human 500）。两端都用观测点云的中心和半径归一化，再做 Hungarian 一对一匹配，按输入点顺序排列目标点。训练读取这两组 `[N, 3]` 数组，推理只需观测点。此前统计的 **3.28 GiB** 是各划分采样并匹配后的点对和清单。[预处理命令与上游文件](docs/data.md) · [打包统计与分发许可](docs/distribution.md) · [合成预训练](docs/pretraining.md)
