# repoint

[English](README.md)

## 1. 简介

repoint 从深度相机、激光雷达或毫米波雷达采集的稀疏点云中恢复人体表面点，再用人体回归器从恢复的点云估计网格和关节。

## 2. 运行环境

在配有 BF16 NVIDIA GPU 的 Linux 环境（Python 3.10、CUDA 12.6）中运行 `python -m pip install -r requirements.txt`，即可安装 PyTorch 2.6 和核心依赖。读取旧版 SMPL 文件需另装 Chumpy，生成合成预训练数据时需另装 Open3D。

## 3. 人体模型与权重

请到对应人体模型的官网下载模型文件。下表是每个数据集配套权重（`bridge.pt` 和 `regressor.pt`）在完整测试集上的误差，单位为毫米。

| 数据集 | 评测使用的 GT 人体模型 | MPJPE / PA-MPJPE / PVE | 细化后（顺序相同） |
| --- | --- | --- | --- |
| BEHAVE | SMPL-H（男、女） | 58.27 / 48.91 / 73.20 | 45.74 / 38.61 / 57.11 |
| SLOPER4D | SMPL v1.1（男） | 20.41 / 16.96 / 24.70 | 15.62 / 13.55 / 19.45 |
| M4Human | 原生 SMPL-X（男、女、中性） | 97.96 / 66.48 / 123.29 | 97.27 / 65.99 / 122.99 |

## 4. 数据与运行

每条样本由观测点云和对应的 GT 人体网格组成。文件格式、数据集统计、采样与匹配方法见[数据预处理说明](docs/sampling.zh-CN.md)。

下面以 BEHAVE 为例，其他数据集将 `behave` 换为 `sloper4d` 或 `m4human`。`/data/repoint-reproduction` 换成本机存放数据、标签、人体模型和权重的目录。

```bash
# 用配套权重评测完整测试集。
python run.py reproduce behave --bundle /data/repoint-reproduction

# 对比观测点云和恢复点云，保存为 runs/behave/points.png。
python run.py visualize behave
```

如需自行训练，运行以下命令。

```bash
# 对观测点云和 GT 网格分别采样，再匹配成训练点对。
python run.py reproduce behave --bundle /data/repoint-reproduction --prepare-training

# 训练点云恢复模型。
python run.py train behave

# 训练人体回归器。
python run.py regressor behave
```
