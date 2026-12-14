# repoint

[English](README.md)

本仓库提供 UniPoint 的模型、权重使用方法和训练代码，用于从稀疏人体点云恢复干净的身体表面点。Bridge 接收观测 XYZ，经过多步 DDPM 得到恢复点云。需要人体网格或关节时，再用配套 PointNet 回归人体参数，并通过对应的人体模型解码。

## 第一次运行

在仓库根目录使用 Python 3.10。参考环境为 Linux、PyTorch 2.6.0、CUDA 12.6。先装适合本机的 PyTorch，再执行以下命令。仓库自带一帧程序生成的示例点云，这一步只需 BEHAVE 权重，无需下载数据集或人体模型。

```bash
python -m pip install -r requirements.txt
python run.py --help
unzip /path/to/UniPoint-behave.zip
sha256sum -c checkpoints/manifests/behave.SHA256SUMS
python run.py infer behave --input demo/observed.npy --output runs/demo/restored.npy --device cuda
```

输入可以是单帧 `[N,3]` 或批量 `[B,N,3]`，输出统一为 `[B,N,3]`。推理使用训练时的观测坐标系。对原始传感器数据，按对应数据集做过滤、计算观测中心和半径、采样到指定点数；输出乘以该帧观测半径再加回中心，即可恢复到米。单独恢复点云只需要 PyTorch、NumPy 和 Bridge 权重。

如果已按[数据说明](docs/data.md)准备好缓存，可直接用真实测试集的第 0 帧：

```bash
python run.py infer behave --input data/behave/bridge/test_source.npy --index 0 \
  --output runs/behave/example.npy --steps 50
```

BEHAVE 的训练缓存先选 1,024 个观测点，再用 FPS 取 1,000 点。归档人体测试直接从原始记录取 1,000 点；复现表中指标请用 `test behave`。

## 训练和测试

准备数据和评估人体时，原版 SMPL v1.1 的 pickle 文件还需要 Chumpy，请使用 Python 3.10 和依赖清单中的 NumPy。生成合成预训练缓存还需要 Open3D 0.18.0。

```bash
python -m pip install "setuptools<81" wheel
python -m pip install --no-build-isolation chumpy==0.70
```

`python run.py` 是总入口。数据集名为 `behave`、`sloper4d`、`m4human`。在 Slurm 环境中，数据处理、训练、推理和测试命令均通过已分配节点的 `srun` 执行。

| 目的 | 示例命令 |
| --- | --- |
| 查看数据资产和准备参数 | `python run.py prepare behave --help` |
| 使用发布权重跑完整测试 | `python run.py test behave` |
| 只跑一帧，确认环境 | `python run.py test behave --max-samples 1` |
| 对完整测试的恢复点做人体拟合 | `python run.py refine behave --pose-prior /path/to/gmm_08.pkl` |
| 训练 Bridge 和人体回归器 | `python run.py train behave` 和 `python run.py regressor behave` |
| 查看消融配方 | `python run.py ablate --help` |

默认测试读取 `checkpoints/<dataset>/bridge.pt` 和 `regressor.pt`。测试自己训练的模型时应显式传入训练产物，避免误测发布权重：

```bash
python run.py test behave --unipoint-checkpoint runs/behave/train/ema.pt \
  --regressor-checkpoint runs/behave/regressor/final.pt --output-dir runs/behave/test-retrained
```

完整结果写入 `runs/<dataset>/test/summary.json`。其中 `original_input` 是观测点直接回归，`original_50` 是 50 步恢复点云再回归。一帧检查的结果单独保存在 `debug_first_000001/`。消融涵盖分组方式、训练目标匹配、桥噪声和学习率。各配方和参数见[工作流说明](docs/workflows.md)，合成预训练输入见[预训练说明](docs/pretraining.md)。

## 权重与实验结果

每个数据集分包包含配对的 Bridge 和冻结回归器，单独解压即可用于该数据集测试。重新训练 BEHAVE 需要 PT-015 第 85 轮初始化，SLOPER4D 需要 PT-004 的最终 EMA；M4Human 从零训练。完整权重包包含这五个分包中的全部权重。

下表取自对应实验的完整测试记录。误差单位为毫米，箭头前后分别表示恢复点云回归的人体结果，以及再做 500 次点到网格拟合的结果。

| 数据集 | 模型 | 点数 | 测试帧 | MPJPE ↓ | PVE ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| BEHAVE | BH-091 | 1,000 | 9,179 | 58.27 → 45.74 | 73.20 → 57.11 |
| SLOPER4D | S4-062 | 2,000 | 9,788 | 20.41 → 15.62 | 24.70 → 19.45 |
| M4Human | M4-033 | 500 | 19,938 | 97.96 → 97.27 | 123.29 → 122.99 |

M4-033 在全部划分中只使用动作 36–50，采用 S2 跨受试者划分、三帧雷达融合与中心帧步长 2，train/val/test 为 **74,140 / 5,104 / 19,938**。它沿用 300 点协议的帧与划分，点数扩展到 500。

## 从哪里读代码

先看[总入口](run.py)，再看 [Transformer](unipoint/models/transformer.py) 和 [Bridge 的训练目标与采样](unipoint/models/bridge.py)。数据构建在 [scripts/prepare](scripts/prepare)，模型训练在 [training](unipoint/training)，指标和拟合在 [evaluation](unipoint/evaluation)，可复现参数在 [configs](configs)。

原创代码使用 [MIT 许可证](LICENSE)。数据、人体模型资产、训练权重的条款单独处理。详见[第三方说明](THIRD_PARTY.md)。
