# 在新服务器复现 RePoint

准备两样东西：GitHub 仓库和私有迁移目录 `repoint-reproduction/`。这个目录已经配齐第一阶段数据、评测标签、训练权重和本机使用的人体模型。使用者本人迁移服务器时，整目录复制一次即可。 [迁移包逐文件说明](files.zh-CN.md)

## 1. 传文件，安装环境

在原服务器的迁移目录上一级执行，替换新服务器地址：

```bash
rsync -aP repoint-reproduction/ user@server:/data/repoint-reproduction/
```

在新服务器执行。参考环境是 Linux、Python 3.10.21、PyTorch 2.6.0、CUDA 12.6，评测需要支持 BF16 的 NVIDIA GPU。把 `BUNDLE` 改成实际落盘路径。

```bash
export BUNDLE=/data/repoint-reproduction
(cd "$BUNDLE" && sha256sum -c SHA256SUMS)
git clone https://github.com/cqs0925/repoint.git
cd repoint
git checkout --detach "$(cat "$BUNDLE/SOURCE_COMMIT")"

python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --no-deps torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -m pip install 'setuptools<81' wheel
python -m pip install --no-build-isolation chumpy==0.70
python -m pip check
```

## 2. 用已有权重复算结果

```bash
python run.py reproduce behave --bundle "$BUNDLE" --max-samples 1
python run.py reproduce behave --bundle "$BUNDLE"
```

第一条对一帧执行完整的 50 步采样和 500 步网格细化，检查环境、数据和权重。第二条评测整个测试集。将 `behave` 换成 `sloper4d` 或 `m4human` 即可运行另外两个数据集。在 Slurm 集群上，把数值命令放到计算节点用 `srun` 执行。全量任务可用 `sbatch` 提交，在脚本里激活环境并调用 `srun python run.py reproduce ...`。

全量结果写到 `runs/<dataset>/test/summary.json` 和 `runs/<dataset>/refine/summary.json`。一帧检查各自写进 `debug_first_000001/`。评测使用种子 23、批量 32，结束时会打印下列三个指标相对历史值的差异，单位均为毫米。不同 GPU、驱动与计算库会影响数值末位。

| 数据集 | 测试帧数 | 细化前 MPJPE / PA-MPJPE / PVE | 细化后 MPJPE / PA-MPJPE / PVE |
| --- | ---: | --- | --- |
| BEHAVE · BH-091 | 9,179 | 58.27 / 48.91 / 73.20 | 45.74 / 38.61 / 57.11 |
| SLOPER4D · S4-062 | 9,788 | 20.41 / 16.96 / 24.70 | 15.62 / 13.55 / 19.45 |
| M4Human · M4-033 | 19,938 | 97.96 / 66.48 / 123.29 | 97.27 / 65.99 / 122.99 |

已在隔离的仓库副本中验证三个数据集各自的前 32 个测试样本：与历史全量作业同一批次相比，细化前的恢复点云和逐帧三项指标完全一致。500 步细化后，三项批平均值与历史值的最大差异分别为 0.02211、0.01016 和小于 0.000001 毫米。上表列的是历史全量结果。

## 3. 从第一阶段重新训练

```bash
python run.py reproduce behave --bundle "$BUNDLE" --prepare-training
python run.py train behave
python run.py regressor behave
python run.py test behave --unipoint-checkpoint runs/behave/train/ema.pt \
  --regressor-checkpoint runs/behave/regressor/final.pt --output-dir runs/behave/retrained-test
```

第一条重新对输入点云与 GT 网格采样、归一化并做 Hungarian matching，同时生成回归器训练数据。BEHAVE 和 SLOPER4D 使用包中对应的预训练权重，M4Human 从零开始。M4Human 沿用 P3 动作 36–50、S2 跨受试者、三帧融合、步长 2。第一阶段网格以 float32 保存。距离近乎相同的点可能得到代价等价的不同匹配，加上训练随机性，重新训练的权重与指标可能有差异。采样、点数和 matching 消融可以复用同一份第一阶段数据。[采样与消融](sampling.zh-CN.md)

## 迁移目录里有哪些文件

| 路径 | 用途 |
| --- | --- |
| `stage1/repoint-stage1-<dataset>.zip` | 方法采样前的观测点云、同一坐标系下的完整 GT 网格 |
| `labels/repoint-labels-<dataset>.zip` | 原始人体拟合参数、尺度与划分标识，用于回归和计算原实验的关节、网格指标 |
| `weights/UniPoint-weights.zip` | 三套 Bridge 与回归器、两个预训练父权重、历史全测试集指标 |
| `assets/` | 已授权的人体模型、中性采样模板、拓扑映射和细化用姿态先验 |
| `SOURCE_COMMIT`、`SHA256SUMS` | 配套的代码版本及文件校验和 |

在新服务器保留迁移目录。程序在仓库中解压几何、恢复权重并生成本地缓存，评测直接从迁移目录读取人体模型。单独公开分发各类数据的现状见[文件和来源说明](distribution.md)。
