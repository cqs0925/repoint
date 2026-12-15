# 从几何数据包生成 repoint 训练点对

每条记录包含采样前的观测点云及同一坐标系的 GT 人体网格，单位为米。`source_xyz.npy` 和 `source_offsets.npy` 存储变长点云，`vertices.npy` 存储每帧 6,890 个顶点，`faces.npy` 是所有帧共用的三角面。

| 数据集 | 训练 / 验证 / 测试 | 观测点数范围 | ZIP 大小（字节） |
| --- | --- | --- | ---: |
| BEHAVE | 22,838 / — / 9,179 | 177–1,024 | 2,757,197,648 |
| SLOPER4D | 22,840 / — / 9,788 | 98–1,024 | 2,508,293,899 |
| M4Human | 74,140 / 5,104 / 19,938 | 30–1,275 | 7,673,239,009 |

三个 ZIP 共 12.05 GiB。[逐文件格式与读取示例](files.zh-CN.md) · [环境和目录布局](reproduce.zh-CN.md)

以 BEHAVE 为例，在仓库根目录运行以下命令。第一行解压已经过 SS-HMR 处理的观测和对应完整网格。第二行开始 repoint 自己的预处理，输出到 `data/behave/bridge/`。SLOPER4D 和 M4Human 使用各自的 ZIP 和数据集名。

```bash
unzip repoint-stage1-behave.zip -d data/behave/geometry
python run.py sample-pairs behave --neutral-smpl /path/to/SMPL_NEUTRAL.pkl
```

## 一条样本如何变成训练点对

1. **读取几何。** 在某个划分中，`source_offsets[i]:source_offsets[i+1]` 指向 `source_xyz.npy` 里第 `i` 条记录的观测点；`vertices.npy[i]` 是同一记录的 6,890 个 GT 顶点。两者均在同一米制坐标系中。BEHAVE 和 SLOPER4D 使用保存的 SS-HMR 观测，M4Human 使用融合和过滤后的雷达观测。
2. **采样输入。** 只用观测计算中心和最大半径，再按该数据集的规则取 `N` 个点。默认使用最远点采样（FPS）。BEHAVE 为复现实验先构造 1,024 点的观测集合；SLOPER4D 的有效点少于 2,000 时会循环使用已测点。默认每端点数为 BEHAVE 1,000、SLOPER4D 2,000、M4Human 500。[观测采样实现](../scripts/prepare/geometry_pairs.py) · [FPS 与重复点处理](../repoint/modules/body_sampling.py)
3. **采样 GT。** 在中性 SMPL 模板上选出 `N` 个顶点编号，默认在主导蒙皮关节为 0–21 的区域做 FPS，种子为 17。每一帧都从其完整 GT 网格取相同编号的顶点。用第 2 步的观测中心和半径，把两端变换到同一归一化坐标系。[模板采样实现](../repoint/modules/body_sampling.py)
4. **做 matching。** 默认逐条样本用 Hungarian 求解一对一分配，使点对的平方距离总和最小。保持输入点顺序，按分配结果重排 GT。训练文件 `<split>_source.npy` 和 `<split>_points.npy` 都是 `float32 [样本数, N, 3]`。一对一模式还保存 `<split>_target_permutations.npy`；推理只需观测点。[匹配与写盘](../scripts/prepare/geometry_pairs.py) · [Hungarian 实现](../repoint/datasets/paired.py)

## 如何做可比的消融

每个对照使用同一几何包、相同划分、相同训练和测试设置。一次只改一项，并用 `--output` 写到新目录。

| 要改变的变量 | 开关 | 含义 |
| --- | --- | --- |
| 输入采样 | `--input-sampling fps` 或 `random` | 保持相同观测、点数和 GT，改变输入点的选取方式 |
| GT 采样 | `--target-sampling fps` 或 `random` | 在相同人体候选区域内选择一组跨帧共享的顶点；也可用 `--vertex-indices FILE.npy` 显式指定编号 |
| 匹配 | `--matching hungarian`、`random_permutation` 或 `sinkhorn_ot` | 保持采样不变，比较一对一最优分配、随机排列或软匹配；软匹配输出加权重心 |
| 点数 | `--num-points N` | 同时改变输入和目标点数，各划分保持同一预算 |

例如，在 BEHAVE 上只改变目标顺序，下面的缓存目录与仓库现有的随机匹配消融配置一致。

```bash
python run.py sample-pairs behave --neutral-smpl /path/to/SMPL_NEUTRAL.pkl \
  --matching random_permutation --output data/behave/bridge-random
python run.py ablate behave_random_permutation
```

自定义实验请让训练配置的 `data.*path` 指向派生点对。训练器从数组读取点数。使用预训练权重时还需要核对初始化的点数策略，例如 BEHAVE 使用 1,000 点的预训练权重。每个训练点对目录的 `metadata.json` 记录点数、采样和匹配设置。`validation.json` 记录校验和。几何 ZIP 可以供所有这些实验共用。[训练配置和已有消融](workflows.md) · [数据包格式与导出命令](data.md)
