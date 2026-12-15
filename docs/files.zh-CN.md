# RePoint 数据与模型文件手册

**想读一条训练样本，打开 `stage1/`。** 一条样本由观测点云和同一时刻的 GT 人体网格组成。**想用现成权重复算关节和网格误差**，运行 `python run.py reproduce <dataset> --bundle "$BUNDLE"`，程序会同时读取 `stage1/`、`labels/`、`weights/` 和 `assets/`。[新服务器复现步骤](reproduce.zh-CN.md) · [源代码逐文件索引](source-files.zh-CN.md)

## 迁移目录的入口

下文以 `repoint-reproduction/` 为根目录。`<dataset>` 取 `behave`、`sloper4d` 或 `m4human`。

| 文件或文件夹 | 什么时候打开 |
| --- | --- |
| `START-HERE.txt` | 第一次复制到新服务器后打开。里面有与这批文件配套的安装和运行说明。 |
| `FILES.zh-CN.md` | 本手册的随包副本。离线可查各个文件的内容和用途。 |
| `SOURCE_COMMIT` | 存放配套 Git 提交号。根据复现说明执行 `git checkout`，就能选中同一版本的代码。 |
| `SHA256SUMS` | 整个迁移目录的文件校验清单。在目录内运行 `sha256sum -c SHA256SUMS`，检查迁移后文件是否完整。 |
| `stage1/` | 三个数据集的观测点云与对应人体网格。可直接读取，也可重新采样生成新的实验数据。 |
| `labels/` | 三个数据集的原生人体拟合参数、尺度和行号对照，供回归器训练及基准评测使用。 |
| `weights/` | 已训练好的 Bridge、回归器及下游训练使用的预训练权重。 |
| `assets/` | 解码人体用的 SMPL 系列模型、拓扑映射，以及网格细化时用的姿态先验。 |

**单独迁移第一阶段数据时**，三个 ZIP 旁边的 `SHA256SUMS` 只列这三个 ZIP。在该目录执行同样的校验命令即可。私有 Hugging Face 数据集采用 `stage1/` 布局。整套复现还需迁移目录中的标签、权重和人体模型。

## `stage1/` 中的三个数据文件

| 压缩包 | 每条观测从哪里来 | 划分及记录数 | 观测点数范围 |
| --- | --- | --- | ---: |
| `repoint-stage1-behave.zip` | SS-HMR 保留的单个深度相机视角。对应的人体是该观测的 SMPL-H 拟合 | train 22,838 / test 9,179 | 177–1,024 |
| `repoint-stage1-sloper4d.zip` | SS-HMR 已处理的激光雷达观测，已去掉零填充。对应男性 SMPL 拟合 | train 22,840 / test 9,788 | 98–1,024 |
| `repoint-stage1-m4human.zip` | 已融合相邻三帧并过滤离群点的毫米波雷达观测。GT 为中心帧 SMPL-X 映射到 SMPL 拓扑的完整网格 | train 74,140 / val 5,104 / test 19,938 | 30–1,275 |

三个 ZIP 共 12.05 GiB。ZIP 内的 `train/` 用于训练，`test/` 是留出的测试样本。M4Human 另有 `val/` 验证划分。每个划分的四种文件及其用法相同。以下 `F` 为该划分的样本数，`R` 为该划分的观测点总数，`i` 为从 0 开始的样本行号。

| ZIP 内路径 | 实际内容 | 怎么用 |
| --- | --- | --- |
| `metadata.json` | 数据集名称、单位、坐标系、拓扑、观测预处理说明，各划分的样本数及点数统计 | 第一次打开包时先读它，确认数据集、划分和单位。坐标以米为单位。 |
| `faces.npy` | `int32 [13776, 3]`，每行是一个三角面的三个顶点编号，从 0 开始 | 三个编号连接 `vertices.npy[i]` 中的三个顶点。一个包中的所有样本共用这份三角面表。 |
| `<split>/records.jsonl` | 每行一个 JSON 对象，与其他文件的样本行一一对应 | 查 `source_index` 追溯上游记录。BEHAVE 还记录序列、时间戳和视角。M4Human 记录受试者、动作、中心帧和实际融合的帧号。SLOPER4D 用上游行号。 |
| `<split>/source_xyz.npy` | `[R, 3]`，把所有样本的有效观测 XYZ 依次连接。BEHAVE 用 float32，另外两套用 float64 | 与 `source_offsets.npy` 一起读取第 `i` 条完整观测，是 RePoint 输入采样的起点。 |
| `<split>/source_offsets.npy` | `int64 [F+1]`，每条观测在 `source_xyz.npy` 中的起止位置 | 第 `i` 条观测取 `xyz[offsets[i]:offsets[i+1]]`，两位置之差就是它的实际点数。 |
| `<split>/vertices.npy` | `float32 [F, 6890, 3]`，每条记录的完整 GT 人体顶点，和观测在同一坐标系 | `vertices[i]` 与第 `i` 条观测配对。配合 `faces.npy` 可绘制网格，按选定的顶点编号取行则得到第二阶段的 GT 采样点。 |

### 实际读取一条样本

在代码仓库根目录执行以下示例。已运行过 `reproduce behave` 时，直接使用解压好的 `data/behave/geometry/`。首次手动查看时运行：

```bash
unzip "$BUNDLE/stage1/repoint-stage1-behave.zip" -d data/behave/geometry
```

```python
from itertools import islice
from pathlib import Path
import json
import numpy as np

geometry = Path("data/behave/geometry")
split = geometry / "test"
i = 0
xyz = np.load(split / "source_xyz.npy", mmap_mode="r")
offsets = np.load(split / "source_offsets.npy", mmap_mode="r")
vertices = np.load(split / "vertices.npy", mmap_mode="r")

observed = xyz[offsets[i]:offsets[i + 1]]       # 本条的输入点云，米
gt_vertices = vertices[i]                       # 与这条观测配对的完整 GT
faces = np.load(geometry / "faces.npy")         # 三角面连接关系
with (split / "records.jsonl").open() as f:
    record = json.loads(next(islice(f, i, None)))

print(record["source_index"], observed.shape, gt_vertices.shape, faces.shape)
```

三个真实测试集第 0 条观测分别有 **1,024、412、630** 个点（BEHAVE、SLOPER4D、M4Human）。三者的 `gt_vertices.shape` 都是 `(6890, 3)`，`faces.shape` 都是 `(13776, 3)`。观测点与网格顶点在样本层面配对。点与点的对应关系留到第二阶段，由采样和 matching 决定。

## `labels/` 中的回归和评测标注

`repoint-labels-behave.zip` 对应 BEHAVE 的 SMPL-H，`repoint-labels-sloper4d.zip` 对应 SLOPER4D 的 SMPL，`repoint-labels-m4human.zip` 对应 M4Human 的原生 SMPL-X。Bridge 的点对可以直接从第一阶段几何生成。要训练人体参数回归器或复算关节和网格误差，`python run.py reproduce` 会读取同一数据集的标签包，并按样本顺序与几何配对。

这些 ZIP 的文件都在压缩包顶层。下表中的 `<split>` 在 BEHAVE、SLOPER4D 分别取 `train`、`test`，在 M4Human 还可取 `val`。例如 `test_centers.npy[i]` 就是测试集第 `i` 个 GT 人体的中心。设 `F` 为该划分的记录数。

| ZIP 内文件 | 适用数据集 | 内容与用途 |
| --- | --- | --- |
| `descriptor.json` | 全部 | 标签包的入口。列出数据集、每个划分的记录数和文件名、参考点数、人体模型类型和资产指纹。加载器据此核对本机模型和数据版本。 |
| `vertex_indices.npy` | 全部 | 一维整数数组，每个元素是公共 6,890 顶点网格上的顶点编号。所有帧复用同一顺序，从完整网格读取已发布回归器所需的 GT 点。BEHAVE、SLOPER4D、M4Human 分别为 1,000、2,000、500 个编号。 |
| `<split>_source_indices.npy` | 全部 | `[F]`，每一行在上游划分中的记录索引。按同一划分、同一行读取，和第一阶段 `records.jsonl` 的 `source_index` 核对。M4Human 这里指向官方 `p1/s2` 原索引。 |
| `<split>_records.json` | 全部 | 逐行的身份对照表。需要追溯一条记录时用它查 `cache_index`、`source_index` 和数据集特有的来源信息。 |
| `<split>_centers.npy` | 全部 | `[F,3]`，每个原生 GT 人体完整网格的顶点均值，单位为米。减去这个中心即可把 GT 点移到人体自身坐标系。 |
| `<split>_radii.npy` | 全部 | `[F]`，每个原生 GT 人体的顶点到其中心的最大距离，单位为米。干净点云缓存中的 GT 坐标为 `(顶点 − 中心) / 半径`，回归器读取后再按训练配置归一化。M4Human 的中心和半径取自 10,475 顶点的原生 SMPL-X 人体，选点使用映射后的 6,890 顶点网格。 |
| `<split>_fits.npz` | BEHAVE | 每行的 SMPL-H 拟合。内部 `gt_pose` 为 `[F,156]`，表示 52 个关节的轴角，`gt_shape` 为 `[F,10]`，表示体型系数。`camLoc` 为 `[F,3]`，表示拟合的平移（米）。`gender` 为 `[F]`，选择男模型（0）或女模型（1）。 |
| `<split>_pose.npy` | SLOPER4D、M4Human | 每帧每关节的轴角旋转。SLOPER4D 为 `[F,24,3]`，M4Human 为 `[F,55,3]`。M4Human 的手部使用对应模型的均值，下颌和眼部使用零旋转。 |
| `<split>_betas.npy` | SLOPER4D、M4Human | `[F,10]`，每帧的 10 个体型系数。配合姿态和对应模型解码 GT 人体。 |
| `<split>_genders.npy` | SLOPER4D、M4Human | `[F]`，选择人体模型。SLOPER4D 使用男性 SMPL。M4Human 的模型编码为男性 0、女性 1、中性 2。 |
| `<split>_trans.npy` | SLOPER4D | `[F,3]`，上游拟合的 `camLoc` 平移，单位为米。准备数据时按 SLOPER4D 的轴向约定转换，与观测对齐。 |
| `<split>_translations.npy` | M4Human | `[F,3]`，完成标定后的 GT 人体平移，单位为米，用于把中心帧人体放到与雷达对应的位置。 |
| `<split>_indicators.npy` | M4Human | `[F,3]`，三列依次为受试者编号、动作编号、中心帧编号。用它定位样本并核对 P3/S2 划分。 |
| `<split>_temporal_window_frame_ids.npy` | M4Human | `[F,3]`，记录本条雷达观测在 `t−1、t、t+1` 三个位置实际用到的帧号。缺失的邻帧记为 `-1`，GT 取中心帧。 |

## `weights/` 中训练好的网络

这个目录只有 `UniPoint-weights.zip`（4.89 GiB）。运行 `python run.py reproduce <dataset> --bundle "$BUNDLE"` 时，程序会从中取出所选数据集的权重，校验后放到代码仓库的 `checkpoints/` 中。下表的路径都相对于 ZIP 内的 `checkpoints/`。

| ZIP 内文件 | 什么时候用、做什么 |
| --- | --- |
| `behave/bridge.pt`、`behave/regressor.pt` | BEHAVE 的 BH-091 实验。前者把 1,000 个观测点恢复为人体表面点，后者从点云估计人体姿态和体型，再由 SMPL-H 生成人体网格。 |
| `sloper4d/bridge.pt`、`sloper4d/regressor.pt` | SLOPER4D 的 S4-062 实验。前者处理 2,000 点输入，后者预测供 SMPL 解码的姿态和体型。 |
| `m4human/bridge.pt`、`m4human/regressor.pt` | M4Human 的 M4-033 实验。前者处理 500 点输入，后者预测供 SMPL-X 解码的姿态和体型。 |
| `pretrain/pt004.pt` | PT-004 最终的指数移动平均（EMA）权重，重新训练 SLOPER4D Bridge 时用作起点。 |
| `pretrain/pt015_epoch85.pt` | PT-015 第 85 轮的 EMA 权重，重新训练 BEHAVE Bridge 时用作起点。M4Human 的参考 Bridge 从零训练。 |
| `MANIFEST.json` | 机器可读的总清单。复现入口从中读取权重的 SHA-256、实验编号和历史全测试集指标，用来校验权重和比较结果。 |
| `README.md` | 给人看的权重说明，列出每组模型的实验来源、用途和手动校验命令。 |
| `SHA256SUMS` | 八个 `.pt` 的文件校验和。手动完整解压后，在代码仓库根目录运行 `sha256sum -c checkpoints/SHA256SUMS`。 |
| `manifests/behave.json`、`manifests/sloper4d.json`、`manifests/m4human.json` | 每个下游数据集的权重清单，各自记录 Bridge 与回归器的来源、哈希和该实验的历史全测试集结果。 |
| `manifests/pt004.json`、`manifests/pt015_epoch85.json` | 两个预训练起点各自的来源、训练进度和文件哈希。 |
| `manifests/behave.SHA256SUMS`、`manifests/sloper4d.SHA256SUMS`、`manifests/m4human.SHA256SUMS` | 每份只校验对应数据集的两个 `.pt`。例如只解压 BEHAVE 组件时，可运行 `sha256sum -c checkpoints/manifests/behave.SHA256SUMS`。 |
| `manifests/pt004.SHA256SUMS`、`manifests/pt015_epoch85.SHA256SUMS` | 每份只校验对应的一个预训练 `.pt`，适合单独迁移初始化权重时使用。 |

## `assets/` 中的人体模型、拓扑映射与细化先验

这些文件在迁移目录中就地读取。人体模型把姿态、体型参数解码为顶点和关节，供回归训练、网格评测和细化使用。以下路径相对于 `assets/`。

| 文件 | 什么时候用、做什么 |
| --- | --- |
| `smpl/basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl` | 三个数据集共用的中性 SMPL 模板。第二阶段的标准训练配方在模板上选择固定的一组 GT 顶点编号，再从每帧人体网格取出这些顶点。 |
| `smpl/basicmodel_m_lbs_10_207_0_v1.1.0.pkl` | SLOPER4D 的男性 SMPL 模型。把该数据集的参考拟合或网络预测解码为人体顶点和关节。 |
| `smplh/SMPLH_male.pkl`、`smplh/SMPLH_female.pkl` | BEHAVE 的男性、女性 SMPL-H 模型，按样本的性别标签选择。 |
| `smplx/SMPLX_MALE.npz`、`smplx/SMPLX_FEMALE.npz`、`smplx/SMPLX_NEUTRAL.npz` | M4Human 的男性、女性、中性 SMPL-X 模型。按记录的模型类别解码，原生网格有 10,475 个顶点。 |
| `transfer/smplx_to_smpl_numeric.npz` | M4Human 的顶点对应。里面的 `indices` 和 `weights` 指定怎样把原生 SMPL-X 网格的顶点加权映射成 6,890 个 SMPL 顶点，使三套数据能共用同一套顶点编号采样。 |
| `transfer/metadata.json` | 上述映射的说明与来源校验，包括输入和输出顶点数、原始对应文件的哈希，以及转换后 NPZ 的哈希。重建 M4Human 原始预处理时与 NPZ 一起读取。 |
| `gmm_08.pkl` | SMPLify 的八分量姿态先验。网格细化时，它对不常见的人体姿态施加代价，与恢复点到最近人体网格顶点的拟合误差一起参与优化。 |

## 运行后，新服务器上会多出哪些文件？

下面的路径从代码仓库根目录算起。`data/<dataset>/geometry/` 是第一阶段 ZIP 解压后的目录。其余是运行命令后在本地生成的文件。

### `data/<dataset>/bridge/` 中的训练点对

运行 `sample-pairs` 或 `reproduce --prepare-training` 时生成。两端分别采样，再共用观测的中心和半径归一化。参考实验的每端点数 `N` 分别为 1,000、2,000 和 500。以下 `F` 表示当前划分的样本数。[改变采样或 matching](sampling.zh-CN.md)

| 文件 | 怎么读 |
| --- | --- |
| `<split>_source.npy` | `float32 [F,N,3]`。训练时送入 Bridge 的固定点数观测。坐标已归一化。 |
| `<split>_points.npy` | `float32 [F,N,3]`。默认 Hungarian 匹配后的 GT。第 `i` 条的第 `j` 行与 `source[i,j]` 对齐，是该点的训练目标。 |
| `<split>_target_permutations.npy` | 一对一匹配使用的整数索引。值 `p[i,j]` 表示输入点 `j` 配到了所采 GT 点集的第几个点。软 Sinkhorn 输出加权重心，因此该模式只存目标坐标。 |
| `vertex_indices.npy` | 采样前公用人体网格上的 `N` 个顶点编号。默认 Hungarian 下，输入点 `j` 的匹配目标在原网格上的编号是 `vertex_indices[p[i,j]]`。 |
| `<split>_sensor_centers.npy`、`<split>_sensor_radii.npy` | 每帧观测的米制中心和半径。用 `点坐标 × 半径 + 中心` 把归一化点还原到观测坐标系。 |
| `metadata.json`、`validation.json` | 前者记录数据集、点数、采样与匹配策略和文件路径，后者记录各划分文件的校验和，方便核对实验实际用了哪份缓存。 |

### 用于回归与评测的 `clean/` 与 `benchmark-test/` 缓存

`--prepare-training` 为所有划分构建 `clean/`。用已有权重运行 `reproduce` 时构建 `benchmark-test/`，只为测试划分生成派生点数组。这两个目录都带有前述标签 ZIP 中的文件。另生成以下文件：

| 文件 | 用途 |
| --- | --- |
| `metadata.json` | 记录本机人体模型路径、标签和几何指纹、已准备的划分和数组名。评测器借此核对数据与权重。 |
| `<split>_points.npy` | 从完整 GT 网格选出的参考顶点，用 GT 自身的中心和半径归一化，用于回归器的干净点云输入。Bridge 目录下的同名文件采用观测坐标系和匹配后的顺序。 |
| `<split>_sensor_centers.npy`、`<split>_sensor_radii.npy` | 每条观测的中心和半径，供评测还原物理尺度。 |
| `<split>_sensor_points.npy` | SLOPER4D、M4Human 缓存固定点数的归一化观测。BEHAVE 的基准评测逐条读取第一阶段点云，按原评测种子直接选点。 |

### 在 `runs/<dataset>/` 查看模型输出

| 文件或路径 | 用途 |
| --- | --- |
| `train/ema.pt`、`regressor/final.pt` | 自己重新训练后用于推理的 Bridge EMA 和最终回归器。`latest.pt` 用于恢复中断的训练。`config.json`、`status.json` 和 `metrics.jsonl` 分别记录训练设置、当前进度和指标日志。 |
| `test/evaluation_identity.json`、`test/status_bridge.json`、`test/summary.json` | 分别回答“测的是哪份数据和权重”“测到哪了”“完整指标是多少”。看全量结果时同时检查 `full_test` 和 `samples`。 |
| `test/source_indices.npy`、`test/sensor_centers.npy`、`test/sensor_radii.npy` | 逐行的来源编号、观测中心与半径，用于找回原样本或把恢复点云转换回米制坐标。 |
| `test/clean/`、`test/original_input/`、`test/original_50/` | 同一测试集的三种输入条件：干净 GT 点、实测输入点、Bridge 经过 50 步恢复的点。各自包含 `metrics.json`（汇总指标）、`per_sample_metrics.npy`（每帧的 MPJPE、PA-MPJPE、PVE，毫米）、`pred_pose6d.npy`（预测旋转）、`pred_betas.npy`（预测体型）和 `identity.json`（本条件运行标识）。 |
| `test/original_50/predicted_points.npy`、`test/original_input/predicted_points.npy` | 看恢复效果时取前者，逐点输出为归一化 XYZ。后者存入回归器前的实测点，可与恢复结果比较。 |
| `test/metrics_bridge.json`、`test/sensor_input_manifest.json`、条件目录内的 `progress.json` | BEHAVE 额外输出 Bridge 指标和传感器输入来源。SLOPER4D、M4Human 的条件目录用 `progress.json` 保存续跑位置。 |
| `refine/identity.json`、`refine/batches/<起始行>-<结束行>.npz`、`refine/summary.json` | 分别保存细化的输入和设置、每批拟合参数和逐帧误差、全体样本细化前后的平均指标。批文件保存姿态、体型、平移、尺度和对应的来源编号。 |

用 `--max-samples 1` 时，到 `test/debug_first_000001/` 和 `refine/debug_first_000001/` 找这次单帧测试的文件。要对照历史成绩，看完整测试的 `test/summary.json` 与 `refine/summary.json`。
