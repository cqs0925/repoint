# GitHub 仓库文件索引

在新服务器上运行模型，先看[中文复现步骤](reproduce.zh-CN.md)。下面按目录列出仓库中的代码、配置、示例和测试。文件名可点击查看源码。

## 仓库根目录

| 文件 | 用途 |
| --- | --- |
| [README.md](../README.md)、[README.zh-CN.md](../README.zh-CN.md) | 英文、中文首页，列出项目用途、环境、所需模型和数据集。 |
| [run.py](../run.py) | 命令总入口。用 `reproduce` 复测发布的模型，用 `sample-pairs` 采样和匹配，用 `train`、`regressor` 分别训练两个模型。 |
| [requirements.txt](../requirements.txt) | 在 Python 环境里用 `pip install -r requirements.txt` 安装项目依赖，PyTorch 和旧模型所需的 Chumpy 按复现指南安装。 |
| [LICENSE](../LICENSE) | 本仓库原创代码的 MIT 许可证。 |
| [THIRD_PARTY.md](../THIRD_PARTY.md) | 列出第三方实现、引用以及数据、人体资产与权重的许可说明。 |
| [.gitignore](../.gitignore) | 告诉 Git 忽略本地生成的数据、模型、运行目录和虚拟环境。 |

## `docs/` · 使用说明

| 文件 | 用途 |
| --- | --- |
| [files.zh-CN.md](files.zh-CN.md) | 迁移包和 ZIP 逐文件用途、读取一条点云与 GT 网格的示例、本地缓存和结果路径。 |
| [source-files.zh-CN.md](source-files.zh-CN.md) | 当前这份索引，按目录定位源码和配置。 |
| [reproduce.zh-CN.md](../docs/reproduce.zh-CN.md)、[reproduce.md](../docs/reproduce.md) | 新服务器复现步骤，依次说明安装、迁移数据、复测和重新训练。前者为中文，后者为英文。 |
| [data.md](../docs/data.md) | 解释两阶段数据格式、上游数据准备、点对生成和消融参数。 |
| [sampling.zh-CN.md](../docs/sampling.zh-CN.md) | 中文详解输入采样、GT 顶点采样、matching 及其代码和消融命令。 |
| [workflows.md](../docs/workflows.md) | 串起模型结构、训练、测试、细化、参考结果与消融。 |
| [pretraining.md](../docs/pretraining.md) | 说明如何从已解码的人体序列生成多视角数据并重跑预训练。 |
| [distribution.md](../docs/distribution.md) | 记录数据与权重清单、容量、校验和以及获取或分发条件。 |

## `configs/` · 实验配置

| 文件 | 用途 |
| --- | --- |
| [behave/bridge.json](../configs/behave/bridge.json)、[sloper4d/bridge.json](../configs/sloper4d/bridge.json)、[m4human/bridge.json](../configs/m4human/bridge.json) | 三个数据集的 Bridge 主训练配方，分别对应 BH-091、S4-062、M4-033。包括训练点对路径、网络、噪声和优化参数。 |
| [behave/regressor.json](../configs/behave/regressor.json)、[sloper4d/regressor.json](../configs/sloper4d/regressor.json)、[m4human/regressor.json](../configs/m4human/regressor.json) | 各数据集的下游人体回归器配方，规定训练缓存、点云归一化、损失和优化参数。 |
| [ablations/behave_fps_voronoi.json](../configs/ablations/behave_fps_voronoi.json) | 把 BEHAVE 的分组编码切换为 FPS 中心加 Voronoi 分组，比较分组方式。 |
| [ablations/behave_random_permutation.json](../configs/ablations/behave_random_permutation.json) | 使用随机打乱目标顺序的 BEHAVE 点对训练，对比一对一匹配的影响。 |
| [ablations/behave_sinkhorn_ot.json](../configs/ablations/behave_sinkhorn_ot.json) | 使用软 Sinkhorn 匹配的 BEHAVE 点对训练，对比目标配对方法。 |
| [ablations/sloper4d_noise_001.json](../configs/ablations/sloper4d_noise_001.json) | 把 SLOPER4D 的 Bridge 噪声尺度改为 0.01。 |
| [ablations/m4human_lr_0008.json](../configs/ablations/m4human_lr_0008.json) | 使用学习率 0.0008 和对应调度训练 M4Human。 |
| [pretrain/pt004.json](../configs/pretrain/pt004.json)、[pretrain/pt015.json](../configs/pretrain/pt015.json) | 分别定义 PT-004 的 300 点预训练和 PT-015 的 1,000 点混合预训练。 |
| [pretrain/random_xyz.json](../configs/pretrain/random_xyz.json) | 合成观测的随机视角、遮挡和坐标噪声参数，供预训练数据生成器读取。 |
| [pretrain/pose_array.json](../configs/pretrain/pose_array.json) | 定义随人体姿态变化的稀疏格点观测参数，用于 PT-015 的第二种合成数据。 |

## `demo/` · 用合成点云试运行

| 文件 | 用途 |
| --- | --- |
| [README.md](../demo/README.md) | 给出推理示例的命令和预期输出形状。 |
| [make_input.py](../demo/make_input.py) | 用固定随机过程生成示例人体点云，重新创建同目录的 observed.npy。 |
| [observed.npy](../demo/observed.npy) | 一个由椭球组合成的直立人形观测，包含 1,000 个归一化 XYZ 点，可直接传给 `run.py infer behave --input`。 |

## `scripts/` · 编排复现

| 文件 | 用途 |
| --- | --- |
| [__init__.py](../scripts/__init__.py) | 将这些入口作为 Python 包导入。 |
| [reproduce.py](../scripts/reproduce.py) | 由 `run.py reproduce` 调用，安装几何和权重，重建缓存，执行测试与细化并同历史指标对照。 |

## `scripts/prepare/` · 生成几何、点对和评测标签

| 文件 | 用途 |
| --- | --- |
| [__init__.py](../scripts/prepare/__init__.py)、[README.md](../scripts/prepare/README.md) | 前者标记 Python 包。后者列出数据准备入口。 |
| [geometry_export.py](../scripts/prepare/geometry_export.py) | 从各数据集处理后的记录导出第一阶段观测、完整拟合网格和行标识。 |
| [geometry_pairs.py](../scripts/prepare/geometry_pairs.py) | 第二阶段入口。读取第一阶段的点云和网格，分别采样、做坐标归一化和 matching，写入 Bridge 训练数组。 |
| [benchmark.py](../scripts/prepare/benchmark.py) | 结合第一阶段几何、标签 ZIP 和人体模型，为回归器或评测重建可读取的本地缓存。 |
| [benchmark_labels.py](../scripts/prepare/benchmark_labels.py) | 从完整的历史干净人体缓存导出私有 benchmark 标签包，记录原始拟合参数及身份信息。 |
| [reference_benchmarks.json](../scripts/prepare/reference_benchmarks.json) | 记录发布版三个标签包及其关联几何文件的哈希，重建评测缓存时校验文件身份。 |
| [reference_splits.json](../scripts/prepare/reference_splits.json)、[split_identity.py](../scripts/prepare/split_identity.py) | 前者保存参考划分的样本顺序和摘要，后者核对重建后的划分是否对应同一批记录。 |
| [behave.py](../scripts/prepare/behave.py)、[behave_records.py](../scripts/prepare/behave_records.py) | 前者准备 BEHAVE 观测与训练缓存，后者读取 SS-HMR 记录、解码带平移的 SMPL-H 网格。 |
| [sloper4d.py](../scripts/prepare/sloper4d.py) | 读取 SS-HMR 的 SLOPER4D 划分与男性 SMPL 拟合，生成观测和监督缓存。 |
| [m4human.py](../scripts/prepare/m4human.py)、[radar_records.py](../scripts/prepare/radar_records.py) | 前者按指定协议准备融合雷达与中心帧监督，后者读取 M4Human 数据库和索引、解码标定后的人体参数。 |
| [m4human_protocol.json](../scripts/prepare/m4human_protocol.json) | 记录 M4Human 的 P3 动作、S2 受试者划分和上游索引标识。 |
| [projection.py](../scripts/prepare/projection.py) | 将授权取得的 SMPL-X → SMPL 对应矩阵转换为运行时可加载的数值文件。 |
| [cache.py](../scripts/prepare/cache.py)、[source_frame.py](../scripts/prepare/source_frame.py) | 前者分配并发布缓存文件，后者把 GT 换算到观测坐标系、执行匹配并验证生成结果。 |
| [matching.py](../scripts/prepare/matching.py) | 从已有 BEHAVE 缓存派生随机排列或软 Sinkhorn 的匹配消融点对。 |
| [pretrain.py](../scripts/prepare/pretrain.py) | 从已解码的人体序列生成 PT-004、PT-015 使用的多视角预训练缓存。 |

## `unipoint/` · Python 包

| 文件 | 用途 |
| --- | --- |
| [__init__.py](../unipoint/__init__.py) | 对外导出 UniPoint 网络、Bridge、配置和边缘分布函数。源码包沿用 unipoint 这个名称。 |
| [paths.py](../unipoint/paths.py) | 集中定义可选外部人体资产、SS-HMR、M4Human 的默认路径以及 Python 解释器位置。 |

## `unipoint/datasets/` · 训练和推理读什么

| 文件 | 用途 |
| --- | --- |
| [__init__.py](../unipoint/datasets/__init__.py) | 标记数据加载模块所在的包。 |
| [points.py](../unipoint/datasets/points.py) | 读取固定点数的点云数组。 |
| [paired.py](../unipoint/datasets/paired.py) | 定义成对观测和干净目标的数据集，并实现观测归一化、目标排列和可选扰动。 |
| [behave.py](../unipoint/datasets/behave.py) | 从原 SS-HMR 文件或可迁移的数值标签中读取 BEHAVE 拟合参数。 |
| [native.py](../unipoint/datasets/native.py) | 读取 SLOPER4D、M4Human 的原生人体缓存，核对资产并提供回归器训练样本。 |
| [cached_views.py](../unipoint/datasets/cached_views.py)、[mixed_cached_views.py](../unipoint/datasets/mixed_cached_views.py) | 前者按帧和训练轮次数读取合成缓存中的一个视角，后者混合两个帧对齐的多视角缓存。 |
| [prepared_gt_index.py](../unipoint/datasets/prepared_gt_index.py) | 从原序列和帧号建立可复查的 GT 行索引及训练、验证、测试划分。 |
| [sensor_simulation.py](../unipoint/datasets/sensor_simulation.py) | 根据完整网格的可见性模拟深度、LiDAR 或雷达观测。 |
| [p2p_matching.py](../unipoint/datasets/p2p_matching.py) | 可选的离线 P2P 贪心目标配对实现。 |
| [target_matching.py](../unipoint/datasets/target_matching.py) | 用于消融的有种子随机排列和 Sinkhorn 软匹配实现。 |

## `unipoint/models/` · 模型由哪些部分组成

| 文件 | 用途 |
| --- | --- |
| [__init__.py](../unipoint/models/__init__.py) | 标记模型包。 |
| [bridge.py](../unipoint/models/bridge.py) | 实现有观测端和干净端的 Schrödinger Bridge、训练目标和采样过程。 |
| [transformer.py](../unipoint/models/transformer.py) | UniPoint 主网络，把点特征和扩散时间送入 Transformer，输出干净的 XYZ。 |
| [factory.py](../unipoint/models/factory.py) | 按配置或 checkpoint 构建去噪网络和 Bridge，供训练及推理共用。 |
| [smplh_regressor.py](../unipoint/models/smplh_regressor.py) | BEHAVE 的 PointNet 人体回归器和可微 SMPL-H 解码器，由点云预测姿态、体型并得到关节和网格。 |
| [native_body.py](../unipoint/models/native_body.py) | 实现 SLOPER4D 的 SMPL 与 M4Human 的 SMPL-X 回归器和解码器。 |
| [local_body_regressor.py](../unipoint/models/local_body_regressor.py) | 可选的局部注意力回归器，迭代更新姿态与体型。 |

## `unipoint/modules/` · 采样、坐标、网络和拟合的共用实现

| 文件 | 用途 |
| --- | --- |
| [__init__.py](../unipoint/modules/__init__.py) | 标记共用模块包。 |
| [body_sampling.py](../unipoint/modules/body_sampling.py) | 在中性人体模板上选定 GT 顶点，并独立地对输入观测做 FPS 或随机采样。 |
| [sensor_filtering.py](../unipoint/modules/sensor_filtering.py)、[temporal_points.py](../unipoint/modules/temporal_points.py) | 前者据邻域密度和人体中心剔除离群点，后者按序列及步长选择中心帧并融合相邻雷达帧。 |
| [sampling_projection.py](../unipoint/modules/sampling_projection.py)、[smpl_gt_sampling.py](../unipoint/modules/smpl_gt_sampling.py) | 前者应用稀疏顶点对应将网格映射到统一拓扑。后者实现固定 300 点的 GT 采样，并保留原生网格的中心、半径。 |
| [geometry.py](../unipoint/modules/geometry.py) | 管理观测坐标系、回归器输入的尺度与中心，以及从预测点云恢复人体物理尺度的规则。 |
| [tokenizers.py](../unipoint/modules/tokenizers.py) | 将点云编码为 Transformer 的输入特征，包含主配方的 PointNet 分组及其他分组变体。 |
| [transformer.py](../unipoint/modules/transformer.py)、[point_rope.py](../unipoint/modules/point_rope.py) | 前者实现时间嵌入与带条件的 Transformer 块。后者根据三维点坐标计算旋转位置编码。 |
| [body_regression.py](../unipoint/modules/body_regression.py) | 为局部人体回归器提供邻域和注意力编码。 |
| [chamfer.py](../unipoint/modules/chamfer.py) | 计算可微的点云 Chamfer 距离，用于人体监督损失。 |
| [chamfer_fitting.py](../unipoint/modules/chamfer_fitting.py) | 细化阶段的核心，从回归器预测开始，使用点到网格顶点的距离及姿态、体型先验优化人体。 |
| [safeguarded_fitting.py](../unipoint/modules/safeguarded_fitting.py)、[unordered_fitting.py](../unipoint/modules/unordered_fitting.py) | 另两种实验性拟合方式，分别使用回归器初始化的信赖域方法、或从无序点集直接拟合。 |
| [synthetic_pair_storage.py](../unipoint/modules/synthetic_pair_storage.py)、[point_count_pair_storage.py](../unipoint/modules/point_count_pair_storage.py) | 定义并读写合成多视角点对的紧凑数组。后者支持自定义点数。 |
| [synthetic_sensor_preview.py](../unipoint/modules/synthetic_sensor_preview.py)、[pointcloud_degradation.py](../unipoint/modules/pointcloud_degradation.py) | 前者计算相机可见区域、遮挡和误差，后者用这些操作生成带噪观测及对应目标。 |
| [pose_array_degradation.py](../unipoint/modules/pose_array_degradation.py) | 生成人体姿态驱动的稀疏格点观测。 |
| [body_fps_observation.py](../unipoint/modules/body_fps_observation.py) | 用于预览先选人体候选点、再生成观测的实验性方案。 |
| [gradient_accumulation.py](../unipoint/modules/gradient_accumulation.py)、[distributed_diagnostics.py](../unipoint/modules/distributed_diagnostics.py) | 前者把多个小批次按样本数累计为一次优化更新，后者并行计算固定噪声的验证指标。 |

## `unipoint/training/` · 训练时如何更新权重

| 文件 | 用途 |
| --- | --- |
| [__init__.py](../unipoint/training/__init__.py) | 标记训练包。 |
| [bridge.py](../unipoint/training/bridge.py) | Bridge 训练主循环，读取点对、计算损失、记录 EMA 权重、保存和恢复 checkpoint。 |
| [body_regressor.py](../unipoint/training/body_regressor.py) | 从干净点云与拟合参数训练独立的人体回归器，按数据集选用 SMPL-H 或原生人体模型。 |
| [distributed.py](../unipoint/training/distributed.py) | 管理多 GPU 训练、全局批次顺序和跨进程 I/O。 |
| [transfer.py](../unipoint/training/transfer.py) | 检查和配置预训练权重的迁移方式，包括点数和 tokenizer 改动。 |
| [joint_regressor.py](../unipoint/training/joint_regressor.py)、[native_joint_regressor.py](../unipoint/training/native_joint_regressor.py) | 为可选的联合训练提供可微人体监督，后者处理数据集原生人体模型和顶点映射。 |

## `unipoint/inference/` · 单独用 Bridge 恢复点云

| 文件 | 用途 |
| --- | --- |
| [__init__.py](../unipoint/inference/__init__.py)、[bridge.py](../unipoint/inference/bridge.py) | 前者标记推理包，后者是 `run.py infer` 调用的入口，读取观测与 checkpoint，输出恢复后的点云。 |

## `unipoint/evaluation/` · 测试与细化时如何产生结果

| 文件 | 用途 |
| --- | --- |
| [__init__.py](../unipoint/evaluation/__init__.py) | 标记评测包。 |
| [behave.py](../unipoint/evaluation/behave.py) | BEHAVE 测试入口，从观测采样，运行 Bridge 和冻结的 SMPL-H 回归器，计算测试指标。 |
| [native.py](../unipoint/evaluation/native.py) | SLOPER4D、M4Human 的测试入口，使用各自的原生人体模型解码并评测。 |
| [refine.py](../unipoint/evaluation/refine.py) | 读取测试阶段保存的恢复点和预测参数，调用 Chamfer 拟合，并保存细化前后指标。 |
| [body_metrics.py](../unipoint/evaluation/body_metrics.py) | 从预测和 GT 的关节、顶点计算 MPJPE、PA-MPJPE 和顶点误差。 |
| [cache_identity.py](../unipoint/evaluation/cache_identity.py) | 检查回归器与所用缓存的样本身份、顶点选择和人体模型是否匹配。 |
| [archived_bridge.py](../unipoint/evaluation/archived_bridge.py) | 核对并读取历史保存的 Bridge 预测，供更换冻结回归器的实验复用。 |

## `unipoint/visualization/` · 如何查看输出

| 文件 | 用途 |
| --- | --- |
| [__init__.py](../unipoint/visualization/__init__.py) | 标记可视化包。 |
| [pointcloud.py](../unipoint/visualization/pointcloud.py) | 将两组点云并排渲染为 PNG，在无图形界面的服务器也可运行。 |
| [summary.py](../unipoint/visualization/summary.py) | 把训练损失与完整测试指标汇总成图表。 |
| [video.py](../unipoint/visualization/video.py) | 用 FFmpeg 将轨迹 PNG 序列编码为 MP4。 |

## `tests/` · 修改实现后检查什么

| 文件 | 用途 |
| --- | --- |
| [README.md](../tests/README.md) | 给出从仓库根目录运行单元测试的命令。 |
| [test_entrypoint.py](../tests/test_entrypoint.py)、[test_reproduce.py](../tests/test_reproduce.py) | 分别检查命令到配置的分派、迁移包安装及区分小样本测试和全量结果的逻辑。 |
| [test_geometry_export.py](../tests/test_geometry_export.py)、[test_geometry_pairs.py](../tests/test_geometry_pairs.py) | 分别检查第一阶段变长点云和网格的导出、第二阶段采样与匹配及生成文件能否被训练程序读取。 |
| [test_behave_stage1.py](../tests/test_behave_stage1.py) | 验证可迁移的 BEHAVE 数值标签和第一阶段点云可以恢复基准评测输入。 |
| [test_body_metrics.py](../tests/test_body_metrics.py)、[test_endpoint_geometry.py](../tests/test_endpoint_geometry.py) | 分别验证关节对齐及误差计算、观测坐标系和人体物理尺度的还原。 |
| [test_bridge.py](../tests/test_bridge.py)、[test_bridge_integration.py](../tests/test_bridge_integration.py)、[test_bridge_training.py](../tests/test_bridge_training.py) | 依次检查 Bridge 数学与网络实现、从观测端开始的推理、训练结果保存和断点恢复。 |
| [test_tokenizers.py](../tests/test_tokenizers.py)、[test_point_rope.py](../tests/test_point_rope.py)、[test_target_matching.py](../tests/test_target_matching.py) | 分别检查点分组与特征传播、三维旋转位置编码、随机排列和 Sinkhorn 软匹配。 |
