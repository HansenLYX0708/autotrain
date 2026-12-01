# Checkpoint 分析与权重实验

管理员侧栏的 **Checkpoint Analysis** 用于检查 checkpoint 本身，并用实际检测验证测量权重干预的效果。当前完整支持 **PaddleDetection `.pdparams`** 和 **TorchDet `.pt` state_dict**。TorchOBB / TorchPose、分割、分类和异常模型尚未接入；不能把它们的检测头或指标套用为 COCO 水平框检测。

## 使用流程

1. 选择训练任务和该任务目录中的 checkpoint。任务运行中不允许分析，避免读取正在写入的文件。
2. 点击「分析权重结构」。按参数名推断 Backbone / Neck / Head，未识别名称显示为「未归类」。表格列出浮点张量的形状、RMS、零值比例、非有限值；统计包含 BN 缓冲区，不等同于可训练参数量。
3. 选择卷积权重，按输出通道、组内输入通道查看二维核的全部数值。常规卷积布局为 `[out, in/groups, h, w]`；转置卷积的布局需要按实际网络解释。最小 RMS 通道只是筛选候选的线索。
   TorchDet 可额外执行 **Taylor 梯度敏感度**：固定种子从 EvalDataset 抽取 1–64 张图（默认 16），计算模块、层、输出通道对原生检测损失的一阶敏感度。页面提供高/低敏感度排序，点击候选即可选中该通道继续消融或倍率搜索。
4. 做一次 Backbone / Neck / Head 对比，或对选定模块、层、输出通道、二维核做消融。每个实验都先重新验证原始权重，再把目标权重乘 0 并验证。结果显示 COCO mAP、AP50 基线及每个干预的 ΔmAP。未识别/没有矩阵权重的模块在模块对比时跳过。
5. 想直接调整权重时，输入 1–5 个倍率（0–2，不含 1），运行「搜索并保存改善候选」。每个倍率独立作用于原始 checkpoint，避免累计缩放。仅当 COCO bbox mAP 比基线提高超过 `1e-6` 时保存当前最佳候选；最终没有提升则没有替代文件。
6. 复制候选路径，到 Validation 指定该权重和独立验证数据复验。报告可下载 JSON，历史记录可重新打开；页面不自动部署、不覆盖原始权重、不配套生成恢复训练的优化器状态。

## 指标解释

**权重范数不等于贡献度**。BN 缩放、残差连接和输入分布都会改变同样大小权重的作用。消融的「下降量」是 `原始 mAP − 干预后 mAP`；负数表示干预在当前验证集反而有改善。不同模块之间有交互，下降量不能相加或转换成总和 100% 的贡献占比。

模块干预仅改变矩阵/卷积权重（维度 ≥ 2），不改变 BN 缓冲区和偏置；逐层干预明确作用于用户选中的整个张量。置零某个核不等于移除通道输出，因为偏置、BN 和残差仍可产生信号。置零也不会让计算图变小或直接获得加速。

实验使用原训练 YAML 的 **完整 EvalDataset**，不是训练集，也不是独立留出测试集。两个后端均强制保留无标注图片；TorchDet 不允许缺少 EvalDataset 时回退到训练集。空预测用 COCO 空结果评估，得零分而不是把实验判为解析失败。没有有效标注导致 mAP 不存在时失败。固定随机种子 2026，每次恢复完整原始状态；GPU 数值仍可能有微小波动。在同一验证集反复选参数存在过拟合，不能把搜索集提升视为实际泛化提升。

**Taylor 的精确定义**：对每张校准图，先在一个权重缩放目标内求 `Σ(w × ∂L/∂w)`，再取绝对值，最后对图片求均值。该目标可以是模块的矩阵权重、一个层或一个输出通道；不能先对每个标量取绝对值，也不能先跨图片平均有符号梯度。TorchDet 用原生检测训练损失，输入采用验证预处理，BN 统计和 dropout 固定，不执行优化器更新，结束后恢复原始 state_dict。未产生梯度的层显示为空，零分只表示这些样本的一阶敏感度低。它不是 mAP、因果贡献占比或 Fisher 二阶估计。PaddleDetection 的 Taylor 尚未接入。

当前执行的方法是静态统计、TorchDet Taylor 敏感度、真实权重消融和局部倍率搜索。相关方法和进一步方向：

- [Taylor 重要性](https://arxiv.org/abs/1906.10771)：用损失梯度筛选通道，当前实现上述一阶权重缩放门估计，适合降低逐核完整消融的成本。
- [Optimal Brain Compression / OBS](https://arxiv.org/abs/2208.11580)（未实现）：用曲率和误差补偿辅助剪枝/量化，需要校准数据。
- [DepGraph](https://arxiv.org/abs/2301.12900)（未实现）：描述残差、拼接、相邻层等结构依赖，支持维度一致的结构剪枝；它本身不是重要性评分。
- [Optimal Brain Connection（2025）](https://arxiv.org/abs/2508.05521)（未实现）：研究组件交互及层间依赖的剪枝评估方法，不代表在本项目模型上已验证优于其他方法。

优先级取决于目标：追求检测质量可先定位敏感层，再针对困难样本微调/蒸馏；追求模型体积或速度则需要依赖图剪枝、量化和恢复微调。没有脱离数据、仅检查卷积核就能保证精度提升的通用方法。

## 运行与实现

- UI：`src/components/pages/checkpoint-analysis.tsx`；API：`/api/checkpoints/analysis`；任务服务：`src/lib/checkpoint-analysis.ts`；Python：`tools/checkpoint_analysis.py`。
- Python 使用 `resolvePythonPath(framework, 0, systemConfig)`，默认 CPU，也可选 GPU 0。`spawn` 使用参数数组、`shell: false`、UTF-8 输出和框架仓库 cwd。
- 全应用最多一个 checkpoint 分析进程，超时两小时，可以取消。任务清单、原始 YAML、请求参数、日志、报告和改善候选位于 `{userDatabasePath}/.autotrain-checkpoint-analysis/<UUID>/`。无需数据库迁移。历史保留在磁盘，页面显示当前任务最近 50 条记录；没有自动清理，管理员需要管理磁盘占用。
- 每次先复制源权重并计算 SHA256；正常结束移除这份临时副本。失败/取消清理临时权重与候选。原 checkpoint 始终不写入。候选保留原 TorchDet 外层元数据和 tensor dtype。
- Torch 使用 `weights_only=True`；不对失败的文件回退到任意 pickle 对象加载。Paddle 使用本机配置环境的 `paddle.load`。文件只能从服务端枚举出的任务目录选择，拒绝目录之外的软链接。
- 输入 YAML 必须已展开 `_BASE_`。Paddle 通过原生 Trainer 构建网络，检查所有模型键/形状，再使用 loader/metric 完成 COCO 评估；Torch 复用现有 `load_model_for_inference` / `evaluate`。不下载预训练模型，不运行训练。
- 内存 worker 表跨 HMR 保留；完整服务重启后未完成任务标记失败。进程监管依赖当前服务实例，重启前应取消正在运行的分析；系统不提供多实例调度或重启续算。
- `npm run build` 的 `copy.js` 和最小升级包均携带 Python helper。

验证命令（分别用对应框架的 Python）：

```text
python -m unittest discover -s torchtrain/tests -p test_checkpoint_analysis.py -v
```

默认 TorchDet；Paddle 环境设置 `CHECKPOINT_TEST_FRAMEWORK=PaddleDetection`。测试覆盖源文件不变、单核修改边界、BN 排除、独立倍率搜索、最佳候选保留、无提升不保存、非有限数统计、空预测 COCO 评估，以及 Taylor 跨样本符号抵消、无梯度层和 BN 状态不变。

设置 `CHECKPOINT_TEST_INTEGRATION=1` 可额外运行两张合成 COCO 图片上的真实检测器模块消融；Paddle 还需提供 `CHECKPOINT_TEST_PD_ROOT`。`npx tsx scripts/check-analysis-access.ts` 检查权限入口；设置 `CHECKPOINT_TEST_PYTHON` 为 Torch Python 路径后，还验证真实后台进程、目录约束、并发限制、轮询、取消和历史持久化，所有数据库读取使用测试替身。
