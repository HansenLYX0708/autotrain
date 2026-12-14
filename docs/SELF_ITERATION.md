# Hawkeye+：训练与候选交付

Hawkeye+ 管理数据、标注、训练、验证和导出。SwiftFlow 负责实际推理与现场证据；Deployment Tool 负责受控交付。训练完成、得到最优 checkpoint、导出模型和批准上线是四个不同事件。

## 当前工作路径

| 步骤 | 操作与检查 | 参考 |
|---|---|---|
| 准备 | 确认数据集所属用户、目录、类别顺序、标注格式与框架环境 | [安装](WINDOWS_SETUP.md)、[用户手册](USER_MANUAL.md) |
| 生成作业 | 数据集 → 训练 → 模型配置逐键合并，后者优先。以 YAML 为准，不从展示列反推配置 | [架构](ARCHITECTURE.md)、[数据模型](DATA_MODEL.md) |
| 监控 | 按框架的 epoch、iter 或 step 解读进度；异常先查作业日志和 `autotrain-console.log`。重启后先查实际进程再决定是否续训 | [功能排障](FEATURES.md)、[接口](API_REFERENCE.md) |
| 选择候选 | 对照基线记录验证集、指标、阈值与导出格式。异常检测的训练期验证不是独立验收 | [Checkpoint 分析](CHECKPOINT_ANALYSIS.md)、[异常检测](ANOMALY_DETECTION_DESIGN.md)、[定位](LOCALIZATION_WORKFLOW.md) |

框架能力以 `src/lib/frameworks.ts` 为准；命令看 `src/lib/job-commands.ts`。真实作业使用 `src/app/api/training-jobs/[id]/route.ts`，不要把模拟训练服务的日志当作训练证据。

## 计划中的交付检查表

- H1：现场反馈先复判，样本关联来源批次、工件和内容摘要；同一工件不得跨训练与盲测集。新批次单列，验收数据不回流调参。
- H2：保留任务 ID、数据版本、最终 YAML、运行环境、训练作业、checkpoint 和导出文件摘要；记录失败与恢复关系。
- H3：交付候选实例名、后端、任务、图/权重和标签、输入尺寸与布局、颜色与归一化、输出解码与阈值。逐项和目标实例对比。

接收方使用 SwiftFlow 的 `tools/ModelCandidateCli` 做 `check → register → verify → run`。静态兼容不代表可加载；回放通过不代表效果达标。当前不是自动推送通道，配置迁移、类别变化或不支持的后端需要单独评审。四模块清单维护在 HwkUltra_g 的 `docs/SELF_ITERATION.md`。
