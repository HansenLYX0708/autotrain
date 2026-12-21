# 功能模块说明

## 工程中心标注回传和多轮训练

H4.6：更新中心、中继和 `scripts/training_node.py` 后，节点通过 `/schedule` 一次查询多卡任务，支持独立计划按卡并行。仅用 Python 3.10+ 标准库和 NVIDIA 驱动工具。环境上报、目录共享和训练授权须同时开启，启动训练/评测前复核正在运行的作业、计算进程、GPU 利用率、显存和框架路径。`TRAINING_GPUS` 只填允许中心使用的物理卡号。调度器不阻止外部程序同时使用 GPU。

管理员打开 **Settings → 工程中心授权**，更改后点卡片内的 **保存授权**（不是页面顶部 Save Changes）。设置对本安装的全部工程中心生效，首次保存前沿用原有账号和节点权限。**立即撤销全部** 需确认，关闭总开关，保留上次保存的分项选择。仅查看本机环境时，可只留「环境上报」并使用只读节点。

- 环境上报中的项目列表仅控制数据集路径，取节点许可和管理员勾选的交集；取消跟随且不选项目时不分享数据集路径和存储根目录。Python 和框架路径仍随环境上报。目录共享是另一项授权，仍按登录账号原有可见范围分享元数据。
- 标注协作控制样本回传和划分核对。训练与评测需要目录共享；使用标注关联的计划还需要标注协作。开启授权不代替确认派单。撤销仅阻止后续请求，不停止运行中的进程、不撤回已分享的材料，也不限制独立使用平台的普通操作。
- 只读节点通常每分钟刷新一次。撤销上报后，本机控制台可能返回登录提示；重新启用后按提示重新登录。旧节点升级时一并更新 `scripts/training_node.py`，以便领取队列前检查授权。

节点脚本启动时及约每分钟将 AutoTrain 版本、GPU、框架解释器、仓库和许可项目的数据集路径上报至工程中心的训练节点页。路径可能含用户名，启用前确认共享范围。设置 `TRAINING_INVENTORY_ONLY=1` 仅上报环境，不同步目录、不领取作业；默认 `0` 仍会领取任务。复用原有节点密钥、管理员登录、`TRAINING_PROJECTS` 和 `TRAINING_GPUS`，无需对外开放 3000 端口。

H4.4–5：可选择运行 `scripts/training_node.py`，在本机 Autotrain 上执行中心下发的多轮计划。只允许配置清单内的项目和 GPU，独立中继通过 HTTPS 通信，浏览器关闭后仍可继续。一个安装只运行一个节点进程，勿与窗口重复派发同一计划。PaddleDetection 仅支持 COCO + MultiClassNMS 和扁平的 `model_final.pdparams`，使用独立分析作业，不自动调阈值或发布。

从本机 AgentTest 7860 打开 `engineering-cycle.html`。管理员确认后可同步当前账号的标注完成度；关联数据集时检查全部已复核原图是否在选定 COCO 训练索引且未进入验证索引。此流程不修改标注、不替用户构建数据集。

TorchDet 计划由工程中心基于最新共享目录编排。确认执行会真实使用 GPU，逐轮创建、启动、等待并独立评测。保持弹窗开启；关闭不终止已提交作业。再次打开同一计划可从服务器已有状态继续；同浏览器只允许一个活动编排。失败后先检查 Jobs 和 Validation。结果仅用于推荐候选，不会自动部署。

## 从 AgentTest 接收待标注样本

管理员先登录本机 Autotrain 3000，在 AgentTest 7860 的模型试点中选择已冻结的现场困难复核集，确认交付。弹窗显示名称、演练标记、图片数和来源摘要；输入实际检测类别（每行一个）后确认。到 Annotation 打开新建的定位标注集。所有图片均未复核、未划分、无标注框；必须人工复核和标注，不会自动进入训练。相同账号重复接收同一冻结集会被拒绝，不会覆盖标注。此过程和只读目录分享相互独立。

## 分享到 AgentTest

为支持 H2.8–H2.11，TorchDet 独立评测和受支持的 PaddleDetection COCO 阈值分析还保留原始图片摘要与正确检出框。请保留原图及原始标注文件，在 AgentTest 中手动选择，浏览器核对 SHA-256 后本地显示，图片不经过目录传输。人工复核和修正任务只写入工程台账，不回写训练平台。旧评测需重跑才能补采这些证据。

新版 TorchDet 独立评测和符合条件的 PaddleDetection COCO 阈值分析同时记录错误实例及原始标注文件摘要。分享时包含错误图片 ID、类别、框位置和误报置信度，不上传图片。AgentTest 可按图追踪回退、分组复核和导出 COCO 标注子集。请保留原始评测标注文件，重新格式化会改变字节摘要；旧结果不能仅靠重新同步补出逐图明细。

新评测可产生用于 AgentTest H2 对照的证据。TorchDet 独立 `eval` 记录实际输入张量、标注与类别的联合摘要、checkpoint SHA-256 和字节数；按分数 ≥ 0.5、IoU 0.5、每图每类最多 100 个检测进行实例匹配，忽略 crowd 命中。COCO AP 仍来自原评测器，不应用这个分数切点。训练中的验证不做额外采样。PaddleDetection 的 COCO `analysis` 在完成时读取标注与图像文件计算摘要，使用支持的 MultiClassNMS、IoU 0.5 和不低于模型分数下限的 0.5 分数阈值；不使用人工调参结果。请保持验证文件在评测期间不变。缺少有效摘要或不支持的 NMS 时仅展示已有指标。

TorchDet 计时仅覆盖 batch=1 的前向调用（包含首次调用，CUDA 同步），不含数据加载、搬运及 COCO 统计，记录均值和最近秩 P95。显存为评测期间 PyTorch 峰值已分配量；进程峰值为主进程到采样时的常驻内存高水位，包含加载，不含子进程。Windows 需 psutil 才有此项。两者均按 MiB；CPU 不填显存。该离线结果不能代表生产机台的 ONNX 推理时间。

由工程中心的 Autotrain 页签打开 `/engineering.html`。登录后点击「读取目录」，确认当前可见项目及训练任务数量，再选择发送到发起连接的本机工程中心或下载 JSON。仅 `http://127.0.0.1:7860` 与 `http://localhost:7860` 支持直接接收；跨主机请使用文件导入。训练平台不接收来自 AgentTest 的训练命令或登录凭据。分享的目录将保存在工程中心的共享台账，请先确认适合共享，尤其注意管理员可见范围。

按界面组织，说明每个模块**能做什么、怎么操作、背后发生了什么**。实现原理见 [ARCHITECTURE.md](ARCHITECTURE.md)，接口细节见 [API_REFERENCE.md](API_REFERENCE.md)。

应用是单页结构：左侧边栏切换模块，页面组件全部在 `src/components/pages/`。

开发环境通过 `http://localhost:3000` 或本机局域网 IP 访问。Next.js 16 会检查开发脚本与 HMR 的来源；`next.config.ts` 的 `allowedDevOrigins` 包含本机主机名、回环地址和启动时的 IPv4 网卡地址，避免通过 IP 打开时脚本返回 403、页面停在 `Loading...`。网卡地址变化后需重启开发服务。同一工作目录只运行一个 `next dev`；遇到 `EADDRINUSE` 时先确认已有服务，不要删除正在使用的 `.next/dev/lock` 后启动第二个实例。

| 侧边栏 | 组件 | 可见性 |
|---|---|---|
| Dashboard | `dashboard.tsx` | 全部用户 |
| Projects | `projects.tsx` | 全部用户 |
| Datasets | `datasets.tsx` | 全部用户 |
| Dataset Analysis | `dataset-analysis.tsx` | **仅 admin** |
| Threshold Tuning | `threshold-tuning.tsx` | **仅 admin** |
| Checkpoint Analysis | `checkpoint-analysis.tsx` | **仅 admin** |
| Models | `models.tsx` | 全部用户 |
| Configurations | `training.tsx` | 全部用户 |
| Jobs | `jobs.tsx` | 全部用户 |
| Monitoring | `monitoring.tsx` | 全部用户 |
| Validation | `validation.tsx` | 全部用户 |
| Annotation | `annotation.tsx` | **仅 admin** |
| User Management | `users.tsx` | **仅 admin** |
| Settings（侧栏底部） | `settings.tsx` | **仅 admin** |
| Manual（顶栏/页脚按钮） | `user-manual.tsx` | 全部用户 |

**Checkpoint Analysis**：管理员可检查 PaddleDetection / TorchDet 权重的模块、逐层和逐卷积核统计，运行实际 COCO 验证消融，以及对选中权重做倍率搜索并保存改善候选。TorchDet 还支持按验证样本的原生损失梯度计算 Taylor 敏感度，为模块、层和输出通道排序。完整操作、指标限制和高级方法说明见 [CHECKPOINT_ANALYSIS.md](CHECKPOINT_ANALYSIS.md)。

顶栏还有：用户手册入口、系统状态灯、主题切换（明/暗/跟随系统）、用户菜单（改密码、登出）。

---

## 0. 标准工作流

```
① 建项目（选框架）
        ↓
② 备数据集 ──► 上传 / 导入 / 格式转换 / 解析统计 / 抽样预览
        ↓
③ 配模型     ──┐
④ 配训练参数 ──┼──► ⑤ 建训练任务（三份配置深度合并成一份任务 YAML）
   （数据集配置）─┘        ↓
                    ⑥ 启动 → Monitoring 看曲线
                          ↓
                    ⑦ Validation 评估 / 推理 / 导出 / 发布为生产模型
```

**框架在第 ① 步就定下来了**，后续每一步的表单字段、可选架构、数据集格式、命令行参数都随之变化。切换项目框架会重算 `task`，并使原本匹配旧框架的配置不再适用。

---

## 1. Dashboard

只读总览，**每 30 秒自动刷新**。

- **统计卡片**：活跃项目数、数据集数、模型数，以及训练任务按 running / completed / pending / failed 的计数（`GET /api/dashboard/stats`，普通用户只统计自己的）。
- **GPU / 计算设备**：现场调用 `nvidia-smi` 得到利用率、显存、温度；无 NVIDIA 卡时显示 "No GPU detected" 并退化为 CPU 指标。另外叠加「正在运行的训练任务占用了多少显存」（`/api/system/gpu-usage`）。
- **存储配额**：已用 / 配额 / 剩余。用量是**实时递归统计** `{userDatabasePath}/{username}` 目录大小得到的，数据集很大时这个请求会偏慢。
- **环境体检**（Version compatibility check）：各框架仓库标志文件是否齐、各 Python 环境能否 import 对应模块、Python 版本是否在 3.7–3.12。**只报告，不安装**。
- **Recent Activity**：当前用户最近 10 条操作（建项目、导数据集、启停训练…）。

> GPU **历史曲线**目前没有数据：`GpuMetric` 表虽在 schema 中，但没有任何代码定时写入。

---

## 2. Projects

项目是一切数据的归属容器，也是**框架开关**。

- 新建项目：名称、描述、**框架**（六选一）、任务类型。任务类型由框架推导——检测框架额外允许 `instance_segmentation`，其余框架只有唯一合法值。
- 列表展示每个项目下的数据集 / 模型 / 配置 / 任务数量。
- 列表服务端分页（每页 12 条，数字翻页）。搜索框按名称/描述在服务端过滤（约 300 ms 防抖）；修改搜索回到第 1 页。
- 归档：把 `status` 置为 `archived`，Dashboard 不再统计。
- **删除是级联的**：会连带删除该项目下所有数据集、模型、训练配置、训练任务与验证任务（已发布模型只解除关联）。

---

## 3. Datasets

最复杂的一个模块（`datasets.tsx` 约 126 KB），承担「把现场采集的图和标注变成框架能吃的数据」这件事。

### 3.1 三种数据集格式

| 格式 | 适用框架 | 磁盘布局 |
|---|---|---|
| `COCO` | PaddleDetection、PaddleClas、TorchDet | 图片目录 + COCO JSON 标注 |
| `PaddleSeg` | PaddleSeg、TorchSeg | `JPEGImages/` + `Annotations/` + `train.txt`/`val.txt` + `class_names.txt` |
| `AnomalyFolder` | TorchAnomaly | 四个目录：`normalDir`（必填）、`normalTestDir`、`abnormalDir`、`maskDir` |

### 3.2 上传

- **分片上传**（`upload/init` → `upload/chunk` → `upload/complete`）绕开大文件请求体限制。开始前做**配额检查**，不足直接拒绝。小文件打包成批量请求（≤64 文件或 16MB）、大文件 10MB 分片、4 并发、3 次重试，由全局 upload manager 驱动——切换页面不会中断上传。
- **From server folder**：让服务器在后台任务中把服务器本地目录复制进数据集存储（`UploadTask source='server'`），关掉浏览器也不受影响。
- 数据集名称只允许字母、数字、下划线、连字符。
- 同名已存在时弹 **Confirm Overwrite** 确认框。
- **Upload Tasks**（侧边栏，活动数徽标）：合并展示进行中（速度/ETA）与历史任务，支持取消、断点续传（重新选文件夹）、删除记录；完成后提示去 Datasets 页 **Import Dataset**（`annotation` 格式的任务提示改为「Images are linked to the annotation set」）。服务端分页（每页 20），行删除与「Clear finished」批量清理需确认且只删记录不删文件；**admin** 可查看/操作所有用户的任务，并按用户过滤（表格多出 User 列）。
- **Manage Uploaded**：列出磁盘上真实存在的数据集目录（包括没有数据库记录的遗留目录），可直接删除。

### 3.3 格式转换

- **Convert Labelme**：
  - → **COCO**：多边形/矩形标注转 COCO JSON。图片匹配走 `src/lib/labelme-images.ts` 共享规则：先按 `imagePath` 文件名在 `imgs/`（含子目录、大小写不敏感）查找，重名时用 `imagePath` 的尾部目录消歧；找不到再按 **JSON 文件名**回退（`5A3B.json` ↔ `5A3B.jpg`，图片被改名成与 JSON 同名时常用这条）；带 BOM 的 JSON 也能解析。训练或验证分区为空会报错；已有输出目录不会被覆盖。
  - → **PaddleSeg**：产出官方 `labelme2seg` / Pascal VOC 风格布局。掩码是 **8-bit 索引色 PNG**——调色板索引即 class id，所以 PaddleSeg/PIL 读到的是可直接训练的二维标签图，而任何图片查看器都能看到亮色伪彩（纯灰度 0..N-1 在肉眼看来和全黑没区别）。类别顺序完全确定：0 恒为 `_background_`，1..N 按文件名排序扫描时首次出现的顺序。多边形按 even-odd 扫描线填充，**后面的形状覆盖前面的**（形状顺序即 z-order）。
- **合并数据集**：把 ≥2 个同格式、同框架的数据集合并为**新**数据集（源不修改，各源保留自己的 train/val/test 划分，文件名加 `源名__` 前缀）。支持 COCO、PaddleSeg、YOLOOBB、YOLOPose、AnomalyFolder；格式为空的旧行按项目框架推断。COCO/OBB 类别按名合并（不一致需勾选确认），PaddleSeg `class_names.txt` 与 Pose `keypointNames` 必须一致；跨源相同内容的文件会被拒绝。预览给出每源每划分计数、类别差异与重复清单。选择列表可按项目筛选并分页（每页 10 条），已选数据集以标签形式固定显示在列表上方、跨筛选与翻页保持可见；合并结果的根目录以绝对路径存储。
- **生成旋转增广数据集**：对 YOLOOBB 数据集做离线内切旋转增广（仅训练集，`<stem>__rot<序号>_±角` 命名并继承组/划分），生成新数据集并在 `augment-report.json` 记录 kept/shrunk/dropped。注意：在此类数据集上再开在线内切旋转等于旋转两次。
- **Merge Labelme**：把一批新的 labelme 标注合并进既有 COCO 数据集，可指定 `trainRatio` / `valRatio`。合并前有 **Verify** 步骤，先给出影响预览再决定是否执行：
  - 训练集 / 验证集图片数的「合并前 → 合并后」及增量
  - 源数据里有效样本数（相对 JSON 总数）、按比例被跳过的数量
  - **类别名对照**：Matched / Only in Labelme / Only in COCO。Verify 后，新类别逐项勾选是否导入，默认不选。勾选的类别以相同的新 ID 加入 train/val；未选类别的标注不导入，图片仍按比例加入（可能成为无标注图片）。
  - 目标 train/val 的类别名和 ID 必须一致。新增类别后同步已导入的数据集统计、数据集 YAML 的 `num_classes`、类别名称文件及已保存的 YAML 文件。

### 3.4 解析与统计

触发解析后写回数据集记录：类别数、标注数、训练/验证图片数、逐类别统计。界面展示：

- Train Set / Validation Set 概览
- **Train Set Distribution / Val Set Distribution / Class Distribution** 柱状图
- COCO 分别统计 train/val 的标注数和包含该类别的图片数，并提供明细表；概览标注数是 train + val，不含 test。同一图片可以包含多个类别，因此各类别图片数不能相加作为总图片数。
- 导入和重新解析都支持绝对数据集目录。配置了验证标注但文件读取失败时返回错误，不再静默保存只有 train 的统计。旧记录可点击 **Parse Dataset Statistics** 重新计算。
- LabelMe → COCO 的导入/重新解析会在验证路径缺失时识别标准 `data/annotations/instance_val.json`（也支持 `annotations/instance_val.json`），同时恢复 val 图片路径。旧记录重新解析后会同步修复数据集 YAML。界面区分「没有验证统计」与「没有验证数据」，可直接点击 **Parse train / val statistics**；显式选择的错误标注路径不会被自动替换。
- Labelme categories 与 COCO categories 的对照（转换前后核对类别有没有丢）
- 右侧面板顶部有 **Location** 块：Owner（自己时标 `(you)`）、完整解析路径 `resolvedDatasetDir`（等宽字体 + 复制按钮）以及存储的 train/val 标注相对路径。数据集卡片在他人数据集上显示所有者徽标。相对 `datasetDir` 始终按**数据集所有者**的用户目录解析，管理员打开他人数据集不会错用自己的目录。

### 3.5 样本预览

按类别抽样展示原图与标注。分割数据集用专门的 `SegSampleView` 组件叠加显示掩码——掩码经 `/api/datasets/image?colorize=1&classes=N` 按同一 VOC 调色板着色，**与训练读到的类别 id 完全一致**，所以肉眼看到的颜色错了就是标注错了。TIFF 会被自动转码成 PNG 以便浏览器显示。

### 3.6 Dataset Analysis（数据集分析）

侧栏「Dataset Analysis」页（管理员也可由 Datasets 详情面板的 **Analyze** 按钮带参跳转），**仅管理员可见和调用接口**，仅支持 COCO 检测数据集，七个页签：

- **Overview**：图片/实例/类别/背景图数、平均每图标注数、不均衡比、归一化熵、Gini 系数；规则化优化建议（不均衡、稀少类、val 缺类、小目标占比、背景图占比、train/val 分布偏移）与数据问题表（缺文件、非法框、越界框、极小框、重复框、空类等，含示例文件名）。
- **Classes**：每类实例/图片柱图、train vs val 占比对比、含分位数的明细表（类名可点击跳到 Class Detail）、类别共现矩阵。
- **Class Detail**：单类别下钻分析。顶部选择类别（Classes 页签中点击类名也会跳转过来）。内容：KPI（实例数及排名、图片覆盖、占比、每图实例均值/最大值、solo 图数、边长 p10–p90、相对边长、长宽比、贴边率、S/M/L、train/val 对比）；规则化提示卡（无实例、稀少类、val 缺该类、train/val 占比偏移、小目标占比、贴边过多、该类数据问题计数）；边长/相对边长/长宽比三对比直方图（该类 vs 全体 vs 另一 split 同类，各归一化为百分比）；每图实例数分布与 size bucket 对比；该类 16×16 位置热力图 + X/Y 边缘分布；w×h 对数散点（该类彩色、其他类浅灰垫底）；共现类表与含该类图片的分辨率表；样本画廊（最小/最大实例各至多 4 张 + 至多 8 张等距抽样，缩略图上 SVG 叠加该类框与其他类虚线框，点击看原图）。
- **Location**：16×16 归一化框中心热力图（可按类筛选）、各类贴边率。
- **Size**：目标边长 / 相对边长 / 长宽比直方图（均可按类筛选）、small/medium/large 堆叠柱、按类着色的 w×h 对数散点。
- **Similarity**：近似重复检测。pHash（快）或 CNN 嵌入（慢但认语义重复）二选一 + 阈值滑杆，后台任务带进度轮询；分组为 leader 制（非传递闭包，不会一传到底合成巨组），勾选「Only treat as duplicates when annotations also match」（默认开）时还要求标注一致才判重复 —— AOI 整图相似但缺陷不同的图不会被误删。结果按组展示缩略图（`/api/datasets/image?thumb=192`），跨 train/val 组标红（数据泄漏）。keeper 规则：跨 split 组留 val，否则留标注最多的。每个非 keeper 成员可勾选「remove」（顶部显示已选数）；缓存落在 `{userDatabasePath}/.autotrain-analysis-cache/` 不占配额。
- **Optimize**：用上一步勾选的 removeKeys + 欠采样（多数类限量、保护含稀少类的图、背景图限量）、过采样（几何+光度变换复制少数类图）、缺陷 copy-paste（上下文 pad、羽化、亮度匹配、落点 original/random、destination background/any）生成**新** COCO 数据集 `<name>_optimized`，源数据不动。Preview 给出每类 before/after 柱图、移除计数与 warnings；Render samples 渲染至多 4 张合成图缩略图（含框叠加）；Create（须先 Preview 当前选项）后台执行，产出数据集含 `optimize-report.json`，完成后可一键跳 Datasets。seed 决定计划、可复现。

---

## 4. Models（模型配置）

这里管理的是**模型配置**（`yamlConfig`），不是权重文件。

对话框分三个页签：

| 页签 | 内容 |
|---|---|
| **Basic** | 名称、描述、所属项目、默认模型配置下拉导入 |
| **Architecture** | 架构 / backbone / neck / head。可选组合由框架决定 |
| **Advanced** | 归一化类型、EMA、深度/宽度系数，以及分割任务的 `loss:` 等 |

- 右侧是 **YAML 实时预览**（`ConfigYamlPane`），可直接编辑；语法错误会即时提示。表单与预览共用 `src/lib/model-yaml.ts`，因此**看到的 YAML 就是保存的 YAML**。
- **Import Model**：从内置默认模板或用户配置目录里的 YAML 文件导入。
- **Basic → Import default model configuration**：选择项目后读取对应框架的 `models/` 默认目录；把 `.yml` / `.yaml` 文件放入界面提示的目录，点击 **Refresh** 即可出现。选择后载入完整 YAML 并填充可识别的表单字段，进入手动 YAML 编辑模式，保留模板中的额外字段、标签和别名。
- 模型创建页不再单独配置类别数。创建训练任务时，类别数由所选 dataset 的 YAML 决定（未声明时使用 dataset 的缓存列）；即使旧模型模板含固定类别数，任务配置也会按 dataset 校正。分割含背景类；TorchAnomaly 不设置类别数。
- 保存时会把 YAML **同步写回**用户配置目录的同名文件，避免文件与数据库行漂移。

### 架构选择的硬约束

- **检测**：承载检测头的键随 meta-architecture 变化（`yolo_head` / `head` / `bbox_head` / `detr_head`），骨干超参也是骨干专属。合法组合编码在 `DETECTION_PRESETS`，界面只给出合法项。
- **分割**：`len(loss.types)` 必须等于架构输出的 logits 数（主头 + 辅助头），否则训练直接 `RuntimeError`。数量记在 `SEG_ARCHITECTURES[].logits`，界面会自动对齐。**`loss:` 属于模型配置**，不要写到训练配置里。
- **异常检测**：`ANOMALY_PRESETS` 决定每个算法支持什么。分块（tiling）只有 PaDiM / PatchCore / ReverseDistillation / STFPM 支持，选 EfficientAD 时该开关会被禁用；EfficientAD 还强制 `train_batch_size = 1` 且预处理不得归一化。异常检测的**学习率、输入尺寸、归一化都在模型配置里**（anomalib 里它们是模型构造参数，写在训练配置会被合并覆盖）。
- **分类**：`CLAS_ARCHITECTURES`。

---

## 5. Configurations（训练配置）

对话框分四个页签：

| 页签 | 内容 |
|---|---|
| **Schedule** | 训练长度（epochs 或 iters）、保存间隔、LR 调度器、warmup、里程碑、power/endLr/gamma |
| **Optimizer** | 优化器类型、基础学习率、momentum、weight decay、正则化类型、梯度裁剪 |
| **Data** | batch size、worker 数、输入尺寸、多尺度训练、各类数据增强开关、归一化 |
| **Runtime** | 是否用 GPU、AMP、日志间隔、保存/输出目录、权重与预训练权重 |

**表单只渲染当前框架真正生效的字段**，由 `TRAINING_FIELD_SUPPORT` 驱动。举例：

- PaddleSeg / TorchSeg 看到的是 **iters / save_interval / warmup_iters**，而不是 epochs。
- TorchDet 没有「正则化类型」（torch 优化器的 weight decay 恒为 L2）和归一化字段（torchvision 内部做归一化）。
- TorchSeg 比 PaddleSeg 多一个 AMP 开关。
- TorchAnomaly 没有优化器和调度器可选，取而代之是分块参数、验证间隔（`autotrain.val_interval`）和「最佳检查点监控哪个指标」（`image_AUROC` / `image_F1Score` / `pixel_AUROC` / `pixel_F1Score`）。

给 PaddleSeg 用户看一个「Epochs」滑块但它什么都不做——这类事情是这个界面刻意避免的。

同样有右侧 YAML 实时预览、**Import Config**、保存时同步写回磁盘文件。

创建/编辑窗口的 **Import default training configuration** 下拉从对应框架的 `training/` 目录读取模板。支持 **Refresh**、完整 YAML 导入及保留自定义设置，与 Models Basic 的行为相同。导入后在右侧编辑 YAML；要改为表单驱动，使用 **Regenerate from form**（会丢弃表单不支持的自定义字段）。

默认目录在 Settings 配置的 `userConfigsPath` 下：PaddleDetection 使用 `default/`，PaddleSeg 使用 `defaultSeg/`，TorchDet 使用 `defaultTorchDet/`，TorchSeg 使用 `defaultTorchSeg/`，PaddleClas 使用 `defaultClas/`，TorchAnomaly 使用 `defaultTorchAnomaly/`。每个目录分别包含 `models/` 和 `training/`。

---

## 6. Jobs（训练任务）

### 创建任务

选择 **项目 + 数据集 + 模型配置 + 训练配置**，填名称，选 **GPU**（可多选，如 `0,1`），勾选 AMP / VisualDL。界面会显示**将要执行的命令预览**——该预览与 runner 用的是同一个 `job-commands.ts`，所以不会出现「预览与实际不一致」。

**Validate during training** 默认开启，可关闭以仅训练。开启后按训练配置中的验证间隔执行 val（检测通常是 `snapshot_epoch`，分割是 `save_interval`），结果自动进入 Monitoring；与 VisualDL 开关无关。创建时检查实际合并 YAML 中的验证标注是否可读、非空，不能只凭缓存图片数判断。TorchAnomaly 需要验证来校准分数和选择检查点，因此此开关固定开启。已有任务保留原命令；旧 PaddleDetection 任务若未启用验证，需要新建任务。

提交后服务端：修复 COCO 标注里非正的 `area` → **检查存储配额（预留 5 GB）** → 深度合并三份 YAML → 写任务配置文件 → 生成训练/评估/推理命令 → 从合并后的 YAML 算出总步数。任务初始状态是 `pending`，**不会自动开始**。

### 启动 / 停止 / 删除

- **启动**前会逐项预检：命令存在、系统配置存在、能解析出 Python 解释器、框架仓库目录存在、**该解释器里确实能 import 框架模块**。任一项失败，任务立刻变 `failed` 并给出可执行的错误说明（例如「TorchSeg 任务请在 Settings 里为该框架单独配一个装了 PyTorch 的环境，按 GPU 的映射通常指向 PaddlePaddle 环境」），而不是让任务深入 Python 之后抛 `ModuleNotFoundError`。
- **停止**会杀掉整棵进程树——只杀启动器不够，`paddle.distributed.launch` 为每张卡 fork 的 worker 会活下来继续占显存。手动停止的任务状态是 `stopped`，**不是** `failed`。
- 如果服务在任务运行期间重启过，平台就失去了进程句柄：此时「停止」仍会把记录标记为 `stopped`，但会提示你用 `nvidia-smi` 确认是否有孤儿进程需要手工清理。
- **断点续训（Resume）**：`failed`/`stopped` 且框架支持续训（PaddleDetection / PaddleSeg / TorchDet / TorchSeg）的任务会出现 Resume 按钮，弹出对话框列出输出目录中**真正可恢复**的检查点（带优化器状态；按步数倒序），并预览将执行的命令。确认后以 `resumeFrom` 启动——训练仍使用任务当前的配置文件（对它的手工修改，例如 batch size，会生效），学习率调度与优化器状态从检查点继续。活动日志记 `resume_training`。
- **Disable validation**：如果训练在验证阶段失败，可在 Resume 弹窗打开此开关，仅本次续训跳过验证，不生成新的验证指标。命令预览同步更新，下次恢复仍默认沿用原任务设置。
- **删除**任务会连带删除其日志；另有单独的「删除文件」操作清理检查点与导出产物。

### 列表

按状态 / 项目 / 数据集 / 模型 / 配置筛选，服务端分页（每页 10 条）。展示进度、当前 loss、学习率、耗时，以及失败任务的错误信息——长错误默认折叠为两行，点「Show more」展开全文（超高时内部滚动）。

---

## 7. Monitoring（训练监控）

选一个训练任务，**每 5 秒轮询**刷新（无 WebSocket）。

**顶部指标卡**：Epoch Progress（进度条）、Current Loss、Learning Rate、ETA。

> 对按迭代计数的框架（PaddleSeg / TorchSeg / TorchAnomaly），进度条的分子分母**都是迭代/步数**，不是 epoch。

**图表**（随框架显示不同组合）：

| 图表 | 适用 | 数据来源 |
|---|---|---|
| Loss Over Time | 全部 | 每条训练日志行的 `loss` |
| Learning Rate Schedule | 全部 | `learningRate` |
| Detection Metrics | 检测 | `mAP`（AP@[0.50:0.95]）、`mAP50` |
| Segmentation Metrics | 分割 | `mIoU`、`acc`、`kappa`、`dice` |
| Anomaly Detection Metrics | 异常检测 | `imageAuroc`、`imageF1`、`pixelAuroc`、`pixelF1`、`threshold` |
| Performance Metrics | 全部 | `batchCost`、`dataCost`、`readerCost`、`ips`、显存占用 |
| Console Output | 全部 | `autotrain-console.log`：stdout+stderr 逐字节捕获（见下文） |

### 看图时要知道的事

- **PatchCore / PaDiM 的 loss 恒为 0**（它们不做梯度下降，是内存库方法）。**平坦的 loss 曲线不代表训练卡住。**
- 异常检测的指标来自 anomalib 在验证划分上的自适应阈值，而该划分正是拟合阈值用的，因此**训练期指标偏乐观**。要无偏结论请单独跑一次 Validation。
- 评估点比训练点稀疏很多（按 `save_interval` / `snapshotEpoch` 触发），指标折线天然是阶梯状。
- Monitoring 载入任务的**完整**日志历史（`fields=compact` 翻完所有页，之后用 `afterTimestamp`/`afterId` 游标增量追加），验证行直接从其中筛出；图表超过 4000 点会按 min/max 抽稀（峰值保留），卡片标题出现「Sampled」徽标并在图下注明「Sampled: showing N of M points … Full data in the console output below」。
- Loss / LR 图的 X 轴是数值轴并标注覆盖范围（描述行形如「Epoch 1 → 200 · 14,800 points」或「Iter 310 → 38,810」）：迭代单调递增时按迭代计（分割/异常），迭代每 epoch 重置时按分数 epoch 计（`epoch-1+iter/totalIter`，1 基日志），缺 `totalIter` 时退化为行序号。悬浮提示显示真实 epoch 与 iteration。
- **Console Output** 卡片默认**不加载**控制台输出：卡片右上角的「Load console」开关打开后才读取文件尾部，运行中每 5 秒按 `offset` 追加（不会显示半行）；关闭状态下只通过 `summary=1` 探测文件是否存在及其大小（AMP 溢出告警照常显示）；「Load earlier」向前翻页，搜索框对整文件做大小写不敏感行搜索（`line N: text`），另有整文件下载链接。`Found inf or nan` 行标黄、Traceback/Error 标红。更新前启动的任务没有该文件，卡片回退显示解析日志行。AMP 溢出会在图表上方给出「AMP loss-scale overflow」告警（本次运行的溢出次数与 loss scale 变化）。
- 一次运行的**最后一次评估**（通常也是最好的一次）依赖进程退出时的日志 flush，这条路径已专门处理，不会丢。

---

## 8. Validation（评估 / 推理 / 导出 / 发布）

三个页签：**Eval**、**Infer**、**History**。

### 8.1 选择模型来源

- 选一个训练任务 → 平台自动列出它的检查点（`/api/checkpoints`）。按框架的检查点布局查找：`nested`（PaddleSeg/TorchSeg/TorchDet）找 `<save_dir>/best_model/<权重文件>`，`flat`（PaddleDetection/PaddleClas）扫 `save_dir` 下的权重文件。
- 或从 **Deployed Models 面板**把一条已发布模型「加载」进表单。

### 8.2 Eval

用任务的配置 + 选定权重跑框架的 eval 脚本，结果指标写进 `resultJson` 并展示在 **Evaluation Results**。

### 8.3 Infer

输入可以是单张图或整个目录，指定输出目录。输入/输出路径旁的文件夹按钮打开服务器路径选择器（浏览的是**服务器**文件系统，接口 `GET /api/fs/browse`），也可手填绝对路径。**Inference Results** 以缩略图网格展示结果，点开看大图（Detection Result 面板）。

几个已经处理好的坑：

- **PaddleSeg 不认 TIFF**：其 `get_image_list()` 只接受 JPEG/JPG/BMP/PNG，遇到 `.tif` 会当成列表文件去按文本打开，在 Windows 上直接 `UnicodeDecodeError`。平台会先把 TIFF 透明转成 PNG 放进 `_input_staging` 目录再喂给 `predict.py`。**TorchSeg 不需要**——它直接读 TIFF。
- **分割结果不在输出根目录**：`predict.py` 写进 `added_prediction/` 和 `pseudo_color_prediction/` 子目录。结果扫描会递归一层，并跳过 `_input_staging`（那是输入的 PNG 副本，不是结果）。
- **异常检测**额外读输出目录下的 `scores.json` 展示每张图的异常分数；该文件缺失不会让任务判失败（热力图仍然有用）。

失败原因显示在 `outputLog`（验证任务没有独立的错误字段）。

### 8.4 导出

对有 export 入口的框架，可把检查点导出为推理模型（TensorRT / ONNX / TorchScript 方向，取决于框架），并打包下载（目录会压成 zip）。

### 8.5 发布模型（Deployed Models）

把「配置 + 权重（+ 导出目录）」注册为一条按 **product 标签** 管理的生产模型：

- 一个 product 可以有多条记录（多个版本），**同时只有一条处于激活状态**，切换在事务里完成。
- 记录可带 `metrics`（mAP / mIoU / bestIter…）和备注，便于追溯。
- 外部推理服务通过 `GET /api/deployed-models/active?product=X&framework=Y` 拉取当前该用的模型。

`(用户, product, 名称)` 三元组唯一，重复注册返回 409。

### 8.6 Threshold Tuning（阈值调优）

独立的**管理员专属**页面，只支持 **PaddleDetection** 项目。普通用户的验证任务列表排除 analysis 任务，直接访问分析任务、快照和报告接口也被拒绝。对一个训练任务的检查点跑一次 COCO eval（`tools/eval.py --output_eval`），收集全部检出框与 GT，做**逐类别**后处理参数分析：score 阈值、最小框面积、最小边长、NMS IoU（仅 MultiClassNMS 可调，且只能比模型值更严）。

- 指标分两层：**image-level**（NG 图零检出的 underkill、OK 图有检出的 overkill）和 **instance-level**（TP/FN/FP、recall、precision），并有 underkill escaped（整图零检出）、misclass（检出无该类 GT 的 NG 图）细分。
- 匹配 IoU、baseline（draw_threshold，默认 0.5）可调；Auto-suggest 按 image/instance 准则在给定 underkill 上限内挑最高阈值。
- 每类有阈值扫描曲线（underkill/overkill/FN/FP vs threshold）和 TP/FP 分数直方图；Underkill/Overkill 样本可点开看 GT（绿）与检出框（红，被过滤的虚线灰）叠加图。
- **结论只存为报告**（`resultJson.reports`），可导出 JSON/CSV；**不影响**部署、推理、导出。Paddle 本身没有 per-class 阈值，这些参数是分析用的假设值。
- 可指定另一套标注集（anno json + 图片目录，必须成对提供且类别 id+name 顺序与训练评估集一致，否则 400）——用于分析生产线上的漏检/误检样本。
- 要求合并配置 `metric: COCO`（只有 COCO metric 会写 `bbox.json`）；输出目录为 `<save_dir>/analysis/<validationJobId>`。

---

## 9. Annotation（仅 admin）

内置的**旋转框 + 结构关键点标注**工具，面向 slider ABS / tapring 等生产定位；另有**像素级分割标注**编辑器（`tools/napari_seg/annotate.py` 的网页移植）。页面分三个标签：**Annotation sets**（管理，默认）、**Box / keypoint editor** 和 **Segmentation editor**。

- Annotation sets 标签页按 Active / Archived / All 过滤并搜索，表格含类型（Localization / Segmentation）、图片、实例/掩码数、类别数、状态、最后保存时间和自动归档倒计时；操作：打开进编辑器、改名、归档/激活、导出 JSON、删除（不删源图片）。**最后保存超过 7 天的集合自动归档**（懒归档，在列举/读取时写入 `<id>.meta.json` 边车）；每次保存会重新激活并重置计时。数据集导入与「打开已保存项目」只显示 active 集合。两种集合共用 `annotations/<user>/projects/` 目录，按项目 JSON 的 `format` 字段区分。
- **Classes & keypoint template**（框编辑器）和分割编辑器的 **Template** 共用结构化模板编辑器：逐行改名即重命名、上下移调序、删除、追加；改名/调序保留已有标注，删除仍在使用的类别/点位会提示将移除其标注。支持导入 `.txt`（一行一名，class_names.txt 风格，`_background_` 行自动合并）与 `.json`（`autotrain-template` / 定位 / 分割项目 JSON，按名合并）及导出模板 JSON。只有真正删除内容的图片才需要重新确认。

- 水平框两点绘制、旋转矩形三点绘制，支持数值调整、实例拖动、缩放和平移。缩放快捷键：`+`/`−` 步进、`0` 适配、`1` 100%、`Ctrl/⌘ + =/-/0` 等价（阻止浏览器整页缩放），`Ctrl+滚轮` 以光标为锚点缩放，工具栏按钮以视口中心为锚点。
- 「导入定位标注」的 `detect` 任务把轴对齐框导出为标准 COCO 检测数据集（可选 TorchDet / PaddleDetection 框架），旋转框转包围盒并提示数量。
- **Segmentation editor**：掩码为每像素一个类别 id（0 = `_background_`，255 = `__ignore__`），服务器以 8 位调色板 PNG 存于 `<id>.masks/`。工具：画笔/橡皮/油漆桶/拾取器/多边形（点击闭合或 Enter/双击），笔刷大小 `[` `]`（1–500），「仅涂背景」开关，轮廓模式，透明度与显隐（H），0–9 快捷选类。平移：Space/Alt/中键拖拽；缩放：Ctrl+滚轮（光标锚点）、Ctrl+=/-/0。逐图撤销/重做（按脏矩形记录，上限约 256 MB）。切换图片自动保存当前掩码；手编保存置 `reviewed:true, source:'manual'`，「标记已确认」用于审核导入的预测掩码。「导入 PaddleSeg 数据集目录」读 class_names.txt 按名合并模板并上传 JPEGImages/Annotations；「导入掩码（模型预测）」按文件名主干匹配、校验尺寸与调色板（RGB 吸附容差 30、>5% 脱色即拒收——`added_prediction` 会被拒，请用 `pseudo_color_prediction`）。模板重排/删除类别时经 `/template` 接口重写所有已存掩码（删除类可清零或置 255）。像素统计面板显示各类占比。
- **导入分割标注**（Datasets 页）把有掩码的图片导出为 PaddleSeg 布局（JPEGImages + Annotations + train/val/test.txt + class_names.txt + autotrain_template.json），与 `annotate.py --out` 目录互相兼容；支持随机（group 感知）或沿用划分的 split、仅确认过滤、像素统计预览与三段配置创建。
- 关键点按名称与实例关联，区分可见、遮挡但位置确定、无法确定；支持单点拖动。
- 可配置类别/关键点模板，50 步撤销/重做，按采集批次设置 train/val/test，确认已完成标注或负样本。
- 导入标准两点 Labelme 矩形和旋转矩形，保留关键点关联；任意透视四边形不会被错误转换为 OBB。
- **保存项目**通过管理员专用 `/api/annotation/projects` 原子保存元数据；**打开已保存项目**恢复后重新关联本地原图。项目 JSON 可下载备份，单图可导出 Labelme。
- **Upload images to server**：把本地关联的图片经分片上传管线推到 `{userDatabasePath}/{username}/annotation/<目录>`（合并写入，不删旧文件），目录记录进集合 meta（`imageFolder`）；之后打开该集合会直接从 `/api/annotation/projects/[id]/images` 加载服务器图片，导入定位标注时 `imagesRoot` 自动预填。
- **越界 OBB**：标注时允许旋转框部分超出图片（中心须留在图内，可见关键点须在图内）；数据校验仅在框**完全**在外（裁剪面积 < 1 px²）时报错。导出训练数据时按 Sutherland–Hodgman 裁剪到图内：OBB 取裁剪多边形的最小面积外接矩形（全在图内时标签行逐字节不变），Pose 框取裁剪后的轴对齐包围盒。
- **检查 OBB/Pose 数据**提示漏标、越界、类别覆盖和组级泄漏；配套 CLI 生成训练目录，并提供独立的训练/验证/推理/导出入口。

完整标注规范、详细计划与运行命令见 [LOCALIZATION_WORKFLOW.md](LOCALIZATION_WORKFLOW.md)。
**TorchOBB / TorchPose 已接入 Training Jobs**：Datasets 的“导入定位标注”创建数据集（可选同时创建模型和训练参数配置），Jobs 使用真实 Python/CUDA 进程训练，Validation 执行评估、推理和模型导出。漏标关键点不能当成不可见点导入 Pose。

**模型预测预标注**选择已训练检查点后直接显示预测实例（TorchOBB/TorchPose 旋转框/关键点，PaddleDetection 轴对齐检测框），默认保护已有人工标签。角点/边手柄缩放、黄色手柄旋转（Shift 吸附 15°），支持撤销。结果先待审核，人工逐图确认并保存后可进入训练数据；再次编辑会撤回确认。旧 `/api/annotation/save` 文件仍保留，旧标注可作为 Labelme 文件随原图导入。

其它独立 Python 工具：

- [`tools/napari_seg/`](../tools/napari_seg/readme.md) —— 基于 napari 的分割标注流程（与网页分割编辑器输出互通）
- [`tools/tem_analysis/`](../tools/tem_analysis/readme.md) —— TEM 图像的几何测量与报告

---

## 10. User Management（仅 admin）

- 新建用户：用户名、密码（≥ 6 位）、角色、**存储配额**（默认 200 GB）。
- 修改用户名 / 角色 / 状态（`active` / `disabled`）/ 密码 / 配额。
- 禁用（`disabled`）会让该用户的会话立即失效。
- 删除用户：**拒绝删除最后一个 admin**。注意删除用户**不会**删除他的业务数据，只是把 `userId` 置空——而无主数据对**所有用户可见**，需要的话请先手工清理。
- `default` 是保留用户名。

新用户创建时会自动建好目录结构：`{userConfigsPath}/{username}/{datasets,models,training,jobs}/` 和 `{userDatabasePath}/{username}/`。若这两个路径没在 Settings 里配置，创建会被跳过（只打告警），后续训练会因为找不到目录而失败。

---

## 11. Settings（仅 admin）

平台的所有环境依赖都在这一页，配错了后面每一步都会失败。

| 分组 | 字段 | 说明 |
|---|---|---|
| 框架仓库路径 | `paddleDetectionPath`、`paddleClasPath`、`paddleSegPath`、`torchPath` | 子进程的工作目录。`torchPath` 指向内置 `torchtrain/`，三个 torch 框架**共用** |
| Python 环境 | `frameworkPythonMappings` | JSON，如 `{"TorchSeg": "D:/pythonEnvs/torchEnv/Scripts/python.exe"}`。键也可写 `"TorchSeg:0"` 指定某张卡 |
| Python 环境 | `gpuPythonMappings` | JSON，如 `{"0": "C:/envs/gpu0/python.exe"}`。历史遗留，优先级**低于**上者 |
| Python 环境 | `pythonEnvsBasePath` | 多环境根目录，仅供浏览 |
| conda | `condaEnv`、`condaPath` | 填了就用 `conda run -n <env>` 启动；留空时会尝试从解释器路径识别，但只有真找到 `conda` 可执行文件才启用 |
| 用户目录 | `userConfigsPath` | 用户 YAML 配置根 |
| 用户目录 | `userDatabasePath` | 用户数据与训练产物根 |
| 默认值 | `defaultFramework` | 新建项目的默认框架 |

**System Status** 面板实时展示环境体检结果：每个框架仓库的标志文件是否齐全、每个解释器能否 import 对应模块、Python 版本是否受支持。

### 为什么必须配 per-framework 解释器

Paddle 环境里没有 `torch`，torch 环境里没有 `paddle`，而 anomalib 还会钉住 Lightning 和 jsonargparse——所以 **TorchAnomaly 需要自己独立的 venv**（`torchtrain/requirements-ad.txt`，`anomalib==2.6.*`）。只配了按 GPU 的映射时，torch 任务会拿到 PaddlePaddle 的解释器；平台会在启动预检阶段拦住并明确告诉你去哪配。

---

## 12. 用户手册（应用内）

顶栏 **Manual** 按钮或页脚链接打开 `user-manual.tsx`，是一份内嵌在应用里的操作手册，与 [USER_MANUAL.md](USER_MANUAL.md) 内容同源。

---

## 13. 常见故障速查

| 现象 | 原因与处理 |
|---|---|
| 启动训练立刻 failed，提示没有 Python 环境 | Settings → Framework Python environments 里为该框架加一条映射 |
| `ModuleNotFoundError: No module named 'paddleseg' / 'torch'` | 解释器指向了另一个运行时的环境。按框架分别配置 |
| `train.py: error: unrecognized arguments: --do_eval --save_dir` | 项目框架与实际仓库路径不匹配（例如 PaddleSeg 任务跑到了 PaddleDetection 的 `train.py`） |
| `RuntimeError: The length of logits_list should equal to the types of loss config` | 分割模型的 `loss.types` 数量与架构 logits 数不符。检查模型配置，不要把 `loss:` 写进训练配置 |
| 进度条一直 0% 或显示成 2278/160000 | 分割/异常框架的进度单位是迭代数。若数值离谱，检查任务的 `totalEpochs` 是否由合并后 YAML 正确推导 |
| 分割推理「成功但 0 张结果图」 | 结果在 `added_prediction/`、`pseudo_color_prediction/` 子目录，确认扫描到了子目录 |
| PaddleSeg 推理报 `UnicodeDecodeError` | TIFF 输入。平台会自动转存 PNG；若失败，手动转好再传 |
| 异常检测 loss 曲线全是 0 | PatchCore / PaDiM 是内存库方法，没有梯度下降。这是正常的 |
| Labelme 合并/转换报「image not found」 | `imagePath` 记录的是标注时的原始路径，与上传后文件名常常不同。解析器依次尝试：imgs/（含子目录）按文件名匹配 → 按 JSON 文件名匹配。把图片改成与 JSON 同名即可修复；同名图在多个子目录时需让 `imagePath` 带上目录前缀以消歧 |
| Monitoring Loss 图早期曲线“看不到” | 旧版 X 轴直接用每 epoch 重置的 `iteration`，刻度挤成一团看似缺早期数据。现已改为分数 epoch 数值轴；悬浮显示「Epoch N · iter i/total」 |
| Monitoring 出现「Non-finite values detected」告警 | 训练日志打印了 NaN/Inf（loss、mIoU、逐类别数组等）。这些点在图上被略过；训练很可能已发散——降低学习率、关闭 AMP，或检查标注数据 |
| Console 显示 `Found inf or nan, current scale is …` | AMP 梯度溢出（Paddle AMP 自动把 loss scale 减半，该步被跳过）。早期偶尔几次正常；反复出现说明梯度持续溢出——降学习率、检查标注/box，或关 AMP。Monitoring 的「AMP loss-scale overflow」告警会汇总次数与 scale 变化 |
| 任务 failed，错误以「训练进程原生崩溃（0xC0000005…）」开头 | 进程在 C/C++ 层崩溃（访问冲突），不是配置或数据错误。读错误里附带的 workerlog.0 尾部；换一块 GPU/环境重试，去掉重增强（如 RandomExpand）、降低 batch，并把 snapshot_epoch 调小以缩短 resume 损失 |
| 停止训练后任务显示 failed | 旧版本行为。当前版本手动停止会写 `stopped` |
| 停不掉训练，显存一直被占 | 服务在任务运行期间重启过，进程句柄已丢失。用 `nvidia-smi` 找到 PID 手工结束 |
| 登录后一片空、项目全没了 | `DATABASE_URL` 指错，SQLite 新建了空库。看服务启动日志里的醒目告警 |
| 重启服务后需要重新登录 | 会话在内存里，重启即失效。这是已知限制 |
| 创建任务报「存储空间不足」 | 配额检查会预留 5 GB。联系 admin 扩容或清理数据 |
| 上传大数据集失败 | 用分片上传路径；确认 `userDatabasePath` 已配置且磁盘有空间 |
| EfficientAD 首次运行卡在下载 | 它会拉教师模型和 ImageNette（约 1.5 GB）。离线机器需预热缓存 |
| Threshold analysis 创建报 400「metric: COCO」 | 只有 COCO metric 在 `--output_eval` 下写 `bbox.json`；VOC 配置无法分析 |
| Threshold analysis 任务 failed 且日志写「snapshot failed」 | eval 成功但生成 `analysis.json` 失败（anno json 缺失/损坏、输出目录不可写）。看 outputLog 尾部原因 |
| Threshold analysis 的 OK 图统计为 0 | EvalDataset 没生效 `allow_empty` 时无标注图被 COCODataSet 丢弃。平台命令强制 `EvalDataset.allow_empty=true`；若手动跑过 eval 记得带上 |
| Threshold analysis 覆盖标注集报「categories do not match」 | 覆盖 anno json 的类别必须与原评估集 id+name 顺序一致，否则 category_id 与 num_classes 错位 |
| 阈值表格里 NMS IoU 灰着 | 模型不是 MultiClassNMS，或要求的值不低于模型 `nms_threshold`（只能调得更严） |
