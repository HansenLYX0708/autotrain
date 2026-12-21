# REST 接口参考

## 工程中心回传与实验

- `GET /api/engineering-access`（管理员）返回 `data.policy` 和项目选项 `data.projects`。同源管理员 `PUT` 完整提交 `{enabled,inventory,datasetProjects,catalog,review,training}`；除 `datasetProjects` 外均为布尔值。`datasetProjects` 为 `null` 时跟随节点，数组为允许共享路径的项目 ID（最多 500 个）。策略原子写入 SQLite 数据库文件旁的 `<数据库文件>.engineering-access.json`，迁移备份时一并保留。文件不存在时沿用原有权限，损坏或读取失败时工程请求返回 503。
- 总开关关闭或对应授权不足返回 403。`inventory` 控制环境；`catalog` 控制目录；`review` 控制 `engineering-link` 和 `annotation/engineering-review`；`training` 和 `catalog` 同时开启才允许 `engineering-round` 以及工程中心命名的 `cycle_<32位小写十六进制>_<1–10>` 任务创建、启动和 `_eval` 评测创建。节点派单前检查 `HEAD /api/engineering-round`（管理员，通过为 204）。这些限制叠加在原有角色检查之上。

- `POST /api/engineering-inventory`（管理员，只读，禁止缓存）：`{"projects":["项目ID"],"gpus":["0"]}`，两项必填。返回 `{success:true,data:{version,platform,nodeVersion,storage,devices,environments,datasets,truncated}}`。`devices` 仅含指定编号的 NVIDIA 设备（显存 MiB），读取失败为空。`environments` 按框架和 GPU 返回 `pythonPath,repo,pythonFound,repoFound`，未配置为 null，仅检查路径，不导入框架。`datasets` 按项目过滤，按 ID 最多 1000 项，`root` 按所有者解析，无法解析为 null。版本来自应用包。无登录 401，非管理员 403，参数错误 400。此接口包含本机路径，与分享目录分离。

- `GET /api/engineering-catalog` 另含 `configs` 及 `jobs[].configId`，不传训练 YAML 正文。
- `POST /api/engineering-link`（管理员）：`set,projectId,datasetId?`，返回源标注集的原图摘要列表、复核数量、标注摘要；指定同项目数据集则额外核对 COCO 索引与训练/验证图片内容并返回分区摘要。
- `POST /api/engineering-round`（管理员）：`projectId,model,dataset,config,name,gpu,framework?`。支持 TorchDet（默认）及 PaddleDetection，返回 `new/pending/running/evaluate/evaluating/complete` 或失败状态。待验证时返回服务端解析的配置、权重位置及 `kind`（`eval` 或 `analysis`）；完成时返回精简 `job,evaluation`。查询不启动作业。浏览器或授权节点调用原有 training-jobs 和 validation-jobs 接口。

## AgentTest 待标注导入

`POST /api/annotation/engineering-review`：管理员同源请求，`X-Review-Import: confirm`，表单 `manifest` 为 `agenttest-review-v1`（`source,set,model,drill,name,labels,images`，其中 images 是按顺序排列的 SHA-256），多个 `image` 对应原图。1–128 张，单图 ≤64 MiB、≤1600 万像素，合计 ≤512 MiB。校验图片摘要、格式和类别，返回 `{success:true,data:{id,images,set}}`。同一所有者重复导入返回 409。只创建未标注的定位项目，不启动训练。

## AgentTest 只读目录

检测评测新增 `validations[].frames[{image,sha256,hits:[{category,box,score}]}]`，只包含图片 ID、原文件 SHA-256 及当前评测工作点下的正确检出框。类别为该评测的数组下标，框为 xywh，误报和漏检仍在 `errors`。每次评测最多约 768 KiB，优先有错误的图片；目录中所有评测的帧预算共 2 MiB，按更新时间优先，整帧保留或省略。缺帧与 `hits:[]` 语义不同。没有新增图片读取 API，不传文件名、路径或图片数据。

`autotrain-catalog-v1` 新增可选 `validations[]` 和 `jobs[].files[].bytes`。仅分享账号可见的 ValidationJob，`analysis` 仅管理员可见。白名单提取训练关联、名称、状态、评测类型、时间、样本量、COCO 指标、分割及异常指标、类别指标（最多 512 类，超出标记 truncated）、协议及性能信息；不发送 resultJson 原文、日志、配置路径、图像、完整预测或人工调参报告。比例为 0–1，未测、无效或缺失字段为 null。历史记录无 `resultJson.engineering` 时不反查当前目录猜测历史样本身份。

新版检测证据增加 `annotationSha256`、`errorsTruncated` 和 `errors[{image,category,kind,box,instance,score}]`。`image` 为 COCO 图片 ID，`category` 是当前评测类别数组下标，`kind` 为 fn 或 fp，框为 xywh，漏检保留评测器标注索引，误报保留置信度。每次最多 2,000 个错误；目录错误明细预算 3 MiB，超限任务标记截断，不据此分析完整变化。`null` 表示没有可用明细，空数组只有在未截断且汇总错误为零时代表无错误。

`GET /api/engineering-catalog` 需要登录，以 `buildUserFilter` 过滤项目、数据集、模型、训练和部署登记。返回 `{success:true,data:{schema:"autotrain-catalog-v1",generated,projects,datasets,models,jobs,deployed}}`，禁止缓存。`jobs` 包含进度和框架单位、合并 YAML 的 SHA-256、`indexStatus` 与 `files[{name,sha256}]`，不包含命令、配置正文、绝对路径或权重内容。文件名相对导出目录，不读取部署登记中手工填写的路径。

仅索引所属用户 `jobs/<任务>/export_model` 下常用模型文件（`.onnx/.pdmodel/.pdiparams/.json/.pt/.torchscript/.data/.bin`）；定位任务按实际输出目录名定位且必须直接位于用户 jobs 下。跳过不受支持的格式，不跟随符号链接。每目录树最多 3 层子目录、512 项、64 个文件，每次请求最多读取 8 GiB，优先最近更新任务。缺失、越界、读取不完整或超预算的任务显示 `unavailable`，无可索引文件显示 `empty`。导出目录是当前快照，不是不可变的训练来源证明。

路由文件位于 `src/app/api/**/route.ts`，均运行在 Node runtime（会访问文件系统与子进程）。

## 通用约定

**鉴权**：Cookie `auth-token`（`httpOnly`、`sameSite=strict`、7 天）。下表「鉴权」列含义：

| 标记 | 含义 | 实现 |
|---|---|---|
| — | **无鉴权**（当前事实，非设计意图） | |
| 登录 | 需要有效会话 | `requireAuth` / `getCurrentUser` |
| 归属 | 需要登录且该行属于调用者（admin 不限） | `requireOwnedScope` |
| admin | 仅管理员 | `requireAdmin` |

**数据可见性**：列表接口对普通用户过滤 `userId = 自己 OR userId = null`（`buildUserFilter`），admin 不过滤。无主行（`userId = null`）对所有人可见，这是用户系统上线前历史数据的兼容行为。

**响应包络不统一**（历史原因）：存在 `{ success, data }`、`{ data, pagination }`、裸对象三种。下表在「返回」列注明。新增接口请统一用 `{ success, data | error }`。

**错误体**：`{ error: string, message?: string }` 或 `{ success: false, error: string }`。

---

## 目录

- [认证与用户](#认证与用户)
- [项目](#项目)
- [数据集](#数据集)
- [模型配置](#模型配置)
- [训练配置](#训练配置)
- [训练任务](#训练任务)
- [检查点与导出](#检查点与导出)
- [验证（评估/推理）](#验证评估推理)
- [发布模型](#发布模型)
- [系统与监控](#系统与监控)
- [其他](#其他)

---

## 认证与用户

### `POST /api/auth`

单入口，用 `body.action` 分派。**无需鉴权**（`logout`/`changePassword` 自行校验 cookie）。

| action | body | 行为 |
|---|---|---|
| `login` | `username`, `password` | 校验后生成 token 写入内存会话 + 下发 cookie。账号 `status !== 'active'` 返回 403 |
| `register` | `username`, `password` | 密码 ≥ 6 位；`default` 为保留名；**第一个注册的用户自动为 admin**；同时创建用户配置目录与数据目录 |
| `logout` | — | 删除会话并清 cookie |
| `changePassword` | `oldPassword`, `newPassword` | 新密码 ≥ 6 位。**不会吊销其它会话** |

### `GET /api/auth`

当前用户信息。返回 `{ success, data: { id, username, role, status, createdAt } }`；未登录 401。

### `GET /api/users`

**admin**。全部用户列表（`maxStorageQuota` 序列化为字符串）。返回 `{ success, data }`。

### `POST /api/users`

**admin**。body：`username`, `password`, `role`（默认 `user`）, `maxStorageQuota`。密码 ≥ 6 位，`default` 保留。

### `PUT /api/users?id=<userId>`

**admin**。body：`username`, `role`, `status`, `password`, `maxStorageQuota`（均可选）。

### `DELETE /api/users?id=<userId>`

**admin**。拒绝删除**最后一个 admin**。用户的业务数据不会被删，只是 `userId` 置 null（随后对所有用户可见）。

### `GET /api/users/storage`

**登录**。当前用户的存储信息。递归统计 `{userDatabasePath}/{username}` 的实际大小。

返回 `{ success, data: { userId, username, maxStorageQuota, usedStorage, availableStorage, userDatabasePath } }`。

### `POST /api/users/storage`

**admin**。body：`userId` 或 `username`，查询任意用户的存储信息。（注意方法是 POST，注释里的 `?userId=` 写法已过时。）

---

## 项目

### `GET /api/projects`

**登录**。项目列表，含各关联实体计数。

- 无参数时行为不变：按 `createdAt` 倒序返回全部项目（供各页面下拉框使用），响应 `{success,data}`。
- 带任一参数 `limit` / `page` / `pageSize` / `q` 时改用分页响应 `{success,data,total,page,pageSize}`，按 `updatedAt` 倒序：
  - `limit`：返回最近 N 条（1–100）。
  - `page`（1 起）+ `pageSize`（1–100，默认 12）：分页返回。
  - `q`：名称/描述大小写不敏感包含匹配；两种模式均可用。

### `POST /api/projects`

**登录**。创建项目。`task` 由 `resolveTask(framework, task)` 归一化。

### `GET /api/projects/[id]`

**归属**。单个项目及其关联数据。

### `PUT /api/projects/[id]`

**归属**。更新名称/描述/框架/任务/状态。切换 `framework` 会重新推导 `task`。

### `DELETE /api/projects/[id]`

**归属**。**级联删除**其下全部数据集、模型、训练配置、训练任务、验证任务。

---

## 数据集

### `GET /api/datasets?projectId=<id>`

**登录**。数据集列表（含项目信息）。每行带 `user: { id, username }` 与计算字段
`resolvedDatasetDir`：相对 `datasetDir`（如 `COCO/tiny`）按
`{userDatabasePath}/{ownerUsername}/{datasetDir}` 解析为绝对路径；绝对路径原样返回。
`GET /api/datasets/[id]` 同样返回这两个字段。

- 无 `page` / `pageSize` 参数时返回全部行，响应 `{success,data}`（供各页面下拉框使用）。
- 带 `page`（1 起）或 `pageSize`（1–100，默认 10）时分页，响应 `{success,data,total,page,pageSize}`。
- `q`：按名称包含匹配；分页与否均可用。

### `POST /api/datasets`

**登录**。创建数据集记录。body 字段：

- 公共：`name`, `description`, `projectId`, `format`, `datasetDir`, `username`
- COCO / PaddleSeg：`trainImagePath`, `trainAnnoPath`, `evalImagePath`, `evalAnnoPath`
- AnomalyFolder：`normalDir`（必填）, `normalTestDir`, `abnormalDir`, `maskDir`
- 统计：`numClasses`, `numAnnotations`, `numTrainImages`, `numEvalImages`

AnomalyFolder 的名称会被 slug 化（anomalib 用 datamodule `name` 拼结果路径，必须是安全路径段）；发现 `.tif` 文件时会给出告警（anomalib 经 PIL 读取，16-bit TIFF 不保证可用）。

### `GET | PUT | PATCH | DELETE /api/datasets/[id]`

**归属**。`PATCH` 只接受白名单字段——历史上它把整个 body 透传给 `db.dataset.update`，调用方可以改写 `userId`（把数据送给/抢走别人）甚至 `id`。

### `GET /api/datasets/available`

**登录**。扫描 `{userDatabasePath}/{username}` 下磁盘上真实存在的数据集目录（COCO 与 labelme 两种布局），用于「导入已有数据」。

### `DELETE /api/datasets/available?name=<datasetName>`

**登录**。从文件系统删除该数据集目录。找不到时返回 404 并回显搜索过的路径。

### `POST /api/datasets/upload`

**登录**。multipart 一次性上传：`files[]`, `format`（`COCO` \| `labelme`）, `datasetName`。名称只允许字母数字下划线连字符；同名已存在则报错。

### `POST /api/datasets/upload/init`

**登录**。分片上传初始化，同时创建 `UploadTask` 行（`source='browser'`）。body：`datasetName`, `format`（`COCO` \| `labelme` \| `annotation`）, `totalFiles`, `totalSize`, `files`, `confirmedOverwrite`。**此处做存储配额检查**，不足返回 403；同名 labelme 且未确认时返回 `requiresConfirmation`；`annotation` 格式目标为 `{userDatabasePath}/{username}/annotation/{datasetName}`，同名目录存在时**合并**（同名文件覆盖、新文件追加，不清空、不确认，`overwrite=false`）。传 `resumeUploadId` + `files` 可恢复既有任务，返回各文件已上传的分片下标。

### `POST /api/datasets/upload/chunk`

**登录** + 校验 `uploadId` 属于本人且任务仍在 `uploading`。两种形态：

- 批量：`uploadId`, `manifest`（JSON `[{relativePath, chunkIndex, totalChunks}]`），以及 `file0..fileN`（Blob，与 manifest 同序），一次请求最多 200 个分片，只做一次进度写库。
- 兼容旧形态：`uploadId`, `relativePath`, `chunkIndex`, `totalChunks`, `chunk`。

`relativePath` 经 `safeRelativePath` 校验（拒绝绝对路径、盘符、`..`、反斜杠逃逸、NUL）。

### `POST /api/datasets/upload/complete`

**登录**。body：`uploadId`, `files`。目标目录一律取自 `UploadTask.targetDir`（不接受客户端传入）；单分片文件直接 rename，多分片文件流式拼接（不再整文件 Buffer.concat）。状态置 `finalizing` → `completed`/`failed`；labelme overwrite 会先清空既有目录。

### `GET /api/upload-tasks`

**登录**。服务端分页：`?page=1&pageSize=20`（pageSize 1–100，默认 20），返回 `{success, data, total, page, pageSize}`，每行附 `username`（任务所有者）。普通用户只见本人任务；**admin** 可见全部，并可加 `?userId=<id>` 按单个用户过滤（普通用户的该参数被忽略）。读取时会把仍停在 `pending`/`uploading`/`finalizing` 且没有活动 runner 的 server 任务标记为 `failed`（“Interrupted by server restart”）。

### `DELETE /api/upload-tasks`

**登录**。批量删除范围内所有**非活动**任务记录（非 `pending`/`uploading`/`finalizing`）：普通用户删自己的，admin 删全部（或加 `?userId=<id>` 只删某用户的）。返回 `{success, deleted}`；只删记录，不动数据集文件。

### `GET /api/upload-tasks/[id]` / `DELETE /api/upload-tasks/[id]`

**登录** + 本人任务（admin 不限）。DELETE 仅允许非活动状态（先 cancel），只删记录不删数据目录。

### `POST /api/upload-tasks/[id]/cancel`

**登录** + 本人任务（admin 不限）。server 任务置取消标志（runner 自行清理半成品目录）；browser 任务标记 `cancelled` 使后续 chunk 被拒，并删除 `.uploads/<id>` 临时目录（按**任务所有者**的用户名解析）。已完成任务的 `targetDir` 不会被删除。

### `POST /api/upload-tasks/server-import`

**登录**（与 `/api/fs/browse` 同一访问策略）。body：`sourcePath`, `datasetName`, `format`, `confirmedOverwrite`。校验 sourcePath 是存在目录、配额按源目录大小计算，规则与 upload/init 相同；立即返回任务并异步在进程内复制（4 并发、每秒最多一次进度写库）。

### `POST /api/datasets/parse`

**登录**。body：`datasetId`, `annotationPath`, `imageDir`。解析标注并**写回**数据集统计（`numClasses` / `numAnnotations` / `numTrainImages` / `numEvalImages` / `classStats`）。相对路径一律按**数据集所有者**（`dataset.userId`）的用户目录解析——管理员解析他人数据集时不会落到自己的目录。

### `GET /api/datasets/parse?path=<file>&datasetDir=<dir>`

**登录**。只解析不落库，用于上传后的预览。

### `GET /api/datasets/samples?datasetId=<id>&categoryId=<id>&limit=20`

**登录**。按类别抽样返回样本图片与标注，供数据集预览使用。COCO 读标注 JSON，PaddleSeg 读列表文件。相对 `datasetDir` 同样按数据集所有者的用户目录解析（`resolveDatasetRoot`）。

### `GET /api/datasets/image?path=<abs>&colorize=1&classes=<n>`

**无鉴权**。提供数据集图片/掩码文件。

- 路径含 `..` 返回 403（仅此一道防线）
- TIFF/TIF 一律转码为 PNG（浏览器不显示 TIFF）
- `colorize=1` 且源图解码为**单通道**时，按 `src/lib/seg-colors.ts` 的 VOC 调色板把 class id 映射成伪彩色 PNG；多通道输入原样返回，以便已有的 PaddleSeg 伪彩色掩码继续可用
- `thumb=<px>`（32–1024）返回等比缩小的 JPEG（q80，`fit:inside`，不放大），用于相似图片网格等缩略图场景

### `POST /api/datasets/labelme-to-coco`

**登录**。把 labelme 标注转换为 COCO 格式。

按 `imagePath` 文件名解析上传后的图片位置，支持两种路径分隔符与 `imgs/` 子目录；找不到时回退按 JSON 文件名（`xxx.json` ↔ `xxx.<ext>`）匹配——规则集中在 `src/lib/labelme-images.ts`。输出目录已存在且非空、或 train/val 转换后为空时返回 400。成功响应 `stats.skippedCount` / `stats.skipped` 报告跳过的样本，`stats.matchedByJsonName` 记录按 JSON 文件名匹配上的数量。

### `POST /api/datasets/labelme-to-paddleseg`

**登录**。把 labelme 多边形标注转为 PaddleSeg 布局（`{userDb}/{user}/PaddleSeg/{name}/data/`）：`JPEGImages/`、`Annotations/`（8-bit 调色板 PNG）、`train.txt`、`val.txt`、`class_names.txt`。类别顺序确定（0 恒为 `_background_`），多边形按 even-odd 扫描线填充且后者覆盖前者。详见 [ARCHITECTURE.md §14](ARCHITECTURE.md#14-数据集处理管线)。

### `POST /api/datasets/merge-labelme`

**登录**。把一批 labelme 标注合并进既有 COCO 数据集。body：`action`（`verify` / `merge`）, `cocoDataset`, `labelmeDataset`, `trainRatio`, `valRatio`, `addCategories?: string[]`。

`addCategories` 是用户选择导入的新类别名，省略等于空数组。未选择的新类别标注不复制，图片仍保留。Verify 返回类别差异、`labelme.shapeCounts`、`planned.addedCategories` / `droppedCategories` / `droppedAnnotations`（源样本全部 shape 数，尚未按比例抽样），以及 `labelme.matchedByJsonName`——有多少样本的图片是按 JSON 文件名（而非 `imagePath`）匹配上的。图片解析同样走 `labelme-images` 共享解析器（子目录、JSON 名回退、BOM、重名按 imagePath 尾部目录消歧、同一图片被两个 JSON 引用报 invalid）。Merge 重新验证目标 train/val 类别名和 ID 一致性，同步新类别 ID、统计、数据集 YAML 和已有配置/类别名称文件。

---

## 模型配置

### `GET /api/models?projectId=<id>`

**登录**。模型配置列表。分页参数与 `GET /api/datasets` 相同：无 `page` / `pageSize` 时
返回全部 `{success,data}`；带参数时 `{success,data,total,page,pageSize}`（pageSize 1–100，
默认 10）；`q` 按名称包含匹配。

### `POST /api/models`

**登录**。创建模型配置。

### `GET | PUT | DELETE /api/models/[id]`

**登录 + 归属校验**。`PUT` 接受 `name`, `description`, `yamlConfig`；保存时会**把 YAML 同步写回**用户配置目录下的同名文件（best-effort），避免文件与数据库行漂移。文件名规则与导入接口一致，因此编辑是原地覆盖。

### `GET /api/models/import?projectId=<id>`

**登录**。列出可导入的模型配置：**框架专属的默认模板** + 该用户配置目录下的 YAML 文件。

默认模板存放在 `{userConfigsPath}/{默认文件夹}/models/`，文件夹名由 `getDefaultFolderName(framework)`（`src/lib/default-configs.ts`）决定：

| 框架 | 文件夹 |
|---|---|
| PaddleSeg | `defaultSeg/` |
| TorchSeg | `defaultTorchSeg/` |
| TorchDet | `defaultTorchDet/` |
| PaddleDetection | `default/` |
| PaddleClas | `defaultClas/` |
| TorchAnomaly | `defaultTorchAnomaly/` |

首次访问时会用内置的 starter 配置**播种**该目录，保证新装环境下拉列表不为空。torch 框架单独建目录是因为——虽然它们复用 Paddle 的配置 *schema*，但架构不同（`PPLiteSeg` 的模板对 TorchSeg 毫无用处）。`userConfigsPath` 未配置时退回 `{框架仓库}/configs/autotrain/models/default/`。

响应 `data.defaultConfigDir` 是实际扫描的默认目录绝对路径，供创建页显示放置模板的位置。GET 每次重新扫描 `.yml` / `.yaml` 文件。

### `POST /api/models/import`

**登录**。body：`projectId`, `name`, `description`, `yamlContent`, `isDefault`, `configPath`。导入并落库，同时用 `parseModelParams` 推导展示列。

---

## 训练配置

### `GET /api/training-configs?projectId=<id>&page=1&limit=<n>`

**登录**。训练配置列表。仅当带 `page` / `limit` / `pageSize`（`pageSize` 是 `limit` 的
别名，1–100，默认 10）之一时才分页；无分页参数时返回全部行（供各页面下拉框使用）。
`q` 按名称包含匹配。返回 `{ data, total, page, pageSize, pagination: { page, limit, total, totalPages } }`；
不分页时 `pagination` 为 `{ page: 1, limit: 行数, total: 行数, totalPages: 1 }`。

### `POST /api/training-configs`

**登录**。创建。body 可带全部标量列（`epoch`, `batchSize`, `baseLr`, `momentum`, `weightDecay`, `scheduler`, `warmupEpochs`, `maxEpochs`, `workerNum`, `evalHeight`, `evalWidth`, `useGpu`, `logIter`, `saveDir`, `snapshotEpoch`, `outputDir`, `weights`, `pretrainWeights`）与 `yamlConfig`。**`yamlConfig` 是事实源**，标量列只是展示缓存。

### `GET | PUT | DELETE /api/training-configs/[id]`

**登录 + 归属校验**。`PUT` 接受 `name`, `yamlConfig`，并同步写回磁盘文件。

### `GET /api/training-configs/import?projectId=<id>`

**登录**。列出可导入的训练配置。与模型导入同一套机制，只是子目录是 `training/`：`{userConfigsPath}/{默认文件夹}/training/` + 用户自己的配置目录。

响应同样包含 `data.defaultConfigDir`；创建页下拉与独立 Import Config 使用同一接口。

### `POST /api/training-configs/import`

**登录**。body：`projectId`, `name`, `description`, `yamlContent`, `isDefault`, `configPath`, `trainingParams`。

---

## 训练任务

### `GET /api/training-jobs`

**登录**。查询参数：`page`（默认 1）、`limit`（**默认 5**）、`status`、`projectId`、`datasetId`、`modelId`、`configId`。

返回 `{ data, pagination: { page, limit, total, totalPages } }`。每条记录额外附带：

- `trainingParams`：已解析成对象（不是字符串）
- `absoluteConfigPath`：把相对 `configPath` 按 `userConfigsPath` 解析后的绝对路径

### `POST /api/training-jobs`

**登录**。创建任务（状态 `pending`，**不会自动开始**）。

body：`projectId`, `datasetId`, `modelId`, `configId`（可选）, `name`, `gpuIds`, `useAmp`, `useVdl`, `doEval`（boolean，默认 true）。

`doEval` 保存到 `trainingParams`。开启时检查合并后 YAML 的验证标注文件可读、非空，再生成训练命令：PaddleDetection 使用 `--eval`，PaddleSeg/TorchDet/TorchSeg 使用 `--do_eval`，PaddleClas 使用 `-o Global.eval_during_train=true/false`。TorchAnomaly 的训练期验证是校准和检查点选择所必需，传 false 返回 400。

服务端依次完成：归属校验 → COCO `area` 修复 → **存储配额预检（预留 5 GB，不足 403）** → 名称 slug 化 → `gpuIds` 校验（逗号分隔的 0–63 整数，最多 16 个）→ 三段 YAML 深度合并 → 改写 `save_dir` → 落盘到 `{userConfigsPath}/{username}/jobs/{slug}.yml` → 生成 `command`/`evalCommand`/`inferCommand` → 由合并后 YAML 算出 `totalEpochs`。

常见 400：三份配置都没有 YAML 内容；框架路径未配置；`gpuIds` 非法；缺 `name`。

### `GET /api/training-jobs/[id]`

**归属**。含 project/dataset/model/config、**最近 100 条**日志、日志总数，以及 `pythonPath`（展示用，解析不到时回退裸 `python`）和 `absoluteConfigPath`。

### `PUT /api/training-jobs/[id]`

**归属**。**这是启动/停止训练的入口。**

可更新字段：`name`, `status`, `errorMessage`, `currentEpoch`, `totalEpochs`, `currentLoss`, `currentLr`, `outputDir`, `weightsPath`, `vdlLogDir`, `startedAt`, `completedAt`，以及行为参数 `resumeFrom`（见下）和 `disableValidation`。

`disableValidation`（可选 boolean，仅与 `resumeFrom` 一起使用，否则 400）：true 仅对本次续训移除 `--eval` 或 `--do_eval`，不修改原任务命令或训练参数。省略或 false 时沿用原设置。

> **`command` 被刻意拒绝**：它会被 `spawn(..., { shell: true })` 执行，接受调用方传值等于任意命令执行。

- `status: "running"`（且当前不是 running）→ 清空上次失败信息、记录活动日志，然后依次校验 command / SystemConfig / Python 解释器 / 框架目录 / **框架模块预检**，全部通过才 `spawn` 子进程。任一步失败直接把任务写成 `failed` 并附可执行的错误提示。
- `status: "stopped"`（且当前是 running）→ 先记入 `stoppingJobs` 再整树杀进程（Windows `taskkill /T /F`；POSIX 对进程组 SIGTERM → 5s 后 SIGKILL）。若本实例没有进程句柄（服务重启过），仍标记 `stopped`，但在 `errorMessage` 中提示用 `nvidia-smi` 检查孤儿进程。
- `resumeFrom`（可选，检查点**名称**而非路径）：仅在 `status: "running"` 且当前状态为 `failed`/`stopped` 时有效，否则 400。服务端用 `listResumeCheckpoints` 按名称查找（找不到或框架不支持均 400），把 `buildResumeCommand` 生成的命令传给本次启动——**不写回 `job.command`**，后续正常重启仍从头训练。活动日志记 `resume_training`，控制台日志写入一行 `[AutoTrain] Resuming from checkpoint …`。

`status` 只接受 `pending` / `running` / `completed` / `failed` / `stopped`。

### `DELETE /api/training-jobs/[id]`

**归属**。先整树杀掉进程，再删除任务（`TrainingLog` 级联删除）。

### `GET /api/training-jobs/[id]/logs`

**归属**。查询参数：`page`（默认 1）、`limit`（默认 100，**上限 1000**）、`epoch`、`minLoss`、`maxLoss`、`sort`（`asc` \| 默认 `desc`）、`fields`（`compact`）、`afterTimestamp` + `afterId`。

GET 的 `kind=eval` 参数只返回带检测、分割或异常检测验证指标的行（包括值为 0 的指标），返回 `{ job, data, pagination }`。`fields=compact` 用 Prisma `omit` 去掉 `rawLog` 列，供只画图的前端翻完整个历史。`afterTimestamp`（ISO）+ `afterId` 是游标翻页：只与 `sort=asc` 同用，两个参数必须同时给出（否则 400），过滤条件与其他过滤项 AND 组合。排序以 timestamp、id 保证分页稳定。

### `GET /api/training-jobs/[id]/console`

**归属**。读取任务输出目录下的 `autotrain-console.log`（启动进程时逐字节捕获的 stdout+stderr，见 `src/lib/job-console.ts`）。文件不存在或无 `outputDir` 时返回 `{ available: false, size: 0, amp: null }`（仍 200），前端据此回退到解析日志行。

查询参数：`maxBytes`（默认 256 KB，夹取 4 KB..1 MB）。模式：

- `download=1`：整文件流式下载，`text/plain; charset=utf-8`，`Content-Disposition: attachment; filename="<任务名 slug>-console.log"`。
- `summary=1`：轻量探测，只返回 `{ available: true, size, amp }`，不含 `text`。前端「Load console」关闭时用它维持文件大小显示与 AMP 告警。
- `q=<text>`：整文件大小写不敏感子串搜索，返回 `{ available, path, size, matches: [{line, text}], totalMatches, truncated, amp }`（matches 上限 1000，行号 1 起）。
- `offset=<字节>`：从偏移量正向读。运行中的任务绝不返回半行；任务结束后含 EOF 处的未闭合行（`includePartial`）。
- `before=<字节>`：返回以该偏移结尾的一段，用于「Load earlier」向前翻。
- 默认：文件尾部 `maxBytes`。

区间响应为 `{ available: true, path, size, start, end, text, hasMore, amp }`，永远按行边界裁剪，`end` 是**字节**偏移（多字节字符不会错位）。`amp` 是最近一次运行的 AMP loss-scale 溢出汇总（`{count, initialScale, currentScale, minScale, lastLine}`，增量扫描缓存）。非法数字参数返回 400。

### `GET /api/training-jobs/[id]/resume`

**归属**。该任务可断点续训的检查点清单（`src/lib/job-resume.ts`——只列带优化器状态、真正可恢复的检查点）。框架不支持续训时返回 `{ supported: false, saveDir: null, checkpoints: [], command: null }`；否则 `{ supported: true, saveDir, checkpoints, command }`，每个 checkpoint 含 `name` / `step` / `path` / `mtime` / `command`（对 `PUT …/resumeFrom` 将执行命令的预览，按最新在前排序），顶层 `command` 为第一个检查点的预览。

### `POST /api/training-jobs/[id]/logs`

**归属**。手工插入日志行（同时会更新父任务的进度快照）。body 为 `TrainingLog` 的字段子集。返回 201。

### `DELETE /api/training-jobs/[id]/logs`

**归属**。清空该任务的全部日志。

### `DELETE /api/training-jobs/[id]/files`

**归属**。删除该任务的检查点与导出模型文件。目录按 **slug** 定位（用原始 `job.name` 会导致带空格/大写的任务永远匹配不上自己的文件夹，删除静默失效），删除前用 `isInside` 复核包含性。

---

## 检查点与导出

### `GET /api/checkpoints`

**登录**（`?jobId=` 额外走**归属**校验）。

| 参数 | 说明 |
|---|---|
| `jobId` | 从任务解析 `save_dir`：先看命令里的 `--save_dir`（`saveDirOnCli` 框架），再看 YAML 的 `save_dir`，再看 `outputDir` |
| `dir` | 显式目录。**仅允许指向调用者自己的存储目录内**（admin 不限）；用户存储未配置时返回 400 |
| `checkExported` | `true` 时附带导出目录的存在性信息 |

按 `FRAMEWORK_META.checkpointLayout` 列举检查点（`flat` 扫 `save_dir` 下的权重文件，`nested` 找 `best_model/<weightFile>`），返回文件名、大小、修改时间。

### `GET | POST | DELETE /api/checkpoints/analysis`

**admin**。未登录 401，普通用户 403。支持 PaddleDetection / TorchDet。

- `GET ?jobId=`：返回 `{checkpoints, history}`。检查点名称由服务端枚举产生，不能提交任意文件路径；历史为此任务最近 50 条记录。
- `POST`：`{jobId, checkpoint, action:'inspect'|'kernel'|'taylor'|'ablate'|'optimize', device?:'cpu'|'gpu', target?, moduleSweep?, factors?, calibrationSamples?}`，返回任务元数据（202）。`checkpoint` 必须匹配 GET 返回的 `name`；拒绝正在训练的任务。GPU 指设备 0。
- `target`：`{group:'backbone'|'neck'|'head'}` 或 `{layer, outputChannel?, inputChannel?}`；单核查看要求 layer，通道索引由 Python 按实际形状校验。`inputChannel` 要求同时提供 `outputChannel`。`moduleSweep:true` 只用于 `ablate`，逐个消融已识别模块。
- `optimize` 需要 1–5 个 `factors`（0–2，不含 1）。每次恢复原始状态，只有 mAP 提升超过 `1e-6` 才保存当前最佳独立候选，原权重不写入。
- `taylor` 仅支持 TorchDet，不需要 target；`calibrationSamples` 为 1–64 的整数，默认 16。报告含实际样本数、imageIds、平均检测损失及模块/层/输出通道的 `mean(abs(sum(w*grad)))` 敏感度。没有梯度的层 score 为 null。固定 BN 统计和 dropout，无优化器更新。
- `GET ?taskId=`：返回状态、末尾日志；完成后带 `report`（源 SHA256、逐层统计/核值或基线和干预后的 COCO 指标、候选路径）。
- `DELETE ?taskId=`：终止运行中的分析。全应用同时仅允许一个分析；超时两小时。重启后未完成状态转 failed。

详细存储布局、指标解释、支持限制见 [CHECKPOINT_ANALYSIS.md](CHECKPOINT_ANALYSIS.md)。

### `POST /api/checkpoints/export`

**登录**。body：`jobId`, `checkpointPath`, `checkpointName`, `configPath`（可选）, `outputDir`（可选）, `format`。用 argv 数组调用框架的 export 脚本。框架没有 export 入口、框架路径未配置、或该框架没有可用 Python 环境时返回 400。

### `GET /api/checkpoints/export?path=<p>&folder=true`

**登录**。下载导出产物；`folder=true` 时打包为 zip。越界返回 403。

---

## 验证（评估/推理）

### `GET /api/validation-jobs?projectId=&status=&type=`

**登录**。验证任务列表（含项目信息）。普通用户列表排除 `type: analysis`；明确请求 `type=analysis` 需要 **admin**。

### `POST /api/validation-jobs`

**登录**。创建并可选立即执行。`type: analysis` 需要 **admin**。

body：`projectId`（必填）, `name`（必填）, `type`（`eval` \| `infer` \| `analysis`，默认 `eval`）, `trainingJobId`, `configPath`, `weightsPath`, `datasetPath`, `inferInputPath`, `inferOutputPath`, `customCommand`, `runImmediately`。

- 不传 `customCommand` 时由 `buildEvalCommand` / `buildInferCommand` 生成（与 UI 预览同源）。
- `runImmediately: true` 时用 **argv 数组** spawn（带空格的路径无需引号），`cwd` 为框架仓库，`PYTHONPATH` 指向该目录。
- **PaddleSeg + infer + TIFF 输入**会先透明转成 PNG 放进 `_input_staging`，再喂给 `predict.py`（PaddleSeg 的 `get_image_list()` 只认 JPEG/JPG/BMP/PNG）。TorchSeg 不需要。
- 结果图片扫描**递归一层**（分割结果写在 `added_prediction/`、`pseudo_color_prediction/` 子目录），跳过 `_input_staging`。
- 异常检测的 EVAL 行按 `key: value` 通配解析；推理额外读 `scores.json`，缺失或损坏时忽略而不是判失败。
- `type: 'analysis'`（阈值分析，**仅 PaddleDetection**）：要求 `configPath` 指向合并配置且 `metric: COCO`；可选 `analysisAnnoPath` + `analysisImageDir`（必须成对提供，且 anno 类别 id+name 顺序与训练评估集一致，否则 400）。命令由 `buildAnalysisCommand` 生成（`tools/eval.py --output_eval <dir>`，强制 `EvalDataset.allow_empty=true`）。输出目录 `<save_dir>/analysis/<jobId>`（无 save_dir 时回退 `<repo>/output/analysis/<jobId>`）。进程退出后把 `bbox.json` + eval anno 合并成 `analysis.json` 快照；`resultJson` 写入 `{taskKind:'det-analysis', imageCount, ng/okImageCount, gt/detCount, effective, coco, reports:[]}`。快照生成失败 → 任务判 failed。

失败原因写进 `outputLog`（本表**没有** `errorMessage` 列）。

### `GET /api/validation-jobs/[id]/analysis`

**admin + 归属查询**。返回该 analysis 任务的 `analysis.json` 快照原文（GT、全部检出、effective params）。任务非 analysis / 未完成 / 文件缺失均 404。

### `POST | DELETE /api/validation-jobs/[id]/analysis/reports`

**admin + 归属查询**。`POST` body：`{name, notes?, matchIou, drawThreshold, params: Record<catId, {scoreThreshold,minArea,minSide,nmsIou}>, summary?}`——校验数值范围后追加到 `resultJson.reports`（返回新报告，201）。`DELETE ?reportId=` 删除一条。报告纯属分析结果，不作用于部署/推理/导出。

### `GET | PUT | DELETE /api/validation-jobs/[id]`

**归属**。analysis 类型任务的读取、修改、删除，以及把任务改为 analysis 均要求 **admin**。`PUT` 可更新 `name`, `type`, `status`, `configPath`, `weightsPath`, `datasetPath`, `inferInputPath`, `inferOutputPath`, `resultJson`, `resultPath`, `outputLog`, `startedAt`, `completedAt`。

---

## 发布模型

### `GET /api/deployed-models?product=&framework=&projectId=&activeOnly=true`

**登录**。返回 `{ success, data, products }`（`products` 是可切换的产品标签集合）。

### `POST /api/deployed-models`

**登录**。注册一条发布模型。必填 `name`, `product`, `framework`, `configPath`, `weightsPath`；可选 `architecture`, `projectId`, `trainingJobId`, `exportedDir`, `metrics`, `notes`。

`(userId, product, name)` 唯一，冲突返回 **409**。成功返回 201 `{ success, data, warnings }`。

### `GET | PATCH | DELETE /api/deployed-models/[id]`

**登录**。`PATCH` 可更新 `metrics` 等元数据。

### `POST /api/deployed-models/[id]/activate`

**登录**。在**事务**内把同一 `(userId, product)` 下的其他记录置为非激活，再激活本条——「同一产品同时只有一个激活模型」由此保证。

### `DELETE /api/deployed-models/[id]/activate`

**登录**。清除激活标记（已经是非激活时为空操作）。

### `GET /api/deployed-models/active?product=X&framework=Y`

**登录**。查询当前激活的模型，供外部推理服务拉取。

---

## 系统与监控

### `GET /api/settings`

**admin**。系统配置；不存在时创建默认记录。`torchPath` 在内置 `torchtrain/` 目录确实存在于服务旁时给出可用默认值。

### `PUT /api/settings`

**admin**。body：`condaEnv`, `condaPath`, `pythonEnvsBasePath`, `gpuPythonMappings`, `frameworkPythonMappings`, `userConfigsPath`, `userDatabasePath`, `paddleDetectionPath`, `paddleClasPath`, `paddleSegPath`, `torchPath`, `defaultFramework`。

### `GET /api/system/gpu`

**无鉴权**（登录页会轮询）。执行 `nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader,nounits`（5s 超时）。

返回 `{ success, data: { gpus[], cpu: { usage, memoryUsed, memoryTotal }, hasNvidia, platform } }`。无 NVIDIA 卡时 `gpus` 退化为一条「CPU (No GPU detected)」；**发生异常也返回 HTTP 200 + 默认数据**，以免打挂 UI。

### `GET /api/system/gpu-usage`

**无鉴权**。从正在运行的训练任务视角汇总 GPU 占用。

### `GET /api/system/environment-check`

**无鉴权**。对每个框架校验 `requiredFiles` 是否存在；对每个配置过的解释器起一个短命 Python 进程探测模块可用性与版本（接受 3.7–3.12）。

返回 `{ success, data: { validGpus, frameworks: {...}, paddleDetection: { isValid }, ... } }`。**只报告，不安装。**

### `GET /api/dashboard/stats`

**登录**。返回 `{ success, data: { totalProjects, totalDatasets, totalModels, runningTrainingJobs, completedTrainingJobs, pendingTrainingJobs, failedTrainingJobs, gpuMetrics[] } }`。

项目只统计 `status = 'active'`。`gpuMetrics` 来自 `GpuMetric` 表，而**当前没有任何代码写这张表**，因此通常为空。

### `GET /api/activity-logs`

**登录**。当前用户最近 **10** 条活动。

### `POST /api/activity-logs`

**登录**。body：`action`, `entityType`, `entityId`, `entityName`, `details`。服务端内部一般直接调用 `logActivity()` 而不走 HTTP。

### `POST /api/init-defaults`

**admin**。为新装环境播种一套示例项目/数据集/模型/训练配置（YAML 内容是该路由文件里的内联常量，与 `src/lib/default-configs.ts` 的 starter 模板是两套东西），全部**归属调用的 admin**。

> 该接口原先无鉴权且创建无主行（`userId: null`），而无主行对所有用户可见——等于匿名请求可以往每个账号里注入一个项目。现已收紧。

### `GET /api/init-defaults`

**登录**。检查默认数据是否已存在。

---

## 其他

### `GET /api/images`

**无鉴权**。

- `?path=<abs>`：直接返回图片字节（`Cache-Control: public, max-age=3600`）
- `?action=list&dir=<abs>`：列出目录内图片（`.jpg/.jpeg/.png/.bmp/.gif/.tiff/.webp`），按修改时间倒序，返回 `{ success, data: { dir, images[], imageCount } }`；目录不存在时返回**成功**加空数组

### `POST /api/annotation/save`

**无鉴权**。body：`fileName`, `annotation`。保存标注 JSON 文件。

### `GET /api/annotation/save`

**无鉴权**。列出已保存的标注。

### `GET | POST /api/annotation/projects`

**管理员**。新的完整标注项目接口，只访问当前管理员自己的文件。

- `POST`：body 为 `autotrain-localization` v1 项目（`id` UUID、`name`、`labels`、`keypointNames`、`images`）或 `autotrain-segmentation` v1 项目（`classes` 首项必须 `_background_`、2–255 个、`images`）。按 `format` 分派校验；允许未完成草稿。返回 `{success:true,data:{id}}`。无效数据返回 400，大于 20 MB 返回 413。
- 保存路径：`annotations/{userId}/projects/{id}.json`，先写临时文件再原子替换。项目含旋转框、实例关键点、可见性、采集批次、划分和确认状态（分割集合为类模板 + 图片记录），不含原图，不修改数据库。每次保存同时把集合标记为 active 并重置自动归档计时（保存已归档集合会重新激活它）。
- 分割集合的像素掩码存于同目录 `<id>.masks/<sha1(image.name)>.png`（8 位调色板 PNG，调色板索引 == 类别 id，255 = `__ignore__`）。列举/删除/改名/上传图片对两种格式一致；删除集合同时删除掩码目录。
- 生命周期元数据存于同目录的 `<id>.meta.json` 边车文件（`src/lib/annotation-store.ts`）：`{status, activeSince, archivedAt?, archivedReason?: 'auto'|'manual', createdAt}`。无边车文件视为 active，`activeSince`/`createdAt` 取项目文件 mtime/birthtime——因此早于 7 天的历史集合在首次列举时自动归档（有意行为）。懒归档在 list/get 时应用并持久化。`ARCHIVE_AFTER_DAYS = 7`，自**最后一次保存**起算。
- `GET ?status=active|archived|all&q=`（默认 `active`，数据集导入对话框和编辑器「打开已保存项目」只见 active）：返回 `{success:true,data:[{id,name,kind,images,reviewedImages,instances,labels,status,activeSince,archiveAt,archivedAt,archivedReason,createdAt,modified,imageFolder?,imagesRoot?}]}`，`archiveAt` 仅 active 时返回（activeSince+7d）。`kind` 为 `localization` / `segmentation`；分割集合的 `instances` 为掩码文件数、`labels` 为前景类数（classes.length−1）。`imageFolder` 为 meta 边车中记录的相对图片目录（`annotation/<上传目录>/<所选顶层目录>`），`imagesRoot` 为其解析后的绝对路径（`userDatabasePath/<username>/annotation/<imageFolder>`，需经 `isInside` 校验）。
- `GET ?id=<UUID>`：返回 `{success:true, data: 完整项目, meta: {imageFolder, imagesRoot}}`；分割集合的 meta 另含 `maskNames`（已有掩码的图片名列表）。归档集合也可读取；非法 ID 返回 400，不存在/非本人项目返回 404。

### `PATCH | DELETE /api/annotation/projects/[id]`

**管理员**，同样只限当前管理员自己的存储目录。

- `PATCH`：`{name?, status?: 'active'|'archived', imageFolder?}`，至少一项。改名原子重写项目 JSON 并重新校验；激活把 `activeSince` 重置为现在，归档记 `archivedAt`/`archivedReason: 'manual'`。`imageFolder` 必须是正斜杠相对路径（无 `..`、反斜杠或盘符，各段非空），写入 meta 边车；保存/改名/状态切换都会保留它。
- `DELETE`：删除项目 JSON 和 meta 边车；不触碰源图片。

### `GET /api/annotation/projects/[id]/images`

**管理员**。基于 `imageFolder` 链接的服务器图片：

- 无参数：`{success, data: {imagesRoot, names[]}}` —— 项目图片名中实际存在于 imagesRoot 下的列表。
- `?name=<image.name>`：返回图片字节（按扩展名给 Content-Type，`isInside` 校验，越界/不存在返回 404）。

### `GET | PUT | DELETE /api/annotation/projects/[id]/masks`

**管理员**，仅 `autotrain-segmentation` 集合；`name` 必须是项目自身的图片名。

- `GET ?name=`：无掩码返回 404；否则解码存储 PNG 并返回原始标签字节（`application/octet-stream` + `X-Mask-Width`/`X-Mask-Height` 头）。
- `PUT ?name=`：body 为 w×h 原始标签字节（`X-Mask-Encoding: gzip` 表示 gzip 压缩）。校验长度等于图片记录的 w×h、每个值 < classes.length 或 == 255（否则 400 列出非法 id）。原子写入（临时文件+改名）调色板 PNG，并刷新集合 `activeSince`。
- `DELETE ?name=`：删除该图的掩码。

### `POST /api/annotation/projects/[id]/masks/import`

**管理员**。multipart：`files[]` 掩码文件 + `names`（JSON 数组，每个文件对应的项目图片名，客户端按文件名主干匹配）+ `overwrite`（'1'/'0'）+ 可选 `sourceClasses`（JSON 字符串数组，源模板类别名；给出时按**名字**把 id 重映射到项目类别，源中缺失的名字拒绝该文件）。尺寸必须等于图片记录。成功导入的图片在项目中标记 `reviewed:false, source:'imported'`，路由会改写并保存项目 JSON。返回 `{imported, skipped, rejected}`（napari 报告措辞）。

### `POST /api/annotation/projects/[id]/template`

**管理员**。body `{classes: string[], remap: number[256]}`：按 segProjectSchema 校验新类别表，把每个已存掩码经 remap 重写（解码→重映射→编码，逐文件原子），然后保存新类别的项目。用于模板改动涉及重排/删除类别时；纯改名/追加可传恒等 remap。返回更新后的项目。

Labelme→COCO、Labelme→PaddleSeg、合并 Labelme 到 COCO 三个旧转换接口遇到 `point` 或 `flags.autotrain_obb=true` 时返回 400，提示使用定位数据准备工具，避免悄悄丢失关键点/方向监督。

### `GET /api/fs/browse`

**登录**。服务器文件系统的只读目录列举（不返回文件内容），供 Validation 推理输入/输出等路径选择器浏览服务器路径。

- `?path=<abs>`：列出该目录；缺省或为空时列出文件系统根（Windows 为存在的盘符，其它为 `/`）。
- `?images=1`：除目录外同时列出图片文件（`.jpg/.jpeg/.png/.bmp/.gif/.tif/.tiff/.webp`，不区分大小写）；否则只返回目录。
- 返回 `{success,data:{path,parent,entries:[{name,path,type}],truncated}}`；`path`/`parent` 在根列表时为 `null`，目录优先、按名称数字序排序，最多 2000 项（`truncated` 标记）。路径不存在或不是目录返回 400。

### `GET /api`

健康检查，返回 `{ message: "Hello, world!" }`。

---

## 编写新接口时的强制约定

摘自 [../AGENTS.md](../AGENTS.md#api-routes)：

1. 每个 `[id]` 路由**必须**调用 `requireOwnedScope(request, id)` 并用 `findFirst({ where: scope.where })` 查询。按裸 `{ id }` 查再操作就是 IDOR。
2. **绝不**从请求体接受 `command`。命令由服务端生成并以 `shell: true` 执行。
3. 命令字符串**必须**由 `src/lib/job-commands.ts` 构造，不许手拼——它同时被 UI 预览 import，这是两边不漂移的唯一保证。
4. 解释器**必须**用 `resolvePythonPath(framework, gpuId, systemConfig)` 解析，不要直接读 `gpuPythonMappings`。
5. 任何进入路径段的用户字符串必须过 `toSafeSlug`；任何拼好的路径在销毁性操作前必须过 `isInside`。
6. PATCH 类接口必须白名单字段，绝不把 body 整体透传给 `update({ data: body })`。

## 定位数据导入与模型预标注

### `POST /api/datasets/import-localization`

管理员专用，只读取当前用户保存的标注项目。JSON 参数：

- `annotationProjectId`：已保存标注项目 UUID，必须是 active 集合（已归档集合报「Annotation set is archived; reactivate it on the Annotation page first」）；`imagesRoot`：服务器原图绝对目录。
- `name`：数据版本名称；`task`：`obb` / `pose` / `detect`。
- `detect`：纯 TypeScript 导出标准 COCO 检测数据集到 `userDatabasePath/<username>/COCO/<slug>`（`data/{train,val,test}` 保留子目录结构 + `data/annotations/instance_{train,val,test}.json`），不需要 torchPath 或 Python 环境（仅要求 `userDatabasePath`/`userConfigsPath`）。轴对齐矩形原样导出，旋转框转为其角点的轴对齐包围盒（计入 `report.rotatedConverted` 并在对话框提示），关键点忽略；类别按 `project.labels` 顺序编号 1..N。`detectFramework`：`TorchDet`（默认）/ `PaddleDetection`，决定项目框架与 `createConfigs=all` 时生成的模型/训练配置。要求至少 1 张 train 和 1 张 val 图片。
- `splitMode`：`existing` 保留人工划分；`filename-index` 按 `-编号.扩展名` 分组；`random` 按 `valRatio`/`testRatio`/`seed` 对已确认图片随机划分（相同 `group` 不拆分，空 `group` 视为单张独立）。`report.splits.<split>.excludedUnreviewed` 为 `existing` 模式下标在该划分但未确认而被排除的图片数。
- `seed`（默认 42）、`valRatio` / `testRatio`（默认各 0.2）。
- `preview`（默认 true）：仅检查并返回报告；正式提交传 false 及预览返回的 `sourceRevision`，源标注变化时拒绝旧提交。
- `createConfigs`（默认 `all`）：`all` 创建数据集 + 模型 + 训练参数三段配置；`dataset` 只创建项目与数据集配置，`model`/`trainingConfig` 返回 `null`，需在 Models / Training Configurations 手动补齐后再建任务。

返回 `{success,data}`。预览包含 `report`（保留/排除图片、类别、实例、分组、错误和 SHA256 版本）；正式提交还返回 `project`、`dataset`，以及 `model`、`trainingConfig`（`createConfigs=dataset` 时为 `null`）。只导入已确认（`reviewed`）且有实例的图片；无实例图片计入 `emptyImages`，有实例但未确认的图片计入 `unreviewedImages`，两者合并为 `excludedImages`。Pose 漏点、数据泄漏和错误几何会阻止导入。成功后可直接创建系统训练任务。

### `POST /api/datasets/import-segmentation`

管理员专用，只读取当前用户保存的 `autotrain-segmentation` 集合。JSON 参数：

- `annotationProjectId`：集合 UUID（须 active）；`imagesRoot`：原图绝对目录；`name`：数据集名；`framework`：`PaddleSeg` / `TorchSeg`。
- `onlyReviewed`（默认 true）：只导入已确认图片；入选条件 = 已存掩码（且按要求 reviewed）。
- `splitMode`：`random`（默认，group 感知的种子随机划分，同 `group` 不拆分、空 `group` 为独立单元，>1 单元时 train/val 均不为空）或 `existing`（用图片保存的划分，入选但未分配的图片列为错误；`test` 划分写入 `test.txt`）。`trainRatio`（0.5–0.95，默认 0.8）、`seed`（默认 0）。
- `createConfigs`（默认 `dataset`）：`dataset` 只建项目 + 数据集配置；`all` 同 import-localization 再建模型 + 训练参数。`preview`（默认 true）+ `sourceRevision` 语义与 import-localization 相同。
- 输出 `{userDatabasePath}/{username}/PaddleSeg/<slug>-<8hex>/data/`：临时目录 + 原子改名、失败清理；`JPEGImages/<sanitize 后文件名>`（自 imagesRoot 复制，`isInside` 校验）、`Annotations/<stem>.png`（复制已存掩码）、`train.txt`/`val.txt`/`test.txt`、`class_names.txt`（首行 `_background_`）、`autotrain_template.json`（`{format:'autotrain-template',version:1,classes,ignoreIndex:255,sourceSet}`）、`import-report.json`。
- 预览报告：sourceImages、includedImages、excluded（noMask / unreviewed）、各 split 数、各类别像素统计（忽略像素单独计）、numClasses、缺失源图（计入 errors）、errors。

### `POST /api/datasets/merge`

**登录**。合并 ≥2 个同格式、同框架的数据集为**新**数据集（源不修改）。body：`action`（`preview` / `merge`）、`datasetIds`（≥2，顺序即类别顺序）、`name`、`projectId`（默认第一个源的项目，须同框架）、`allowClassMismatch?`。用户只能合并自己的数据集（admin 不限，但所有源须属同一用户）。规则：文件名加 `源名__` 前缀；各源保留自己的 train/val/test 划分；COCO/OBB 类别按名合并（不同需 `allowClassMismatch`），PaddleSeg `class_names.txt`、Pose `keypointNames` 必须一致；跨源相同内容文件（SHA256）阻止合并；OBB/Pose 走 Python `prepare` 生成，目标目录先写临时目录再原子改名，写 `merge-report.json`。`maxDuration: 600`。

### `POST /api/datasets/rotate-augment`

**登录**，owner 或 admin。对受管 YOLOOBB 数据集做离线内切旋转增广（核心在 `torchtrain/torchtrain/inscribed_rotation.py`）。body：`action`（`preview` / `create`）、`datasetId`、`name`、`degrees`（0<d≤45）、`copies`（1–20）、`seed`。仅训练集增广（`<stem>__rot<序号>_±角.jpg`，继承源 group/split；Windows 混合架构 CPU 上增广进程固定在能效核运行，见 LOCALIZATION_WORKFLOW），val/test 原样复制；写 `augment-report.json`（kept/shrunk/dropped），创建同项目的新 Dataset 行。

### `GET /api/annotation/predict`

管理员专用，列出存在可用检查点的已完成/停止的 TorchOBB、TorchPose、PaddleDetection 训练任务。PaddleDetection 检查点按 `best_model.pdparams` → `model_final.pdparams` → 最大编号 `N.pdparams` 选择；`outputDir` 为相对路径时按 PaddleDetection 仓库目录解析（旧任务），其后还会尝试 `{userDatabasePath}/{project.user.username}/jobs/{job.name}`（旧记录 `output/<project>/<job>` 指向的目录常已不存在，权重实际保存在这里）。管理员可选用其权限范围内的模型。返回 `{success,data:[{id,name,framework,projectName,checkpoint,bestMetric}]}`。

### `POST /api/annotation/predict`

管理员专用。`multipart/form-data` 字段：`jobId`、`confidence`（0.01–0.99，默认 0.25）、`names`（原项目相对图片名称的 JSON 数组）和重复 `images` 文件字段。每批 1–16 张、总计≤128 MB，支持 JPEG/PNG/BMP/WebP。

使用任务保存的配置和最佳权重，通过配置的 Python/CUDA 环境实际推理；临时上传文件与可视化输出随后清理。PaddleDetection 任务改走仓库内 `tools/paddledet_annotate.py`（`--ppdet_root` 注入 PD 仓库路径，cwd=PD 仓库），任务 `task:'detect'`，返回轴对齐 `bbox_xyxy_px`；配置文件优先复用 `configPath`（绝对 → `userConfigsPath` 相对 → PD 仓库相对），找不到时把 `job.yamlConfig` **原文**写入临时文件（不做 YAML parse，避免丢失 `!COCODataSet` 等自定义标签）。返回任务、类别/点位 schema 和原图像素坐标的实例结果。接口不改写人工标注；浏览器将结果设为 `reviewed:false`，人工确认并通过项目保存接口持久化后，才可被训练导入。

### 定位模型导出约定

`POST /api/checkpoints/export` 对 TorchOBB / TorchPose 支持 `format: "onnx" | "torchscript"`，默认 ONNX；使用任务冻结的合并配置，要求检查点位于该任务目录。输出按检查点隔离于 `<job.outputDir>/export_model/<checkpoint>/<obb|pose>_<format>/`。`exportedFiles` 只返回本次请求格式的模型包，避免下载到旧格式或其他检查点的结果。模型包包含权重/计算图、类别与点位 schema、预处理和后处理说明；下载接口按目录打包 ZIP。

### `GET /api/datasets/analysis?datasetId=<id>`

**admin**。对 COCO 检测数据集（`format === 'COCO'` 且 `isDetection(project.framework)`，否则 400「COCO detection datasets only」）做分布分析。返回 `{dataset, train: SplitAnalysis, val: SplitAnalysis|null, comparison, recommendations}`：每类实例/图片/占比、边长与长宽比分位数、COCO size bucket、贴边率、侧长/相对侧长/长宽比直方图（含 per-class 分解）、16×16 位置热力图、w×h 散点（≤2000 点）、类别共现矩阵、数据问题清单（missing_file、invalid_bbox、out_of_bounds、tiny_box、duplicate_box、empty_class 等）以及规则化建议（类别不均衡、稀少类、val 缺失类、小目标占比、背景图比例、train/val 分布偏移）。每个 SplitAnalysis 还带 `classDetails: Record<categoryId, ClassDetail>`（每个声明类别一项，含零实例类）：`perImageHistogram`/`perImageMean`/`perImageMax`（该类在含其图片中的每图实例分布）、`soloImages`（只含该类的图数）、`scatter`（该类 w×h 点，≤600）、`imageSizes`（含该类图的分辨率 top10）、`issues`（按类归因的 invalid_bbox/tiny_box/out_of_bounds/duplicate_box/missing_image_size/missing_file 计数）、`samples`（smallest/largest 各 ≤4 + stride 抽样 ≤8 张图，含该类别框 `boxes` 与其他类框 `otherBoxes`，各 ≤50，`path` 可直接喂 `/api/datasets/image`）。聚合在服务端完成（`src/lib/dataset-analysis.ts`），19k 图片数据集约 0.6s。

### `POST /api/datasets/analysis/similarity` 与 `GET /api/datasets/analysis/similarity?datasetId&method&threshold`

**admin**，同样的 COCO 检测限定。计算 train+val 全部图片的近似重复分组。

- POST `{datasetId, method:'phash'|'cnn', force?}` 启动后台任务（`globalThis.__autotrainSimilarity` 上的内存任务表，键 `datasetId:method`，防 HMR 丢失）；同键运行中重复 POST 只返回当前进度。结果缓存于 `{userDatabasePath}/.autotrain-analysis-cache/<datasetId>/`（phash.json / cnn.json），按标注文件 path+size+mtime 指纹失效，`force:true` 强制重算。
- `phash`：32×32 灰度 DCT 64-bit 感知哈希（sharp，并发 8），阈值为汉明距离 0–16（默认 6），直接在 Uint32Array 上分组（19k 图约 1s）。
- `cnn`：调用 `torchtrain/tools/dataset_embed.py`（ResNet50 `fc=Identity`，CUDA fp16/CPU fp32，整图 resize 224 不裁中心），需要任一 `frameworkPythonMappings` 下配置了 torch 环境的框架（TorchDet 等），否则 400 并提示配置；阈值为 cosine 0.85–0.999（默认 0.95）。权重离线兜底顺序：已缓存的 IMAGENET1K_V2/V1 → 已缓存的 FasterRCNN-COCO `backbone.body.*` → 在线下载。嵌入配对每图只保留 topk=30，CNN 组大小受此上限约束。
- **分组是 leader 制而非传递闭包**：按优先级（val 先、标注数降序、key 升序）遍历，未被吸收的项成为 leader，吸收所有仍游离且与该 leader 相似度达标的项；组 = leader + 被吸收者，成员 score 为与 leader 的距离/相似度（总是有定义）。
- GET 参数 `annotationAware`（默认 true）：候选并入组前还要标注一致 —— 每类框数相同，且同类框贪心一对一匹配、IoU ≥ 0.5（框按各图自身宽高归一化，尺寸未知用原坐标）；无框图之间视为一致。AOI 整图近似但缺陷不同的样本因此不会被判重复。
- GET 返回 `{status, processed, total, error, cached, result?}`；`result`（仅 done 时）为阈值处的分组：`{annotationAware, groups（按大小排序、≤500、成员 ≤50）, groupCount, imagesInGroups, crossSplitGroups, suggestedRemoveKeys}`。分组 memo 键包含阈值与 annotationAware；跨 split 组的 keeper 恒为 val 成员（保留基准集、删 train 泄漏），否则取标注数最多者。

### `POST /api/datasets/analysis/optimize` 与 `GET /api/datasets/analysis/optimize?taskId`

**admin**（包括 GET 任务状态），COCO 检测限定。按 Similarity 页选中的 removeKeys + 欠采样/过采样/copy-paste 选项生成一个**新** COCO 数据集（源数据不动），输出目录 `{userRoot}/COCO/<slug>`，布局 `data/train|val` + `data/annotations/instance_{train,val}.json`，并写 `optimize-report.json`（源 sha256、选项、seed、summary、移除与合成清单、warnings）。

- `{action:'preview', datasetId, options}` → 纯函数 `planOptimization` 的摘要（各类 before/after、移除按原因计数、合成数、warnings），不落盘。计划由 seed 决定、确定性可复现。
- `{action:'sample', ...}` → 把计划中至多 4 张合成图（优先 copy-paste）渲染到 `<cache>/samples/`（覆盖旧样本），返回 `{path, kind, boxes, width, height}`，前端用 `?thumb=` + SVG 叠加框展示。
- `{action:'create', datasetId, name, options}` → 校验（name、重名、目标目录、配额估计：保留图字节数 + 合成数×平均字节）后启动后台任务（`globalThis.__autotrainOptimize`，每数据集一个 running），返回 `{taskId}`；GET `?taskId` 轮询 `{status, processed, total, error, dataset?, summary?}`。文件全部写完后才建 Dataset 行；失败会删掉 stage/目标目录。
- options 由 `optimizeOptionsSchema`（zod）校验，越界 → 400。合成图文件名 `<base>__aug<N>` / `__cp<N>`；.bmp/.gif 源的合成图改存 .png（sharp 不能写 bmp）；jpeg q95、png、tiff 否则保持原格式；不做 EXIF 自动旋转（像素空间必须与 COCO 坐标一致）。图像/标注 id 从 1 重编，categories 原样拷贝；val 只减不加（仅 removeKeys 生效）。
- copy-paste 在 raw buffer 上合成：bbox+contextPad 裁剪、scaleRange 缩放、按 hflipProb 翻转、feather 羽化 alpha、可选亮度匹配（gain 限 [0.7,1.4]）；`destination:'background'` 无背景图时回退到标注最少的图并记 warning。RLE segmentation 会被丢弃并计数 warning。

定位训练目前每个任务只支持一张 GPU；请求多个 GPU 会返回 400。验证/推理继承训练任务的首张 GPU，并通过 `resolvePythonPath` 选择框架对应的 Python 环境。验证命令由服务端生成，客户端 `customCommand` 不作为执行命令。
