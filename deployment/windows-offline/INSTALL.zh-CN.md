# AutoTrain 全新安装与 Python 环境

适用 Windows 10/11 x64。请先安装兼容的 NVIDIA 驱动，在命令行运行 `nvidia-smi` 确认显卡可见。预留至少 35 GB 空间，训练数据另计。版本以 `manifest.json` 为准；CUDA 12.6 的 Torch 包不适用于 RTX 50 系列。不要覆盖现有部署。

## 一键安装

1. 将压缩包完整解压到短路径，如 `D:\Setup`，不要在压缩包内运行。若有同名 `.sha256`，可用 `Get-FileHash 压缩包路径 -Algorithm SHA256` 核对。
2. 双击 `Install-AutoTrain.cmd`，允许管理员权限，输入全新安装目录（推荐 `D:\AutoTrain`，回车默认 `C:\AutoTrain`）。避免空格、中文和特殊字符。
3. 等待离线安装、导入和 GPU 检查完成。浏览器打开 `http://localhost:3000` 后立即注册首个管理员账号。服务监听所有网卡，注册完成前不要向不可信网络开放端口。
4. 后续在安装目录双击 `Start-AutoTrain.cmd` 或 `Stop-AutoTrain.cmd`。启动失败查看 `logs\server-error.log`。

## Python 安装步骤（安装器自动执行，无需另装 Python 或 Conda）

1. 安装 VC++ x64 运行库；复制私有 Python 到 `runtime\python`，不修改系统 PATH。
2. 用私有 `python.exe -m venv` 分别建立 `runtime\envs\paddle`、`torch`、`anomaly`。
3. 每个环境使用自己的 `Scripts\python.exe -m pip install --no-index --find-links`，从包内 `payload\wheels` 安装 pip、setuptools、wheel，再按清单和 `payload\requirements` 安装依赖。
4. `paddle` 注册 PaddleDetection、PaddleClas、PaddleSeg 源码路径；`torch` 运行 TorchDet、TorchSeg、TorchOBB、TorchPose（含 Ultralytics、Polars）；`anomaly` 单独安装 anomalib，供 TorchAnomaly 使用。
5. 自动写入新库 `data\autotrain.db` 的八个框架解释器映射。可在系统设置中核对。不要移动安装目录或混用三个环境。

## 手动运行和复查

在解压目录打开管理员 PowerShell。以下是替代双击的命令，可修改端口。仅测试 Web 时可去掉 `-RequireGpu`，仍会安装并检查三个环境。已安装 VC++ x64 时可加 `-SkipVcRedist`。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Install.ps1 -InstallRoot D:\AutoTrain -Port 3000 -RequireGpu
```

安装后可单独复查，不会重建环境：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File D:\AutoTrain\Test-Installation.ps1 -RequireGpu
foreach ($envName in 'paddle','torch','anomaly') {
    & "D:\AutoTrain\runtime\envs\$envName\Scripts\python.exe" -m pip check
}
```

安装包不含业务数据库、个人账号和训练数据。离线安装不代表每种模型的权重均已缓存；使用未缓存模型时需提前准备对应权重和外部数据（例如 EfficientAD 的 ImageNette）。可选导出后端如 OpenVINO 需另装。
