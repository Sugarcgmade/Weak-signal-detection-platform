# WeakLightLab

WeakLightLab 是面向微弱光信号增强与空间定位的科研算法库，用于复现图像处理与数学分解论文、积累可复用的公共功能、验证自主方案，并保存可追溯的实验结果。

项目提供方案与实验模板，以及可独立调用的 SCRG、局部及全局 BSF、单组 FROC 评价工具。项目架构以 [AGENTS.md](AGENTS.md) 中的审批规则为准。

## 项目目录

```text
.
├── AGENTS.md
├── README.md
├── .venv/
├── AlgorithmLibrary/
│   ├── Common/
│   │   └── FUNCTION_RECORD.template.md
│   └── 方案模板/
│       ├── METHOD_RECORD.md
│       └── method.template.yaml
├── 输入图像/
├── 实验管理/
│   └── experiment.template.yaml
├── 评价体系/
│   ├── README.md
│   ├── METRIC_RECORD.template.md
│   ├── froc.py
│   ├── froc_detector.py
│   ├── froc_view.py
│   ├── scrg_bsf.py
│   ├── test_froc.py
│   └── test_scrg_bsf.py
└── 输出与评价/
    └── 报告模板/
        ├── EXPERIMENT_REPORT.template.md
        ├── BATCH_EXPERIMENT_REPORT.template.md
        └── SPECIAL_EXPERIMENT.template.md
```

- `AlgorithmLibrary/Common/` 存放可复用的公共功能和版本记录。每个完整方案有独立目录，与 `Common` 并列。可从 [方案模板](AlgorithmLibrary/方案模板/METHOD_RECORD.md) 开始记录经批准的方案。
- `输入图像/` 存放输入图像和适用的标注。每次实验通过 [实验配置模板](实验管理/experiment.template.yaml) 记录输入、方案版本、实际参数、输出位置和所选指标。
- `评价体系/` 保存评价定义。[评价体系 V1.0](评价体系/README.md) 记录固定基础评价、可选的 Runtime、数据真值和过程图要求，包含 [FROC 调用方式](评价体系/README.md#froc)。指标用 [指标定义模板](评价体系/METRIC_RECORD.template.md) 登记，经用户确认后再实现。定义变更时保留历史版本。
- `输出与评价/` 按 `方案目录名/实验编号/` 归档。每次实验下设五类图像目录，见[过程图与最终结果图规范](评价体系/README.md#过程图与最终结果图)。

## 开始一次实验

1. 从本方案的 `METHOD_RECORD.md` 找到运行入口、输入要求和预计输出。
2. 选择一个未使用的实验编号，再选一张或多张输入。IPI 和联调验证会自动保存一份实验配置。需要手动记录时使用[实验配置模板](实验管理/experiment.template.yaml)。配置和命令中的相对路径从项目根目录算起。
3. 按方案入口运行，再根据研究问题选用[评价工具](评价体系/README.md)。已有处理结果时，可直接调用评价模块。用原图、处理图和矩形 ROI 计算 SCRG 和 BSF，用连续灰度目标分量图和真值框计算 FROC。
4. 每个实验编号归档一份报告。一张图使用[单图实验报告模板](输出与评价/报告模板/EXPERIMENT_REPORT.template.md)，多张图使用[多图实验报告模板](输出与评价/报告模板/BATCH_EXPERIMENT_REPORT.template.md)。多图报告可按样本编号查看逐图参数、评价和产物。验证单项算法改动时可附[专项实验记录](输出与评价/报告模板/SPECIAL_EXPERIMENT.template.md)。

例如，在一次 IPI 实验中处理两张公开图像，先按[输入数据恢复说明](输入图像/README.md#git-同步与数据恢复)放好 SIRST 原图，再使用同一个新编号并把路径依次传给 `--image`。

```powershell
.\.venv\Scripts\python.exe -B -m AlgorithmLibrary.IPI.run --experiment-id EXP_0012 `
  --image '输入图像/Public/SIRST/images/Misc_70.png' '输入图像/Public/SIRST/images/Misc_96.png'
```

为每张图指定矩形标注时，使用 [IPI 逐图标注命令](AlgorithmLibrary/IPI/METHOD_RECORD.md#文件与运行)。合成样本可把多个目录依次传给 `--sample-directory`。

## Git 同步范围

同步方案代码、实验配置、报告模板、实验报告和数值记录。五类实验图继续完整归档在本地，只有 `.gitignore` 中逐文件列出的报告配图随 Git 同步。目前选入 IPI `EXP_0001` 和 `EXP_0002` 的最终目标响应预览，便于直接对照两份合成样本的响应。

换设备后，可用仓库中的 `输入图像/Synthetic/单高斯光斑/001/` 跑最小实验。其余数据按[输入数据恢复说明](输入图像/README.md#git-同步与数据恢复)放回原相对路径。查看其余归档图像时，将原实验归档复制到同一相对路径。复算时使用新实验编号，旧报告中的图像链接指向原实验归档。

## 开发环境

Python 使用项目根目录下的 `.venv`。在 Windows PowerShell 中可直接调用其中的解释器。

```powershell
.\.venv\Scripts\python.exe --version
```

如需重建环境，可在项目根目录执行以下命令，安装评价模块使用的依赖。FROC 窗口使用 Python 附带的 Tkinter。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy==2.4.2 opencv-python==4.13.0.92
```

MATLAB 用于运行与复现原始 MATLAB 论文代码。Codex Standalone 用于辅助开发和按需撰写分析。

## 验证评价模块

从项目根目录运行 SCRG、BSF 和 FROC 的测试。

```powershell
.\.venv\Scripts\python.exe -m unittest 评价体系.test_scrg_bsf 评价体系.test_froc
```
