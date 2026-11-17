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
        └── SPECIAL_EXPERIMENT.template.md
```

- `AlgorithmLibrary/Common/` 存放可复用的公共功能和版本记录。每个完整方案有独立目录，与 `Common` 并列。可从 [方案模板](AlgorithmLibrary/方案模板/METHOD_RECORD.md) 开始记录经批准的方案。
- `输入图像/` 存放输入图像和适用的标注。每次实验通过 [实验配置模板](实验管理/experiment.template.yaml) 记录输入、方案版本、实际参数、输出位置和所选指标。
- `评价体系/` 保存评价定义。[评价体系 V1.0](评价体系/README.md) 记录固定基础评价、可选的 Runtime、数据真值和过程图要求，包含 [FROC 调用方式](评价体系/README.md#froc)。指标用 [指标定义模板](评价体系/METRIC_RECORD.template.md) 登记，经用户确认后再实现。定义变更时保留历史版本。
- `输出与评价/` 按 `方案目录名/实验编号/` 归档。每次实验下设五类图像目录，见[过程图与最终结果图规范](评价体系/README.md#过程图与最终结果图)。需要解读时，由用户主动发起分析，并用 [实验报告模板](输出与评价/报告模板/EXPERIMENT_REPORT.template.md) 记录。用于检验算法创新点的对照和消融可用 [专项实验模板](输出与评价/报告模板/SPECIAL_EXPERIMENT.template.md) 记录。

各方案保留自己的运行方式。配置模板中的相对路径以项目根目录为起点。对照实验在各自配置中保存实际使用的参数，以便复查结果。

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
