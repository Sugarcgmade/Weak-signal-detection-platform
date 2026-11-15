# WeakLightLab

WeakLightLab 是面向微弱光信号增强与空间定位的科研算法库，用于复现图像处理与数学分解论文、积累可复用的公共功能、验证自主方案，并保存可追溯的实验结果。

V0.1 提供基础目录和记录模板。项目架构以 [AGENTS.md](AGENTS.md) 中的审批规则为准。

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
│   └── METRIC_RECORD.template.md
└── 输出与评价/
    └── 报告模板/
        └── EXPERIMENT_REPORT.template.md
```

- `AlgorithmLibrary/Common/` 存放可复用的公共功能和版本记录。每个完整方案有独立目录，与 `Common` 并列。可从 [方案模板](AlgorithmLibrary/方案模板/METHOD_RECORD.md) 开始记录经批准的方案。
- `输入图像/` 存放输入图像和适用的标注。每次实验通过 [实验配置模板](实验管理/experiment.template.yaml) 记录输入、方案版本、实际参数、输出位置和所选指标。
- `评价体系/` 保存评价定义。先用 [指标定义模板](评价体系/METRIC_RECORD.template.md) 整理初版，经用户确认后再实现。定义变更时保留历史版本。
- `输出与评价/` 按实验编号保存输出图像、必要的中间结果和客观评价数据。需要解读时，由用户主动发起分析，并用 [实验报告模板](输出与评价/报告模板/EXPERIMENT_REPORT.template.md) 记录。

各方案保留自己的运行方式。配置模板中的相对路径以项目根目录为起点。对照实验在各自配置中保存实际使用的参数，以便复查结果。

## 开发环境

Python 使用项目根目录下的 `.venv`。在 Windows PowerShell 中可直接调用其中的解释器。

```powershell
.\.venv\Scripts\python.exe --version
```

如需重建环境，可在项目根目录运行以下命令。初始环境不引导安装 pip 或第三方包，后续按实际方案确认依赖。

```powershell
python -m venv --without-pip .venv
```

MATLAB 用于运行与复现原始 MATLAB 论文代码。Codex Standalone 用于辅助开发和按需撰写分析。

## 后续开发

完成首个获批方案后，按实验配置保存输出和中间结果。确认指标初版后实现评价计算。V0.1 尚无算法实现、指标计算、实验执行程序或自动分析功能。
