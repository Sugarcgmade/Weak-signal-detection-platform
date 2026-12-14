# 实验配置

## 运行与归档

- [按问题选归档位置](../输出与评价/AGENTS.md#选择归档位置)。`purpose` 写实际操作。只有任务提出假设才记录。每个方案的每个编号对应一份配置和一份报告。
- 多图求解前集中检查文件、形状和标注。每图记录实验内唯一编号、路径、标注和逐图生效参数。报告用编号加短名，例如 `001 · SIRST_Misc_1`。
- 配置记录方法版本、参数、评价定义与适用范围、缺项原因和产物路径。逐次迭代与长扫描通过数值记录引用。旧实验按配置定位。

## 实验复现记录

- 新实验的配置使用项目现有的 JSON 兼容 YAML，UTF-8 编码，路径相对项目根。逐图记录输入、标注、校验值、方法入口及实际生效参数，另记录输出路径、所用源码摘要、环境、评价口径和数值对照容差。`annotations: null` 表示没有标注。模板见 `experiment.template.yaml`。
- 研究者需要复现时，agent 读取实验配置，检查所需输入、源码、环境和原始结果，按记录的参数调用已有算法，在独立位置计算并与原始数值结果比较。浮点比较使用实验配置中记录的容差；整数计数和形状精确比较。记录实际差异及无法核对的内容。历史配置不要求补齐，也不覆盖原始实验。
- 新方案保存完整复现信息，无需为每个实验添加专门的重跑程序。缺少输入、原始结果、代码或环境时，应说明缺失内容，不把缺项当作复现通过。

## 报告与证据

[报告交付规则](../输出与评价/报告模板/AGENTS.md)规定四个区域的取数和展示方式。配置 `reader_report` 保存摘要和实际发现。新实验的参数、标注和方法版本写入配置，逐样本数值与迭代记录写入 `run.json`。只生成一份阅读报告。历史记录中的 `technical_markdown` 和 `previous_report_markdown` 原样保留。

- [按任务选指标](../评价体系/AGENTS.md#本次实验怎么选指标)。固定项从 `run.json` 读取。多路用 `evaluation.report_response` 的 `key` 和 `label` 指定响应。指标版本和阈值记录在 `evaluation.metrics` 和 `evaluation.settings`。
- 增评列在 `evaluation.report_columns` 中提供 `title`、`reason` 和按样本编号组织的 `values`。新发布时实测值移入 `run.json` 的 `report_values`，配置保留 `value_key`。兼容旧配置的内联值。单图编号 `001`，值可为数字、结果字符串或逐框列表，缺项表示未评，`null` 表示未定义。

## 只读查询

追问未展示的图、参数或数值时，优先读取已有归档。用配置或对应 Markdown 报告定位，先用 `--summary` 读取已记录的摘要，再按编号或字段取值。不可把未保存当成零。缺文件先核对原路径和备份，已保存响应能补评时只补评，用户未要求时不启动算法。只读查询不改配置、报告或原始记录。

在项目根目录使用独立环境。下列命令依次查看摘要、核对两组样本、读取 035 号图的冻结点计数，均不改写归档。

```powershell
.venv/Scripts/python.exe -B -X utf8 -m AlgorithmLibrary.Common.archive 实验管理/IPI_EXP_0014.yaml --summary
.venv/Scripts/python.exe -B -X utf8 -m AlgorithmLibrary.Common.archive 实验管理/IPI_EXP_0014.yaml --compare 实验管理/PCA双路LRSD_组合实验_EXP_0007.yaml
.venv/Scripts/python.exe -B -X utf8 -m AlgorithmLibrary.Common.archive 实验管理/PCA双路LRSD_组合实验_EXP_0006.yaml --sample 035 --get fixed_points.confirmation
```

- `--list-data` 列出数值记录的顶层键、样本编号和已存文件角色。用 `--sample 035` 查单个样本的输入、文件和数值，附加 `--get record.roi_scores` 可缩小范围。若已保存冻结点，`--sample 035 --get fixed_points.confirmation` 直接查该样本各路命中与虚警。
- `--get evaluation.fixed_points.circle_split.samples.035` 从数值记录逐级取值。对象按键，列表按从零开始的序号。字段以实际记录为准。
- `--summary` 查看样本计数、配置中原有的结果摘要和记录状态。`--compare` 以原图校验值配对，检查标注、有效区域、边缘模式、响应尺度、评价版本和设置。重复内容不按顺序强行配对。仅在共同条件下汇总。缺项标为待核对，确需补评时用原精度响应。该检查不修改记录，不代替核对阈值来源、数据独立性和指标适用范围，不自动宣称可比或复现成功。
