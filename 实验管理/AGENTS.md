# 实验配置
- 一次实验用同一方案处理一张或多张输入。每个实验编号对应一份配置和一份实验报告。配置记录方案版本、实际参数、输入和设置、输出位置及评价定义。多图实验为每张图记录实验内唯一的样本编号、图像路径、对应标注，以及随图像变化的实际参数和设置。
- 多图实验在求解前检查本次所需的全部输入和选用的标注，并集中报告发现的问题。多图报告在样本编号旁显示可读短名，例如 `001 · SIRST_Misc_1`。
每次归档用同一编号关联配置与产物。purpose 和 sample_short_name 是人可读标识。output.directory 和 output.report 记录实际路径；读取历史结果时按配置定位。保存完整生效参数、评价版本、逐样本证据、适用范围及缺失原因。较长的迭代与扫描数据通过数值记录路径引用。

## 实验复现记录

- 新实验的配置使用项目现有的 JSON 兼容 YAML，UTF-8 编码，路径相对项目根。逐图记录输入、标注、校验值、方法入口及实际生效参数，另记录输出路径、所用源码摘要、环境、评价口径和数值对照容差。`annotations: null` 表示没有标注。模板见 `experiment.template.yaml`。
- 研究者需要复现时，agent 读取实验配置，检查所需输入、源码、环境和原始结果，按记录的参数调用已有算法，在独立位置计算并与原始数值结果比较。浮点比较使用实验配置中记录的容差；整数计数和形状精确比较。记录实际差异及无法核对的内容。历史配置不要求补齐，也不覆盖原始实验。
- 新方案保存完整复现信息，无需为每个实验添加专门的重跑程序。缺少输入、原始结果、代码或环境时，应说明缺失内容，不把缺项当作复现通过。

报告由配置 reader_report 填写 summary、confirmed，可选 title、uncertain、guess。guess 只写一句并明确属于猜测。comparison 记录 B 的对照对象。日常按 A 发布；仅在用户指定时用 python -m AlgorithmLibrary.Common.archive 实验管理/配置文件.yaml --style B，重排无需重新求解。--style A 切回逐图版。历史技术底稿留在 previous_report_markdown，详细测量数据使用 output.numerical_record。

逐图评价遵循[指标选用规则](../评价体系/AGENTS.md#本次实验怎么选指标)。固定项从 `run.json` 读取。多路实验用 `evaluation.report_response` 的 `key` 和 `label` 指定固定项所用响应。需要显示的增评项写入 `evaluation.report_columns`，每列记 `title`、一句 `reason`，以及按样本编号对应的实测 `values`。单图使用 `001`。值可用数字、结果字符串或逐框数值列表。缺项表示未评，`null` 表示未定义。指标版本和阈值等仍记入 `evaluation.metrics` 和 `evaluation.settings`。逐图检测结果的写法见[检测报告规则](../评价体系/指标定义.md#报告写法)。
