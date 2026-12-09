# 实验配置
- 一次实验用同一方案处理一张或多张输入。每个实验编号对应一份配置和一份实验报告。配置记录方案版本、实际参数、输入和设置、输出位置及评价定义。多图实验为每张图记录实验内唯一的样本编号、图像路径、对应标注，以及随图像变化的实际参数和设置。
- 多图实验在求解前检查本次所需的全部输入和选用的标注，并集中报告发现的问题。多图报告在样本编号旁显示可读短名，例如 `001 · SIRST_Misc_1`。
每次归档用同一编号关联配置与产物。purpose 和 sample_short_name 是人可读标识。output.directory 和 output.report 记录实际路径；读取历史结果时按配置定位。保存完整生效参数、评价版本、逐样本证据、适用范围及缺失原因。较长的迭代与扫描数据通过数值记录路径引用。

报告由配置 reader_report 填写 summary、confirmed，可选 title、uncertain、guess。guess 只写一句并明确属于猜测。comparison 记录 B 的对照对象。日常按 A 发布；仅在用户指定时用 python -m AlgorithmLibrary.Common.archive 实验管理/配置文件.yaml --style B，重排无需重新求解。--style A 切回逐图版。历史技术底稿留在 previous_report_markdown，详细测量数据使用 output.numerical_record。

逐图评价遵循[指标选用规则](../评价体系/AGENTS.md#本次实验怎么选指标)。固定项从 `run.json` 读取。多路实验用 `evaluation.report_response` 的 `key` 和 `label` 指定固定项所用响应。需要显示的增评项写入 `evaluation.report_columns`，每列记 `title`、一句 `reason`，以及按样本编号对应的实测 `values`。单图使用 `001`。值可用数字、结果字符串或逐框数值列表。缺项表示未评，`null` 表示未定义。指标版本和阈值等仍记入 `evaluation.metrics` 和 `evaluation.settings`。逐图检测结果的写法见[检测报告规则](../评价体系/指标定义.md#报告写法)。
