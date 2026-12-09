# 查一次实验是怎么做的

每次实验有一份配置，按方案名和编号查找。日常从实验报告阅读；追问某个结论时，agent 可据配置定位实际参数、逐图标注、原始响应和数值记录。

需要复现时，将实验配置交给 agent。agent 根据配置检查输入、代码与环境，调用原有算法，并与原始数值结果比较。可参考[配置模板](experiment.template.yaml)和[配置约定](AGENTS.md)。多图以 `inputs.samples` 列出，使用 `method.sample_parameters` 记录逐图参数，以 `output.samples` 按编号记录每张图的浮点输出。
