# IPI 论文复现

运行前检查 `method.yaml` 的默认样本。缺失时，新试跑可显式指定[单高斯样本](../../运行说明.md#开始一次实验)。复现实验若缺原图，报告缺项，不以其他样本替换。

从 `run.py` 发布，按[输出规则](../../输出与评价/AGENTS.md)归档。修改方案时同步[方法记录](METHOD_RECORD.md)，运行 `.venv/Scripts/python.exe -B -m unittest AlgorithmLibrary.IPI.test_ipi`。

核对原图与分量的样本编号、标注状态和求解停止原因。处理 PC、OC 重建图时还要核对同景配对和相加结果。按[统一报告规则](../../输出与评价/报告模板/AGENTS.md)检查新报告，发现差异先查数值和配置。
