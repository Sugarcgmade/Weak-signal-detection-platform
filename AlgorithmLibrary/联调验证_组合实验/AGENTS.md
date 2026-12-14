# 平台直通验证

默认配置见 method.yaml，计算流程和验证依据见 METHOD_RECORD.md。从 run.py 发布实验，遵循上级算法库与输出模块规则。变更本方案时同步方法记录并验证。

核对读写前后的尺寸、类型和像素值。任一不一致则中止发布。从项目根运行 `.venv/Scripts/python.exe -B -m unittest AlgorithmLibrary.IPI.test_ipi.ExperimentRunTest.test_pca_and_identity_publish_from_records_without_drafts`。按[统一报告规则](../../输出与评价/报告模板/AGENTS.md)检查新报告，发现差异先查数值和配置。
