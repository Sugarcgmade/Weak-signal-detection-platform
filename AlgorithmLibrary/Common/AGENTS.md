# 维护公共功能

- `archive.py` 负责归档、查询和报告。按[统一报告规则](../../输出与评价/报告模板/AGENTS.md)生成报告，完成后校验暂存文件，再发布。缺图或缺配置时指出样本与路径，不能用占位报告发布。
- `catalog.py` 负责索引和获批方案登记。遵循[算法库约定](../AGENTS.md)，不要手改生成区。
- 更新 [FUNCTION_RECORD.md](FUNCTION_RECORD.md)。在项目根运行 `.venv/Scripts/python.exe -B -m unittest AlgorithmLibrary.IPI.test_ipi` 和 `.venv/Scripts/python.exe -B -m AlgorithmLibrary.Common.catalog --check`。
