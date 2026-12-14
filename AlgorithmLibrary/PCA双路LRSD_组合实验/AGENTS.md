# PCA 双路低秩稀疏分解

默认配置见 method.yaml，计算流程和验证依据见 METHOD_RECORD.md。从 run.py 发布实验，遵循上级算法库与输出模块规则。变更本方案时同步方法记录并验证。

先核对各路输入、标注与有效区域。对照时核查各档预算、命中分母与排除样本。按[统一报告规则](../../输出与评价/报告模板/AGENTS.md)检查新报告，发现差异先查数值和配置。

在项目根目录用 PowerShell 按模块名运行测试，保留包内相对导入。

```powershell
$tests = Get-ChildItem -Path 'AlgorithmLibrary/PCA双路LRSD_组合实验/test_*.py' | ForEach-Object { "AlgorithmLibrary.PCA双路LRSD_组合实验.$($_.BaseName)" }
.venv/Scripts/python.exe -B -m unittest $tests
```
