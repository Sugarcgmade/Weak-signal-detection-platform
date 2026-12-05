# WeakLightLab

从研究问题选择算法，按实验目的看报告，再按样本对照原图、分量和响应。

## 方案索引

<!-- catalog:methods -->

| 方案 | 用途 |
| --- | --- |
| [IPI 论文复现](<AlgorithmLibrary/IPI/README.md>) | 复现单幅图像的低秩背景与稀疏目标分解，提供对照基线。 |
| [PCA 双路低秩稀疏分解](<AlgorithmLibrary/PCA双路LRSD_组合实验/README.md>) | 比较原版 IPI、仅 PC、仅 OC 与块矩阵域双路融合。 |
| [传感器噪声秩结构预研](<AlgorithmLibrary/传感器噪声秩结构预研/README.md>) | 用带真值的弱光图与标定帧，检验热像素和像元增益差异的低秩结构能否改善图像恢复和光斑测光。 |
| [图像块矩阵 PCA](<AlgorithmLibrary/对matchMatrix的PCA/README.md>) | 观察目标在主成分 PC 和正交补 OC 中的分布。 |
| [平台直通验证](<AlgorithmLibrary/联调验证_组合实验/README.md>) | 用合成样本检查读写、数值精度和归档。 |

<!-- /catalog:methods -->

## 查评价与结果

- [评价指南](评价体系/README.md)解释哪些指标能回答你的问题。
- [输出与评价](输出与评价/README.md)按方案浏览实验。[实验配置](实验管理/README.md)用于复现与追问。
- [输入数据](输入图像/README.md)区分合成、自采、公开和精选样本。
- [运行说明](运行说明.md)涵盖首次运行、环境、Git 同步与数据恢复。
