# WeakLightLab · 弱光目标检测

用同一批图像比较不同算法能找出多少弱光斑、产生多少虚警。每次实验都可回看原图、处理结果和对应的评价数据。

**[打开实验报告](输出与评价/README.md)**　·　[核对实验条件](实验管理/README.md)　·　[选算法](#方案索引)

## 按问题看结果

<!-- catalog:questions -->

暂无新实验。[查看历史实验](输出与评价/README.md#历史实验)

<!-- /catalog:questions -->

## 开始一次实验

| 想做什么 | 可以直接这样说 |
| --- | --- |
| [先看效果](输入图像/README.md) | “用精选五图跑一次 IPI，只看原图和目标分量。” |
| [比较检测结果](评价体系/README.md) | “沿用上次那批图，平均每图最多 0.5 次虚警时，哪种方法检出的目标更多？” |

## 方案索引

<!-- catalog:methods -->

| 方案 | 用途 |
| --- | --- |
| [IPI 论文复现](<AlgorithmLibrary/IPI/README.md>) | 从单张图中分离背景和稀疏目标，给新方法提供对照。 |
| [PCA 双路低秩稀疏分解](<AlgorithmLibrary/PCA双路LRSD_组合实验/README.md>) | 比较只用主成分、只用正交补、两路融合和原版 IPI 的检出表现。 |
| [传感器噪声秩结构预研](<AlgorithmLibrary/传感器噪声秩结构预研/README.md>) | 检查热像素和像元增益差异对图像恢复、光斑测光的影响。 |
| [图像块矩阵 PCA](<AlgorithmLibrary/对matchMatrix的PCA/README.md>) | 把图像拆成主成分（PC）和正交补（OC），查看光斑落在哪个分量里。 |
| [平台直通验证](<AlgorithmLibrary/联调验证_组合实验/README.md>) | 让合成图原样读入再写出，检查像素值和精度有没有变化。 |

<!-- /catalog:methods -->

[自己运行实验或恢复数据](运行说明.md)
