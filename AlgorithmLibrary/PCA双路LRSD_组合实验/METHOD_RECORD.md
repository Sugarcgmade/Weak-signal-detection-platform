# PCA 双路 LRSD 组合实验 1.0

本方案在同一个 IPI 块矩阵上对照原版 IPI 和 PCA 双路 LRSD，并展示每条支路的稀疏分量。目标是观察 PCA 分拆及稀疏矩阵相加对目标响应、背景波动和虚警的影响。

## 原始来源

| 论文 | 作者 | 年份与期刊 | DOI |
| --- | --- | --- | --- |
| Infrared Patch-Image Model for Small Target Detection in a Single Image | Chenqiang Gao、Deyu Meng、Yi Yang、Yongtao Wang、Xiaofang Zhou、Alexander G. Hauptmann | 2013，IEEE Transactions on Image Processing | [10.1109/TIP.2013.2281420](https://doi.org/10.1109/TIP.2013.2281420) |

块矩阵、APG 和中位数重建沿用 [IPI 1.0](../IPI/METHOD_RECORD.md)。PCA 沿用 [对matchMatrix的PCA 1.0](../对matchMatrix的PCA/METHOD_RECORD.md) 的逐图中心化和主空间拟合。组合次序来自本项目的实验设计。

## 流程与对照控制

1. 以 $50\times50$ 窗口、纵横各 10 像素步长构造块矩阵。用有效块内的最小值和动态范围一次性做 `mat2gray`。同图的基线和两条分支共用这一强度坐标以及 IPI 的 $\lambda=1/\sqrt{\max(H,W)}$。
2. 令 $X$ 是归一化矩阵，$m$ 是跨块的均值，$U_5$ 含五个主方向。块矩阵分拆为 $X_{\rm PC}=m\mathbf{1}^\top+U_5U_5^\top(X-m\mathbf{1}^\top)$ 和 $X_{\rm OC}=X-X_{\rm PC}$。
3. 各分支分别调用 IPI 的 APG，求解 $\min_{L,S}\|L\|_*+\lambda\|S\|_1+\|X_{\rm branch}-L-S\|_F^2/(2\mu)$。沿用 IPI 的 continuation 和停止规则，$\mu$ 的初值和下限按各路矩阵的奇异值分别计算。宽矩阵的奇异值软阈值可由左 Gram 矩阵求得，阈值接近数值分辨极限或某个谱值时使用原 SVD。该计算沿用相同的软阈值公式与 APG 迭代。
4. 对 $S_{\rm OC}+S_{\rm PC}$ 在块矩阵上逐元素相加一次，并对合成矩阵做重叠中位数重建。两条单路也分别重建以便消融。所有响应乘回原始动态范围，保留正负号。实际覆盖区外填零。
5. 基线从 `method.yaml` 指定的 IPI 归档读取，并核对输入 SHA-256、版本、分块和 APG 参数、归一化与覆盖区。对原图使用同一组标注，在覆盖区以 `scrg-bsf-v1.1` 计算逐框评价，以 `froc-v1.0` 比较组级 Pd 与 FPPI。阈值扫描列于实验配置。

## 运行与输出

从项目根目录运行。复算选择尚未使用的实验编号。

```powershell
$env:OPENBLAS_NUM_THREADS = '8'
.\.venv\Scripts\python.exe -B -m AlgorithmLibrary.PCA双路LRSD_组合实验.run --experiment-id EXP_0001
```

配置记录五张 `ichoose_less` 源图、全部标注、基线档案和实际参数。样本目录同时保存本次原图和各路稀疏分量，`最终目标响应图/` 保存相同浮点响应以及四路目标区域对照。逐图评价的 SCRG 和局部 BSF 基于双路融合响应。`run.json` 保存各路停止原因、逐框评价及各阈值下的检测计数。

## 版本记录

| 版本 | 变更 |
| --- | --- |
| 1.0 | 在归一化块矩阵上分拆 PC、OC，分别执行同一 APG，将两个有符号稀疏矩阵相加后重建。与直接 IPI 分解及两条单路逐图对照。 |

归档按 `--purpose` 指定的实验目的和样本短名命名，样本内原图与分量同目录。[阅读与归档](../../输出与评价/README.md)
