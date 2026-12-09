# 对matchMatrix的PCA 1.0

对每张输入独立构建 IPI 的 Patch Matrix，再用主成分分析（PCA）将图像分为 PC 和 OC。

## 基础来源

分块与重建依照项目的 IPI 1.0。窗口内按 MATLAB 列优先顺序展开，滑窗先沿横向遍历，每一块是矩阵的一列。Chenqiang Gao、Deyu Meng、Yi Yang、Yongtao Wang、Xiaofang Zhou、Alexander G. Hauptmann 的论文 *Infrared Patch-Image Model for Small Target Detection in a Single Image* 发表于 2013 年的 *IEEE Transactions on Image Processing*。 [IPI 方案记录](../IPI/METHOD_RECORD.md) · [论文 DOI](https://doi.org/10.1109/TIP.2013.2281420)

## PCA 与图像重建

分块支持 IPI 的 `boundary_mode`。`legacy` 沿用原始固定步长，`edge` 补充贴边窗口；默认 `edge`，运行时可用 `--boundary-mode legacy`。实验配置记录实际模式。两种模式下重叠区域均按中位数重建。

令 $D\in\mathbb{R}^{d\times n}$ 为矩阵，$d$ 是每块的像素数，$n$ 是滑窗数量。按同一块内位置跨全部块求均值向量 $\mu$，中心化得 $X=D-\mu\mathbf{1}^\mathsf{T}$。令 $U_k$ 为 $XX^\mathsf{T}/(n-1)$ 最大的 $k$ 个特征值对应的正交方向。

$$
D_{\mathrm{PC}}=\mu\mathbf{1}^\mathsf{T}+U_k U_k^\mathsf{T}X,\qquad
D_{\mathrm{OC}}=X-U_k U_k^\mathsf{T}X.
$$

帧内按原窗口位置重建，重叠像素沿用 IPI 的中位数。某个像素在各原始块中取相同的值，因此 OC 可在覆盖区用原灰度图减去 PC 得到，与逐块求 OC 再取中位数等价。PC 和 OC 在覆盖区相加还原输入灰度。右侧和底部未覆盖处沿用 IPI 填零，具体宽度见逐图报告。

`pca.py` 复用 IPI 的 `PatchGrid`。小样本矩阵采用 SVD。全尺寸图分批提取窗口，累加中心化协方差的分子，再做特征分解，避免同时将所有块放入内存。所有拟合都使用 `float64`，保持原图灰度单位。累计解释方差是前 $k$ 个特征值之和占总体特征值之和的比例。总方差为零时该比例记为未定义。

## 运行与输出

`method.yaml` 默认使用 50×50 窗口、纵横步长各 10、固定 `n_components=5`。运行时可用 `--input-directory` 指定项目内实际输入目录，省略时使用 `method.yaml` 的默认。合成样本从 `metadata.json` 读取混合图 D，普通图像沿用 IPI 的读取与灰度转换。开始 PCA 前检查整批图像。

在项目根目录运行下列命令。每次归档使用一个尚未使用的 PCA 实验编号。

```powershell
.\.venv\Scripts\python.exe -B -m AlgorithmLibrary.对matchMatrix的PCA.run --experiment-id EXP_0001
```

- 在 `输出与评价/对matchMatrix的PCA/EXP_XXXX_实验目的_样本短名/` 归档多图报告和 `run.json`。配置写入 `实验管理/对matchMatrix的PCA_EXP_XXXX.yaml`，记录图像校验值、实际参数和产物路径。
- 样本目录同时保存原文件与 PC、OC 的有符号 `float64` TIFF 和 PNG 预览。PC 按输入灰度范围显示。报告中的「OC 预览显示范围」记录预览黑白两端对应的残差值，零显示为中灰。两张分量图在逐图报告里并排展示。
- 本方案按实验要求跳过评价体系中的指标。解释方差随 PCA 数值记录保存。

## 版本记录

| 版本 | 改动 |
| --- | --- |
| 1.0 | 复用 IPI 1.0 的 Patch Matrix 几何与中位数重建，使用中心化 PCA 投影和正交残差生成 PC、OC。 |
| 1.0 | 输入目录支持独立读取 `ichoose_less`，记录实际来源，不改变 PCA 计算。 |
| 1.0 | 增加贴边模式，按实际窗口坐标分批拟合与中位数重建。 |

归档按 `--purpose` 指定的实验目的和样本短名命名，样本内原图与分量同目录。[阅读与归档](../../输出与评价/README.md)
## 从图像数组调用

`AlgorithmLibrary.对matchMatrix的PCA.pca.decompose_image(image, patch_height=..., patch_width=..., y_step=..., x_step=..., n_components=...)` 接受灰度数组与分块参数，返回 PC、OC 和方差诊断。
