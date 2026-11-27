# IPI 公开图复现实验汇总

使用作者公开 MATLAB 示例的参数 `50×50` 窗口和两轴步长 `10`，λ 按每张原图最大维度计算。8 张图均执行作者的 APG 与中位数重建，均由作者代码中的秩上限条件停机。每张保存原始文件、背景分量和目标分量的浮点 TIFF，以及 PNG 预览。目标分量 `T` 的 TIFF 和 PNG 预览也归档在 `最终目标响应图/`。`k=3` 用于统一展示平台定位。

## 作者原始示例

按 `main.m` 取齐 `images/1.jpg` 至 `images/5.jpg`。这些图用于核对作者示例和显示候选。逐像素比较原始 MATLAB `winRPCA_median` 的浮点输出，比较前将两端统一到原图灰度单位。发表使用示例图时，按作者 README 引用 IPI 论文及 Gao、Zhang、Li 的 2012 年论文。 [作者仓库](https://github.com/gaocq/IPI-for-small-target-detection/tree/92098285a7bcfac4b5848c16ae2d92ac86472f82) · [IPI 论文](https://doi.org/10.1109/TIP.2013.2281420) · [示例图补充引用](https://doi.org/10.1109/MAES.2012.6196254)

| 图像 | APG 步数 | k=3 候选数 | 背景或目标最大绝对差 |
| --- | ---: | ---: | ---: |
| [1.jpg](EXP_0003_复现作者示例_IPI作者示例图1_1张/EXP_0003_IPI作者示例图1_1张.md) | 22 | 1 | `2.77e-12` |
| [2.jpg](EXP_0004_复现作者示例_IPI作者示例图2_1张/EXP_0004_IPI作者示例图2_1张.md) | 42 | 10 | `7.05e-12` |
| [3.jpg](EXP_0005_复现作者示例_IPI作者示例图3_1张/EXP_0005_IPI作者示例图3_1张.md) | 37 | 3 | `5.88e-12` |
| [4.jpg](EXP_0006_复现作者示例_IPI作者示例图4_1张/EXP_0006_IPI作者示例图4_1张.md) | 29 | 13 | `2.96e-12` |
| [5.jpg](EXP_0007_复现作者示例_IPI作者示例图5_1张/EXP_0007_IPI作者示例图5_1张.md) | 24 | 4 | `3.91e-13` |

## SIRST 测试集三张

依照本地 `idx_427/test.txt` 的原顺序取前三张。评价框从官方掩膜转换为零基、半开区间的最小外接矩形。三张各有一个目标。SCRG 和 BSF 采用 `scrg-bsf-v1.1`，FROC 采用 `froc-v1.0`。 [SIRST 数据集](https://github.com/YimianDai/sirst) · [数据集论文](https://openaccess.thecvf.com/content/WACV2021/html/Dai_Asymmetric_Contextual_Modulation_for_Infrared_Small_Target_Detection_WACV_2021_paper.html)

| 图像 | APG 步数 | k=3 命中 | 虚警 | 漏检 | SCRG | 局部 BSF | 全局 BSF | 背景或目标最大绝对差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Misc_70](EXP_0008_验证公开图分解_SIRST-Misc70_1张/EXP_0008_SIRST-Misc70_1张.md) | 37 | 1 | 1 | 0 | 7.27 | 9.55 | 28.65 | `1.17e-12` |
| [Misc_214](EXP_0009_验证公开图分解_SIRST-Misc214_1张/EXP_0009_SIRST-Misc214_1张.md) | 22 | 1 | 0 | 0 | 15.07 | 18.34 | 14.61 | `2.73e-12` |
| [Misc_96](EXP_0010_验证公开图分解_SIRST-Misc96_1张/EXP_0010_SIRST-Misc96_1张.md) | 47 | 1 | 5 | 0 | 29.12 | 247.29 | 508.58 | `2.00e-12` |

3 张图合计在 `k=3` 时命中 3 个、虚警 6 个、漏检 0 个，`Pd=1`，`FPPI=2`。FROC 扫描 `k=0…85`，步长为 `0.25`。本次扫描的逐图点记录在各实验的 `run.json`。这些结果适用于所选三张图。

