# IPI 1.0（论文复现）

Chenqiang Gao、Deyu Meng、Yi Yang、Yongtao Wang、Xiaofang Zhou、Alexander G. Hauptmann，*Infrared Patch-Image Model for Small Target Detection in a Single Image*，*IEEE Transactions on Image Processing*，22(12)，4996–5009，2013。[论文 DOI](https://doi.org/10.1109/TIP.2013.2281420)

以作者 MATLAB 仓库提交 `92098285a7bcfac4b5848c16ae2d92ac86472f82` 的 `main.m`、`winRPCA_median.m` 和 `APG_IR.m` 为运行基准。作者代码仅供非商业研究使用，发表时引用 Gao 等的原论文。作者的 `APG_IR.m` 还要求引用 Wright 等的 *Robust PCA: Exact Recovery of Corrupted Low-Rank Matrices via Convex Optimization* 和 Toh、Yun 的 *An Accelerated Proximal Gradient Algorithm for Nuclear Norm Regularized Least Squares Problems*。[作者源码与引用说明](https://github.com/gaocq/IPI-for-small-target-detection/tree/92098285a7bcfac4b5848c16ae2d92ac86472f82)

## 模型与实现

1. 按先横向、后纵向的顺序提取重叠块。块内按 MATLAB 列优先顺序展平，每块对应矩阵 `D` 的一列。对 `D` 执行作者代码中的 `mat2gray`。
2. 按论文式 (10) 求解 $\min_{B,T}\|B\|_*+\lambda\|T\|_1+\|D-B-T\|_F^2/(2\mu)$。核范数偏好能由少数模式描述的背景，元素的 L1 范数偏好稀疏目标。APG 使用两步动量外推与固定步长 `1/2`。背景更新将奇异值减去 `μ/2` 并截零，目标更新对元素施加 `λμ/2` 的有符号软阈值。
3. 将 `B` 和 `T` 的列分别放回原坐标，每个像素分别取覆盖它的块值的中位数。窗口网格和未覆盖处的零值沿用作者代码。

| 设置 | 原论文 | 公开 MATLAB 源码与本方案默认值 |
| --- | --- | --- |
| 窗口与步长 | 仿真实验包含 50×50 / 9 和 80×80 / 14 | 50×50 / 10，两轴相同 |
| 稀疏权重 λ | `1/sqrt(max(D.shape))` | `1/sqrt(max(input_image.shape))` |
| μ 初始化、递减和下限 | `s₂`、`0.99`、`0.05·s₄` | `s₂`、`0.9`、`0.005·s₄`，`sᵢ` 为 `D` 的第 i 个奇异值 |
| 停止条件 | Algorithm 1 写为迭代至收敛 | `tol=1e-6`，上限 1000 次。连续超过 10 次秩未变且非零数与上次秩变化时相差小于 20，或背景秩超过较小矩阵维度的 30%，均可提前停止 |

论文式 (12) 对亮目标使用 `max(v_min, mean(T_image) + k·std(T_image))`，选择高于阈值的像素，`k` 和 `v_min` 为经验参数。论文式 (13) 给出暗目标下阈值 `min(v_max, mean(T_image) - k·std(T_image))`。这两式属于论文的检测环节。平台的 FROC 则使用项目定义的 `k` 扫描及真值框计算曲线。本版本执行分解和重建，检测分割待确认。

## 文件与运行

- `ipi.py` 保存分块、APG 和重建。`run.py` 支持在同一实验中逐张处理及归档。`method.yaml` 保存可人工修改的参数，沿用已有方案的 JSON 兼容 YAML 格式。
- 从项目根目录运行 `.\.venv\Scripts\python.exe -m AlgorithmLibrary.IPI.run --experiment-id EXP_0001`。`--sample-directory` 可接收一个或多个合成样本目录，每个目录须包含 `metadata.json` 及其中指定的混合图。每次用新实验编号。
- 提亮样本的命令为 `.\.venv\Scripts\python.exe -m AlgorithmLibrary.IPI.run --experiment-id EXP_0002 --sample-directory '输入图像/Synthetic/多弱光斑_复杂噪声_2448x2048_提亮/001'`。上述两个编号为已归档实验，复跑时改用新编号。归档实验使用 `OPENBLAS_NUM_THREADS=8`。
- 公开图像通过 `--image` 传入，可依次列出多个图像路径。RGB 图按作者代码的 `rgb2gray` 转为同位深灰度，原始文件按原格式归档。
- 单图可继续用 `--roi` 和可选的 `--roi-index`。多图如需逐张指定标注，每张使用一次 `--sample 输入路径 [标注路径 [框序号]]`。输入可以是公开图像文件或合成样本目录，框序号从 0 开始。在同一条命令中可给有标注的图附加标注路径，其余图只填输入路径。例如以下命令处理两张带标注的图。

  ```powershell
  .\.venv\Scripts\python.exe -B -m AlgorithmLibrary.IPI.run --experiment-id EXP_0012 `
    --sample '输入图像/Public/SIRST/images/Misc_70.png' '输入图像/Public/SIRST/masks/Misc_70.weaklight.json' `
    --sample '输入图像/Public/SIRST/images/Misc_96.png' '输入图像/Public/SIRST/masks/Misc_96.weaklight.json'
  ```

- 多图共用 `method.yaml` 的方案参数。若 `lambda_weight` 由图像尺寸决定，实际值逐图写入配置的 `method.sample_parameters`。`inputs.samples`、`output.samples` 与 `run.json` 用同一个 `sample_id` 对应图像、产物和数值记录。整批成功后发布一份配置和一份报告。
- `run.py` 归档原始输入及无损 `float64` 分量 TIFF。有效覆盖区的背景恢复为 `B × (Dmax−Dmin) + Dmin`，目标恢复为 `T × (Dmax−Dmin)`，使两张图使用原图的强度单位。报告记录用于求解的实际偏移和倍率。
- 重建出的 `T` 同时作为目标分量和阈值检测前的最终响应。`分量图/` 和 `最终目标响应图/` 各保存一份字节一致的 TIFF，实验配置记录两份路径。`EXP_0001`–`EXP_0010` 的响应 TIFF 和 PNG 预览从原有目标分量文件逐字节复制。
- `EXP_0001` 和 `EXP_0002` 已补充 `_预览.png` 和 `最终检测定位图/001_IPI检测_k3.png`。预览统一使用灰度范围 `[0, 0.025]`。补齐矩形标注后，使用平台 `froc-v1.0` 对浮点目标分量逐图扫描 `k=0…47`，步长 `0.25`。定位图用 `k=3` 展示，完整计数和匹配记录见各实验的 `run.json`。
- `run.json` 保留 APG 迭代记录、覆盖范围、停止原因和评价状态。若已有矩形标注，可通过 `--roi` 指定项目原生或 Labelme JSON，多框文件用 `--roi-index` 选框。评价直接使用原图和同尺度目标分量，调用平台 `scrg-bsf-v1.1` 的比例环默认值 `1.5`、`4.0`。样本只有高斯生成参数时，记录 SCRG、BSF 缺少矩形 ROI。
- 实验编号对应的配置保存在 `实验管理/`，图像、数值记录和报告保存在 `输出与评价/IPI/`。临时验证文件留在临时目录，完成对照后清理。
- `run.py` 读取当前的[单图报告模板](../../输出与评价/报告模板/EXPERIMENT_REPORT.template.md)或[多图报告模板](../../输出与评价/报告模板/BATCH_EXPERIMENT_REPORT.template.md)，按模板标题和顺序填写报告。
- `EXP_0011` 用一个实验编号处理三张 SIRST 图，逐图计算 SCRG 与 BSF。[多图实验报告](../../输出与评价/IPI/EXP_0011/EXPERIMENT_REPORT.md)

## 数值验证

- `.\.venv\Scripts\python.exe -m unittest AlgorithmLibrary.IPI.test_ipi` 验证列优先分块、重叠中位数、边缘零值和有解析解的 APG，并检查单图和多图入口、同名图像归档、标注对应及失败清理。对角阵测试使用提高的提前停止上限，以检验 APG 能达到 `1e-6` 数值容差。
- MATLAB R2020a 使用两份样本的相同裁块 `image[1512:1640, 1934:2080]`（Python 零基半开区间），裁块尺寸 146×128。双方均使用 50×50 / 10，λ 为 `1/sqrt(146)`。以 `winRPCA_median.m` 对照重建，并在 `APG_IR.m` 的临时副本中记录首步矩阵与逐步状态。

| 裁块 | 停止迭代数 | 原始分块最大误差 | 归一化 D 最大误差 | 首步 B/T 最大误差 | 末步 B/T 最大误差 | 重建 B/T 最大误差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原版 | 5 | 0 | `1.11e-16` | `5.00e-16` | `3.19e-15` | `1.61e-15` |
| 提亮 | 7 | 0 | `1.11e-16` | `7.08e-16` | `3.14e-15` | `1.94e-15` |

- 误差在撤销仿射变换前计算。原版裁块首步的第 2 个奇异值贴近阈值，Python 计秩 2，MATLAB 计秩 1。后续秩、稀疏非零计数及停止轮次一致。两张全尺寸图由 Python 完成，MATLAB 对照范围为上述裁块。
- 带已知矩形的 43×37 合成测试通过完整运行入口计算 SCRG、局部 BSF 和全局 BSF。从归档 TIFF 重算得到完全相同的结果。两张全尺寸样本补齐矩形后也已逐框计算，结果见各实验报告。
- `EXP_0003`–`EXP_0010` 运行作者随附的 `1.jpg`–`5.jpg` 及 SIRST 本地 `idx_427/test.txt` 前三张。原始 MATLAB 对照覆盖完整 8 张灰度图及重建分量。SIRST 使用官方像素掩膜外接框。公开图实验按作者参数 50×50 / 10 运行，定位预览使用平台 `k=3`。 [实验汇总](../../输出与评价/IPI/IPI_公开图复现汇总.md)

## 改动记录

| 版本 | 改动 | 与作者实现的对应关系 |
| --- | --- | --- |
| 1.0 | Python 复现及平台归档 | NumPy `float64` 经济型 SVD、软阈值及中位数。固定步长下，以 `B−T` 保存动量所需状态，代数上等价于分别外推两分量。重建按条带汇集中位数。输出撤销 `mat2gray` 的仿射缩放，保留有符号浮点值。 |
| 1.0 | 公开单图输入 | 支持直接传入公开图片及对应矩形标注。RGB 灰度转换和原 MATLAB 输入逐像素对照，沿用同一 APG 与重建。 |
| 1.0 | 同一个实验处理多张图 | 每张图沿用原单图分解和评价，按样本编号对应产物、参数、标注和数值记录。多张图生成同一份多图报告。 |
