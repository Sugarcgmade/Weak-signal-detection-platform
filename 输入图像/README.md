# 输入数据 V1.0

按来源和数据集保存输入。一次实验可选择一张或多张图像，统一记录在同一份实验配置中。保留原始图像、标注和真值文件，补充的标注或说明另存。

```text
输入图像/
├── Synthetic/<数据集名>/<样本编号>/
│   ├── D_混合图像.tif
│   ├── B_背景真值.tif
│   ├── T_光斑真值.tif
│   ├── N_噪声真值.tif
│   └── metadata.json
├── Real/<数据集名>/
│   ├── Images/
│   └── Annotations/
└── Public/<数据集名>/
    ├── Images/
    └── Annotations/
```

文件名和格式可按实际数据调整。新数据按上图归档，存量文件沿用已有路径。

## 图像与真值对应

- **合成数据 `Synthetic`**。每张图使用独立的样本编号目录，例如 `001/`。目录内保存混合输入 `D` 和同尺寸、逐像素对齐的背景 `B`、光斑 `T`、噪声 `N` 真值。逐样本保留生成记录，注明各文件对应的分量、生成程序及版本、光斑参数、实际生成配置和随机种子，使该样本可重新生成。`metadata.json` 是生成记录的示例格式，可使用生成器已有的记录文件。
- **自采数据 `Real`**。默认按同一图片编号匹配，例如 `Images/001.tif` 对应 `Annotations/001.json`，编号在数据集内唯一。使用 Labelme 矩形工具时保留导出的 JSON，按 `imagePath` 核对原图文件名。使用项目原生 JSON 时，`image_id` 须等于图片编号。标注尺寸须与原图尺寸相同。需要中心点时从框计算 `(x + w/2, y + h/2)`。掩膜按需保存，沿用同一编号并与原图像素对齐。评价可以直接读取 [Labelme 矩形标注](../评价体系/README.md#labelme-矩形标注)。
- **公开数据 `Public`**。保留原文件名、目录和数据集提供的框、JSON 或掩膜。实验配置用实际图像和标注路径记录对应关系。多张图共用标注文件时，在相应图像的 `settings` 记录该图在文件中的原始编号或记录键。

评价按样本实际具备的真值选择指标。只有明确核实无目标的样本才使用空框列表。

## Git 同步与数据恢复

- **合成数据**。同步生成记录、标注和点名的小样本。目前完整同步 `Synthetic/单高斯光斑/001/` 的 `D/B/T/N` 与生成记录，可直接用来运行实验。两个全尺寸样本的 TIFF 通过原数据副本恢复，或按样本 `metadata.json` 中的生成器版本、配置和种子重新生成。将文件放回实验配置记录的相对路径。
- **公开数据**。同步此处的来源说明及项目补充的 `*.weaklight.json` 矩形标注。新增数据集可用 `SOURCE.md` 记录来源、版本和恢复路径。公开示例取得再分发许可后，在 `.gitignore` 中逐文件加入例外。目前 SIRST 和 IPI 作者示例的图像均从上游获取。
  - SIRST 使用 [SIRST 原版仓库](https://github.com/YimianDai/sirst) 的 `images.zip` 和 `masks.zip`。解压到 `Public/SIRST/` 下对应的 `images/` 和 `masks/`，保留仓库已有的 `*.weaklight.json`。需要原始划分时，从同一来源取 `idx_427/`。IPI 实验配置里的输入 SHA-256 可用于核对原图。
  - IPI 作者示例使用 [IPI 作者仓库](https://github.com/gaocq/IPI-for-small-target-detection) 的 `images/1.jpg` 至 `5.jpg`，按[方案记录](../AlgorithmLibrary/IPI/METHOD_RECORD.md)的上游版本取用，放到 `Public/IPI_作者示例/`。
- **自采数据**。原图、掩膜及标注通过本地数据副本恢复到 `Real/` 下对应位置。

## 记录单图实验

复制[现有实验配置模板](../实验管理/experiment.template.yaml)，填写 `inputs`、方案及实际参数。所有相对路径都从项目根目录算起，路径使用 `/`。

```yaml
inputs:
  source_type: "Real"
  dataset: "输入图像/Real/采集批次A"
  images: "输入图像/Real/采集批次A/Images/001.tif"
  annotations: "输入图像/Real/采集批次A/Annotations/001.json"
  settings: {}
```

`images` 是单个文件路径。合成图选择 `D` 文件，`annotations` 填同一张图的样本目录以定位 `B`、`T`、`N` 和生成记录。自采或公开数据填相应标注文件。没有可用标注或真值时填 `null`。数据与标注版本、其他真值路径及本次输入设置可记录在 `settings`。

`输入图像/` 根目录的既有 PNG 可以直接按原路径引用，例如将 `inputs.images` 填为 `输入图像/图片1.png`。在来源或所属数据集待核实时，相应的 `source_type` 或 `dataset` 可填 `null`。

## 记录多图实验

`inputs.samples` 按处理顺序列出各图。`sample_id` 在本次实验中唯一，同时用于索引图像产物、逐图参数和评价结果。`image`、`annotations` 和 `settings` 分别记录该张图的路径、真值或标注和输入设置。

```yaml
inputs:
  samples:
    - sample_id: "001"
      source_type: "Public"
      dataset: "输入图像/Public/SIRST"
      image: "输入图像/Public/SIRST/images/Misc_70.png"
      annotations: "输入图像/Public/SIRST/masks/Misc_70.weaklight.json"
      settings: {}
    - sample_id: "002"
      source_type: "Public"
      dataset: "输入图像/Public/SIRST"
      image: "输入图像/Public/SIRST/images/Misc_96.png"
      annotations: "输入图像/Public/SIRST/masks/Misc_96.weaklight.json"
      settings: {}
```
