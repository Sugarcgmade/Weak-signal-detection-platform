# EXP_0009 · 验证公开图分解 · SIRST-Misc214_1张

**摘要**　本图的 Python 目标分量与 MATLAB 参考结果接近，逐像素最大绝对差为 5.15e-13 个原灰度单位。

**目录**　[逐图对照](#section-1) · [逐图评价](#section-2) · [关键结果与解释](#section-3)

<a id="section-1"></a>

## 逐图对照

<!-- 每种分量独立一列，列头标明符号和含义。 -->

| 样本 | 输入 | L（低秩背景） | S（稀疏目标） | 最终响应 | 定位 |
| --- | --- | --- | --- | --- | --- |
| 001 · SIRST_Misc_214 | <a href="%E6%A0%B7%E6%9C%AC_001/Misc_214_%E5%8E%9F%E5%9B%BE%E7%81%B0%E5%BA%A6_%E9%A2%84%E8%A7%88.png"><img src="%E6%A0%B7%E6%9C%AC_001/Misc_214_%E5%8E%9F%E5%9B%BE%E7%81%B0%E5%BA%A6_%E9%A2%84%E8%A7%88.png" width="115" alt="Misc_214_原图灰度" title="Misc_214_原图灰度"></a> <a href="%E6%A0%B7%E6%9C%AC_001/Misc_214_%E5%8E%9F%E5%A7%8B%E8%BE%93%E5%85%A5.png"><img src="%E6%A0%B7%E6%9C%AC_001/Misc_214_%E5%8E%9F%E5%A7%8B%E8%BE%93%E5%85%A5.png" width="115" alt="Misc_214_原始输入" title="Misc_214_原始输入"></a> | <a href="%E6%A0%B7%E6%9C%AC_001/Misc_214_%E8%83%8C%E6%99%AF%E5%88%86%E9%87%8F_%E9%A2%84%E8%A7%88.png"><img src="%E6%A0%B7%E6%9C%AC_001/Misc_214_%E8%83%8C%E6%99%AF%E5%88%86%E9%87%8F_%E9%A2%84%E8%A7%88.png" width="115" alt="Misc_214_背景分量" title="Misc_214_背景分量"></a> | <a href="%E6%A0%B7%E6%9C%AC_001/Misc_214_%E7%9B%AE%E6%A0%87%E5%88%86%E9%87%8F_%E9%A2%84%E8%A7%88.png"><img src="%E6%A0%B7%E6%9C%AC_001/Misc_214_%E7%9B%AE%E6%A0%87%E5%88%86%E9%87%8F_%E9%A2%84%E8%A7%88.png" width="115" alt="Misc_214_目标分量" title="Misc_214_目标分量"></a> | <a href="%E6%A0%B7%E6%9C%AC_001/%E6%9C%80%E7%BB%88%E7%9B%AE%E6%A0%87%E5%93%8D%E5%BA%94%E5%9B%BE/Misc_214_%E6%9C%80%E7%BB%88%E7%9B%AE%E6%A0%87%E5%93%8D%E5%BA%94_%E9%A2%84%E8%A7%88.png"><img src="%E6%A0%B7%E6%9C%AC_001/%E6%9C%80%E7%BB%88%E7%9B%AE%E6%A0%87%E5%93%8D%E5%BA%94%E5%9B%BE/Misc_214_%E6%9C%80%E7%BB%88%E7%9B%AE%E6%A0%87%E5%93%8D%E5%BA%94_%E9%A2%84%E8%A7%88.png" width="115" alt="Misc_214_最终目标响应" title="Misc_214_最终目标响应"></a> | <a href="%E6%A0%B7%E6%9C%AC_001/%E6%9C%80%E7%BB%88%E6%A3%80%E6%B5%8B%E5%AE%9A%E4%BD%8D%E5%9B%BE/Misc_214_%E6%A3%80%E6%B5%8B_k3.png"><img src="%E6%A0%B7%E6%9C%AC_001/%E6%9C%80%E7%BB%88%E6%A3%80%E6%B5%8B%E5%AE%9A%E4%BD%8D%E5%9B%BE/Misc_214_%E6%A3%80%E6%B5%8B_k3.png" width="115" alt="Misc_214_检测_k3" title="Misc_214_检测_k3"></a> |

<a id="section-2"></a>

## 逐图评价

| 样本 | 目标区分度 SCRG | 局部背景抑制 BSF | 命中 / 标注 | 虚警数 |
| --- | ---: | ---: | ---: | ---: |
| 001 · SIRST_Misc_214 | 15.07 | 18.34 | 1/1 | 0 |

**增评依据**　为观察定位表现，增列归档展示阈值 k=3 下的命中和虚警。

<a id="section-3"></a>

## 关键结果与解释

**肯定（限本实验）**　背景分量最大绝对差为 2.73e-12。在展示阈值 k=3 下，检测命中 1 个目标，虚警 0 个，漏检 0 个。

[实验配置](<../../../实验管理/IPI_EXP_0009.yaml>) · [数值记录](run.json) · [模板 A](<../../报告模板/A_逐图速读.template.md>)
