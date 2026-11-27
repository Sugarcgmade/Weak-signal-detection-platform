# EXP_0014 · 补齐IPI基线 · 精选3图

**摘要**　三张精选图的 IPI 基线已补齐，其中两张能计算目标区分度增益。

**目录**　[逐图对照](#section-1) · [逐图评价](#section-2) · [关键结果与解释](#section-3)

<a id="section-1"></a>

## 逐图对照

<!-- 每种分量独立一列，列头标明符号和含义。 -->

| 样本 | 输入 | L（低秩背景） | S（稀疏目标） | 最终响应 | 定位 |
| --- | --- | --- | --- | --- | --- |
| 001 · SIRST_Misc_1 | <a href="%E6%A0%B7%E6%9C%AC_001/001_Misc_1_%E5%8E%9F%E5%A7%8B%E8%BE%93%E5%85%A5.png"><img src="%E6%A0%B7%E6%9C%AC_001/001_Misc_1_%E5%8E%9F%E5%A7%8B%E8%BE%93%E5%85%A5.png" width="115" alt="001_Misc_1_原始输入" title="001_Misc_1_原始输入"></a> | <a href="%E6%A0%B7%E6%9C%AC_001/001_Misc_1_%E8%83%8C%E6%99%AF%E5%88%86%E9%87%8F_%E9%A2%84%E8%A7%88.png"><img src="%E6%A0%B7%E6%9C%AC_001/001_Misc_1_%E8%83%8C%E6%99%AF%E5%88%86%E9%87%8F_%E9%A2%84%E8%A7%88.png" width="115" alt="001_Misc_1_背景分量" title="001_Misc_1_背景分量"></a> | <a href="%E6%A0%B7%E6%9C%AC_001/001_Misc_1_%E7%9B%AE%E6%A0%87%E5%88%86%E9%87%8F_%E9%A2%84%E8%A7%88.png"><img src="%E6%A0%B7%E6%9C%AC_001/001_Misc_1_%E7%9B%AE%E6%A0%87%E5%88%86%E9%87%8F_%E9%A2%84%E8%A7%88.png" width="115" alt="001_Misc_1_目标分量" title="001_Misc_1_目标分量"></a> | <a href="%E6%A0%B7%E6%9C%AC_001/%E6%9C%80%E7%BB%88%E7%9B%AE%E6%A0%87%E5%93%8D%E5%BA%94%E5%9B%BE/001_Misc_1_%E6%9C%80%E7%BB%88%E7%9B%AE%E6%A0%87%E5%93%8D%E5%BA%94_%E9%A2%84%E8%A7%88.png"><img src="%E6%A0%B7%E6%9C%AC_001/%E6%9C%80%E7%BB%88%E7%9B%AE%E6%A0%87%E5%93%8D%E5%BA%94%E5%9B%BE/001_Misc_1_%E6%9C%80%E7%BB%88%E7%9B%AE%E6%A0%87%E5%93%8D%E5%BA%94_%E9%A2%84%E8%A7%88.png" width="115" alt="001_Misc_1_最终目标响应" title="001_Misc_1_最终目标响应"></a> | — |
| 002 · SIRST_Misc_5 | <a href="%E6%A0%B7%E6%9C%AC_002/002_Misc_5_%E5%8E%9F%E5%A7%8B%E8%BE%93%E5%85%A5.png"><img src="%E6%A0%B7%E6%9C%AC_002/002_Misc_5_%E5%8E%9F%E5%A7%8B%E8%BE%93%E5%85%A5.png" width="115" alt="002_Misc_5_原始输入" title="002_Misc_5_原始输入"></a> | <a href="%E6%A0%B7%E6%9C%AC_002/002_Misc_5_%E8%83%8C%E6%99%AF%E5%88%86%E9%87%8F_%E9%A2%84%E8%A7%88.png"><img src="%E6%A0%B7%E6%9C%AC_002/002_Misc_5_%E8%83%8C%E6%99%AF%E5%88%86%E9%87%8F_%E9%A2%84%E8%A7%88.png" width="115" alt="002_Misc_5_背景分量" title="002_Misc_5_背景分量"></a> | <a href="%E6%A0%B7%E6%9C%AC_002/002_Misc_5_%E7%9B%AE%E6%A0%87%E5%88%86%E9%87%8F_%E9%A2%84%E8%A7%88.png"><img src="%E6%A0%B7%E6%9C%AC_002/002_Misc_5_%E7%9B%AE%E6%A0%87%E5%88%86%E9%87%8F_%E9%A2%84%E8%A7%88.png" width="115" alt="002_Misc_5_目标分量" title="002_Misc_5_目标分量"></a> | <a href="%E6%A0%B7%E6%9C%AC_002/%E6%9C%80%E7%BB%88%E7%9B%AE%E6%A0%87%E5%93%8D%E5%BA%94%E5%9B%BE/002_Misc_5_%E6%9C%80%E7%BB%88%E7%9B%AE%E6%A0%87%E5%93%8D%E5%BA%94_%E9%A2%84%E8%A7%88.png"><img src="%E6%A0%B7%E6%9C%AC_002/%E6%9C%80%E7%BB%88%E7%9B%AE%E6%A0%87%E5%93%8D%E5%BA%94%E5%9B%BE/002_Misc_5_%E6%9C%80%E7%BB%88%E7%9B%AE%E6%A0%87%E5%93%8D%E5%BA%94_%E9%A2%84%E8%A7%88.png" width="115" alt="002_Misc_5_最终目标响应" title="002_Misc_5_最终目标响应"></a> | — |
| 003 · 多弱光斑_复杂噪声_2448x2048_再提亮_001 | <a href="%E6%A0%B7%E6%9C%AC_003/003_001_%E5%8E%9F%E5%A7%8B%E8%BE%93%E5%85%A5_%E9%A2%84%E8%A7%88.png"><img src="%E6%A0%B7%E6%9C%AC_003/003_001_%E5%8E%9F%E5%A7%8B%E8%BE%93%E5%85%A5_%E9%A2%84%E8%A7%88.png" width="115" alt="003_001_原始输入" title="003_001_原始输入"></a> | <a href="%E6%A0%B7%E6%9C%AC_003/003_001_%E8%83%8C%E6%99%AF%E5%88%86%E9%87%8F_%E9%A2%84%E8%A7%88.png"><img src="%E6%A0%B7%E6%9C%AC_003/003_001_%E8%83%8C%E6%99%AF%E5%88%86%E9%87%8F_%E9%A2%84%E8%A7%88.png" width="115" alt="003_001_背景分量" title="003_001_背景分量"></a> | <a href="%E6%A0%B7%E6%9C%AC_003/003_001_%E7%9B%AE%E6%A0%87%E5%88%86%E9%87%8F_%E9%A2%84%E8%A7%88.png"><img src="%E6%A0%B7%E6%9C%AC_003/003_001_%E7%9B%AE%E6%A0%87%E5%88%86%E9%87%8F_%E9%A2%84%E8%A7%88.png" width="115" alt="003_001_目标分量" title="003_001_目标分量"></a> | <a href="%E6%A0%B7%E6%9C%AC_003/%E6%9C%80%E7%BB%88%E7%9B%AE%E6%A0%87%E5%93%8D%E5%BA%94%E5%9B%BE/003_001_%E6%9C%80%E7%BB%88%E7%9B%AE%E6%A0%87%E5%93%8D%E5%BA%94_%E9%A2%84%E8%A7%88.png"><img src="%E6%A0%B7%E6%9C%AC_003/%E6%9C%80%E7%BB%88%E7%9B%AE%E6%A0%87%E5%93%8D%E5%BA%94%E5%9B%BE/003_001_%E6%9C%80%E7%BB%88%E7%9B%AE%E6%A0%87%E5%93%8D%E5%BA%94_%E9%A2%84%E8%A7%88.png" width="115" alt="003_001_最终目标响应" title="003_001_最终目标响应"></a> | — |

<a id="section-2"></a>

## 逐图评价

| 样本 | 目标区分度 SCRG | 局部背景抑制 BSF |
| --- | ---: | ---: |
| 001 · SIRST_Misc_1 | 1.328 | 1.364 |
| 002 · SIRST_Misc_5 | 73.29 | 125.7 |
| 003 · 多弱光斑_复杂噪声_2448x2048_再提亮_001 | 未定义 | 未定义 |

<a id="section-3"></a>

## 关键结果与解释

**肯定（限本实验）**　按样本 001 至 003 的顺序，所选框的 SCRG 分别为 1.33、73.29、未定义。SCRG 大于 1 表示该框相对邻近背景更容易区分。

[实验配置](<../../../实验管理/IPI_EXP_0014.yaml>) · [数值记录](run.json) · [模板 A](<../../报告模板/A_逐图速读.template.md>)
