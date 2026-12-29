# ResDyn Atlas · 跨块研究手记

> 压缩边界是固定的，但信息的归属可以是动态的。

[返回 ResDyn-CSA](../README.md) · Zhichen Liu · 2026-12-29 更新

建议先读 [06 阶段总结](06-从跨块写入到内容检索.md)，再看 [07 的双向提示实验](07-改变提示还是改变邻居.md)。这些研究笔记包含进行中的假说、失败样例和论文以外的探索性实验。

公开版收录全部七篇笔记与配图。脚注中的路径标识本地实验文件，方便追溯结果。原始训练权重、语料和工作目录保留在本地。

## 研究笔记

| 入口 | 适合查什么 |
|---|---|
| [01　研究贡献总览](01-研究贡献总览.md) | 从合成记录到真实文本，哪些结果已写进论文，哪些仍待验证 |
| [02　Shift 可解释性](02-Shift可解释性.md) | 标点、逐层搬运、固定上下文与向量交换实验，含原始数据索引 |
| [03　训练动力学与 ICML 备忘](03-训练动力学与ICML备忘.md) | 滑窗竞争、配对种子、梯度变化、反例与后续干预设计 |
| [04　W128 的 Shift 消融](04-W128的Shift消融.md) | 五组变长复制、块首错误、B/C/E 的权重和逐层追踪 |
| [05　五组检索剖析](05-五组检索剖析.md) | A–E 全部 50 份权重、提示重定向、跨块写入、逐层移植与真实错例 |
| [06　从跨块写入到内容检索](06-从跨块写入到内容检索.md) | 阶段总结，串起真实文本、五组消融和两项检索判据 |
| [07　改变提示还是改变邻居](07-改变提示还是改变邻居.md) | 可寻址性和可分辨性，双向提示冲突、邻居编辑与 137 个错误的配对复查 |

## 按问题查实验

| 问题 | 关联实验 |
|---|---|
| 信息跨过块界后，在哪里能读出？ | 合成关系探针[^local1] · 真实文本相位[^local2] · FA 读取路径[^local3] |
| 选对位置之后，为什么仍可能选错续词？ | 成对消歧[^local4] · K/V 移植[^local5] |
| 增大压缩率后，窗口带来了什么？ | 4×、8×、16×[^local6] · 固定 W128[^local7] |
| 远距检索为何随长度和种子变化？ | 延长训练[^local8] · 距离外推[^local9] · 种子 123[^local10] · Indexer RoPE[^local11] |
| 哪些设置改善语言建模？ | 六层布局[^local12] · 去掉 Indexer RoPE[^local13] · 分层对照[^local14] |
| 这些数值能用来比较哪套基线？ | 共享与分离 K/V 审计[^local15] · RoPE 宽度复核[^local16] |

## 论文

[新版双栏稿](../paper/resdyn_csa_preprint.pdf) · [LaTeX 源文件](../paper/main.tex) · 完整源码包[^local17] · 上一版双栏稿[^local18]

---

*脚注记录原实验工作区中的相对路径，这些文件保留在本地。*

[^local1]: `la_exp/semantic_recall/event_sweep/factorial/inspect_memory/README.md`
[^local2]: `output/lm_strategy/README.md`
[^local3]: `output/fa_strategy/README.md`
[^local4]: `output/ab_conflict/README.md`
[^local5]: `output/ab_conflict/forced/README.md`
[^local6]: `output/ratio_w128/README.md`
[^local7]: `output/ratio_resdyn_w128/README.md`
[^local8]: `la_exp/mqar_window_12k/interpretation.md`
[^local9]: `output/mqar_distance/README.md`
[^local10]: `output/mqar_distance/routes.md`
[^local11]: `output/mqar_distance/index_rope/README.md`
[^local12]: `output/lm_layout/README.md`
[^local13]: `output/lm_index_rope/README.md`
[^local14]: `output/lm_depth/README.md`
[^local15]: `la_exp/gutenberg_kv_audit.md`
[^local16]: `output/rope_audit/README.md`
[^local17]: `output/pdf/ResDyn-CSA-Review/ResDyn-CSA-Review-source.zip`
[^local18]: `output/pdf/ResDyn-CSA/resdyn_csa_preprint_fixed.pdf`
