# ResDyn Shift 可解释性实验记录

[返回 ResDyn Atlas 总目录](README.md)

> **研究问题**　当局部 token 相同，ResDyn 能否把更早的上下文带到当前位置？这些信息是否影响预测，又有多少证据能把作用定位到压缩分支？

**目前最有力的发现**是，固定句点及前三个 token 后，第一层的历史门值与搬入向量完全一致，深层逐渐分化。保持接收者门值和搬入向量长度，只交换来自其他前文的向量方向，预测分布仍更匹配对应的来源。另一组实验发现，仅从主 K/V 压缩器输入中去掉跨块项，两个无窗模型的 PPL 都升高了。两组实验分别验证了**内容传递**和**跨块项的预测用途**。尚未单独验证前一组识别出的内容经压缩后仍能被远处读取。

## 1　数据在哪里

本地目录为 `output\resdyn_transport\`。公开版附图，脚注记录原始数组、统计表和脚本在实验目录中的位置。查汇总结果可直接打开 CSV，追踪单个样本再读 NPZ。下表中 `{s}` 取 1337 或 2026，`{w}` 取 0 或 64，`{k}` 取 2、4 或 6。

|要查的问题|统计表与详细记录|原始数组文件名|
|---|---|---|
|固定局部输入后，门值、向量和预测是否随前文变化|逐层分化[^local1] · 交换干预及区间[^local2] · 方法[^local3]|`fixed{k}_{s}.npz`，使用 version=2|
|同一位置换六种标点|分层及分组[^local4] · 排序与方差分解[^local5] · 干预[^local6] · 方法[^local7]|`w{w}_{s}_marks.npz`、`w0_{s}_mcut.npz`|
|同一个句点的不同用途|初探[^local8] · 未参与初探的文本段[^local9]|初探沿用 marks、mcut，复核用 `w0_{s}_dotcheck.npz`|
|逗号何时接收、何时被读，能否中转|逐距离[^local10] · 前三位及后三位[^local11] · 路径干预[^local12] · 方法[^local13]|`w0_{s}_relay.npz`、`w0_{s}_relay_plus2.npz`、`w0_{s}_relay_plus3.npz`、`w0_{s}_foreign.npz`|
|真实语料、例句、切断跨块路径的 PPL|语料统计[^local14] · [例句热力图](figures/sentence.png) · 方法[^local15]|`w{w}_{s}_shift.npz`、`w{w}_{s}_nll.npz`、`w{w}_{s}_sent.npz`、`w0_{s}_isolated.npz`|

### 模型和度量

四份现有 Gutenberg 语言模型均为六层 ResDyn、分离 K/V、非重叠压缩、块长 4。W0 保留块内因果前缀，W64 有 64-token 滑窗。本文没有用官方对齐的共享 K/V CSA 做机制对照。结论限于这些小模型。采用 GPT-2 分词，字母 token 可能只是词的一部分。**成对数值始终按 1337 / 2026 排列**，未分种子的汇总按种子等权平均。

- **搬入向量**是前三个位置的直接项之和。每一项等于该位置的归一化隐状态逐通道乘以“静态系数 + 动态门”。门由当前位置和前一位置的本层输入共同决定。深层输入本身已有上下文。
- **分量占比**用各项平方范数除以四项平方范数之和，分母含当前位置，忽略向量间的交叉项。它衡量直接分量大小，不能读成注意力概率、信息量或预测贡献率。
- **预测影响**用原分布相对干预分布的 KL 衡量变化幅度。ΔNLL 为干预后减去干预前的真实下一 token 负对数似然，正值表示预测变差。两者以 nat 计。分布变化大不一定意味着真实标签预测变差。

## 2　固定局部 token，模型还在搬什么？

**设计。** 每组取三段自然前文 A、B、C，结尾的 k 个 token 完全一致且含句点，前面紧接的一个 token 和原文下一 token 各不相同。每组保留相同长度的前文，句点位于相同块相位。原文下一 token 仅用于选样和打分。k=2 和 k=4 各 384 组，k=6 有 32 组。不同 k 的样本集合不同，不能据此拟合随距离衰减的规律。

**最严格的主要对照是 k=4。** 例如三段文字都以 ` in those days.` 结尾，整个 Shift 直接感受野相同。两个种子在第一层的门值和搬入向量都完全一致，第二层开始分化。组内搬入向量的平均余弦相似度由 L1 的 1.000 / 1.000 降至 L5 的 0.696 / 0.697。门值差异也随层数变化。

![固定四个 token 后的逐层分化与向量交换](figures/fixed.png)

**方向性检验。** 让 A 分别接入 B 或 C 的内容，比较两次预测与 B、C 原本的预测分布。下表的“匹配优势”是交叉错配时的平均 KL 减去对应配对时的平均 KL。正数说明预测能区分来源。它不保证比未干预的 A 更接近供体。区间按三元组重采样 4,000 次，计算式见方法记录[^local3]。

|固定四个 token，只在句点干预|种子 1337 的匹配优势与 95% 区间|种子 2026 的匹配优势与 95% 区间|
|---|---:|---:|
|交换三项来源向量，保留接收者历史门值|0.01105 [0.00716, 0.01599]|0.01034 [0.00736, 0.01358]|
|再把搬入合向量恢复到原长度|0.01085 [0.00704, 0.01572]|0.01063 [0.00773, 0.01377]|
|只交换历史门值|−0.00071 [−0.00139, −0.00004]|−0.00035 [−0.00133, 0.00057]|

**可能结论。** 方向本身携带了与来源前文有关、会被模型使用的信号。只换门值没有得到一致的正向匹配优势，这一结果仍允许门控承担选择或抑制功能。检验动态门控相对静态卷积的独立收益，需要相同条件下的专门对照。

**真实后继的证据更有限。** 固定句点及前一个 token，只换前一位置的来源向量，真实后继匹配优势为 0.01396 / 0.00618，两个种子的区间都高于零。固定四个 token、交换三项来源时为 0.00238 / 0.00903，其中 1337 的区间跨零。此时跨种子更稳定的是完整分布的匹配效应。固定六个 token 的结果列在交换表中，样本较少，仅作探索。

## 3　标点会改变信息传递吗？

在 Gutenberg 验证文件[^local16]中按原标点和四个块相位平衡抽样。每个位置前后紧邻的 token 都是字母。3,072 个上下文各换入六种单 token 标点，每个模型共 18,432 条输入。六次替换属于同一上下文，统计时配对处理。

|替换字符|W0 前三位进入标点|W0 后一位读标点|W0 后一位越过标点读前文|W64 前三位进入标点|
|---|---:|---:|---:|---:|
|逗号 `,`|37.94%|22.20%|6.25%|15.39%|
|分号 `;`|22.85%|25.12%|4.94%|6.66%|
|冒号 `:`|26.41%|24.49%|4.86%|7.50%|
|句点 `.`|25.18%|23.20%|5.43%|9.06%|
|叹号 `!`|22.73%|26.61%|5.18%|7.98%|
|问号 `?`|16.63%|26.91%|4.92%|5.29%|

在 W0 下，先对每个上下文取六层和两种子均值，3,068 例中逗号接收最多，3,064 例中问号接收最少。没有一例按表中顺序严格递减。去掉两端后，分号、冒号的均值与句点、叹号的均值只差 0.68 个百分点。**两端的差异可复现，六级语义边界排序未获支持。** [逐层热力图](figures/marks.png)

### 同一个句点也会分化

初探中，512 个原始句点里有 78 个紧跟单字母或常见称谓等候选形式，它们占切断输入后总 ΔNLL 的 85.1% / 79.5%。为检查这一事后发现，另取同一验证文件中未参与六标点采样的 2,048-token 段。复核要求句点前后两个 token 都以空格开头，后一个 token 的首字母为大写。

|句点前的 token|例数|六层接收占比|第三层接收占比|切断历史项后的 ΔNLL|
|---|---:|---:|---:|---:|
|单个大写字母|379|45.07% / 41.34%|77.46% / 78.19%|+1.438 / +2.090|
|称谓或缩写候选，如 Mr|100|48.12% / 39.21%|73.99% / 78.36%|+3.603 / +3.668|
|至少四个小写字母|1,491|24.36% / 22.43%|36.83% / 27.74%|−0.028 / −0.022|

**可能结论。** 同一个句点在不同词形环境中的接收强度和预测用途差异很大。这个分组是词形代理，尚未用人工标注区分句末、缩写等语法角色。前词身份、频率和后继可预测性仍有混杂。第 2 节的固定输入实验补充了更远前文起作用的证据，但未直接检验语义消歧。

## 4　逗号是中转站吗？

### 从例句到自然文本

`The cat was sleeping | , while the dog | was running .` 中竖线表示压缩块边界。`sleeping` 能跨块直接进入 `while`，但两种子六层中逗号的直接项都更大。预测紧随 `while` 的 `the` 时，原概率是 28.43% / 31.98%。切掉逗号 → while 后降至 15.33% / 22.44%，切掉 sleeping → while 后为 27.76% / 31.44%。这是入口所有路径的结果。只改主压缩器时，第二块在 `dog` 位置才开始可读。

- **5,291 个逐例干预。** 在“字母 token、逗号、字母 token”上下文里，两种子各约 94.4% 的样本切断“逗号 → 后一位”比切断“前一位 → 后一位”引起更大的预测 KL。这个比较同时涉及不同距离。
- **5,596 个完整窗口。** 逗号接收前文的平均占比在 L2 达到 67.2%，后三个位置读取逗号的平均占比在 L3 达到 20.1%。但只有 29.3% 的样本与种子组合出现输出峰值晚于接收峰值。接收用历史三项合计，输出用三个接收者处的占比均值，两条曲线不能直接比大小。
- **509 对匹配路径。** 先切掉前一位置在某层搬入逗号的直接项，再只把改变后的逗号内容送入后层的指定位置。对后第 2、3 个位置，两种子在 15 个层对中均以 L2 → L3 路径影响最大。同段、同相位的普通字母 token 对照也出现这一规律。
- **512 例内容替换。** 保持门控输入，六层都将送往后一位的逗号来源换成其他片段的同相位逗号，平均 KL 为 0.0319 / 0.0257。换成原前文下的句点为 0.1314 / 0.1783，置零为 0.2251 / 0.2607。

**可能结论。** 逗号既提供标点本身的线索，也能转交与前文相关的内容。跨层中转是可观察的路径，普通字母 token 也具备这一能力。尚无充分证据说明逗号专门承担中转功能。[逐层曲线和干预结果](figures/comma.png)

## 5　与压缩直接相关的证据

在同一批 64 段、每段 2,048 个预测位置上，保留同层的 Q、局部 K/V 和索引器路径，仅从主 K/V 压缩器输入中减去跨块的显式 Shift 项。后续层自然重新计算。下表从最终 `*_nll.npz` 内的逐 token NLL 取均值后求指数，未采用早期试跑日志。

|架构|原始 PPL|六层切断跨块项|仅第三层切断|
|---|---:|---:|---:|
|W0|64.016 / 64.925|67.821 / 68.024|67.076 / 67.011|
|W64|61.806 / 61.400|62.091 / 61.948|未测|

**可能结论。** 训练后的 W0 确实使用了跨固定块边界写入主压缩器的局部信息，第三层尤其值得关注。W64 对相同干预的 PPL 变化较小。急性干预会改变激活分布，这些结果不足以推断重新训练后的上限，也未证明滑窗引发训练期梯度竞争。

**优先补证的环节。** 在固定四个 token 的三元组上，把交换限定在跨块写入主压缩器的来源项，再比较块完成之后、超出局部可见范围的分布匹配优势。配合同大小、相同训练预算的静态卷积对照，可以分别检验“内容是否经压缩保留”和“动态门控多提供了什么”。这是后续实验设想，尚未执行。

## 6　权重、复算与核验

以下为原实验环境的复算记录。使用 `csa_exp\.venv\Scripts\python.exe`，从根目录运行 `output\resdyn_transport\` 下的脚本。需要本机训练模块、原始验证文件和本地 GPT-2 分词器缓存。分词器路径见 cases.py[^local17]。原始张量保存在工作区本地，本文不包含权重副本。

|架构|1337|2026|
|---|---|---|
|W0|GoldenLM[^local18]|P2LM[^local19]|
|W64|P0LM[^local20]|P0LM[^local21]|

|实验|生成原始结果|汇总及制图|
|---|---|---|
|语料、例句、主压缩分支|measure.py[^local22] · sentence.py[^local23] · isolated.py[^local24]|corpus.py[^local25] · plot.py[^local26]|
|逗号流向与中转|relay.py[^local27] · foreign.py[^local28]|flow.py[^local29] · broad.py[^local30] · path_effect.py[^local31] · comma_plot.py[^local32]|
|标点及句点复核|marks.py[^local33] · mark_cut.py[^local34] · repdot.py[^local35]|summary_marks.py[^local36] · mark_stats.py[^local37] · mark_cut_table.py[^local38] · dotcheck.py[^local39] · mark_plot.py[^local40]|
|固定输入与向量交换|triples.py[^local41] · carry.py[^local42]|carry_report.py[^local43] · carry_plot.py[^local44]|

复算时先看已有 CSV。部分脚本会使用缓存或覆盖同名输出，完整重跑宜将脚本复制到新的输出目录。四份权重的 SHA-256 与 `*_shift.npz` 记录一致。六份固定输入数组均为版本 2，第一层历史门值组内差异为零，原样交换对照的最大绝对 KL 小于 0.000001 nat。文中的区间描述给定检查点和样本下的波动，不能替代更多独立训练种子。

## 7　2026-12-28 后续研究

[近期研究贡献与证据](01-研究贡献总览.md) 接着追问跨块信息如何被远处的查询使用。另一轮六层 W64 模型中，重复续写的相位复测[^local45]定位了压缩 K 对跨块输入的依赖，FA 对照[^local46]和两候选 K/V 移植[^local47]进一步区分了定位与读出。这些实验换了样本和权重，固定句点实验中同一份内容的完整传递路径仍待追踪。

---

*脚注记录原实验工作区中的相对路径，这些文件保留在本地。*

[^local1]: `output/resdyn_transport/fixed_layers.csv`
[^local2]: `output/resdyn_transport/fixed_swaps.csv`
[^local3]: `output/resdyn_transport/fixed.md`
[^local4]: `output/resdyn_transport/marks.csv`
[^local5]: `output/resdyn_transport/marks_stats.csv`
[^local6]: `output/resdyn_transport/marks_cuts.csv`
[^local7]: `output/resdyn_transport/marks.md`
[^local8]: `output/resdyn_transport/dot.csv`
[^local9]: `output/resdyn_transport/dotcheck_holdout.csv`
[^local10]: `output/resdyn_transport/flow.csv`
[^local11]: `output/resdyn_transport/broad.csv`
[^local12]: `output/resdyn_transport/path_effect.csv`
[^local13]: `output/resdyn_transport/comma.md`
[^local14]: `output/resdyn_transport/corpus.csv`
[^local15]: `output/resdyn_transport/README.md`
[^local16]: `csa_exp/data/gutenberg_val_2m.bin`
[^local17]: `output/resdyn_transport/cases.py`
[^local18]: `la_exp/ckpt_golden_resdyn_m4_seed1337.pt`
[^local19]: `la_exp/ckpt_p2_resdyn_m4_seed2026.pt`
[^local20]: `la_exp/ckpt_p0_orig_m4_w64_nooverlap_resdyn_seed1337.pt`
[^local21]: `la_exp/ckpt_p0_orig_m4_w64_nooverlap_resdyn_seed2026.pt`
[^local22]: `output/resdyn_transport/measure.py`
[^local23]: `output/resdyn_transport/sentence.py`
[^local24]: `output/resdyn_transport/isolated.py`
[^local25]: `output/resdyn_transport/corpus.py`
[^local26]: `output/resdyn_transport/plot.py`
[^local27]: `output/resdyn_transport/relay.py`
[^local28]: `output/resdyn_transport/foreign.py`
[^local29]: `output/resdyn_transport/flow.py`
[^local30]: `output/resdyn_transport/broad.py`
[^local31]: `output/resdyn_transport/path_effect.py`
[^local32]: `output/resdyn_transport/comma_plot.py`
[^local33]: `output/resdyn_transport/marks.py`
[^local34]: `output/resdyn_transport/mark_cut.py`
[^local35]: `output/resdyn_transport/repdot.py`
[^local36]: `output/resdyn_transport/summary_marks.py`
[^local37]: `output/resdyn_transport/mark_stats.py`
[^local38]: `output/resdyn_transport/mark_cut_table.py`
[^local39]: `output/resdyn_transport/dotcheck.py`
[^local40]: `output/resdyn_transport/mark_plot.py`
[^local41]: `output/resdyn_transport/triples.py`
[^local42]: `output/resdyn_transport/carry.py`
[^local43]: `output/resdyn_transport/carry_report.py`
[^local44]: `output/resdyn_transport/carry_plot.py`
[^local45]: `output/lm_strategy/README.md`
[^local46]: `output/fa_strategy/README.md`
[^local47]: `output/ab_conflict/forced/README.md`
