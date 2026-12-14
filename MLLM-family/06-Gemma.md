---
tags:
  - mllm/family
  - mllm/gemma
aliases:
  - PaliGemma
  - PaliGemma 2
  - Gemma 3
  - Gemma 3n
  - Gemma 4
family: Gemma / PaliGemma
org: Google DeepMind
years: 2024–2026
status: draft
updated: 2026-12-13
latest: Gemma 4
encoder: SigLIP-So400m/14（PaliGemma 1/2 可训练、Gemma 3 冻结）；MobileNet-V5（Gemma 3n）；ViT patch 16，150M/550M（Gemma 4）；Gemma 4 12B 无 encoder
connector: 线性投影（PaliGemma 1/2、Gemma 3）；RMSNorm → 线性 → RMSNorm（Gemma 3n）；3×3 池化（Gemma 4）；单层 matmul + 2D 坐标编码 + LN（Gemma 4 12B）
posenc: 1D RoPE（PaliGemma 1/2）；5:1 局部/全局，base 1M/10k（Gemma 3）；pp-RoPE p=0.25 + 局部 RoPE，ViT axial 2D-RoPE（Gemma 4）
backbone: Gemma 2 2B/9B/27B（PaliGemma 2）；Gemma 3 1B/4B/12B/27B；MatFormer E2B/E4B（Gemma 3n）；Gemma 4 E2B/E4B/12B/26B-A4B/31B
tokens_1024: 1089
fusion: late adapter 前缀拼接；Gemma 4 12B encoder-free
posttrain: 任务迁移（PaliGemma 1/2）；IT 蒸馏 + RL（BOND/WARM/WARP）；Gemma 4 加 thinking 模式，QAT 扩至视觉与音频 encoder
note: 表格中 ==高亮== 表示相对上一版新增或变化。
---
# Gemma / PaliGemma 系列技术演进

> [!summary] TL;DR
> PaliGemma 以 **SigLIP-So400m + 线性投影 + prefix-LM** 接入视觉，视觉 encoder 与 LLM 端到端联合训练。此后的演进主线有二，一是**视觉 encoder 逐步弱化**，二是**视觉 token 预算由固定转为可调**。encoder 由可训练（PaliGemma 1/2）转为冻结（Gemma 3/4），仅 Gemma 4 12B 以 35M 的单层 matmul 替代 encoder，实现 encoder-free；token 预算由固定 256 个 soft token（896² 输入经 4×4 平均池化）转为受 $N_{\max}$ 约束的保长宽比连续缩放（48 px/token，$N_{\max}\le 1{,}120$）。两条主线在 Gemma 4 12B 汇合。

```mermaid
timeline
    title Gemma / PaliGemma 版本线
    2024-05 : PaliGemma : SigLIP-So400m + Gemma 2B : 线性投影，encoder 可训练
    2024-12 : PaliGemma 2 : Gemma 2 2B / 9B / 27B : 224 / 448 / 896 三档
    2025-03 : Gemma 3 : 256 soft token : 5:1 局部/全局 : encoder 冻结
    2025-06 : Gemma 3n : MatFormer E2B / E4B : MobileNet-V5 : PLE
    2026-03 : Gemma 4 : 受 Nmax 约束的连续缩放 : pp-RoPE : V=K
    2026-06 : Gemma 4 12B : encoder-free
```

## 1 模型架构

Gemma 1/2 为纯文本模型，视觉线自 PaliGemma 起分叉。跨代改动集中于 encoder 训练状态、connector 压缩率与位置编码。

| Model       | Vision Encoder                                            | Connector                          | LLM decoder                                   | 位置编码                  |
| ----------- | --------------------------------------------------------- | ---------------------------------- | --------------------------------------------- | --------------------- |
| PaliGemma   | SigLIP-So400m/14，224 / 448 / 896，可训练                     | 线性投影，零初始化                          | Gemma 2B（第一代）                                 | 1D RoPE，prefix 双向     |
| PaliGemma 2 | 同上                                                        | 同上                                 | ==Gemma 2 2B / 9B / 27B（对外称 3B / 10B / 28B）== | 1D RoPE，prefix 双向     |
| Gemma 3     | SigLIP-So400m/14，417M（§2.1 称 400M），896²，冻结，4×4 平均池化 → 256          | 线性投影                               | Gemma 3 4B / 12B / 27B（1B 无视觉）                | ==5:1 local/global==  |
| Gemma 3n    | ==MobileNet-V5，256² / 512² / 768² 三档，每档 256 token==                  | ==RMSNorm → 线性 → RMSNorm，视觉与音频共用同一结构== | ==MatFormer 嵌套 E2B / E4B，PLE==                |                       |
| Gemma 4     | ==ViT patch 16：150M（E2B/E4B）、550M（26B-A4B/31B）==，可变长宽比，冻结 | ==3×3 池化，48 px/token==             | E2B / E4B / 12B / 26B-A4B / 31B               | ==pp-RoPE + 局部 RoPE== |
| Gemma 4 12B | ==无 encoder：48×48×3 patch==                               | ==单层 matmul 35M + 2D 坐标位置编码 + LN（视觉）；音频 640→d 直投== | 12B dense                                     | ==pp-RoPE + 局部 RoPE；patch 2D 坐标编码== |


### 1.1 视觉接入：encoder 训练状态与 encoder-free

> **Motivation（基线：LLaVA 式 late adapter）**
> 视觉特征经投影后作为前缀拼入 LLM 输入序列。设计自由度有二：encoder 是否随 LLM 更新，以及 encoder 是否必需。

| 接入机制 | 代表 | encoder 状态 | 可训练部分 |
| --- | --- | --- | --- |
| prefix-LM 前缀拼接 | PaliGemma 1/2 | 可训练，学习率慢速线性 warm-up | encoder + 投影 + LLM |
| 前缀拼接，encoder 冻结 | Gemma 3、Gemma 4 | 冻结 | 语言模型 |
| encoder-free 投影 | Gemma 4 12B | 无 | 投影 + LLM |

<p align="center">
  <img src="assets/Gemma/vision_paths.svg" alt="vision paths" width="900">
</p>

**PaliGemma 1/2：prefix-LM。** 图像与提示构成双向注意力的 prefix，回答部分施加因果掩码。设 prefix 长度为 $P$，注意力掩码为
$$M_{ij}=\begin{cases}1,& j\le P\ \text{或}\ j\le i\\ 0,&\text{otherwise}\end{cases}$$
Stage 1 不冻结 SigLIP，为避免未对齐 LLM 回传的梯度破坏视觉表征，encoder 学习率采用慢速线性 warm-up。LLM 保持可训练，连接器取线性层而非 MLP。

**Gemma 3n：共用模态嵌入器。** 视觉与音频共用 `Gemma3nMultimodalEmbedder`：编码器输出经 RMSNorm，由无偏置线性层投至 LLM 隐层宽度，再过一层无缩放 RMSNorm。视觉 MobileNet-V5 不做池化，输出 reshape 为 256 个 soft token，入嵌入器前乘 $\sqrt{d}$；音频由 12 层 Conformer 输出 188 个 soft token，走 token id 路径。

**Gemma 3 → Gemma 4：冻结 encoder。** encoder 不参与梯度更新。Gemma 3 预计算图像嵌入，视觉部分不计入 LLM 的训练计算量。Gemma 4 的 encoder 输出经 3×3 池化，每个 soft token 覆盖 $m=kp=3\times16=48$ 像素。ViT 规格如下。

| 规模 | $d_{\text{model}}$ | $d_{\text{MLP}}$ | heads | layers | 用于 |
| --- | --- | --- | --- | --- | --- |
| 550M | 1,152 | 4,304 | 16 | 27 | 26B-A4B、31B |
| 150M | 768 | 3,072 | 12 | 16 | E2B、E4B |

**Gemma 4 12B：encoder-free。** 图像切分为 48×48×3 patch，经单层 matmul 投影后叠加 2D 坐标位置编码并归一化：
$$\mathbf{E}=\mathrm{LN}\big(\mathbf{X}\mathbf{W}_{p}+\mathbf{P}_{\text{2D}}\big),\qquad \mathbf{X}\in\mathbb{R}^{N\times6912},\ \mathbf{W}_{p}\in\mathbb{R}^{6912\times d},\ |\text{proj}|=35\text{M}.$$
其中 $6912=48\times48\times3$，$N$ 为 patch 数，$d$ 为 LLM 隐层宽度。

音频同样移除 encoder，16 kHz 波形按 40 ms 分块（640 维）直接投影，不叠加位置编码。

### 1.2 视觉 token 与分辨率分配

> **Motivation（基线：固定方形缩放）**
> 固定方形缩放改变长宽比，token 数与图像内容无关，文档、图表与小字号文本细节随之损失。

| Model | 分辨率策略 | token 几何 | 1024² 实算 |
| --- | --- | --- | --- |
| PaliGemma 1/2 | 固定方形 224 / 448 / 896 | patch 14，无压缩：256 / 1,024 / 4,096 | 缩放至 896²，4,096 |
| Gemma 3 | 896² 固定，推理时 Pan & Scan | patch 14 得 64×64 网格，4×4 平均池化 → 256 / crop | 256（单 crop）；非方图经 P&S 追加 crop 后为 $256\,n_{\text{crop}}$ |
| Gemma 3n | 256² / 512² / 768² 三档 | MobileNet-V5，每档 256 token | |
| Gemma 4 | 受 $N_{\max}$ 约束的保长宽比连续缩放 | 16² patch，3×3 pooling，48 px/token | 33×33 = 1,089 |

**Gemma 3：Pan & Scan。** 推理期以自适应窗口算法将图像切分为覆盖全图、等尺寸、互不重叠的 crop，各自缩放至 896² 输出 256 token，总量 $N_{\text{vis}}=256\,n_{\text{crop}}$。P&S 仅在推理期执行，可关闭。

**Gemma 4：连续缩放。** 设 $p=16$、$k=3$、$m=kp=48$。给定上限 $N_{\max}$，取标量缩放因子并向下取整到 $m$ 的整数倍：
$$f=\sqrt{\frac{N_{\max}\,m^{2}}{HW}},\qquad N_{\text{vis}}=\left\lfloor \frac{fH}{m}\right\rfloor\left\lfloor \frac{fW}{m}\right\rfloor\le N_{\max},\qquad N_{\max}\in\{70,140,280,560,1{,}120\}.$$
1024² 且 $N_{\max}=1{,}120$ 时 $f=1.569$，$\lfloor 1606/48\rfloor=33$，$N_{\text{vis}}=1{,}089$。同一权重可在五档预算间切换。ViT 采用 axial 2D-RoPE、2D 绝对位置编码与非因果注意力。

### 1.3 注意力结构与长上下文

> **Motivation（基线：全局注意力）**
> 全局注意力下 KV cache 随序列长度线性增长，长上下文推理受 KV 内存约束。

| Model | 位置编码 | 注意力结构 | 上下文 | KV 措施 |
| --- | --- | --- | --- | --- |
| PaliGemma 1/2 | 1D RoPE | 全局注意力，prefix 双向 | | |
| Gemma 3 | 全局 base 1M，局部 10k，rescale ×8 | 5:1 local/global，窗口 1,024 | 32K → 128K（1B 为 32K） | 局部层仅缓存窗口内 KV |
| Gemma 4 | 全局 pp-RoPE（$p=0.25$）+ 局部 RoPE | 5:1，E2B 为 4:1 | 128K；256K 仅 12B / 26B-A4B / 31B | ==全局层 $\mathbf V=\mathbf K$（E2B/E4B 除外）==；KV 共享 20/35、18/42（E2B/E4B）；全局 KV cache −37.5% |

<p align="center">
  <img src="assets/Gemma/gemma3_kv_layout.svg" alt="gemma3 kv layout" width="920">
</p>

**Gemma 3：局部/全局交替。** 每 6 层为 5 层滑窗注意力加 1 层全局注意力，首层为局部层。全局层 RoPE base 由 10k 提至 1M，预训练末期以 ×8 rescaling 将 32K 扩展至 128K。设上下文长度 $L$、窗口 $w$，每 6 层的 KV 缓存量由 $6L$ 降为
$$5\min(L,w)+L,\qquad w=1{,}024 .$$
**Gemma 4：pp-RoPE 与 $\mathbf V=\mathbf K$。** 全局层仅对比例 $p=0.25$ 的维度施加旋转，其余维度不含位置信息；全局与局部层的 RoPE base 分别为 1M 与 10k。26B-A4B 与 31B 在全局层以 key 投影兼作 value，E2B/E4B 不采此法，改用比例 20/35 与 18/42 的 KV 跨层共享。报告称这些措施使全局 KV cache 降低 37.5%。

### 1.4 端侧部署与推理加速

> **Motivation（端侧约束）**
> 端侧推理受常驻内存、存储带宽与解码延迟约束。参数布局、嵌入表位置、草稿解码与权重量化均纳入架构设计。

| 机制 | 模型 | 结构 | 作用 |
| --- | --- | --- | --- |
| MatFormer | Gemma 3n | 单次训练嵌套 E2B ⊂ E4B，Mix-n-Match 按层选择 FFN 宽度并跳层 | 按设备预算抽取子模型 |
| PLE | Gemma 3n、Gemma 4 E2B/E4B | 每层嵌入表移出加速器，于 CPU 加载与计算 | PLE 置于 CPU 后，E2B 在加速器上的实际参数量约 1.91B |
| 条件参数加载 | Gemma 3n | 视觉与音频参数可不载入，运行时按设备资源动态加载 | 按任务模态裁掉未用参数 |
| KV cache sharing | Gemma 3n、Gemma 4 | 中间层的局部与全局 KV 直接供上层复用 | 中间层不单独缓存 KV |
| MTP drafter | Gemma 4 | 4 层（3 局部 + 1 全局），宽度 256（E2B/E4B）、1,024（26B-A4B/31B）；以主模型末层激活与 token 嵌入为输入，经 cross-attention 读取主模型 KV | 投机解码；免去 MTP prefill，草稿长度不受限 |

MTP drafter 在 E2B/E4B 以 top-k 聚类替代全词表输出，末层投影由 $d\times262\text{k}$ 降为 $d\times4{,}096$。

**量化感知训练按模块拆分如下。**

| 模块 | 模型 | 权重与激活 |
| --- | --- | --- |
| LLM | Gemma 3 | per-channel int4 / per-block int4（$b=32$）/ SFP8；以未量化 checkpoint 的概率为目标微调约 5,000 步 |
| LLM | Gemma 4 | 端侧 int2/int4 混合权重 + int8 激活；大模型 Q4_0 块量化 |
| 视觉 encoder | Gemma 4 E2B/E4B | W8A8 |
| 音频 encoder | Gemma 4 E2B/E4B | 激活 8 bit，权重按层簇取 2/4/8 bit |

Gemma 3 的 QAT 只作用于 LLM，Gemma 4 将其扩至视觉与音频 encoder。

**Gemma 4 参数分布。** 型号名取 embedder 与 LLM（einsum）参数之和，不含 drafter 与 encoder（以下单位为十亿）：E2B 为 $0.40+1.87\approx2.3$，E4B 为 $0.67+3.94\approx4.6$，12B 为 $1.00+10.89=11.89$，26B-A4B 为 $0.74+24.50=25.24$，31B 为 $1.41+29.29=30.70$。报告将 E2B/E4B 的有效参数记作 2.3B 与 4.5B，对应含逐层嵌入与 drafter 的 5B 与 8B 总参数；26B-A4B 的激活参数在表中记 2.8B，正文作 3.8B。

| Model | Embedder | LLM (einsum) | Drafter |
| --- | --- | --- | --- |
| E2B | 400M + 2,340M（PLE） | 1,870M | 76M |
| E4B | 670M + 2,820M（PLE） | 3,940M | 77M |
| 12B | 1,000M | 10,890M | 400M |
| 26B-A4B | 740M | 24,500M（2,800M active） | 430M |
| 31B | 1,410M | 29,290M | 500M |

**模态 encoder 规格。**

| Encoder | 模型 | 规模 | 结构与输出粒度 |
| --- | --- | --- | --- |
| SigLIP-So400m/14 | Gemma 3 | 417M | 896² 输入，256 token / crop |
| MobileNet-V5 | Gemma 3n | 300M（架构名 `mobilenetv5_300m_enc` 含参数规模） | 256² / 512² / 768² 三档，各输出 256 token；不做池化 |
| USM Conformer | Gemma 3n | 680M（Gemma 4 §2.2） | 12 层 Conformer，8 heads；输出 188 个 soft token |
| ViT | Gemma 4 E2B/E4B | 150M | 48 px/token |
| ViT | Gemma 4 26B-A4B/31B | 550M | 48 px/token |
| USM Conformer | Gemma 4 E2B/E4B | 305M | 40 ms 分块 + Mel 滤波器组；2 层下采样卷积 + 12 层 Conformer |

## 2 训练范式

| Model | 融合方式 | Pre-training | Post-training |
| --- | --- | --- | --- |
| PaliGemma 1/2 | prefix-LM，全参数 | 三阶段：224² 联合预训练 → 448²/896² 分辨率提升 → 任务迁移 | 任务迁移微调 |
| Gemma 3 | 冻结 encoder 前缀拼接 | logit 蒸馏，14T / 12T / 4T / 2T token（27B / 12B / 4B / 1B） | IT 教师蒸馏 + RL（BOND / WARM / WARP） |
| Gemma 3n | 同上 | MatFormer 联合训练嵌套子模型 | 同 Gemma 3 |
| Gemma 4 | 同上；12B encoder-free | 沿用 Gemma 3 配方，数据截止 2025-01 | Gemma 3 配方 + thinking 模式；QAT 扩至视觉与音频 encoder |

### 2.1 Pre-training

**PaliGemma 1/2：三阶段。** Stage 0 直接取 SigLIP-So400m 与 Gemma（PaliGemma 2 取 Gemma 2）的公开单模态 checkpoint，不另做单模态预训练。Stage 1 联合训练全部参数，任务混合覆盖 captioning、grounded captioning、OCR、VQA、检测与实例分割。

| Stage | 分辨率 | 样本量 | $N_{\text{txt}}$ | 可训练参数 | 学习率 |
| --- | --- | --- | --- | --- | --- |
| 1 | 224² | 约 10 亿（约 350B token） | 128 | 全部 | 2e-5（PaliGemma 2：3B ×0.5，10B/28B ×0.25） |
| 2 | 448² / 896² | 5,000 万 / 1,000 万（合计约 90B token） | 512 | 全部 | 同上 |
| 3 | 任务分辨率 | 任务数据 | 任务决定 | 全部 | 按任务搜索 |

Stage 2 沿用 Stage 1 的任务集，提高高分辨率任务的采样权重，并延长输出序列：OCR 要求按光栅顺序读全图文本，检测与分割列出全部标注对象。PaliGemma 2 在 Stage 1/2 对 attention 与输出 logits 施加 soft-capping，Stage 3 关闭。

PaliGemma 为结构化视觉任务在词表中新增 1,024 个 location token 与 128 个分割 token，新 token 嵌入以标准差 0.02 的高斯噪声初始化。

**Gemma 3：logit 蒸馏。** 每个 token 从教师分布采样 256 个 logits，学生拟合重归一化的截断分布：

$$\mathcal{L}_{\text{distill}}=-\sum_{v\in\mathcal{S}}\tilde p_{t}(v)\log p_{s}(v),\qquad |\mathcal{S}|=256,\quad \tilde p_{t}(v)=\frac{p_{t}(v)}{\sum_{u\in\mathcal{S}}p_{t}(u)}.$$

预训练序列长度 32K，末期扩展至 128K，词表 262k。架构上以 QK-norm 取代 Gemma 2 的软截断。

**Gemma 4：沿用配方。** 预训练数据覆盖网页、代码、图像与音频（E2B/E4B/12B），截止 2025-01。12B 的统一投影结构从零训练。训练用 TPUv6e 或 TPUv4，芯片数 4,096 至 12,288，并以 Slice-Granularity Elasticity 在局部故障时降片续训。

### 2.2 Post-training

**PaliGemma 1/2：任务迁移。** Stage 3 在单一目标任务上全参数微调 Stage 1 或 Stage 2 checkpoint。

**Gemma 3：蒸馏与 RL。** 先以大规模 IT 教师蒸馏，再以 BOND、WARM、WARP 作 RL 微调。奖励信号包括权重平均的人类偏好奖励模型、代码执行反馈与数学题标准答案。

**Gemma 4：thinking 模式。** 模型在作答前生成推理轨迹。IT 数据过滤 PII、不安全输出、错误自我识别与重复样本，并加入归因、hedging 与拒答子集以降低幻觉。PT 与 IT 模型的结束符不同，PT 输出 `<eos>`，IT 输出 `<turn|>`，微调时须各自补齐。

## 3 数据工程

| Model         | 类型与规模                                                                                                                                  | Data engineering                                                                                                         | Text-only                              |
| ------------- | -------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ | -------------------------------------- |
| PaliGemma 1/2 | Stage 1 约 10 亿样本，任务为 caption（WebLI 100 余种语言、CC3M-35L）、OCR、生成式 VQA、VQG、检测、实例分割与 grounded caption；Stage 2 加 5,000 万（448²）与 1,000 万（896²） | 每个任务加任务前缀以隔离学习信号；标签由公开专用模型生成，不用商用 VLM；Stage 2 提高高分辨率任务采样并拉长输出；从预训练集删除迁移任务图像的近重复；图像预处理随机化（缩放方法、JPEG 编码、轻微 inception_crop） | 与 Gemma 单模态 checkpoint 联合训练，随 Gemma 配方 |
| Gemma 3       | 14T / 12T / 4T / 2T token（27B / 12B / 4B / 1B）；单语与平行多语语料                                                                               | 以 UniMax 式语言采样平衡语种不均衡；质量重加权降低低质数据；评测集去污染；过滤不安全内容与可背诵片段以降低记忆率                                                             | 与图像在同一 token 预算内混合训练         |
| Gemma 3n      | 约 11T token，覆盖 140 余种语言；含网页、代码、数学、图像与音频。知识截止 2024-06                                                                               | CSAM、敏感内容与不安全内容过滤；按内容质量过滤                                                                                          | 与图文、音频数据混合训练         |
| Gemma 4       | 网页、代码、图像与音频（音频仅 E2B/E4B/12B），截止 2025-01                                                                                                | 去污染；过滤不安全内容与可背诵片段                                                                                                        | 沿用 Gemma 3 文本配方                        |

PaliGemma 2 将任务面扩至文档、分子、乐谱与医学，对应数据如下。

| 新任务 | 数据来源 | 规模 |
| --- | --- | --- |
| 文本检测与识别 | ICDAR'15、Total-Text、MLT17、MLT19、HierText、TextOCR、IntelOCR 训练混合；ICDAR'15 与 Total-Text 测试 | |
| 表格结构识别 | PubTabNet / FinTabNet | 516k / 113k |
| 分子结构识别 | PubChem 经 Indigo 渲染，含绘图风格增强 | 1M |
| 乐谱识别 | GrandStaff | 53.7k |
| 长 caption | DOCCI，平均 7.1 句、136 词 | 15k |
| 放射报告生成 | MIMIC-CXR，用 Gemini 1.5 Pro 去除既往影像提及 | 377k |

## 4 核心能力

| Model | 文档与细粒度感知 | 多图、视频与长上下文 | Grounding | 推理 |
| --- | --- | --- | --- | --- |
| PaliGemma | 896² 下的 OCR、图表与文档 QA（迁移后） | 多图（NLVR2）与 16 帧短视频经迁移，16 帧 224² 共 4,096 个视觉 token | location token 支持检测与 referring segmentation | |
| PaliGemma 2 | 896² 下的 OCR、表格结构、乐谱、分子结构与放射报告（迁移后） | 同上 | 同上 | |
| Gemma 3 | P&S 下的文档与图内文字阅读 | 128K（1B 为 32K）；附录含视频理解 | | 数学、代码与指令遵循（RL） |
| Gemma 3n | 端侧图像与视频 | 音频输入 | | |
| Gemma 4 | $N_{\max}$ 五档可调，最高 1,120 token | 128K；256K 仅 12B / 26B-A4B / 31B；音频（E2B/E4B/12B） | | thinking 模式 |

## 参考文献

- Beyer et al. *PaliGemma: A Versatile 3B VLM for Transfer.* 2024. [arXiv:2407.07726](https://arxiv.org/abs/2407.07726)（v2）
- Steiner et al. *PaliGemma 2: A Family of Versatile VLMs for Transfer.* 2024. [arXiv:2412.03555](https://arxiv.org/abs/2412.03555)
- Gemma Team. *Gemma 3 Technical Report.* 2025. [arXiv:2503.19786](https://arxiv.org/abs/2503.19786)
- Gemma Team. *Gemma 3n.* 2025. [ai.google.dev/gemma/docs/gemma-3n](https://ai.google.dev/gemma/docs/gemma-3n)；模型卡 [google/gemma-3n-E4B-it](https://huggingface.co/google/gemma-3n-E4B-it)
- Gemma Team. *Gemma 4 Technical Report.* v2, 2026-07. [arXiv:2607.02770](https://arxiv.org/abs/2607.02770)
- Google DeepMind. *Introducing Gemma 4 12B: a unified, encoder-free multimodal model.* Blog, 2026-06. [blog.google](https://blog.google/innovation-and-ai/technology/developers-tools/introducing-gemma-4-12b/)
- Barbero et al. *Round and Round We Go! What makes Rotary Positional Encodings useful?* ICLR 2025.（Gemma 4 的 pp-RoPE 出处）
