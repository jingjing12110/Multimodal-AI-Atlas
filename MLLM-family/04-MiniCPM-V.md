---
tags:
  - mllm/family
  - mllm/minicpm
aliases:
  - MiniCPM-Llama3-V 2.5
  - MiniCPM-V 2.6
  - MiniCPM-V 4.0
  - MiniCPM-V 4.5
  - MiniCPM-V 4.6
  - MiniCPM-V 4.7
family: MiniCPM-V
org: OpenBMB / 清华 NLP / ModelBest
years: 2024–2026
latest: MiniCPM-V 4.7
encoder:
  - SigLIP-400M
  - SigLIP2-400M
connector:
  - Perceiver Resampler
  - 3D-Resampler
  - Window Merger + 2×2 Merge + MLP
backbone:
  - MiniCPM-2.4B
  - Llama 3-8B
  - Qwen2-7B
  - MiniCPM4-3B
  - Qwen3-8B
  - Qwen3.5
fusion: Token Concatenation + Causal Self-Attention
posenc:
  - 2D SinCos（Resampler）
  - 1D RoPE
  - Interleaved mRoPE（4.7）
resolution:
  - Fixed resolution
  - LLaVA-UHD
tokens_1024: 424
posttrain:
  - SFT
  - RLHF-V
  - RLAIF-V
  - GRPO
status: draft
updated: 2026-12-15
note: 高亮表示该版本重点引入或改进的内容，— 表示未重点涉及或缺少明确依据。

---
# MiniCPM-V 系列技术演进

[[#1 模型架构|模型架构]] · [[#2 训练范式|训练范式]] · [[#3 数据工程|数据工程]] · [[#4 核心能力|核心能力]] · [[#参考文献|文献]]

> [!summary] TL;DR
> MiniCPM-V 采用 **ViT + Perceiver Resampler + LLM** 的架构，用 **64 个可学习的查询向量**将整张图像压缩为 64 个视觉 token。此后演进的主线是**如何在端侧有限的算力下兼顾图像细节与视频的时间覆盖范围**。MiniCPM-V 2.0 将高分辨率图像切成多个图块，分别编码各个图块和整图缩略图。视频处理从逐帧编码扩展到相邻帧联合编码，4.5 让相邻 6 帧共享 64 个视觉 token。4.6 将部分压缩提前到视觉编码器内部，减少后续各层的计算量。训练也从监督微调与偏好优化扩展到快速回答和深度推理的联合训练。

```mermaid
timeline
    title MiniCPM-V 版本线
    2024-02 : MiniCPM-V 1.0 : SigLIP-400M + MiniCPM-2.4B : 64 query
    2024-04 : MiniCPM-V 2.0 : LLaVA-UHD 切片 : 1.8M 像素
    2024-05 : MiniCPM-Llama3-V 2.5 : Llama3-8B : 96 query
    2024-08 : MiniCPM-V 2.6 : Qwen2-7B : 多图与视频
    2025-08 : MiniCPM-V 4.0 : 4.1B : SigLIP2 + MiniCPM4-3B
    2025-08 : MiniCPM-V 4.5 : 3D-Resampler : 混合快速与深度推理
    2026-05 : MiniCPM-V 4.6 : 1.3B : ViT 内压缩 : 4×/16× 双档
    2026-10 : MiniCPM-V 4.7 : 35B-A3B MoE 与 1B
```

## 1 模型架构

> [!abstract] 模型架构的主线
> **跨模态连接器**：固定查询提取视觉信息 → 相邻帧共享查询 → 分两次合并相邻 patch
> **视觉 token 分配**：单图按长宽比选择切片网格，视频按帧或帧组分配 token。
> **位置编码**：早期模型在连接器中引入二维位置，4.7 在语言模型中分别编码时间、行和列。

MiniCPM-V 采用**视觉编码器 → 连接器 → 语言模型**的串行结构。

| 模型 | 视觉编码器 | 连接器 | 语言模型 |
| --- | --- | --- | --- |
| MiniCPM-V 1.0 | SigLIP-400M/14（前 26 层） | Perceiver Resampler（64 个查询） | MiniCPM-2.4B |
| MiniCPM-V 2.0 | SigLIP-400M/14（前 26 层） | ==每个切片独立使用 64 个查询== | MiniCPM-2.4B |
| MiniCPM-Llama3-V 2.5 | SigLIP-400M/14（==全部 27 层==） | ==96 个查询== | ==Llama 3-8B-Instruct== |
| MiniCPM-V 2.6 | SigLIP-400M/14 | ==64 个查询== | ==Qwen2-7B== |
| MiniCPM-V 4.0 | ==SigLIP2-400M== | 64 个查询 | ==MiniCPM4-3B== |
| MiniCPM-V 4.5 | SigLIP2-400M | ==3D-Resampler（帧组共享 64 个查询）== | ==Qwen3-8B== |
| MiniCPM-V 4.6 | SigLIP2-400M（==可在第 7 层后合并==） | ==2×2 合并 + 两层 MLP== | ==Qwen3.5-0.8B== |
| MiniCPM-V 4.7 | SigLIP2-400M（可在第 7 层后合并） | 2×2 合并 + 两层 MLP | ==35B-A3B（MoE）｜1B（稠密）== |

### 1.1 跨模态连接器

**固定查询。** MiniCPM-V 1.0 将图像缩放到 448×448。视觉编码器按 14×14 像素划分出 1,024 个 patch，连接器用 64 个可学习的查询向量，通过一层交叉注意力读取这些特征。每个查询输出一个视觉 token，压缩率为 1,024 ÷ 64 = 16×。

2.0 起，缩略图与每个局部切片分别经过连接器。2.5 将每份图像的查询数增加到 96，2.6 又降回 64。4.0 保留这一设计，更换视觉编码器和语言模型后，总参数量从 8.1B 降至 4.1B。

> [!question] 如果只在连接器里压缩，视觉编码器的 27 层还要处理多少个 patch？

**编码器内合并。** MiniCPM-V 4.6 在 ViT 第 7 层后（`insert_layer_id=6`）将相邻的 2×2 个位置合并。窗口内先计算自注意力，再把 4 个位置的特征拼成 4,608 维向量，经 LayerNorm 和两层 MLP 投影回 1,152 维，最后加上原特征的均值。MLP 第一层采用块对角初始化，让各位置先独立投影，再逐步学习跨位置的信息交互。

**连接器合并。** 以 448×448 的图像为例，第一次合并将 1,024 个位置减至 256 个，后续 20 层都按这个长度计算。连接器再做一次 2×2 合并，将特征投影到语言模型的隐藏维度，得到 64 个视觉 token。两次合并共压缩 **16×**。将 `downsample_mode` 设为 `4x` 时，模型跳过第一次合并，保留 256 个 token。两档共用同一组权重。

<p align="center">
  <img src="assets/MiniCPM-V/uhdv4_paradigm.png" alt="uhdv4 paradigm" width="860">
</p>

### 1.2 视觉 token 的分配

#### 1.2.1 固定分辨率与动态切片

> [!question] 一页竖版文档缩放到 448×448 后，小字已经模糊。增加查询向量能恢复这些笔画吗？

**动态切片（LLaVA-UHD）。** MiniCPM-V 2.0 在缩放前先划分局部图块，用缩略图保留整页布局。设输入分辨率 $(W_I, H_I)$、ViT 预训练分辨率 $(W_v, H_v)$、切片上限 $M$（默认 9），理想切片数 $N$ 与网格 $(m, n)$ 由下式确定
$$
N = \min\left(\left\lceil \frac{W_I H_I}{W_v H_v} \right\rceil,\; M\right), \qquad
S(m,n) = -\left|\log\frac{W_I/m}{H_I/n} - \log\frac{W_v}{H_v}\right|,
$$
$(m,n)$ 遍历 $N-1$、$N$、$N+1$ 中不超过 $M$ 者的全部因数分解（$m$ 为列数、$n$ 为行数），取 $S$ 最大者。$N$ 为质数时，乘积为 $N$ 的分解只有 $(N,1)$ 与 $(1,N)$ 两种退化解，补入相邻值后候选集不再受限。每个切片按长宽比缩放至面积接近 $448^2$，边长取整到 patch 边长 $p=14$ 的倍数（4.6 起在 16× 档取整到 $4p$），ViT 的绝对位置编码经二维插值适配长宽比。原图另编码一次以提供全局视图。切片间以 `<slice>` 标记，行间以换行符分隔。

**单图预算。** 以 1344×1344 的图像为例，MiniCPM-V 2.6 将原图切成 3×3 个局部图块，加上 1 张缩略图，共 10 份。每份使用 64 个查询，整张图共生成 640 个视觉 token，平均每个 token 对应约 2,822 个原图像素。模型卡用这一比值衡量 token 密度。

| 模型与压缩方式                 | 448×448 | 1024×1024     | 1344×1344 |
| ----------------------- | ------- | ------------- | --------- |
| 2.0、2.6、4.0、4.5（64 个查询） | 64      | 448           | 640       |
| 2.5（96 个查询）             | 96      | 672           | 960       |
| 4.6 / 4.7（16×）          | 64      | 424           | 640       |
| 4.6 / 4.7（4×）           | 256     | 1,696 / 1,816 | 2,560     |

**同样是 16×，为什么 1024×1024 的图像会相差 24 个 token？** 2.6 给 6 个切片和 1 张缩略图各分配 64 个查询，共 448 个 token。4.6 按实际 patch 数合并，6 个切片各有 40×24 个 patch，缩略图有 32×32 个，共 6,784 个，合并后得到 424 个 token。

4× 档的两个结果来自切片边长的取整方式。对于 1024×1024 的输入，按 56 像素取整时，切片为 560×336，共 1,696 个 token。Transformers v5.22 起按 28 像素取整，切片变为 560×364，共 1,816 个 token。

#### 1.2.2 多图与视频的预算分配

**逐帧编码。** MiniCPM-V 2.6 将上下文从 8K 扩展到 32K，多张图像或视频帧依次占用同一段上下文。视频以帧列表送入，每帧独立经过切片与 resampler，无时间维合并。官方示例按 1 FPS 采样、至多 64 帧，每帧 `max_slice_nums` 取 2，帧面积超过 448² 时取 2 切片加 缩略图 共 3 份、192 个 token，不足 448² 时 `get_sliced_grid` 返回 None，仅编码 1 份、64 个 token。

> [!question] 连续 6 帧中，背景几乎没有变化，还需要为每帧单独分配 64 个 token 吗？

**帧组压缩（3D-Resampler）。** MiniCPM-V 4.5 将相邻帧组成一组（package），在二维正弦位置编码的基础上加入时间信息。64 个查询通过交叉注意力读取组内所有帧，模型再按时间顺序拼接各组的输出。设视频共有 $T$ 帧，每组最多 $k$ 帧，每帧分辨率为 448×448。视觉 token 总数与完整帧组的压缩率分别为
$$
N_{\text{tok}} = 64 \left\lceil \frac{T}{k} \right\rceil, \qquad
r_{\text{vid}} = 16k .
$$
每组包含 6 帧时，帧内 16× 的空间压缩与帧间 6× 的时间压缩相结合，完整帧组的压缩率达到 96×。6 秒、2 FPS、448² 的视频共 12 帧，编码为 128 个 token，同等输入在 Qwen2.5-VL 为 1,536、在 InternVL3 为 3,072。采样上限定为 1,080 帧、10 FPS，训练时对 package 大小与帧率施加随机增强。图像与视频共用同一 resampler 的架构与权重，2D 到 3D 的扩展在 SFT 第二阶段完成，所需视频数据量较少。论文报告由此实现图像到视频的知识迁移，未采集视频 OCR 数据即具备视频内文字识别能力。

<p align="center">
  <img src="assets/MiniCPM-V/mcpm45_arch.png" alt="图像切片与视频帧组共用 3D-Resampler" width="820">
</p>

**逐帧合并。** MiniCPM-V 4.6 不含时间维合并，视频帧按 NaViT 格式（`pixel_values` 与 `target_sizes` 逐帧拼接）打包，逐帧经过与图像相同的合并流程，`max_num_frames` 默认 128。亚秒级时间分辨率由 `stack_frames` 承担：取 $N$ 时每秒 1 个主帧加 $N-1$ 个次帧，次帧拼成网格图像后与主帧交错送入，推荐取值 3 或 5。官方示例对图像取 `max_slice_nums` 36、对视频取 1，即视频不切片。

下表按 12 帧计算。除 2.6 另列的切片示例外，每帧均为 448×448，且不额外拼接次帧。

| 模型 | 压缩机制 | 每帧或每包 token | 12 帧示例 |
| --- | --- | --- | --- |
| 2.6（官方示例） | 帧列表，每帧走切片 + resampler | 448² 帧不切片，每帧 64。帧面积超过 448² 时 $64 \times 3 = 192$ | 768（448² 帧） |
| 4.5 | package 内 6 帧联合 cross-attention | 每包 64 | 128 |
| 4.6 / 4.7 | 帧级 MLP 合并，无时间维合并 | 每帧 64（16×）或 256（4×） | 768 或 3,072 |

### 1.3 位置编码与时空建模

**序列位置。** 早期模型在 Resampler 中用二维正弦编码表示空间位置，语言模型沿拼接后的序列使用一维 RoPE。4.5 在帧组内加入时间编码。4.6 逐帧合并后，语言模型通过输入顺序区分先后。

**交错式 mRoPE。** MiniCPM-V 4.7 的语言模型采用交错式多模态旋转位置编码（Interleaved mRoPE），将 `mrope_mode` 设为 `canvas`。每个注意力头的 256 维中有四分之一参与旋转，对应 32 个旋转频率。模型按时间、行、列三个轴交错排列这些频率，三个轴分别使用 11、11、10 个频率（`mrope_section`）。

### 1.4 语言模型的注意力机制

**分组查询注意力（GQA）。** 从 1.0 到 4.5，上下文长度从 4K 扩展到 40K。2.5 至 4.5 让多个查询头共享一组键和值，以减少键值缓存。例如，4.0 的 32 个查询头只需缓存 2 组键和值。

**长序列解码。** 4.5 将 1,080 帧按每组 6 帧压缩后，仍有 11,520 个视觉 token。采用全注意力时，每生成一个新 token，模型都要读取此前各位置的键和值。

**混合注意力。** MiniCPM-V 4.6 的 Qwen3.5-0.8B 共 24 层，按 3:1 交替排列线性注意力层与全注意力层，`full_attention_interval` 为 4。线性层将前缀压缩为固定大小的状态，计算量随序列长度线性增长，每 4 层保留一层全注意力以维持全局交互。`head_dim` 256，`partial_rotary_factor` 0.25，上下文 262,144。

**稀疏专家。** MiniCPM-V 4.7 的 35B-A3B 沿用 3:1 配比，40 层 × 2,048，256 个专家每 token 激活 8 个，专家中间维 512，另设同宽共享专家。1B 版本为 dense，24 层 × 1,024。两者上下文均为 262,144。

**端侧调度。** 当 MoE 总参数超出设备内存时，专家权重需按需自存储载入，载入停顿使解码速度不足以支持实时交互。Lookahead Expert Scheduling 以跨层路由预测预取下一层可能需要的专家，并在 router 实际选中的专家中优先计算已预取者。计算仍遵循模型原本的 token 级路由，预测仅影响预取与调度，预测本身无需额外训练。配合分层混合精度量化与 DSpark 推测解码，35B-A3B 在 iPhone 17 Pro Max 上以 3 GB 内存达到 13 token/s 以上的解码速度。

---
> [!tip] 模型架构设计启示
> - **压缩位置决定哪些层能节省计算**。4.0 和 4.6 的 16× 档都能把 448×448 的图像压成 64 个 token，只有后者在视觉编码器内部就缩短了序列。
> - **空间压缩和时间压缩要分开计算**。4.5 的 96× 来自每帧 16× 的空间压缩和 6 帧共享查询。4.6 的 16× 只合并帧内相邻位置。

## 2 训练范式

> [!abstract] 训练范式的主线
> **预训练**：先训练连接器，再提高视觉分辨率，最后引入动态切片与多模态联合训练。
> **后训练**：监督微调 → 人工纠错与 AI 反馈 → 快速回答和深度推理联合优化

| 模型 | Pre-training | Post-training |
| --- | --- | --- |
| MiniCPM-V 1.0 | ==阶段 1 与阶段 2，未启用切片== | SFT（全参数），未使用 RLAIF-V |
| MiniCPM-V 2.0 | ==阶段 1 至阶段 3，含切片== | ==SFT → RLHF-V（DDPO）== |
| MiniCPM-Llama3-V 2.5 | ==3 阶段，LLM 全程冻结== | SFT（全参数，+ Cauldron 与 90K 多语言）→ RLAIF-V |
| MiniCPM-V 4.5 | 3 阶段，第 3 阶段全参数（WSD 学习率） | ==SFT 2 阶段 → 混合 GRPO + RLAIF-V== |

### 2.1 Pre-training

#### 2.1.1 视觉语言对齐

MiniCPM-V 1.0 只训练前两个阶段，2.0 加入动态切片。2.5 和 4.5 都先让连接器学习将视觉特征映射到语言模型的词嵌入空间，再提高视觉编码器的文字识别能力。

| 阶段 | 2.5 可训练模块 | 2.5 数据 | 4.5 可训练模块 | 4.5 数据 |
| --- | --- | --- | --- | --- |
| 阶段 1 | resampler | 200M 图文对，ViT 分辨率 224 | 2D-Resampler | 图文对 |
| 阶段 2 | ViT，分辨率升至 448 | 200M 图文对 | ViT，LLM 冻结 | OCR 密集数据 + 图文对 |
| 阶段 3 | ViT + resampler，动态切片 | 图文对 + OCR | 全部参数 | 纯文本、图文交错、视频、高质量子集 |

#### 2.1.2 多模态联合训练

> [!question] 同样进入第三阶段，为什么 2.5 继续冻结语言模型，4.5 却解冻全部参数？

**训练数据与解冻时机。** 2.5 的网页图文对中含有低质量描述，冻结语言模型可以减少这些描述对语言能力的影响。4.5 在第二阶段集中学习 OCR，此时数据缺少连贯的自然语言，仍冻结语言模型。第三阶段加入纯文本、交错图文和视频后，4.5 才开始全参数训练，并在 Warmup-Stable-Decay 学习率的衰减阶段提高指令和知识密集型数据的比例。

### 2.2 Post-training

#### 2.2.1 监督微调（SFT）

**从识别到交互。** MiniCPM-V 2.0 和 2.5 在监督微调时解冻全部参数。模型先学习识别类任务的短回答，再学习对话类任务的长回答，使训练末期更接近实际交互。2.5 还加入 Cauldron 的 200 万条样本和覆盖 36 种语言的 9 万条样本。

**通用与专项微调。** MiniCPM-V 4.5 先在通用指令数据中混入 10% 的纯文本，减少语言能力退化。第二阶段用长思维链指令为深度推理做准备，同时将 2D-Resampler 扩展为 3D-Resampler，加入高帧率视频和长视频。

#### 2.2.2 偏好优化与强化学习

**人工纠错（RLHF-V）。** MiniCPM-V 2.0 让标注者修正回答中与图像不符的片段，再用密集偏好优化（DDPO）学习这些局部修改。

> [!question] 一段描述里只有一个物体的颜色说错了，如何让反馈模型找到这处错误？

**AI 反馈（RLAIF-V）。** 2.5 将回答拆成可以逐条核对的陈述。例如，“桌上有一只红杯子”可以拆成“桌上有杯子吗？”和“杯子是红色的吗？”。模型根据核验结果为同一问题的多个回答排序。

1. **采样回答。** 对同一个问题，当前策略模型以较高温度生成 10 条回答，减少不同模型文风对比较结果的影响。
2. **逐条核验。** Llama 3-8B 将每条回答拆成独立陈述并改写为是非题，再由开源多模态模型看图判断。每否定一条陈述，回答就扣 1 分。
3. **构造偏好对。** 将同一问题下得分较高和较低的回答配对。2.5 用 3,000 张图像构造了 6,000 对样本，随后进行 DPO 训练。

**混合推理（GRPO）。** 4.5 在采样时随机交替使用快速回答和深度推理两类提示词，用 GRPO 联合优化两种模式，训练时去掉 KL 惩罚和熵损失。总奖励由答案正确性、格式、重复惩罚和偏好评分四项组成。偏好模型只评估最终答案，避免过长的推理过程偏离其训练分布。训练时先将偏好评分减去均值、除以标准差，再按 0.5 的权重计入总奖励。

答案仅含少量 token 时采用规则校验，校验准确率 98%。复杂自然语言答案采用 RLPR 的概率型奖励。RLAIF-V 在 4.5 扩展至视频输入，图像与视频的偏好数据合并后以 DPO 训练。

---
> [!tip] 训练范式启示
> - **反馈粒度**。图像描述中的错误往往集中在少数细节。人工纠错直接标出错误片段，AI 反馈则先拆分陈述，再逐条看图核验。
> - **奖励对象**。推理过程可以很长，最终答案却只有几个字。将答案校验与偏好评分分开，有助于判断奖励来自哪里。

## 3 数据工程

> [!abstract] 数据工程的主线
> **数据覆盖**：中英文图文对与 OCR → 多语言问答 → 交错图文、文档、视频和长思维链
> **数据构造**：描述改写与样本打包 → 分级遮挡文档 → 校验推理过程与筛选难题

| 模型 | 数据规模 | 数据构成 | 关键数据工程方法 |
| --- | --- | --- | --- |
| MiniCPM-V 1.0 | — | 图文对、视觉问答、定位、OCR、数学与对话 | 按图文相关性清洗，将图像描述改写为问答对 |
| MiniCPM-V 2.0 | — | 图文对、OCR、视觉指令与人工纠错样本 | ==人工标注回答中的错误片段及修正内容== |
| MiniCPM-Llama3-V 2.5 | 520M 图文对<br>50M OCR 与知识样本<br>2M Cauldron 样本<br>90K 多语言指令 | 英文图文（410M）、中文图文（110M）、OCR、知识问答与 36 种语言的指令 | ==定长打包并隔离样本==，用 AI 逐条核验回答，构造 6K 偏好对 |
| MiniCPM-V 4.5 | — | 网页图文、交错图文、文档、视频、STEM、Wikipedia 与长思维链 | 平衡语种与长尾概念，==分级遮挡文档文字==，筛选依赖视觉信息的难题并核验推理过程 |

---
> [!tip] 数据工程启示
> **同一页文档可以同时用于 OCR 和上下文推断**。混合不同遮挡强度后，模型既能学习辨认笔画，也能学习利用版面和上下文，无需先用外部解析器还原阅读顺序。

## 4 核心能力

> [!abstract] 能力演进的主线
> **视觉感知**：单图问答 → 高分辨率文档与表格识别 → 多图对话与视频理解
> **视觉推理**：直接回答 → 快速回答与深度推理联合训练 → 同一组权重切换思考模式

| 模型 | 细粒度感知 | 多图理解 | 视频理解 | 空间理解与定位 | 视觉推理与交互 |
| --- | --- | --- | --- | --- | --- |
| MiniCPM-V 1.0 | 448×448 图像 | — | — | RefCOCO 指代定位训练 | 中英文图像问答 |
| MiniCPM-V 2.0 | ==任意长宽比，约 180 万像素== | — | — | 指代定位 | ==人工纠错减少幻觉== |
| MiniCPM-Llama3-V 2.5 | ==全文 OCR、表格转 Markdown== | — | — | 指代定位 | ==多语言问答== |
| MiniCPM-V 2.6 | 高分辨率 OCR | ==多图对话与上下文学习== | ==视频对话与稠密描述== | — | 图文问答 |
| MiniCPM-V 4.0 | 高分辨率 OCR | 多图对话 | 视频问答 | — | 图文问答 |
| MiniCPM-V 4.5 | ==文档解析与知识推断== | 多图理解 | ==最高 10 FPS、最多 1,080 帧== | — | ==提示词切换快速与深度推理== |
| MiniCPM-V 4.6 | ==4× / 16× 可选== | 多图理解 | 默认 128 帧，支持次帧拼图 | RefCOCO 定位评测 | ==独立 Thinking 版本== |
| MiniCPM-V 4.7 | 4× / 16× 可选 | 多图理解 | 逐帧编码 | — | ==同一组权重用 `enable_thinking` 切换模式== |

---
> [!warning] 能力边界
> - **文档识别**：文字完全遮挡时，模型给出的是上下文推断。核对金额、日期等字段时需要查看清晰原图。
> - **视频理解**：4.5 的采样上限与 4.6 的默认帧数含义不同。比较时需统一视频时长、采样率、单帧分辨率和切片数。
> - **评测范围**：4.6 的模型资料将 OpenCompass、RefCOCO、HallusionBench、MUIRBench 和 OCRBench 的表现与 Qwen3.5-2B 对比。这些结果不能单独证明模型具备完整的图形界面操作能力。
> - **端侧速度**：4.7 的解码速度与设备、量化和专家调度有关，不能直接用于估计其他设备上的首个 token 延迟。


## 参考文献

- Yao et al. MiniCPM-V: A GPT-4V Level MLLM on Your Phone. 2024. [arXiv:2408.01800](https://arxiv.org/abs/2408.01800)
- Yu et al. MiniCPM-V 4.5: Cooking Efficient MLLMs via Architecture, Data, and Training Recipe. CVPR 2026. [arXiv:2509.18154](https://arxiv.org/abs/2509.18154)
- Fang et al. LLaVA-UHD v4: What Makes Efficient Visual Encoding in MLLMs? 2026. [arXiv:2605.08985](https://arxiv.org/abs/2605.08985)
- Xu et al. LLaVA-UHD: an LMM Perceiving Any Aspect Ratio and High-Resolution Images. ECCV 2024. [arXiv:2403.11703](https://arxiv.org/abs/2403.11703)
- Yu et al. RLAIF-V: Open-Source AI Feedback Leads to Super GPT-4V Trustworthiness. CVPR 2025. [arXiv:2405.17220](https://arxiv.org/abs/2405.17220)
- Yu et al. RLHF-V: Towards Trustworthy MLLMs via Behavior Alignment from Fine-grained Correctional Human Feedback. CVPR 2024. [arXiv:2312.00849](https://arxiv.org/abs/2312.00849)
- Hu et al. MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies. 2024. [arXiv:2404.06395](https://arxiv.org/abs/2404.06395)
- OpenBMB. MiniCPM-V 文档：[README](https://github.com/OpenBMB/MiniCPM-V)、[2.6](https://github.com/OpenBMB/MiniCPM-V/blob/main/docs/minicpm_v2dot6_en.md)、[4.0](https://github.com/OpenBMB/MiniCPM-V/blob/main/docs/minicpm_v4_en.md)、[4.5](https://github.com/OpenBMB/MiniCPM-V/blob/main/docs/minicpm_v4dot5_en.md)、[4.6](https://github.com/OpenBMB/MiniCPM-V/blob/main/docs/minicpm_v4dot6_en.md)、[4.7](https://github.com/OpenBMB/MiniCPM-V/blob/main/docs/minicpm_v4dot7_en.md)
- OpenBMB. 权重配置：[MiniCPM-V](https://huggingface.co/openbmb/MiniCPM-V/blob/main/config.json)、[MiniCPM-Llama3-V-2_5](https://huggingface.co/openbmb/MiniCPM-Llama3-V-2_5/blob/main/config.json)、[MiniCPM-V-4](https://huggingface.co/openbmb/MiniCPM-V-4/blob/main/config.json)、[MiniCPM-V-4.5](https://huggingface.co/openbmb/MiniCPM-V-4_5/blob/main/config.json)、[MiniCPM-V-4.6](https://huggingface.co/openbmb/MiniCPM-V-4.6/blob/main/config.json)、[MiniCPM-V-4.7-35B-A3B](https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B/blob/main/config.json)、[MiniCPM-V-4.7-1B](https://huggingface.co/openbmb/MiniCPM-V-4.7-1B/blob/main/config.json)。window merger、merger 与切片预处理实现见 [modeling_minicpmv4_6.py](https://github.com/huggingface/transformers/blob/main/src/transformers/models/minicpmv4_6/modeling_minicpmv4_6.py) 与 [image_processing_minicpmv4_6.py](https://github.com/huggingface/transformers/blob/main/src/transformers/models/minicpmv4_6/image_processing_minicpmv4_6.py)
- Lookahead Expert Scheduling 与 DSpark：[llama.cpp-omni](https://github.com/OpenBMB/llama.cpp-omni/blob/main/docs/les/lookahead-expert-scheduling.md)
