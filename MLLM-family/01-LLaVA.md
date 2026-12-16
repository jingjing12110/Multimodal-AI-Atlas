---
tags:
  - mllm/family
  - mllm/llava
aliases:
  - LLaVA-1.5
  - LLaVA-NeXT
  - LLaVA-OneVision
  - LLaVA-Video
  - LLaVA-OneVision-1.5
  - LLaVA-OneVision-2
family: LLaVA
org: LLaVA 社区
years: 2023–2026
latest: LLaVA-OneVision-2
encoder:
  - CLIP ViT-L/14
  - SigLIP-SO400M
  - RICE-ViT
  - OneVision-Encoder
connector:
  - Linear
  - 2-layer MLP
  - 2×2 Merge + 2-layer MLP
backbone:
  - Vicuna
  - Llama 3
  - Mistral
  - Nous-Hermes-2-Yi
  - Qwen1.5
  - Qwen2
  - Qwen3
fusion: Token Concatenation + Causal Self-Attention
posenc:
  - 1D RoPE（LLM）
  - 2D RoPE（Vision）
  - 3D RoPE（Vision）
resolution:
  - Fixed resolution
  - AnyRes
  - Native resolution
tokens_1024: 1369
posttrain:
  - SFT
  - GRPO
status: draft
updated: 2026-12-15
note: 高亮表示该版本重点引入或改进的内容，— 表示未重点涉及或缺少明确依据。
---
# LLaVA 系列技术演进

[[#1 模型架构|模型架构]] · [[#2 训练范式|训练范式]] · [[#3 数据工程|数据工程]] · [[#4 核心能力|核心能力]] · [[#参考文献|文献]]

> [!summary] TL;DR
> LLaVA 采用 **ViT + 单层线性投影 + LLM** 的简洁架构，并给出**视觉指令微调数据构造方法**。此后演进的主线是**如何在有限的视觉 token 预算下兼顾空间细节与时间覆盖范围**。单图处理从固定分辨率扩展到动态切片与原生分辨率输入，多图与视频则按场景和帧分配 token。在长视频处理中，OneVision-Encoder 利用运动矢量和残差筛选待编码区域，LLaVA-OneVision-2 进一步依据视频编码开销划分时段。训练也从单图指令微调扩展到多场景混合训练和按视频时长分阶段训练。


```mermaid
timeline
    title LLaVA 版本线
    2023-04 : LLaVA : linear projector : 158K GPT-4 数据
    2023-10 : LLaVA-1.5 : MLP projector : 665K 混合指令
    2024-01 : LLaVA-NeXT : AnyRes tiling : 672² : 34B
    2024-08 : LLaVA-OneVision : 单图 多图 视频统一
    2024-10 : LLaVA-Video : SlowFast : LLaVA-Video-178K
    2025-09 : LLaVA-OneVision-1.5 : RICE-ViT : 全开放 : GRPO
    2026-02 : OneVision-Encoder : codec patchification
    2026-05 : LLaVA-OneVision-2 : codec-stream : 共享 3D RoPE
```

## 1 模型架构

> [!abstract] 模型架构的主线
> **跨模态连接器**：从逐个映射视觉特征，到先合并相邻特征再投影，连接器也开始控制序列长度。
> **视觉 token 分配**：单图需要保留局部细节，多图与视频还需要在有限预算内覆盖更多画面。
> **位置编码**：视觉编码器逐步引入二维空间坐标和三维时空坐标，语言模型沿用一维序列位置。

LLaVA 系列沿用**视觉编码器 → 连接器 → 语言模型**的串行结构。

| 模型                | 视觉编码器            | 连接器                  | 语言模型                                             |
| ------------------- | --------------------- | ----------------------- | ---------------------------------------------------- |
| LLaVA               | CLIP ViT-L/14         | 单层线性投影            | Vicuna-13B                                           |
| LLaVA-1.5           | CLIP ViT-L/14         | ==两层 MLP（GELU）==    | Vicuna-7B｜13B                                       |
| LLaVA-NeXT          | CLIP ViT-L/14         | 两层 MLP                | Vicuna-7B｜13B<br>Mistral-7B<br>Nous-Hermes-2-Yi-34B |
| LLaVA-OneVision     | ==SigLIP-SO400M==     | 两层 MLP                | Qwen2-0.5B｜7B｜72B                                  |
| LLaVA-Video         | SigLIP-SO400M         | 两层 MLP                | Qwen2-7B｜72B                                        |
| LLaVA-OneVision-1.5 | ==RICE-ViT==          | ==2×2 合并== + 两层 MLP | Qwen3-4B｜8B                                         |
| LLaVA-OneVision-2   | ==OneVision-Encoder== | 2×2 合并 + 两层 MLP     | Qwen3-8B                                             |

### 1.1 跨模态连接器

**单层线性投影与两层 MLP。** LLaVA 用单层线性投影将视觉特征映射至 LLM 的词嵌入空间。LLaVA-1.5 改用两层 MLP，在两个线性层之间加入 GELU，实现非线性映射。两种连接器都逐个处理视觉 token，保持序列长度不变。LLaVA-1.5 的视觉 token 数增加源于输入分辨率提高。

**2×2 特征合并。** LLaVA-OneVision-1.5 与 LLaVA-OneVision-2 先将相邻 2×2 个 patch 的特征沿通道维拼接，再通过两层 MLP 投影。设视觉编码器输出 $N_v$ 个维度为 $D_v$ 的 token，语言模型的隐藏维度为 $D_l$。当网格的高、宽均为偶数时，张量形状依次为
$$
N_v\times D_v
\xrightarrow{2\times2\ \mathrm{Merge}}
\frac{N_v}{4}\times 4D_v
\xrightarrow{\mathrm{MLP}}
\frac{N_v}{4}\times D_l .
$$
合并发生在视觉编码之后，语言模型接收的视觉序列缩短至原来的四分之一，视觉编码器仍需处理合并前的 patch。

### 1.2 视觉 token 的分配

#### 1.2.1 固定分辨率与动态切片

> [!question] 一页文档和一张自然图像需要相同数量的视觉 token 吗？
> 整页文档缩小后，段落布局仍然可辨，小字和表格中的数字却可能已经丢失。保留全局布局的同时，如何为局部细节分配更多 token？

**LLaVA 与 LLaVA-1.5** 均使用边长为 14 像素的 patch。输入边长从 224 提高至 336 后，网格从 16×16 扩大到 24×24，每张图的视觉 token 数从 256 增至 576，仍与图像内容无关。

**LLaVA-NeXT** 通过 ==AnyRes== 保留一个全局视图，再按长宽比选择网格，切出 $k$ 个局部视图。每个视图均按 336×336 编码。忽略去除填充区域和插入特殊 token 等操作，按完整视图计算的 patch token 总数为
$$
N_{\mathrm{patch}}=(1+k)\times576\leq 2{,}880,\qquad k\leq4 .
$$
以 1024×1024 图像为例，2×2 网格对应四个局部视图，加上全局视图共 2,880 个 patch token。送入 LLM 的序列长度还取决于去填充和换行标记等处理。若把同样的切片策略用于视频的每一帧，总开销还会随帧数增长。

#### 1.2.2 多图与视频的时空预算分配

**LLaVA-OneVision** 用 SigLIP 将 384×384 的基础视图编码为 27×27 个 token，再按输入场景分配预算。

- **单图**　候选切片网格最大为 6×6。Stage-2 的 AnyResMax-9 为局部视图分配相当于 9 个基础视图的预算，另保留一个全局视图，总预算 $\tau=729\times10$。超出预算时，通过双线性插值压缩局部特征网格。
- **多图**　每张图像按原始长宽比缩放并填充至 384×384。视觉编码后去除填充区域对应的特征，每张图像至多保留 729 个视觉 token。
- **视频**　每帧进一步压缩至 196 个 token，以便在相近的总预算下覆盖更多帧。

<p align="center">
  <img src="assets/LLaVA/llava_token_allocation.svg" alt="同一张 1024×1024 图像在不同版本中的切分与 token 计数" width="880">
</p>

**LLaVA-Video** 将采样帧按 384×384 编码，再用 ==SlowFast== 为不同帧分配视觉 token。SlowFast 每 $s$ 帧选一帧作为慢帧，以 $p\times p$ 池化保留空间细节。其余快帧以 $2p\times2p$ 池化，每帧约占慢帧四分之一的 token，用于补充动作过程。

设 $T$ 为总帧数，$M$ 为池化前每帧的 token 数。以所有帧均采用 $p\times p$ 池化为基准，忽略取整时，SlowFast 平均每帧的 token 预算为
$$
\frac{N_{\mathrm{vis}}}{T}
\approx
\underbrace{\frac{M}{p^2}}_{\text{等额分配时的单帧预算}}
\cdot
\underbrace{\frac{s+3}{4s}}_{\text{相对预算比例}} .
$$
当 $s=1$ 时，所有帧采用相同的池化尺度。当 $s=3$ 时，平均每帧约需前者一半的 token。实际池化时，网格的高和宽分别取整。例如，27×27 网格经步长为 2 的 2×2 无填充平均池化后得到 13×13 个 token。[^slowfast]

<p align="center">
  <img src="assets/LLaVA/llava_video_slowfast.svg" alt="LLaVA-Video 的 SlowFast 分组与视觉 token 预算" width="880">
</p>

#### 1.2.3 原生分辨率与压缩域建模

**LLaVA-OneVision-1.5** 借助 RICE-ViT 的区域感知注意力和 2D RoPE 直接处理原生分辨率图像，无需先切成固定尺寸的视图。此时输入图像越大，视觉编码器需要处理的 patch 越多。

**OneVision-Encoder** 通过 Codec Patchification 在编码前筛选视频区域。HEVC 运动矢量和预测残差提供了帧间变化的线索，编码器据此选择部分区域划分 patch，减少重复背景的编码开销。

**LLaVA-OneVision-2** 支持原生分辨率图像、采样帧和压缩视频流。处理压缩视频时，模型利用压缩视频流的编码开销（bit-cost），决定何时划分图像组、组内保留哪些区域，以及如何组织选中的特征块。

1. **时间分组**　根据预测帧的编码开销划分图像组（GOP）。变化剧烈的时段分组短，容易预测的时段分组长。
2. **区域选择**　结合运动、亮度残差和编码开销选择 2×2 的 patch 块，与后续特征合并的粒度一致。
3. **打包**　将选中区域排入 I-canvas 与 P-canvas，沿用图像与采样帧的编码器输出格式，无需额外的适配器。

<p align="center">
  <img src="assets/LLaVA/ov2_codec_stream.svg" alt="LLaVA-OneVision-2 的 Codec-stream 分组、区域选择与打包" width="880">
</p>

> [!warning] 编码开销与问题相关性
> 静止的路牌只需很少的帧间编码开销，牌上的文字却可能决定问题的答案。按运动和残差筛选区域时，这类细节可能被遗漏。

### 1.3 位置编码与时空建模

> [!question] 图像展开成序列后，相邻位置的距离如何变化？
> 对于每行有 $w$ 个 token 的图像，按行展开后位置为 $p(i,j)=iw+j$。左右相邻的序号相差 1，上下相邻的序号相差 $w$。同样的上下关系，会随图像宽度改变而对应不同的序列距离。

**LLaVA 至 LLaVA-Video** 在语言模型中用 1D RoPE 表示视觉与文本 token 的序列位置。视频按帧依次拼接，帧序隐含在排列顺序中，位置索引没有单独的时间坐标。

**LLaVA-OneVision-1.5** 在视觉编码器中引入 2D RoPE，用 $(h,w)$ 分别表示行、列。图像宽度变化时，上下相邻的 patch 在行坐标上仍只相差 1。

**LLaVA-OneVision-2** 将坐标扩展为 $(t,h,w)$。共享 3D RoPE 让图像、采样帧和压缩域画布使用同一套坐标。即使区域被重新打包，模型仍能根据原始时空位置区分它们。

分组注意力（group-visible attention）进一步规定哪些 token 可以相互访问。静态图像构成一个时间组，采样视频按固定的 4 帧槽分组，压缩视频流按自适应 GOP 分组。同一 GOP 的 token 即使分布在不同的 P-canvas 上，也能相互访问。

<p align="center">
  <img src="assets/LLaVA/llava_posenc.svg" alt="视觉编码器的空间与时间坐标，以及语言模型的一维序列位置" width="880">
</p>


> [!tip] 模型架构设计启示
> - **比较压缩收益时，先看压缩发生在哪一侧。** 编码前筛选可减少视觉编码器的输入，编码后合并则缩短语言模型的输入序列。仅比较最终 token 数，无法判断两种方案的总计算量。
> - **分析时空建模时，分开看坐标与可见性。** 位置编码为视觉 token 提供时空位置信息，注意力掩码控制信息交换。视觉编码器引入三维坐标后，语言模型仍以 1D RoPE 处理序列。

---

## 2 训练范式

> [!abstract] 训练范式的主线
> **参数更新**：仅训练连接器 → 联合训练连接器与 LLM → 全参数训练
> **阶段划分**：以视觉语言对齐和指令微调为基础，部分版本引入中期训练或独立的强化学习阶段
> **课程设计**：单图训练 → 多场景混合训练 → 视频时长与帧预算渐进扩展

下表按训练功能归类，各列不一定对应独立的训练阶段。LLaVA-OneVision-2 的视频课程从 S2 起同时包含指令监督。

| 模型                  | Pre-training                     | Mid-training           | Post-training                     |
| ------------------- | -------------------------------- | ---------------------- | --------------------------------- |
| LLaVA               | 595K 图文对齐                        | —                      | 158K 指令，==连接器与 LLM 联合微调==         |
| LLaVA-1.5           | 558K 图文对齐                        | —                      | 665K 混合指令 SFT                     |
| LLaVA-NeXT          | 558K 图文对齐                        | —                      | 760K 指令微调                         |
| LLaVA-OneVision     | 558K 图文对齐                        | 4M 高质量知识扩展             | 3.2M 单图 SFT → 1.6M ==多场景混合 SFT==  |
| LLaVA-Video         | 继承 LLaVA-OneVision 单图阶段权重        | —                      | ==图像与视频联合微调==                     |
| LLaVA-OneVision-1.5 | 558K 图文对齐                        | ==85M 概念均衡图文训练==       | 22M 指令与 FineVision SFT → ==GRPO== |
| LLaVA-OneVision-2   | 继承 LLaVA-OneVision-1.5 的 8B 图像模型 | ==渐进式视频课程==，与 SFT 交叉进行 | S2–S4 融合指令微调，无独立 RL 阶段            |

### 2.1 Pre-training

**视觉语言对齐。** LLaVA 冻结视觉编码器与 LLM，仅训练连接器。模型根据图像和指令生成描述，训练时仅对目标描述计算自回归交叉熵损失，使连接器学习将视觉特征映射至 LLM 的词嵌入空间。

**连接器初始化与对齐。** LLaVA 使用 595K CC3M 图文对训练线性连接器。LLaVA-1.5 将连接器替换为两层 MLP，使用 558K 图文对进行对齐。LLaVA-NeXT 沿用两层 MLP 设计与 558K 对齐数据，连接器的输出维度随语言模型基座变化。LLaVA-OneVision 与 LLaVA-OneVision-1.5 更换视觉编码器和语言模型后，均采用 558K 图文对重新建立视觉语言对齐。

### 2.2 Mid-training

初始对齐阶段仅更新连接器，视觉编码器与 LLM 尚未通过大规模多模态数据进行联合优化。Mid-training 在初始对齐与指令微调之间引入更大规模的图文语料，通过全参数训练扩展视觉知识覆盖与跨模态表示能力。

**LLaVA-OneVision：高质量知识扩展。** Stage-1.5 引入约 4M 高质量知识数据，解冻视觉编码器与 LLM，进行全参数训练。输入分辨率扩展至 384×{2×2, 1×{2,3}, {2,3}×1}，单图视觉 token 上限为 729×5。视觉编码器的学习率取 LLM 的 1/5（$2\times10^{-6}$ 对 $10^{-5}$）。

**LLaVA-OneVision-1.5：大规模概念均衡训练。** 将 Mid-training 数据扩展至 85M，采用原生分辨率与 8K 上下文进行全参数训练。通过概念均衡采样扩大长尾视觉概念的覆盖，通过离线并行打包将多个短样本合并成训练序列，减少填充开销。论文报告的最高打包压缩比约为 11 倍。该阶段使用 128 张 A800，训练耗时 3.7 天。

**LLaVA-OneVision-2：渐进式视频课程训练。** 从 LLaVA-OneVision-1.5 的 8B 图像模型出发，逐阶段扩大视频时长与帧预算。视频表示学习与指令微调在 S2–S4 中交叉进行。

| 阶段 | 该阶段重点引入的视频描述时长 | 帧预算 | 训练重点 |
| --- | --- | --- | --- |
| S1 | ≤ 30 秒 | ≤ 30 帧 | 图文与短视频描述联合训练，采用 1 fps 均匀抽帧 |
| S2 | 30–60 秒<br>60–180 秒 | ≤ 60 帧<br>≤ 90 帧 | 扩展视频时长，引入指令数据与 FineVision |
| S3 | 10–15 分钟 | ≤ 384 帧 | ==长视频理解==，引入长视频描述与视频问答 |
| S4 | 10–15 分钟 | 384 / 768 帧 | ==Codec 重编码==，引入空间问答、目标跟踪与指点数据 |

S1–S3 采用常规抽帧，逐步扩大时间覆盖范围。S4 仅对 350K 条 10–15 分钟的视频描述语料采用 Codec-stream 重编码，同一描述分别对应 384 帧与 768 帧两档视觉输入。其余数据沿用各自的标准输入形式。S4 的训练输入按约 50% 压缩域视频、37.5% 均匀抽帧视频与 12.5% 图像混合，三种输入共享 patch embedding、3D RoPE 与注意力可见性接口。

### 2.3 Post-training

#### 2.3.1 监督微调（SFT）

监督微调以视觉指令与对应回答为训练样本，通过自回归生成目标优化模型的指令遵循、视觉问答与多模态推理能力。各版本主要在参数更新范围与任务组织方式上存在差异。

**LLaVA / LLaVA-1.5 / LLaVA-NeXT：两阶段训练。** 完成视觉语言对齐后，直接进入指令微调。LLaVA 与 LLaVA-1.5 冻结视觉编码器，联合更新连接器与 LLM。LLaVA-NeXT 将指令数据扩展至 760K，加入高分辨率文档与图表任务。

**LLaVA-OneVision：多场景课程式 SFT。** 先使用 3.2M 单图指令进行全参数微调，AnyRes 网格扩展至 6×6，视觉 token 上限由 729×5 提升至 729×10。随后在单图模型基础上，使用 1.6M 单图、多图与视频混合数据继续训练，促进不同视觉场景之间的任务迁移。

**LLaVA-Video：视频专项微调。** 从 LLaVA-OneVision 单图阶段的 checkpoint 出发，将 LLaVA-Video-178K 与 4 个公开视频数据集合并，得到约 1.6M 条视频语言样本，再与 1.1M 条图像语言样本联合微调，训练与推理采用相同的视频表示。

**LLaVA-OneVision-1.5：多任务 SFT。** 完成 85M 图文中期训练后，使用 22M 多任务指令与 FineVision 数据进行全参数微调，为后续强化学习提供初始策略模型。

**LLaVA-OneVision-2：视频课程与 SFT 融合。** S2–S4 持续引入指令监督，S4 进一步加入空间 QA 与 Molmo 2 的目标跟踪、指点数据，未设置独立的强化学习阶段。

#### 2.3.2 强化学习（RL）

LLaVA-OneVision-1.5 在 SFT 后引入 ==GRPO==，通过基于规则的结果奖励优化模型的视觉推理能力。

**数据筛选。** 比较同一任务的 Pass@N 与 Pass@1，筛选模型能够通过多次采样获得正确答案、但单次作答成功率较低的任务。随后采用 reward-based sampling，保留候选答案平均奖励处于中等区间的样本，构造约 67K 强化学习数据，覆盖 STEM、Grounding、Spatial、Counting、Coding、OCR 与 Diagram。

**优化策略。** LLaVA-OneVision-1.5 采用 AReaL 异步强化学习框架，根据同一问题下各回答的相对奖励估计优势。训练时移除 KL 惩罚项（$\beta=0$），保留 PPO 式 token 级概率比裁剪，仅按答案正确性给予奖励，不设独立的格式奖励。组内优势估计与策略裁剪的原理见 [[09-MLLM-Reasoning#5 R1 式结果验证推理|R1 式结果验证推理]]。

**两阶段强化学习课程。**

- **Answer-only**：仅要求模型在 `<answer> </answer>` 中输出最终答案，根据答案正确性计算奖励。
- **Long CoT**：引入长链推理数据，推理过程写入 `<think> </think>`，奖励仅根据 `<answer> </answer>` 中的内容计算。混入小比例 Answer-only 样本，减轻短程感知能力的遗忘。

---
> [!tip] 训练范式启示
> - **参数更新**：初始对齐阶段仅训练连接器，降低训练成本；后续通过联合训练与全参数训练进一步调整视觉表示和语言生成能力。
> - **知识扩展**：在对齐与指令微调之间引入大规模概念均衡图文数据，扩大视觉知识与长尾概念的覆盖。
> - **课程设计**：根据任务复杂度逐步扩展输入分辨率、视觉场景与视频时长，分阶段提高视觉 token 预算。
> - **推理优化**：结合样本难度筛选与结果奖励，提高正确答案的生成概率，同时保留基础感知任务的训练。


## 3 数据工程

> [!abstract] 数据工程的主线
> **数据覆盖**：合成视觉指令 → 多任务混合 → 多场景统一 → 大规模图文与长视频
> **数据构造**：指令合成 → 格式统一 → 技能分布控制 → 概念均衡与时长分层

| 模型                  | 数据规模                                                                     | 数据构成                                       | 关键数据工程方法                                                          |
| ------------------- | ------------------------------------------------------------------------ | ------------------------------------------ | ----------------------------------------------------------------- |
| LLaVA               | 595K 图文对<br>158K 指令                                                      | CC3M；对话（58K）、详细描述（23K）、复杂推理（77K）           | 清洗 CC3M，基于 COCO 标注利用 ==GPT-4 合成视觉指令==                             |
| LLaVA-1.5           | 558K 图文对<br>665K 指令                                                      | 学术 VQA、OCR、区域理解与通用对话                       | 混合学术任务数据，==统一回答格式模板==（短答案、多选、OCR 等）                               |
| LLaVA-NeXT          | 558K 图文对<br>760K 指令                                                      | GPT-4V 对话、文档、图表与科学问答                       | ==GPT-4V 数据扩充==；移除与 TextVQA 共用图像的 TextCaps，引入 DocVQA 与 SynDog-EN  |
| LLaVA-OneVision     | 约 4M 知识<br>3.2M 单图<br>约 1.6M 混合                                              | 高质量图文、单图指令、多图与视频指令                         | 利用 LLaVA-NeXT-34B 与 GPT-4V 重写或生成图像描述；按==视觉内容、指令、回答三级分类==维护技能分布    |
| LLaVA-Video         | 178K 视频<br>1.3M 样本                                                       | 视频描述（178K）、开放式问答（960K）、多选问答（196K）          | 筛选动态视频，利用 GPT-4o 生成==多时间尺度描述==（10 秒、30 秒、整段）与 16 类问题，执行去重与过滤      |
| LLaVA-OneVision-1.5 | 85M 图文<br>22M 指令                                                         | 英文图文（65M）、中文图文（20M）；涵盖 OCR、数学、科学、定位等 8 类指令 | 基于 MetaCLIP-H/14 的 top-k 概念匹配与逆频率采样实现==概念均衡==；重写中英文描述，离线并行打包      |
| LLaVA-OneVision-2   | 4.2M（≤30s）<br>2.7M（30–60s）<br>700K（60–180s）<br>350K（10–15min）<br>4M 空间 QA | 不同时长的视频描述、空间关系问答、目标跟踪与指点数据                 | ==按视频时长分层==组织语料，逐阶段扩大帧预算；对长视频执行 codec 重编码，构造大小、方向、计数、距离与出现顺序等空间问答 |

---
> [!tip] 数据工程启示
> - **指令多样性**：通过任务重构与指令合成，从有限的视觉标注中生成多种形式的监督信号。
> - **分布均衡性**：通过技能分类、概念匹配与逆频率采样，改善低频任务与长尾概念的覆盖。
> - **标注粒度**：细粒度感知需要区域级监督，长视频理解需要多时间尺度的事件描述。
> - **数据质量**：通过描述重写、答案校正、样本去重与评测集重叠检查，提高监督质量。


## 4 核心能力

> [!abstract] 能力演进的主线
> **空间维度**：通用图像感知 → 细粒度感知 → 区域级理解 → 空间定位与跟踪
> **输入场景**：单图理解 → 多图关联与视频理解 → 长视频时序建模

| 模型                  | 细粒度感知              | 多图理解           | 视频理解              | 空间理解与定位                | 视觉推理            |
| ------------------- | ------------------ | -------------- | ----------------- | ---------------------- | --------------- |
| LLaVA               | 通用图像描述与识别          | —              | —                 | —                      | 图像问答与常识推理       |
| LLaVA-1.5           | ==场景文字识别与 OCR 问答== | —              | —                 | —                      | 学术视觉问答          |
| LLaVA-NeXT          | ==高分辨率文档与图表理解==    | —              | —                 | —                      | ==复杂视觉问答与知识推理== |
| LLaVA-OneVision     | 文档、图表与数学公式理解       | ==跨图关联与多视图理解== | ==视频问答与事件理解==     | 指代表达理解                 | 数学与多学科推理        |
| LLaVA-Video         | — | —              | ==细粒度动作与时序事件理解==  | —                      | 视频内容推理          |
| LLaVA-OneVision-1.5 | ==区域级细粒度感知==       | —              | —                 | ==目标定位与计数==            | ==多步视觉推理与长链推理== |
| LLaVA-OneVision-2   | 文档与图表理解            | —              | ==长视频理解与周期性动作定位== | ==2D/3D 空间定位、目标跟踪与指点== | 空间关系与操作过程推理     |

---
> [!warning] 能力边界
> - **长视频理解**：LLaVA-OneVision-2 的长视频训练语料覆盖 10–15 分钟，最高训练帧预算为 768 帧，小时级视频理解仍属于长度外推。
> - **视觉细节保留**：对于依赖局部细节的查询，Codec-stream 的表现可能不及密集抽帧。一种可能的解释是，编码开销较低的区域仍包含与问题相关的信息。
> - **视觉推理可靠性**：LLaVA-OneVision-1.5 的 GRPO 以最终答案为奖励依据，未直接监督中间推理步骤的正确性。答案正确并不能保证推理过程可靠。


---
## 参考文献

[^slowfast]: LLaVA-Video 论文 §4.1 的配置写作 $M=679$，附录表 8 使用 $M=729$。本文按表 8 的 27×27 网格说明池化，正文公式仅估算平均预算。

- Liu et al. Visual Instruction Tuning. NeurIPS 2023. [arXiv:2304.08485](https://arxiv.org/abs/2304.08485)
- Liu et al. Improved Baselines with Visual Instruction Tuning（LLaVA-1.5）. CVPR 2024. [arXiv:2310.03744](https://arxiv.org/abs/2310.03744)
- Liu et al. LLaVA-NeXT: Improved reasoning, OCR, and world knowledge. Blog, 2024-01. [llava-vl.github.io](https://llava-vl.github.io/blog/2024-01-30-llava-next/)
- Li et al. LLaVA-NeXT-Interleave: Tackling Multi-image, Video, and 3D in Large Multimodal Models. 2024. [arXiv:2407.07895](https://arxiv.org/abs/2407.07895)
- Li et al. LLaVA-OneVision: Easy Visual Task Transfer. 2024. [arXiv:2408.03326](https://arxiv.org/abs/2408.03326)
- Zhang et al. Video Instruction Tuning with Synthetic Data（LLaVA-Video）. TMLR 2025. [arXiv:2410.02713](https://arxiv.org/abs/2410.02713) · [官方博客](https://llava-vl.github.io/blog/2024-09-30-llava-video/)
- An et al. LLaVA-OneVision-1.5: Fully Open Framework for Democratized Multimodal Training. 2025. [arXiv:2509.23661](https://arxiv.org/abs/2509.23661)
- Tang et al. OneVision-Encoder: Codec-Aligned Sparsity as a Foundational Principle for Multimodal Intelligence. NeurIPS 2026. [arXiv:2602.08683](https://arxiv.org/abs/2602.08683)
- An et al. LLaVA-OneVision-2: Towards Next-Generation Perceptual Intelligence. 2026. [arXiv:2605.25979](https://arxiv.org/abs/2605.25979)。`patch_size` 14、`spatial_merge_size` 2、`frame_windows_size` 4 见 [LLaVA-OneVision-2-8B config.json](https://huggingface.co/lmms-lab-encoder/LLaVA-OneVision-2-8B-Instruct/blob/main/config.json)
- Shao et al. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models. 2024. [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)
