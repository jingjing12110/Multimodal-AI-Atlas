---
tags:
  - mllm/family
  - mllm/qwen
aliases:
  - Qwen2-VL
  - Qwen2.5-VL
  - Qwen3-VL
  - Qwen3.5
  - Qwen3.8
  - Qwen4
family: Qwen-VL
org: Alibaba Qwen
years: 2023–2026
latest: Qwen4-35B-A3B
encoder:
  - ViT-bigG
  - DFN ViT
  - Qwen2.5-VL ViT
  - Qwen3-ViT
connector:
  - Cross-Attention Adapter
  - 2×2 Merge + 2-layer MLP
  - DeepStack
backbone:
  - Qwen
  - Qwen2
  - Qwen2.5
  - Qwen3
  - Qwen3.5
  - Qwen3.8
  - Qwen4
fusion: Token Concatenation + Causal Self-Attention
posenc:
  - 2D RoPE（Vision）
  - 1D RoPE（LLM）
  - M-RoPE
  - Interleaved MRoPE
resolution:
  - Fixed resolution
  - Naive Dynamic Resolution
tokens_1024: 1024
posttrain:
  - SFT
  - DPO
  - Distillation
  - RL
status: draft
updated: 2026-12-15
note: 高亮表示该版本重点引入或改进的内容，— 表示未重点涉及或缺少明确依据。

---
# Qwen-VL 系列技术演进

[[#1 模型架构|模型架构]] · [[#2 训练范式|训练范式]] · [[#3 数据工程|数据工程]] · [[#4 核心能力|核心能力]] · [[#参考文献|文献]]

> [!summary] TL;DR
> Qwen-VL 采用 **ViT + 交叉注意力适配器 + LLM** 的架构，将边界框坐标写成文本，通过**图像、描述与边界框的联合训练**建立文字与图像区域的对应关系。此后演进的主线是**如何在可变长度的视觉序列中保留空间细节与时间关系**。Qwen2-VL 将每张图固定的 256 个视觉 token 改为按图像面积分配，并用 M-RoPE 分别编码时间、行和列。视频中的时间起初用帧序号表示，Qwen2.5-VL 将时间索引与实际时长对齐，Qwen3-VL 进一步引入文本时间戳。训练也从图文对齐与多任务联合训练扩展到长文档、长视频和多轮工具交互。

```mermaid
timeline
    title Qwen-VL 版本线
    2023-08 : Qwen-VL : fixed 448 + adapter
    2024-09 : Qwen2-VL : Naive Dynamic Resolution : M-RoPE
    2025-02 : Qwen2.5-VL : 窗口注意力 ViT : 绝对时间 M-RoPE
    2025-11 : Qwen3-VL : SigLIP2 + DeepStack : Interleaved MRoPE : MoE + thinking
    2026-02 : Qwen3.5 : VL 并入主线 : 移除 DeepStack : GDN 混合注意力
    2026-08 : Qwen3.8 : 27B 沿用 Qwen3.5 : Qwen3.8-Next（125B-A6B）报告不涉视觉
    2026-12 : Qwen4-35B-A3B : Qwen Sparse Attention : n-gram embedding : 1M 上下文
```

## 1 模型架构

> [!abstract] 模型架构的主线
> **跨模态连接器**：连接器从使用固定数量的查询向量转向合并相邻特征再投影，Qwen3-VL 还将视觉中间层特征注入语言模型。
> **视觉 token 分配**：单图的视觉 token 数从固定 256 个改为随图像面积变化，视频还需在空间细节与采样帧数之间分配预算。
> **位置编码**：语言模型从一维序号扩展到时间、行、列三维坐标，视频时间先由帧序号改为绝对时间，再改用文本时间戳。
> **注意力机制**：Qwen3.5 起，语言模型交替使用线性注意力与全注意力，Qwen4 进一步用稀疏注意力替代全注意力。

Qwen-VL 系列沿用**视觉编码器 → 连接器 → 语言模型**的串行结构。

| 模型            | 视觉编码器                               | 连接器                                 | 语言模型                                                         |
| ------------- | ----------------------------------- | ----------------------------------- | ------------------------------------------------------------ |
| Qwen-VL       | ViT-bigG                            | 交叉注意力适配器（256 个查询）                   | Qwen-7B                                                      |
| Qwen2-VL      | ==675M ViT（DFN 初始化）==               | ==2×2 合并 + 两层 MLP==                 | Qwen2-2B｜7B｜72B                                              |
| Qwen2.5-VL    | 从零训练的 ViT（==28 层窗口注意力 + 4 层全局注意力==） | 2×2 合并 + 两层 MLP                     | Qwen2.5-3B｜7B｜32B｜72B                                        |
| Qwen3-VL      | ==Qwen3-ViT==（SigLIP2 初始化）          | 2×2 合并 + 两层 MLP<br>==DeepStack==    | Qwen3-2B｜4B｜8B｜32B<br>==MoE==：30B-A3B｜235B-A22B              |
| Qwen3.5       | Qwen3-ViT（SO400M 版）                 | 2×2 合并 + 两层 MLP<br>==移除 DeepStack== | Qwen3.5-0.8B｜2B｜4B｜9B｜27B<br>MoE：35B-A3B｜122B-A10B｜397B-A17B |
| Qwen3.8       | Qwen3-ViT（SO400M 版）                 | 2×2 合并 + 两层 MLP                     | Qwen3.8-27B                                                  |
| Qwen4-35B-A3B | Qwen3-ViT（SO400M 版）                 | 2×2 合并 + 两层 MLP                     | Qwen4-35B-A3B（MoE）                                           |

### 1.1 跨模态连接器

**固定查询。** Qwen-VL 使用单层交叉注意力适配器。256 个可学习的查询向量从整张图的 patch 特征中提取信息，输出固定的 256 个视觉 token。查询和键都加入二维绝对位置编码，使适配器能够区分图像中的不同区域。

**2×2 特征合并。** Qwen2-VL 改为按空间邻域组织特征。连接器将相邻 2×2 个 patch 的特征沿通道维拼接，再通过两层 MLP 映射到语言模型的词嵌入空间。每组输出一个视觉 token，序列长度降为原来的四分之一，同时保留了合并后网格的行列关系。

> [!question] 如何利用视觉编码器的中间层特征，又不增加视觉 token 数？

**多层视觉特征注入（DeepStack）。** Qwen3-VL 保留最后一层到语言模型输入端的主连接器，另外从 ViT 的三个中间层各取一组特征。三个独立的连接器按相同的网格合并和投影，使每组特征都能与原有视觉位置一一对应。语言模型在前三层依次将这些特征加到对应的视觉位置，文本位置保持不变。

<p align="center">
  <img src="assets/Qwen-VL/deepstack_qwen3vl.svg" alt="Qwen3-VL 将三组视觉特征注入语言模型" width="720">
</p>

Qwen3.5-27B、Qwen3.8-27B 和 Qwen4-35B-A3B 均移除了 DeepStack，仅保留主连接器。

### 1.2 视觉 token 的分配

#### 1.2.1 固定分辨率与动态分辨率

> [!question] 一张短票据和一页密排文档需要相同数量的视觉 token 吗？
> Qwen-VL 将两者统一缩放到 448×448。长宽比特殊的票据容易变形，密排文档的小字也可能在缩放时丢失笔画。

**动态分辨率（Naive Dynamic Resolution）。** Qwen2-VL 在像素预算内尽量保留原图的长宽比，将高、宽调整到网格步长的整数倍。设 patch 边长为 $p$，经过 2×2 合并后，网格步长为 $s=2p$。对调整后尺寸为 $H'\times W'$ 的图像，视觉 token 数为
$$
N_{\mathrm{vis}}=\frac{H'}{s}\times\frac{W'}{s}.
$$
以 1024×1024 图像为例，若像素预算允许，高、宽分别取最接近的步长整数倍。下表的视觉 token 数不含首尾两个边界标记。

| 模型 | patch 边长 | 合并后步长 | 调整后尺寸 | 视觉 token 数 |
| --- | --- | --- | --- | --- |
| Qwen2-VL、Qwen2.5-VL | 14 | 28 | 1036×1036 | 37² = 1,369 |
| Qwen3-VL | 16 | 32 | 1024×1024 | 32² = 1,024 |

**图像与视频的统一编码。** Qwen2-VL 用三维卷积把相邻两帧中同一位置的 patch 编为一个时空单元。单张图像复制为相同的两帧，沿用同一编码流程。对于分辨率相同的视频帧，每增加一对采样帧，语言模型就要多处理一张合并后的网格。

#### 1.2.2 高分辨率下的编码开销

**单层注意力的计算开销。** 2×2 特征合并发生在 ViT 之后，因此视觉编码器仍需处理合并前的全部 $N$ 个 patch。设窗口边长为 $M$ 个 patch，在特征维度固定时，两种注意力的计算复杂度分别为

- **全局注意力**：每个位置与全部 $N$ 个位置交互，复杂度为 $O(N^2)$。
- **窗口注意力**：每个位置仅与窗口内至多 $M^2$ 个位置交互，复杂度为 $O(NM^2)$。

**Qwen2.5-VL** 在 32 层中有 28 层采用窗口注意力。最大窗口为 8×8 个 patch，即 $M=8$，这些层的注意力复杂度为 $O(64N)$，随 patch 数线性增长。其余 4 层保留全局注意力，让不同窗口交换信息。

**Qwen3-VL** 的视觉编码器恢复逐层全局注意力，同时将 patch 边长从 14 增至 16。同等图像面积下，较大的 patch 减少了进入 ViT 的位置数，但全局注意力的计算量仍随位置数呈平方增长。

### 1.3 位置编码与时空建模

#### 1.3.1 从一维序列到三维时空坐标

> [!question] 图像逐行展开后，上下相邻的两个位置相隔多远？
> 对于宽度为 $w$ 的网格，左右相邻的位置序号相差 1，上下相邻的位置却相差 $w$。同样的垂直距离，在不同宽度的图像中对应不同的序号差。

**视觉编码器。** Qwen2-VL 在 ViT 中使用 2D RoPE，按 patch 的行、列坐标编码空间位置。Qwen3-VL 在此基础上保留 SigLIP2 的绝对位置编码，并按输入网格尺寸插值。

**语言模型。** Qwen-VL 使用 1D RoPE，按图文拼接后的序号编码位置。Qwen2-VL 引入多模态旋转位置编码（M-RoPE），将旋转频率分给时间、高度和宽度三个轴。每个 token 对应一组坐标 $(t,h,w)$。

| 模态 | 时间 $t$ | 高度 $h$ | 宽度 $w$ |
| --- | --- | --- | --- |
| 文本 | 序号 $k$ | $k$ | $k$ |
| 图像 | 常量 | 行坐标 | 列坐标 |
| 视频 | 时间索引 | 行坐标 | 列坐标 |

各段按前一段的最大位置编号加 1 接续。例如，一张从 0 开始编号的 32×32 网格包含 1,024 个视觉 token，行列坐标的最大值为 31。忽略边界标记，下一段文本可从位置 32 开始。

<p align="center">
  <img src="assets/Qwen-VL/qwen2vl_mrope.png" alt="文本、图像和视频的三维位置编号" width="650">
</p>

#### 1.3.2 时间编码与频率分配

**从帧序号到时间戳。** Qwen2-VL 按采样顺序编号。若采样率不同，相同的序号差可能对应不同的实际时长。Qwen2.5-VL 将时间索引与视频中的实际时间对齐，让模型能从索引差判断时间间隔。长视频中，绝对时间索引可能变得很大且稀疏。Qwen3-VL 改为在每组视频特征前插入文本时间戳，如 `<3.0 seconds>`，代价是额外占用上下文。

**交错频率分配（Interleaved MRoPE）。** 早期 M-RoPE 将频率连续分块，时间轴集中使用高频，宽度轴集中使用低频。Qwen3-VL 将三个轴的频率交错排列，使每个轴都能覆盖高频和低频范围。

<p align="center">
  <img src="assets/Qwen-VL/qwen_mrope_freq.svg" alt="时间、高度与宽度的连续和交错频率分配" width="760">
</p>

| 模型                   | 时间编码                | 频率数 $(t,h,w)$       | RoPE 作用范围                |
| -------------------- | ------------------- | ------------------- | ------------------------ |
| Qwen2-VL             | 帧序号                 | (16, 24, 24)，连续     | 全部注意力层                   |
| Qwen2.5-VL           | ==绝对时间==，每秒 2 个位置单位 | (16, 24, 24)，连续     | 全部注意力层                   |
| Qwen3-VL             | ==文本时间戳==           | (24, 20, 20)，==交错== | 全部注意力层                   |
| Qwen3.5、Qwen3.8（27B） | 未公开                 | (11, 11, 10)，交错     | 仅 Gated Attention 层的部分维度 |
| Qwen4-35B-A3B        | 未公开                 | (11, 11, 10)，交错     | 仅 QSA 层的部分维度             |

### 1.4 语言模型的注意力机制

长文档和视频会把大量视觉 token 带入语言模型。全注意力允许当前位置直接读取此前所有位置的特征，读取量随上下文长度增长。

**混合注意力。** Qwen3.5-27B 和 Qwen3.8-27B 每 4 层中安排 3 层 Gated DeltaNet（GDN）和 1 层 Gated Attention。前者将历史信息递归地写入固定大小的状态，后者保留全注意力，周期性地直接访问历史 token。

**稀疏注意力。** Qwen4-35B-A3B 沿用 3∶1 的层配比，将 Gated Attention 换成 Qwen Sparse Attention（QSA）。QSA 先用压缩索引筛选与当前查询相关的片段，再读取片段内各个 token 的特征，从而限制长上下文中的读取量。

---
> [!tip] 模型架构设计启示
> - **计算开销**：窗口注意力减少 ViT 内部的位置交互，2×2 合并缩短语言模型的输入序列，混合注意力降低读取历史信息的开销。
> - **位置与长度**：三维坐标缩小了位置编号的跨度，实际占用的上下文仍由 token 数决定。
> - **特征融合**：DeepStack 通过逐位置相加复用视觉位置，额外开销来自中间层特征的提取与投影。

## 2 训练范式

> [!abstract] 训练范式的主线
> **参数更新**：早期版本先训练视觉编码器，Qwen3-VL 在视觉续训后先对齐连接器，再解冻全部参数。
> **上下文扩展**：Qwen2.5-VL 增设长上下文预训练阶段，Qwen3-VL 进一步将训练序列从 32K 扩展到 256K。
> **后训练**：从监督微调扩展到偏好优化、知识蒸馏与强化学习，训练任务也从单轮问答扩展到多轮工具交互。

<p align="center">
  <img src="assets/Qwen-VL/qwen_training_stages.svg" alt="各版本训练阶段与可训练模块对照" width="860">
</p>

### 2.1 Pre-training

#### 2.1.1 视觉语言对齐

> [!question] 接入语言模型时，为什么有的版本先训练视觉编码器，有的版本只训练连接器？

**先训练视觉编码器。** Qwen-VL 冻结语言模型，在 224×224 分辨率下用弱标注图文对训练 ViT 和交叉注意力适配器。Qwen2-VL 与 Qwen2.5-VL 的首阶段只更新 ViT。其中，Qwen2.5-VL 的 ViT 从零训练，需要先从图像描述、视觉知识和 OCR 数据中学习视觉表示。

**先训练连接器。** Qwen3-VL 以 SigLIP2 初始化 ViT，并单独进行动态分辨率续训。进入多模态预训练后，S0 冻结 ViT 与语言模型，仅用 67B tokens 训练连接器，使已有的视觉特征适配语言模型的输入空间。

#### 2.1.2 多模态联合训练

完成初始对齐后，模型解冻全部参数，让视觉编码器、连接器和语言模型共同适应多模态任务。

**从图文对到多任务。** Qwen-VL 将分辨率提高到 448×448，在约 76.8M 个样本上联合训练图像描述、问答、区域定位和文字识别等任务。混入纯文本生成数据，用于维持语言模型原有的文本能力。

**从单图到图文交错与视频。** Qwen2.5-VL 与 Qwen3-VL 在 8K 序列中混合图文交错内容、视频、数学推理与纯文本。不同任务的样本长度差异较大，Qwen3-VL 按样本 token 数的平方根归一化损失，平衡长短样本对参数更新的贡献。

**多模态训练的起点。** 前述版本以预训练好的文本模型为起点。Qwen3.5 的模型卡将训练方式描述为早期融合（early fusion），即在预训练中共同学习视觉与文本 token。Qwen3.5 及后续版本未完整披露各阶段的训练配方。

#### 2.1.3 长上下文训练

一页文档中的文字识别主要依赖局部细节。跨页查找证据或追踪视频中的连续事件，还要求模型在同一序列中关联相距较远的信息。

| 模型 | 训练长度变化 | 数据侧重 | 训练规模 |
| --- | --- | --- | --- |
| Qwen2.5-VL | 8K → ==32K== | 长视频、长文档、多步智能体交互 | 0.6T tokens |
| Qwen3-VL S2 | 8K → 32K | 增加视频与智能体指令数据，同时提高纯文本占比 | 约 1T tokens |
| Qwen3-VL S3 | 32K → ==256K== | 长视频、长文档 | 100B tokens |

两个版本在长上下文阶段均更新全部参数。Qwen3-VL 将大规模的 32K 联合训练与 256K 超长序列适配分开，后者的训练 token 量约为前者的十分之一。

### 2.2 Post-training

#### 2.2.1 监督微调（SFT）

**指令遵循。** Qwen-VL 在微调时冻结 ViT，更新连接器与语言模型，将多模态指令和纯文本对话混合训练，得到 Qwen-VL-Chat。Qwen2-VL 与 Qwen2.5-VL 沿用冻结 ViT 的做法，后者进一步覆盖文档解析、视频理解与智能体操作。

**长上下文与推理格式。** Qwen3-VL 将监督微调分为 32K 和 256K 两段，使模型在长输入下也能按指令作答。直接回答版本使用标准问答样本，推理版本使用包含思维链的样本。

#### 2.2.2 偏好优化与知识蒸馏

**直接偏好优化（DPO）。** Qwen2.5-VL 在 SFT 后继续冻结 ViT，使用图文和纯文本偏好数据。对于同一条指令，模型通过比较优选回答与较差回答，学习提高优选回答的相对概率。

**强模型向弱模型蒸馏。** Qwen3-VL 仅用纯文本数据迁移强模型的推理能力。学生模型先学习教师生成的回答，再沿自己生成的序列，对齐教师在各位置的下一个 token 概率分布。

#### 2.2.3 强化学习（RL）

Qwen3-VL 根据任务能否直接验证结果，采用不同的奖励设计。

- **推理任务（Reasoning RL）**：使用约 30K 条数学、代码、逻辑推理和视觉定位等问题，通过规则或代码执行器验证答案，采用 SAPO 优化。
- **通用任务（General RL）**：针对视觉问答、OCR 和文档解析等任务设置多种奖励，兼顾回答质量与指令遵循，并对重复、语言混杂和格式错误施加惩罚。

**图像交互推理（Thinking with Images）。** 模型先判断需要查看哪个区域，调用工具获取局部图像，再根据返回的视觉证据继续推理。训练先在 Qwen2.5-VL-32B 上用约 10K 条合成定位样本进行监督微调和多轮工具调用强化学习，再从该模型蒸馏约 120K 条交互轨迹，与合成数据合并后用于 Qwen3-VL 的微调和强化学习。

Qwen3.5 进一步将智能体强化学习扩展至百万级交互环境，并逐步提高任务难度。

---
> [!tip] 训练范式启示
> - **比较对齐成本**：连接器对齐之前可能已有独立的视觉训练。仅比较首阶段的 token 数，容易低估视觉编码器的训练投入。
> - **区分训练长度与数据规模**：序列长度决定一次能读入多少内容，训练 token 总量和样本构成共同决定模型见过多少长程任务。
> - **选择监督信号**：示范回答提供作答范例，偏好对提供相对排序，可验证任务还可以根据答案是否正确给出奖励。

## 3 数据工程

> [!abstract] 数据工程的主线
> **数据覆盖**：图文对与区域定位 → 图文交错与视频 → 结构化文档与长视频 → 空间推理与工具交互
> **数据构造**：网页清洗与标注合成 → 多维质量筛选 → 描述重写、伪标签精炼与视觉必要性筛选

| 模型 | 数据规模 | 数据构成 | 关键数据工程方法 |
| --- | --- | --- | --- |
| Qwen-VL | 1.4B 图文对<br>76.8M 多任务样本 | 图像描述、VQA、区域定位、OCR、纯文本 | 清洗网页图文对，==合成中英文 OCR 数据== |
| Qwen2-VL | 1.4T tokens | 视觉知识、图文交错文章、视频对话 | 混合清洗后的网页数据、开源数据与合成数据 |
| Qwen2.5-VL | 4.1T tokens<br>含 1.5T 视觉预训练 | 文档与图表解析、长视频描述、智能体轨迹 | ==交错图文四维筛选==，指令数据多级过滤与拒绝采样 |
| Qwen3-VL | 约 2.2T tokens<br>不含视觉续训 | 三维定位、空间推理、STEM、代码与工具调用 | ==重写图像描述==，精炼 OCR 伪标签，筛选依赖视觉证据的推理样本 |
| Qwen4-35B-A3B | 未公开 | 知识工作流程、专业工具使用 | 未公开 |

---
> [!tip] 数据工程启示
> - **图文质量**：评估交错图文时，兼顾文本质量、图文相关性、信息互补性与信息密度的均衡程度。
> - **坐标一致性**：Qwen2.5-VL 使用绝对像素坐标，Qwen3-VL 恢复归一化坐标。缩放图像时，标注与评测须采用一致的坐标变换。
> - **标注与审核**：Qwen3-VL 用模型重写描述、精炼 OCR 伪标签，图形界面交互数据仍保留人工审核。长链推理样本还需排除仅凭题干即可作答的情况。


## 4 核心能力

> [!abstract] 能力演进的主线
> **空间维度**：文字识别与区域定位 → 结构化文档解析与点定位 → 三维定位与空间推理
> **输入场景**：多图对话 → 长视频理解与事件定位 → 多页文档理解与工具交互

| 模型 | 细粒度感知 | 多图理解 | 视频理解 | 空间理解与定位 | 视觉推理与工具使用 |
| --- | --- | --- | --- | --- | --- |
| Qwen-VL | 场景文字识别 | 多图对话 | — | 边界框定位与指代理解 | 图像问答 |
| Qwen2-VL | ==多语种 OCR 与文档理解== | — | ==20 分钟以上视频理解== | — | 数学与代码推理、设备操作 |
| Qwen2.5-VL | ==图表与公式解析、表单抽取== | — | ==小时级视频与秒级事件定位== | ==点定位== | 多步推理与图形界面操作 |
| Qwen3-VL | OCR 新增 29 种语言 | ==多页文档理解== | — | ==三维定位、计数与空间推理== | ==局部图像查验与搜索== |
| Qwen3.5 | — | — | — | — | 可切换推理模式 |
| Qwen3.8 | — | — | — | — | 三档推理深度 |
| Qwen4-35B-A3B | — | — | 小时级视频输入 | — | ==多步任务与专业工具调用== |

---
> [!warning] 能力边界
> - **小字识别**：高分辨率文档超过像素上限后会整体缩小。缩放时丢失的笔画细节，无法通过延长上下文恢复。
> - **长视频理解**：Qwen3-VL 与 Qwen4-35B-A3B 的原生上下文分别为 256K 和 1M。能否定位短暂事件，还取决于采样间隔与单帧分辨率。
> - **跨版本比较**：Qwen3.5 及后续版本的推理档位描述的是接口选项，不能据此判断视觉推理水平。表中“—”表示该能力未重点涉及或缺少单独披露的依据。


---
## 参考文献

- Bai et al. Qwen-VL: A Versatile Vision-Language Model for Understanding, Localization, Text Reading, and Beyond. 2023. [arXiv:2308.12966](https://arxiv.org/abs/2308.12966)
- Wang et al. Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution. 2024. [arXiv:2409.12191](https://arxiv.org/abs/2409.12191)
- Bai et al. Qwen2.5-VL Technical Report. 2025. [arXiv:2502.13923](https://arxiv.org/abs/2502.13923)
- Bai et al. Qwen3-VL Technical Report. 2025. [arXiv:2511.21631](https://arxiv.org/abs/2511.21631)；DeepStack 层号见 [Qwen3-VL-8B-Instruct config.json](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/blob/main/config.json)；token 范围见 [preprocessor_config.json](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/blob/main/preprocessor_config.json)
- Meng et al. DeepStack: Deeply Stacking Visual Tokens is Surprisingly Simple and Effective for LMMs. NeurIPS 2024. [arXiv:2406.04334](https://arxiv.org/abs/2406.04334)
- Qwen Team. Qwen3.5: Accelerating Productivity with Native Multimodal Agents. Blog, 2026-02. [qwen.ai/blog?id=qwen3.5](https://qwen.ai/blog?id=qwen3.5)；模型卡 [Qwen3.5-397B-A17B](https://huggingface.co/Qwen/Qwen3.5-397B-A17B)；配置 [Qwen3.5-27B config.json](https://huggingface.co/Qwen/Qwen3.5-27B/blob/main/config.json)
- Qwen Team. Qwen3.5-Omni Technical Report. 2026. [arXiv:2604.15804](https://arxiv.org/abs/2604.15804)
- Huang et al. Revisiting Multimodal Positional Encoding in Vision-Language Models. 2025.
- Qwen Team. On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability. 2026. [arXiv:2608.30320](https://arxiv.org/abs/2608.30320)
- Qwen Team. Qwen3.8 模型卡与配置：[Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)、[Qwen3.8-27B config.json](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)
- Qwen Team. Qwen4. 2026-12-04. [GitHub](https://github.com/QwenLM/Qwen4)；模型卡 [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)；配置 [config.json](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json)、[preprocessor_config.json](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/preprocessor_config.json)、[video_preprocessor_config.json](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/video_preprocessor_config.json)
