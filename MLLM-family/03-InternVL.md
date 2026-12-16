---
tags:
  - mllm/family
  - mllm/internvl
aliases:
  - InternVL 1.5
  - InternVL 2.0
  - InternVL 2.5
  - InternVL3
  - InternVL3.5
family: InternVL
org: Shanghai AI Lab 等
years: 2023–2025
latest: InternVL3.5
encoder:
  - InternViT-6B
  - InternViT-300M
connector:
  - QLLaMA + MLP
  - 2×2 Merge + 2-layer MLP
  - ViR（Flash）
backbone:
  - Vicuna
  - InternLM 系列
  - Qwen2 / Qwen2.5
  - Phi-3 / Yi / Llama 3
  - Qwen3
  - GPT-OSS
fusion: Token Concatenation + Causal Self-Attention
posenc:
  - 1D RoPE
  - V2PE（InternVL3）
resolution:
  - Fixed resolution
  - Dynamic High Resolution
tokens_1024: 2560
posttrain:
  - SFT
  - MPO
  - GSPO
  - ViCO（Flash）
status: draft
updated: 2026-12-15
note: 高亮表示该版本重点引入或改进的内容，— 表示未重点涉及或缺少明确依据。

---
# InternVL 系列技术演进

[[#1 模型架构|模型架构]] · [[#2 训练范式|训练范式]] · [[#3 数据工程|数据工程]] · [[#4 核心能力|核心能力]] · [[#参考文献|文献]]

> [!summary] TL;DR
> InternVL 将视觉编码器扩展到 **InternViT-6B**，通过**图文对比与生成训练**逐步对齐视觉与语言。此后演进的主线是**如何在保留高分辨率图像细节的同时，控制视觉序列的长度与位置跨度**。InternVL 1.5 按图像长宽比动态切片，将每个图块的 1,024 个视觉 token 压缩到 256 个。InternVL3 用 V2PE 缩小相邻视觉 token 的位置间隔，InternVL3.5-Flash 则根据图块内容选择保留 256 或 64 个视觉 token。训练也从分阶段对齐转向纯文本与多模态数据联合预训练，并在指令微调后引入偏好优化与在线强化学习。

```mermaid
timeline
    title InternVL 版本线
    2023-12 : InternVL 1.0 : InternViT-6B + QLLaMA
    2024-04 : InternVL 1.5 : 448 tiling : pixel shuffle 1/4
    2024-07 : InternVL 2.0 : 多图与视频 : 按数据集配置 nmax
    2024-12 : InternVL 2.5 : 三层数据过滤 : progressive scaling
    2025-04 : InternVL3 : native multimodal pretraining : V2PE : MPO
    2025-08 : InternVL3.5 : Cascade RL : ViR : DvD
```

## 1 模型架构

> [!abstract] 模型架构的主线
> **跨模态连接器**：用固定数量的查询向量提取整图信息 → 合并相邻特征 → 按切片内容选择合并范围
> **视觉 token 分配**：单图按长宽比匹配网格，多图共享切片预算，视频每帧保留一个切片。
> **位置编码**：InternVL3 允许视觉 token 使用小于 1 的位置增量，减缓长序列中位置索引的增长。

InternVL 的对话模型采用**视觉编码器 → 连接器 → 语言模型**的串行结构。

| 模型           | 视觉编码器                        | 连接器                                  | 语言模型                                                                                     |
| ------------ | ---------------------------- | ------------------------------------ | ---------------------------------------------------------------------------------------- |
| InternVL 1.0 | InternViT-6B（48 层）           | QLLaMA-8B（96 个查询）+ MLP               | Vicuna-7B｜13B<br>InternLM-7B                                                             |
| InternVL 1.5 | ==InternViT-6B-448px（45 层）== | ==2×2 合并 + 两层 MLP==                  | InternLM2-20B-Chat                                                                       |
| InternVL 2.0 | ==InternViT-300M==｜6B        | 2×2 合并 + 两层 MLP                      | Qwen2-0.5B｜Phi-3-mini 3.8B<br>InternLM2-1.8B｜20B<br>InternLM2.5-7B<br>Yi-34B｜Llama 3-70B |
| InternVL 2.5 | InternViT-300M｜6B（V2.5）      | 2×2 合并 + 两层 MLP                      | InternLM2.5-1.8B｜7B｜20B<br>Qwen2.5-0.5B｜3B｜32B｜72B                                       |
| InternVL3    | InternViT-300M｜6B（V2.5）      | 2×2 合并 + 两层 MLP                      | Qwen2.5-0.5B｜1.5B｜7B｜14B｜32B｜72B<br>InternLM3-8B                                         |
| InternVL3.5  | InternViT-300M｜6B            | 2×2 合并 + 两层 MLP<br>Flash 版加入 ==ViR== | ==Qwen3-0.6B｜1.7B｜4B｜8B｜14B｜32B==<br>==MoE==：Qwen3-30B-A3B｜235B-A22B<br>GPT-OSS-20B      |

### 1.1 跨模态连接器

**固定查询。** InternVL 1.0 在 QLLaMA 中引入 96 个可学习的查询向量，通过交叉注意力从整张图中提取特征。对话模型 InternVL-Chat 再用 MLP 将这些特征映射到语言模型的词嵌入空间。

**2×2 特征合并。** InternVL 1.5 将图像切成若干个 448×448 的图块。每块按 14×14 像素划分为 32×32 个 patch。连接器把相邻四个位置的特征沿通道维拼接，再用两层 MLP 投影。设视觉特征维度为 $C$，语言模型的隐藏维度为 $d_{\text{LLM}}$，则每块的特征变化为
$$
\mathbb{R}^{32\times32\times C}\;\xrightarrow{\ \mathrm{concat}_{2\times2}\ }\;\mathbb{R}^{16\times16\times4C}\;\xrightarrow{\ \mathrm{MLP}_2\ }\;\mathbb{R}^{256\times d_{\text{LLM}}}
$$
每个视觉 token 对应原图块中的 28×28 像素。各版本报告分别使用 pixel shuffle 和 pixel unshuffle 描述这一步，均指将空间位置合并到通道维。

> [!question] 一页文档中的密集表格和大片留白，都需要保留 256 个视觉 token 吗？

**动态压缩（ViR）。** InternVL3.5-Flash 在标准的 2×2 合并之外增加 4×4 合并。路由器逐块决定保留多少细节，同一页文档可以同时使用两种压缩率。

| 合并范围 | 合并后的特征形状 | 每块视觉 token 数 | 保留比例 |
| --- | --- | --- | --- |
| 2×2 | $16×16×4C$ | 256 | 1/4 |
| 4×4 | $8×8×16C$ | 64 | 1/16 |

报告中 Flash 版的视觉 token 总数约减少一半。单张图能节省多少，取决于路由器分给两条分支的图块数量。

### 1.2 视觉 token 的分配

#### 1.2.1 固定分辨率与动态切片

> [!question] 如何用固定输入尺寸的视觉编码器读清一页竖版文档？
> 把整页直接缩放到正方形会改变版面比例，小字的笔画也容易在缩放时丢失。

**网格匹配。** InternViT 的输入从 224×224 提高到 448×448 后，单次编码仍只能处理固定尺寸的图像。InternVL 1.5 将整图匹配到由多个正方形图块组成的网格。设原图宽高为 $W,H$，网格有 $i$ 列、$j$ 行，训练时在 $1\le ij\le12$ 的候选中最小化 $|W/H-i/j|$。

**同一比例下的选择。** 多个网格同样接近原图比例时，优先考虑缩放后面积不超过原图两倍的较大网格。图像缩放到 $448i×448j$ 后切分。若切出多块，再附加一张 448×448 的整图缩略图，保留跨块的版面关系。

<p align="center">
  <img src="assets/InternVL/internvl15_dynamic_hr_compact.svg" alt="动态切片与整图缩略图" width="800">
</p>

**单图预算。** 设局部图块数为 $n=ij$，标准版的视觉 token 总数为
$$
T=256\left(n+\mathbf{1}[n>1]\right).
$$
以 1024×1024 图像为例，1×1、2×2、3×3 都保持正方形。3×3 网格对应 1344×1344，面积仍小于原图的两倍，因此选用 9 个局部图块。加上整图缩略图，共需 $10×256=2{,}560$ 个视觉 token。InternVL 1.5 训练时最多使用 12 个局部图块，测试时可扩展到 40 个，含缩略图分别为 3,328 和 10,496 个视觉 token。

#### 1.2.2 多图与视频的预算分配

**按输入类型分配。** InternVL 2.0 起，训练时根据数据集的分辨率和任务类型设置局部图块上限 $n_{\max}$。

| 输入类型 | 图块预算 | 分配方式 |
| --- | --- | --- |
| 低分辨率单图 | 6–12 | 根据长宽比和面积选择网格 |
| 高分辨率文档、信息图 | 24–36 | 增加局部图块，保留文字和图表细节 |
| 多图 | 每个样本 24–36 | 按图像数量均分，每张图至少一块 |
| 视频 | 每帧 1 块 | 每帧缩放到 448×448 |

**多图。** 将样本的局部图块预算除以图像数量，向下取整，作为每张图的上限。若结果小于 1，则每张图仍分配 1 块。例如，预算为 24 块的样本包含 4 张图，每张图最多分到 6 块。即使其中一张是密排文档，也不会自动获得更多额度。

**视频。** 标准版每帧使用 256 个视觉 token，32 帧和 64 帧分别占用 8,192 和 16,384 个位置。增加采样帧数可以覆盖更多时刻，单帧的空间分辨率保持不变。

### 1.3 位置编码与时空建模

> [!question] 保留全部视觉 token 时，能否让后续文本的位置索引增长得慢一些？

**可变视觉位置编码（V2PE）。** 常规一维 RoPE 为每个 token 的位置索引加 1。InternVL3 按模态设置位置增量，文本仍前进 1，视觉 token 则前进 $\delta$。
$$
p_i=p_{i-1}+\begin{cases}1, & x_i\in\mathcal{T}_{\text{text}}\\[2pt] \delta, & x_i\in\mathcal{T}_{\text{vis}}\end{cases}
$$
同一张图内的增量保持一致。训练时每张图从 $\{1,1/2,1/4,\ldots,1/256\}$ 中随机选取增量，推理时可根据序列长度调整。取 $\delta=1$ 时恢复常规编号。InternVL3 报告中其余实验采用这一设置，InternVL3.5 报告未说明是否沿用 V2PE。

<p align="center">
  <img src="assets/InternVL/internvl3_v2pe_compact.svg" alt="相同的六个视觉 token 在两种位置增量下的分布" width="800">
</p>

---
> [!tip] 模型架构设计启示
> - **切片与压缩**：切片数量决定视觉编码器处理多少图块，合并范围决定每块向语言模型传递多少特征。ViR 在视觉编码之后才选择压缩率。
> - **序列长度与位置跨度**：2,560 个视觉 token 在 $\delta=1/4$ 时只推进 640 个位置单位，注意力仍需处理 2,560 个视觉 token。

## 2 训练范式

> [!abstract] 训练范式的主线
> **预训练**：图文对比与生成对齐 → 分阶段训练连接器和视觉编码器 → 纯文本与多模态数据联合预训练
> **后训练**：指令微调 → 离线偏好优化 → 离线偏好优化与在线强化学习串联

| 模型           | Pre-training                   | Post-training                                          |
| ------------ | ------------------------------ | ------------------------------------------------------ |
| InternVL 1.0 | 图文对比 → 生成对齐                    | 冻结语言模型，微调 MLP 或同时微调 QLLaMA                             |
| InternVL 1.5 | 联合训练 ViT 与 MLP                 | ==全参数 SFT==                                            |
| InternVL 2.0 | ==MLP warm-up==                | 全参数 SFT                                                |
| InternVL 2.5 | MLP warm-up → ==可选的 ViT 增量训练== | 全参数 SFT                                                |
| InternVL3    | ==全参数联合预训练==（约 200B tokens）    | SFT → ==MPO==                                          |
| InternVL3.5  | 全参数联合预训练（约 250B tokens）        | SFT → ==Cascade RL（MPO → GSPO）==<br>Flash 版追加 ==ViCO== |

### 2.1 Pre-training

#### 2.1.1 视觉语言对齐

**渐进式对齐。** InternVL 1.0 先在清洗后的 4.98B 图文对上联合训练随机初始化的 InternViT-6B 和基于 LLaMA-7B 的文本编码器，用对称交叉熵拉近配对图文的表示。随后冻结两侧的主干参数，在 1.03B 图文对上训练新增的查询向量和交叉注意力层，联合优化图文对比、图文匹配与图像条件下的文本生成。

**连接器 warm-up。** InternVL 1.5 在预训练时同时更新 ViT 和 MLP，使视觉编码器适应动态切片。InternVL 2.0 将这一阶段缩减为只训练 MLP，等到指令微调时再解冻视觉编码器和语言模型。

#### 2.1.2 视觉编码器的跨模型复用

> [!question] 换用更大的语言模型时，视觉编码器也需要重新训练吗？

**视觉蒸馏。** InternVL 2.0 为 1B–8B 模型引入 InternViT-300M。该编码器以 CLIP-ViT-Large-336px 初始化，通过余弦相似度损失学习 InternViT-6B 的特征，再接入语言模型，在动态分辨率下通过下一词元预测继续训练。

**渐进式扩展（Progressive Scaling）。** InternVL 2.5 先让视觉编码器与较小的语言模型联合训练，再将其接入更大的语言模型。只有 8B 和 26B 配置执行视觉增量训练，其他配置可复用训练好的编码器，跳过 Stage 1.5。

| 阶段 | 更新参数 | 学习率 | 上下文长度 |
| --- | --- | --- | --- |
| Stage 1 连接器 warm-up | MLP | 2e-4 | 16K |
| Stage 1.5 视觉增量训练（可选） | ViT、MLP | 1e-5 | 16K |
| Stage 2 指令微调 | 全部参数 | 8B 及以下 4e-5<br>26B 及以上 2e-5 | 16K |

<p align="center">
  <img src="assets/InternVL/internvl25_progressive_scaling_compact.svg" alt="InternVL 2.5 的训练阶段与视觉编码器复用" width="800">
</p>

#### 2.1.3 多模态联合训练

**联合预训练。** InternVL3 从已有的视觉编码器和基础语言模型权重出发，取消单独的 MLP warm-up。纯文本与多模态样本从训练开始就共同更新全部参数，模型利用图像和上文预测下一个 token，只在文本位置计算预测损失。

**回答长度与损失权重。** InternVL3 沿用 InternVL 2.5 的平方根加权方法。若一个样本有 $N$ 个参与损失计算的 token，每个有效 token 的权重为 $w_i=N^{-1/2}$，再在批次内归一化。

例如，两个回答分别有 100 和 400 个有效 token。按 token 平均时，长回答的总权重是短回答的 4 倍。按样本平均时两者相同。平方根加权将这一比例调整为 2 倍。

**训练规模。** InternVL3 的 200B tokens 中，纯文本占 50B，多模态占 150B。InternVL3.5 扩展到约 116M 个样本、250B tokens，纯文本与多模态的比例约为 1∶2.5。两代模型的预训练序列长度上限均为 32K。

### 2.2 Post-training

#### 2.2.1 监督微调（SFT）

**参数更新范围。** InternVL 1.0 在渐进式对齐的第三阶段接入对话模型，保持语言模型冻结。InternVL 1.5 解冻全部 26B 参数，上下文长度为 4,096。InternVL 2.0 和 2.5 延续全参数微调，并将多图和视频纳入指令训练。

**指令覆盖。** InternVL3 加入工具调用、三维场景、长上下文与多模态推理。InternVL3.5 进一步加入显式思考过程、具身任务和 SVG 理解与生成，SFT 训练量约为 130B tokens。

#### 2.2.2 偏好优化与强化学习

**混合偏好优化（MPO）。** 监督微调时模型根据标准答案的前缀预测下一个 token，推理时却要接着自己生成的内容作答。为缓解这种差异，InternVL3 用 8B、38B 和 78B 的 SFT 模型生成候选回答，构造约 300K 对偏好样本。MPO 将三项损失加权求和。DPO 损失衡量两个回答的相对偏好，BCO 损失评估单个回答的质量，生成损失让模型学习如何生成优选回答。

**级联强化学习（Cascade RL）。** InternVL3.5 先用约 200K 对偏好样本做离线 MPO，多个模型可共享预先生成的回答。随后在约 70K 道题上进行在线 GSPO，由当前策略生成新回答。GSPO 用同一道题下多条回答的奖励均值和标准差对奖励进行标准化，得到每条回答的相对优势。更新策略时，先计算新旧策略对各个 token 的概率比，再取这些比值的几何平均，得到整条回答的重要性比，并在序列层面进行裁剪。该阶段不额外施加参考模型约束。

**推理时扩展。** InternVL 2.5 对多条思维链的结果做多数投票。InternVL3 改用 VisualPRM-8B 为每一步打分，按平均分从多个候选解中选优（Best-of-N）。InternVL3.5 在推理类评测中结合单条解答的深入思考和多条候选解的并行筛选，评分模型更新为 VisualPRM-v1.1。

#### 2.2.3 视觉压缩训练（ViCO）

> [!question] 如何判断一个图块从 256 个视觉 token 压缩到 64 个后，会不会影响回答？

**一致性训练。** InternVL3.5-Flash 在级联强化学习后追加约 30B tokens 的训练。冻结的参考模型始终保留 1/4 的视觉 token。待训练模型为每张图随机选择 1/4 或 1/16 的保留比例，图内所有图块使用同一比例。训练时使用 SFT 数据，最小化参考模型与待训练模型输出分布之间的 KL 散度。

**路由器训练。** 从 OCR 和视觉问答数据中选取视觉信息丰富的样本。对第 $i$ 个图块，用 $L_i(1/16)$ 和 $L_i(1/4)$ 表示两种保留比例下的一致性损失。以滑动窗口内历史损失比的第 $k$ 分位数作为动态阈值 $\tau$，根据损失比生成路由标签。

$$
r_i=\frac{L_i(1/16)}{L_i(1/4)},\qquad y_i^{\text{router}}=\mathbf{1}\,[r_i\ge\tau].
$$

当 $r_i\ge\tau$ 时，更强的压缩会带来较大的相对损失，图块保留 256 个 token，否则保留 64 个。此时冻结 ViT、MLP 和语言模型，仅用二分类交叉熵训练路由器。

<p align="center">
  <img src="assets/InternVL/internvl35_vir_vico_compact.svg" alt="ViR 逐块路由与 ViCO 两阶段训练" width="800">
</p>

---
> [!tip] 训练范式启示
> - **跨规模复用**：InternVL 2.5 将视觉增量训练设为可选阶段，更换语言模型时仍需训练连接器。
> - **偏好数据的复用**：离线 MPO 可以共享候选回答，在线 GSPO 则用当前策略重新采样。两阶段对采样成本和数据时效性的要求不同。
> - **压缩率选择**：ViCO 先训练模型适应两种压缩率，再根据回答分布的变化训练路由器。

## 3 数据工程

> [!abstract] 数据工程的主线
> **数据覆盖**：网页图文对 → 中英文 OCR 与文档 → 多图、视频与长上下文 → 工具交互与推理过程
> **数据构造**：网页清洗 → 自动标注与翻译 → 分类型质量过滤 → 推理过程审核与题目难度筛选

| 模型 | 数据规模 | 数据构成 | 关键数据工程方法 |
| --- | --- | --- | --- |
| InternVL 1.0 | 4.98B 图文对<br>约 4M SFT 样本 | 网页图文对、多语言描述与指令 | 从 6.03B 图文对中过滤低质量样本，引入 LAION-multi 和 Wukong |
| InternVL 1.5 | 5.1M SFT 样本 | 图像描述、检测、中英文 OCR | 用 ==PaddleOCR 自动标注== Wukong 中文图像与 LAION-COCO 英文图像，将英文指令译为中文 |
| InternVL 2.0 | 7.3M SFT 样本 | ==多图与视频==、文档、图表 | 按数据集设置切片上限，结合序列长度打包样本 |
| InternVL 2.5 | 16.3M SFT 样本 | 文档、图表、医疗、图形界面 | ==分类型过滤==，设置重复采样因子 $r\in(0,4]$，随机施加质量参数为 75–100 的 JPEG 压缩 |
| InternVL3 | 21.7M SFT 样本<br>约 300K 偏好对 | 工具调用、三维场景、长上下文、科学图表 | ==多个规模的模型生成候选回答==，按 MMPR v1.2 流程构造偏好对 |
| InternVL3.5 | 56M SFT 样本<br>约 200K 偏好对、70K 在线训练题 | 思考过程、具身任务、SVG | ==审核推理过程==，按历史正确率筛选在线训练题 |

---
> [!tip] 数据工程启示
> - **区分训练阶段**：InternVL 1.5 的预训练数据中，图像描述占 53.9%，检测占 5.2%，大规模 OCR 和小型 OCR 数据集分别占 32.0% 和 8.9%。表中的 5.1M 是指令微调样本数。
> - **按模态过滤**：InternVL 2.5 对纯文本使用语言模型质量评分、重复检测和启发式规则。多模态样本仅使用后两项，避免仅凭文字判断图文回答的质量。
> - **样本打包**：同时限制序列长度和图块数。不同样本之间隔离注意力，位置索引各自从头计算。
> - **推理数据筛选**：InternVL3.5 检查思考过程的事实正确性、清晰度、冗余和格式。在线训练选用历史正确率在 20%–80% 之间的题目，使同一组回答更容易出现奖励差异。

## 4 核心能力

> [!abstract] 能力演进的主线
> **感知与交互**：中英文文字识别与区域定位 → 多图和视频理解 → 三维空间推理与图形界面操作
> **视觉推理**：多条解答投票 → 逐步评分选优 → 深入思考与并行采样结合

| 模型 | 细粒度感知 | 多图理解 | 视频理解 | 空间理解与定位 | 视觉推理与工具使用 |
| --- | --- | --- | --- | --- | --- |
| InternVL 1.5 | 中英文 OCR、文档与图表理解 | 零样本多图对话 | — | 边界框定位与指代理解 | 图像问答 |
| InternVL 2.0 | 文档与图表理解 | ==多图对话== | ==视频问答== | — | — |
| InternVL 2.5 | ==部分遮挡文本恢复== | 多图理解 | 测试时最多 64 帧 | — | ==思维链与多数投票== |
| InternVL3 | 文档与图表理解 | 长上下文多图输入 | 长上下文视频输入 | ==三维场景与空间推理== | ==工具调用、图形界面操作与解答选优== |
| InternVL3.5 | ==SVG 理解与生成== | — | — | 具身任务 | ==深入思考与并行选优== |

---
> [!warning] 能力边界
> - **遮挡文本恢复**：InternVL 2.5 的指令数据含约 22K 个 VCR 样本。报告将该任务的提升主要归因于指令遵循，单凭这一结果难以判断通用 OCR 的提升幅度。
> - **视频细节**：每帧缩放到 448×448 后，增加帧数能提高时间采样密度，无法恢复缩放时丢失的笔画。
> - **推理评测**：多数投票和 Best-of-N 都需要生成多个候选答案。比较版本时，应同时核对采样次数、思考模式和评分模型。

---
## 参考文献

- Chen et al. InternVL: Scaling up Vision Foundation Models and Aligning for Generic Visual-Linguistic Tasks. CVPR 2024. [arXiv:2312.14238](https://arxiv.org/abs/2312.14238)
- Chen et al. How Far Are We to GPT-4V? Closing the Gap to Commercial Multimodal Models with Open-Source Suites（InternVL 1.5）. 2024. [arXiv:2404.16821](https://arxiv.org/abs/2404.16821)
- InternVL Team. InternVL2: Better than the Best（blog）. 2024-07-04. [internvl.github.io/blog/2024-07-02-InternVL-2.0](https://internvl.github.io/blog/2024-07-02-InternVL-2.0/)
- Chen et al. Expanding Performance Boundaries of Open-Source Multimodal Models with Model, Data, and Test-Time Scaling（InternVL 2.5）. 2024. [arXiv:2412.05271](https://arxiv.org/abs/2412.05271)
- Wang et al. Improving the Reasoning Ability of Multimodal Large Language Models via Mixed Preference Optimization（MPO）. 2024. [arXiv:2411.10442](https://arxiv.org/abs/2411.10442)
- Zhu et al. InternVL3: Exploring Advanced Training and Test-Time Recipes for Open-Source Multimodal Models. 2025. [arXiv:2504.10479](https://arxiv.org/abs/2504.10479)
- Wang et al. InternVL3.5: Advancing Open-Source Multimodal Models in Versatility, Reasoning, and Efficiency. 2025. [arXiv:2508.18265](https://arxiv.org/abs/2508.18265)
- Ge et al. V2PE: Improving Multimodal Long-Context Capability of Vision-Language Models with Variable Visual Position Encoding. ICCV 2025. [arXiv:2412.09616](https://arxiv.org/abs/2412.09616)
