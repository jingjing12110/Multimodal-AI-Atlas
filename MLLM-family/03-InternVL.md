---
tags:
  - mllm/family
  - mllm/internvl
aliases:
  - InternVL 2.5
  - InternVL3
  - InternVL3.5
family: InternVL
org: Shanghai AI Lab 等
years: 2023–2025
status: draft
updated: 2026-12-14
latest: InternVL3.5
encoder: InternViT-300M / InternViT-6B，dynamic 448 tiling
connector: pixel shuffle / unshuffle（1/4）+ 2 层 MLP；Flash 版 ViR 在 1/4 与 1/16 间路由
posenc: V2PE（InternVL3；3.5 报告未述，视觉 token 位置增量 δ < 1）
backbone: Qwen3 / GPT-OSS，MoE 最大 241B-A28B
tokens_1024: 2560
fusion: joint native pretraining（LLM 仍由预训练权重初始化）
posttrain: SFT → Cascade RL（MPO → GSPO）；Flash 加 ViCO
note: 表格中 ==高亮== 表示相对上一版新增的能力。
---
# InternVL 系列技术演进

> [!summary] TL;DR
> InternVL 1.5 以 448 tiling 与 2×2 unshuffle 定义高分辨率视觉前端，此前的 1.0 已把 ViT 扩至 6B，是当时开源 MLLM 中规模最大的视觉基础模型。此后的演进围绕 visual token 的数量、位置与部署：预算分配由全数据集统一上限转为按数据类型与分辨率配置；压缩率由固定 1/4 转为 3.5-Flash 的 ViR 逐 tile 路由，在 1/4 与 1/16 间二选一，visual token 减半；3.0 的 V2PE 以 $\delta<1$ 的位置增量放缓长输入的位置索引增长；DvD 将 ViT 与 MLP 分离到独立的 vision server，以异步流水线使视觉处理与 LLM 的 prefill、decode 重叠。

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

InternVL 系列均由 vision encoder、connector 与 LLM decoder 构成。1.0 面向对比与生成任务：connector 为 8B 的 QLLaMA，对话模型 InternVL-Chat 在 QLLaMA 之后经 MLP 接入 LLM。1.5 起主线为对话模型，结构固定为 InternViT、2 层 MLP projector 与预训练 LLM，2.0 至 3.5 沿用。视觉模块的改动分三处：dynamic high-resolution tiling 作用于预处理与 encoder，pixel unshuffle 与 ViR 作用于 connector，V2PE 作用于 LLM 的位置编码。

| Model | Vision Encoder | Connector | LLM decoder | 位置编码 |
| --- | --- | --- | --- | --- |
| InternVL 1.0 | InternViT-6B，fixed 224（48 层，宽 3200，5.9B） | QLLaMA 8B（96 query + cross-attention） | Vicuna / InternLM（经 MLP 连接） | 1D RoPE |
| InternVL 1.5 | ==InternViT-6B-448px-V1.5（45 层，5.5B），dynamic 448 tiling，训练时 1–12 tile== | ==pixel shuffle / unshuffle 1/4 + 2 层 MLP（1,024 → 256）== | ==InternLM2-20B chat== | 1D RoPE |
| InternVL 2.0 / 2.5 | ==InternViT-300M（24 层，1,024）用于 1B–8B，InternViT-6B 用于 26B 以上；加入多图与视频预处理== | 同上 | ==2.0：Qwen2-0.5B、InternLM2-1.8B/20B、Phi-3-mini、InternLM2.5-7B、Nous-Hermes-2-Yi-34B、Hermes-2-Theta-Llama3-70B，0.9B–76B；2.5：统一为 InternLM2.5 与 Qwen2.5 两系，0.9B–78B== | 1D RoPE |
| InternVL3 | InternViT-300M-448px-V2.5 / InternViT-6B-448px-V2.5 | 同上 | ==Qwen2.5、InternLM3，由 base 模型初始化== | ==V2PE== |
| InternVL3.5 | 300M 用于 1B–30B-A3B，6B 用于 38B 与 241B-A28B | ==Flash 版 ViR：每 tile 在 256 与 64 token 间路由== | ==Qwen3-0.6B 至 235B-A22B，另有 GPT-OSS-20B（20B-A4B）；MoE 最大 241B-A28B 基于 Qwen3-235B-A22B== | 报告未述 |

<p align="center">
  <img src="assets/InternVL/internvl15_arch.svg" alt="internvl15 arch" width="750">
</p>

### 1.1 Dynamic high-resolution tiling

> **Motivation（基线：InternVL 1.0 的 fixed 224 输入）**
> InternViT-6B 在 224×224 上以 CLIP 对比损失预训练。在固定低分辨率图文对上训练的 vision encoder，处理高分辨率图像与文档图像时性能下降；将输入统一缩放为方形又会改变长宽比，小字号文本与版面结构随之损失。InternViT-6B-448px-V1.0 将输入提高到 448×448 并保持固定，V1.2 沿用 fixed 448。

**InternVL 1.5：dynamic aspect ratio matching。** InternViT-6B-448px-V1.2 相对 224px 版本有两处调整。倒数第四层的特征对多模态任务最优，因此去掉最后 3 层，深度由 48 降为 45。输入分辨率由 224 提高到 448。V1.5 将训练分辨率由 fixed 448 改为 dynamic 448，预处理由四条规则确定：

| 步骤 | 规则 |
| --- | --- |
| 长宽比匹配 | 1 至 12 个 tile 构成 35 种候选比例 $\mathcal{R}=\{(i,j):\ 1\le i,j\le n,\ n_{\min}\le ij\le n_{\max}\}$，取与输入长宽比差值绝对值最小的候选 $(i,j)$ |
| 平局判据 | 多个候选差值相同时（如 1:1 与 2:2），取输出面积不超过原图 2 倍的候选，避免低分辨率图像被过度放大；候选中 tile 数最大者胜出 |
| 切分与 thumbnail | 图像缩放至匹配分辨率后切分为 448×448 tile。$n_{\text{tile}}>1$ 时附加 448×448 thumbnail，提供全局视图 |
| token 预算 | 每 tile 经 pixel unshuffle 压缩为 256 token，$T=256\,(n_{\text{tile}}+\mathbf{1}[n_{\text{tile}}>1])$ |

> 注：1.5 与 2.5 报告对平局只给出“取输出面积不超过原图 2 倍者”这一约束，未说明多者如何择一；“tile 数最大者胜出”据官方 `find_closest_aspect_ratio` 实现补入。TODO(source)
>
> 记号约定：$(i,j)$ 中 $i$ 为列数、$j$ 为行数，$(2,3)$ 即 2 列 3 行的竖版网格。报告未定义下标方向，此处依官方 `dynamic_preprocess` 中 `ratio[0]` 对应宽、`ratio[1]` 对应高确定。TODO(source)

训练时 1 至 12 个 tile 对应 256 至 3,328 个 visual token（含 thumbnail），测试时可扩展至 40 个 tile（约 4K 分辨率），加 thumbnail 共 41 个 tile，合计 10,496 个 token。以 1024×1024 单图为例，1:1、2:2、3:3 与输入长宽比的差值相同，三者输出面积 448²、4×448²、9×448² 均不超过输入的 2 倍，按 tile 数最大者取 3×3。加 thumbnail 共 10 个 tile，合计 2,560 个 visual token，frontmatter 的 `tokens_1024` 取此值。

**InternVL 2.0 / 2.5：nmax 按数据集配置。** 2.0 起主线 1B–8B 改用 InternViT-300M（0.3B，24 层，hidden 1,024，16 head，标准 LayerNorm 无 QK-Norm），以 CLIP-ViT-Large-336px 初始化，由 InternViT-6B-448px-V1.5 以 cosine 蒸馏损失训练。随后接入 LLM，以 dynamic 448 与 NTP 损失继续训练，提取 vision encoder 发布为 InternViT-300M-448px；2.5 在其上以 NTP 增量预训练得到 V2.5。1.5 对所有数据集统一取 $n_{\max}=12$，2.0 起按数据类型与分辨率配置：低分辨率图像 6 至 12，多图、高分辨率文档与信息图 24 至 36，视频帧固定为 1。多图样本按图像数量均分 tile 预算，每张图至少分得 1 个 tile：
$$n_{\max,i}=\max\left(1,\left\lfloor \frac{n_{\max}}{N_{\text{image}}}\right\rfloor\right)$$
其中 $N_{\text{image}}$ 为该样本内的图像数，预算在各图间等分，与各图面积无关。

视频将每帧缩放至 448×448，32 或 64 帧对应 8,192 或 16,384 个 visual token。训练时按序列长度上限与 tile 数上限打包样本，attention 不跨样本，各样本的位置索引独立维护。

**InternVL3 / 3.5：预处理不变。** 3.0 与 3.5 沿用同一 tiling，3.5 的 ViR 只改变每个 tile 送入 LLM 前的 token 数。

> 遗留局限：visual token 数随 tile 数线性增长，thumbnail 额外引入 256 个 token。

<p align="center">
  <img src="assets/InternVL/internvl15_dynamic_hr.svg" alt="internvl15 dynamic hr" width="800">
</p>

### 1.2 Pixel unshuffle 与 ViR

> **Motivation（基线：InternVL 1.0 的 QLLaMA）**
> 1.0 以 8B 的 QLLaMA 作为视觉与语言之间的中间层，用 96 个可学习 query 将每张图压缩为固定数量的 visual token。tiling 使单图 patch 数随分辨率与 tile 数增长，测试阶段 40 个 tile 对应 40,960 个 14×14 patch，逐 tile 送入 LLM 前需按固定比率压缩。

**InternVL 1.5：pixel unshuffle 1/4。** 448×448 tile 在 patch 14 下产生 32×32 = 1,024 个 token，特征图形状为 32×32×C。2×2 相邻的 4 个 token 在通道维拼接，token 数降为 1/4，通道数升为 4 倍，再经 2 层 MLP 投影至 LLM 的 hidden 维度：
$$\mathbb{R}^{32\times32\times C}\;\xrightarrow{\ \mathrm{concat}_{2\times2}\ }\;\mathbb{R}^{16\times16\times4C}\;\xrightarrow{\ \mathrm{MLP}_2\ }\;\mathbb{R}^{256\times d_{\text{LLM}}}$$
1.5 与 3.5 报告称该操作为 pixel shuffle，2.5 与 3.0 称 pixel unshuffle，两组指同一操作。合并后每个 visual token 覆盖 28×28 像素。

**InternVL 2.0 至 3.5 标准版：结构不变。** 2.5 的 projector 为随机初始化的 2 层 MLP，压缩比与 1.5 相同，3.0 与 3.5 沿用。

**InternVL3.5-Flash：ViR 按 tile 的语义丰富度选择压缩率。** 在 1/4 之外增加 1/16 的 pixel unshuffle 分支（8×8×16C → 64 token），由二分类 router 为每个 tile 选择 256 或 64 个 token。ViR 使 visual token 总数减少 50%，性能达到标准版的近 100%。ViCO 分两步训练：

1. Consistency training：冻结的 reference model 固定以 $\xi=1/4$ 推理，policy 对同一图像的全部 tile 统一采用随机抽取的 $\xi\in\{1/4,1/16\}$，最小化两者输出分布的 KL 散度：
$$\mathcal{L}_{\text{ViCO}}=\mathbb{E}_{\xi\sim\mathcal{R}}\Big[\frac{1}{N}\sum_{i=1}^{N}\mathrm{KL}\big(\pi_{\theta_{\text{ref}}}(y_i\mid y_{<i},I)\,\big\|\,\pi_{\theta}(y_i\mid y_{<i},I_\xi)\big)\Big]$$
2. Router training：对每个 tile 计算两种压缩率下的损失比 $r_i$，以滑动窗口内历史 $r_i$ 的 $k$ 分位数为动态阈值 $\tau$ 生成二分类标签（$r_i\ge\tau$ 判为需要保留高分辨率，走 1/4；否则走 1/16），以交叉熵训练，窗口内正负样本保持均衡。该阶段冻结 ViT、MLP 与 LLM，仅训练 router：
$$r_i=\frac{\mathcal{L}_{\text{ViCO}}(y_i\mid I_{1/16})}{\mathcal{L}_{\text{ViCO}}(y_i\mid I_{1/4})},\qquad y_i^{\text{router}}=\mathbf{1}\,[\,r_i\ge\tau\,]$$
Consistency 阶段使用 SFT 数据，router 阶段使用富含视觉信息的 OCR 与 VQA 子集。

<p align="center">
  <img src="assets/InternVL/internvl35_vir_vico.svg" alt="internvl35 vir vico" width="900">
</p>

**InternVL3.5：DvD 分离部署。** ViT 与 MLP（Flash 版含 ViR）部署于 vision server，LLM 部署于 language server。视觉特征以 BF16 经 TCP 单向传输，可选 RDMA。视觉处理、特征传输与语言处理构成异步三段流水线，ViT 计算与 LLM 的 prefill、decode 重叠执行。DvD 单独带来最高 2.01 倍推理加速，叠加 ViR 后达 4.05 倍。

<p align="center">
  <img src="assets/InternVL/internvl35_dvd.png" alt="internvl35 dvd" width="860">
</p>

> 遗留局限：标准版的压缩率固定为 1/4，不随内容变化，ViR 仅在 Flash 版本中提供。

### 1.3 位置编码：V2PE

> **Motivation（基线：InternVL 1.0 至 2.5 的 1D RoPE）**
> 1D RoPE 对每个 token 的位置索引统一加 1，与模态无关。高分辨率图像、多图与长视频使 visual token 占据较长的位置区间，位置索引随序列长度线性增长，长多模态输入易超出训练阶段的位置窗口。

**InternVL3：V2PE。** 位置索引按 token 模态递归累加：
$$p_i=p_{i-1}+\begin{cases}1, & x_i\in\mathcal{T}_{\text{text}}\\[2pt] \delta, & x_i\in\mathcal{T}_{\text{vis}}\end{cases}$$
同一图像内 $\delta$ 保持常数，以保留图内相对位置。训练时每张图从 $\delta\in\{1,\tfrac{1}{2},\tfrac{1}{4},\dots,\tfrac{1}{256}\}$ 随机采样，推理时按输入序列长度选择，$\delta=1$ 时退化为常规位置编码。该报告其余实验均固定 $\delta=1$。

<p align="center">
  <img src="assets/InternVL/internvl3_v2pe.svg" alt="internvl3 v2pe" width="820">
</p>

## 2 训练范式

InternVL 的训练分为 pre-training 与 post-training 两部分。1.0 采用三阶段 progressive alignment，依次为对比训练、生成训练与 SFT。1.5 简化为 ViT 与 MLP 预训练加全参数微调两阶段；2.0 把第一段改为只训练 MLP 的 warmup，第二阶段解冻全部参数；2.5 在两者之间加入可选的 ViT 增量学习（Stage 1.5），并形式化为 progressive scaling。3.0 起预训练改为单阶段的 native multimodal pretraining，post-training 在 SFT 之后分别加入 MPO（3.0）与 Cascade RL（3.5）。

| Model | 融合方式 | Pre-training | Post-training |
| --- | --- | --- | --- |
| InternVL 1.0 | late adapter（QLLaMA 桥接） | 3 阶段：对比训练 → 生成训练（冻结 ViT 与 QLLaMA）→ 经 MLP 接入 LLM 执行 SFT | 即第三阶段（见注） |
| InternVL 1.5 | late adapter | ==2 阶段：ViT + MLP → 全参数（26B，context 4096）== | 第二阶段即 SFT，无偏好优化 |
| InternVL 2.0 | late adapter | ==2 阶段：MLP warmup → 全参数 instruction tuning== | 无偏好优化 |
| InternVL 2.5 | late adapter | ==3 阶段：MLP warmup → 可选 ViT 增量学习（Stage 1.5）→ 全参数 instruction tuning；progressive scaling 跨 LLM 规模复用 ViT== | ==无偏好优化，将 preference optimization 列为后续工作== |
| InternVL3 | ==joint native pretraining（LLM 仍由预训练 base 初始化）== | ==单阶段：纯文本与多模态联合训练，全参数，约 200B token== | ==SFT → MPO（约 300K 偏好样本）；test-time 采用 VisualPRM-8B 执行 Best-of-N== |
| InternVL3.5 | 同上 | ==约 250B token（116M 样本），序列 32K== | ==SFT（约 130B token）→ Cascade RL（MPO → GSPO）；Flash 另行训练 ViCO 阶段（约 30B token）== |

> 注：InternVL 1.0 的 SFT 是 progressive alignment 的第三阶段，且冻结 LLM、只训练 MLP（或 MLP 与 QLLaMA），故只在 Pre-training 列记录。


### 2.1 Pre-training

**InternVL 1.0：progressive alignment。** 三个阶段由大规模噪声数据过渡到高质量数据，可训练范围逐阶段缩小：

| 阶段 | 可训练参数 | 数据 | 损失 |
| --- | --- | --- | --- |
| 对比训练 | InternViT-6B（随机初始化）与 LLaMA-7B 文本编码器，全参数 | 6.03B 图文对，清洗后 4.98B | CLIP 对称交叉熵 |
| 生成训练 | 新增 96 个 query 与 cross-attention（约 1B），ViT 与 QLLaMA 冻结 | 1.03B 图文对 | $\mathcal{L}_{\text{ITC}}+\mathcal{L}_{\text{ITM}}+\mathcal{L}_{\text{ITG}}$（BLIP-2） |
| SFT | MLP，或 MLP 与 QLLaMA，LLM 冻结 | 约 4M 指令样本 | 指令微调 |

**InternVL 1.5：ViT 与 MLP 预训练，随后全参数微调。** Stage 1 仅训练 InternViT-6B 与 MLP；Stage 2 解冻全部 26B 参数，采用 LLaVA-1.5 的回答格式，两个阶段的 context 长度均为 4,096。所用 InternViT 经历两轮增量预训练：V1.2 在 InternVL 1.2 阶段完成，去掉末三层、分辨率由 224 提到 448，与 Nous-Hermes-2-Yi-34B 联合训练；V1.5 在 V1.2 权重上继续训练，分辨率由 fixed 448 改为 dynamic 448，并扩大数据规模与多样性。1.5 报告指出，这一代 LLM 已由 Nous-Hermes-2-Yi-34B 换为 InternLM2-20B，而 InternViT 保持良好兼容性，说明视觉特征不紧绑于特定 LLM。

**InternVL 2.0：MLP warmup 后接全参数微调。** 2.0 把第一段改为只训练 MLP 的 warmup：Stage 1 冻结 ViT 与 LLM，只训练 MLP；Stage 2 解冻全部参数，在指令数据上微调，ViT 从这一阶段起参与训练。

**InternVL 2.5：progressive scaling。** 2.5 在 2.0 的两阶段之间插入可选的 Stage 1.5（ViT 增量学习），配置如下：

| 阶段 | 可训练 | 学习率 | context |
| --- | --- | --- | --- |
| Stage 1，MLP warmup | MLP | 2e-4 | 16,384 |
| Stage 1.5，ViT 增量学习（可选） | ViT 与 MLP | 1e-5 | 16,384 |
| Stage 2，全参数 instruction tuning | 全部 | 2e-5（26B 及以上）/ 4e-5（8B 及以下） | 16,384 |

动态分辨率自 Stage 1 启用。Stage 1.5 采用较低学习率以缓解灾难性遗忘。其依据是 ViT 与较小 LLM 联合训练得到的视觉特征同样适用于更大的 LLM：ViT 只需训练一次，之后可接入不同规模的 LLM，更换 LLM 时可跳过该阶段，因此 Stage 1.5 可选，仅 8B 与 26B 配置执行。损失采用 square averaging 重加权：
$$\mathcal{L}=\sum_i \tilde w_i L_i,\qquad \tilde w_i=\frac{w_i}{\sum_j w_j},\qquad w_i=N^{-1/2}$$
其中 $N$ 为样本内参与损失的 token 数。token averaging（$w_i\propto N^{0}$）使梯度偏向长回答，sample averaging（$w_i\propto N^{-1}$）偏向短回答，$N^{-1/2}$ 介于两者之间。训练同时施加质量 75 至 100 的随机 JPEG 压缩。78B 模型的累计训练量约为 120B token。

<p align="center">
  <img src="assets/InternVL/internvl25_progressive_scaling.svg" alt="internvl25 progressive scaling" width="900">
</p>

**InternVL3：native multimodal pretraining。** 取消 MLP warmup 与分阶段对齐，纯文本与多模态数据在同一预训练阶段联合优化，全部参数同时更新。损失仅作用于 text token：
$$\mathcal{L}_{\text{text-only}}(\theta)=-\sum_{i=2}^{L}\mathbf{1}\,[x_i\in\text{Text}]\ w_i\log p_\theta(x_i\mid x_{<i})$$
$w_i$ 沿用 square averaging。训练量约 200B token，其中纯文本 50B、多模态 150B（1 : 3），序列长度最高 32K。ViT 与 LLM 由预训练 base 模型初始化，而非从零训练。

**InternVL3.5：流程不变，规模扩大。** 116M 样本约 250B token，文本与多模态约 1 : 2.5，序列长度 32K，损失函数与随机 JPEG 压缩沿用 2.5。

### 2.2 Post-training

**InternVL 1.5 / 2.0 / 2.5：全参数指令微调是训练的最后阶段。** 2.5 的 Stage 2 对全部参数使用同一学习率，以数据质量控制为重点。LLM 可训练后，少量重复样本即可导致重复输出或 CoT 循环，因此 SFT 数据先经过滤管线。2.5 将 preference optimization 列为后续工作。

**InternVL3：SFT → MPO。** SFT 使用 21.7M 样本，在 2.5 的 SFT 数据基础上新增 tool usage、3D 场景、GUI 操作、长上下文、视频、科学图表、创意写作与多模态推理。MPO 按 MMPR v1.2 管线构造约 300K 偏好样本对，由 InternVL3-8B、38B、78B 的 SFT 模型生成 rollout。损失为三项加权和：
$$\mathcal{L}_{\text{MPO}}=w_p\mathcal{L}_p+w_q\mathcal{L}_q+w_g\mathcal{L}_g$$
$\mathcal{L}_p$ 为 DPO preference loss，$\mathcal{L}_q$ 为 BCO quality loss，$\mathcal{L}_g$ 为 LM generation loss，使模型拟合偏好回答本身的生成过程。引入偏好优化的动机是缓解 teacher forcing 与自回归推理之间的分布偏移，该偏移会削弱 CoT 推理能力。消融显示 MPO 数据是 SFT 数据的子集，性能提升主要来自训练算法而非数据。Test-time scaling 采用 VisualPRM-8B：以多轮对话为解法的每一步打分，取均值作为整体分数，在候选解中执行 Best-of-N 选优。

**InternVL3.5：SFT → Cascade RL。** SFT 数据在 3.0 基础上新增两类。thinking 模式的推理数据由大规模推理模型采样生成，按事实正确性、思考过程清晰度、冗余程度与格式规范过滤。能力扩展数据覆盖 GUI、embodied 与 SVG 理解生成。SFT 约 56M 样本、130B token。Cascade RL 分两步：

1. Offline：MPO 在 MMPR-v1.2 的约 200K 偏好样本对上微调，rollout 与参数更新解耦，rollout 可跨模型共享，采样成本低于在线 RL。
2. Online：GSPO，不施加 reference model 约束。数据为 MMPR-Tiny 的约 70K query，按 MMPR-v1.2 rollout 上的模型准确率筛选 0.2 至 0.8 的 query。优势按同一 query 内响应奖励的均值与标准差归一化，重要性比取各 token 概率比的几何平均，并在序列级施加 clip：
$$\hat A_i=\frac{r(x,y_i)-\operatorname{mean}_j\,r(x,y_j)}{\operatorname{std}_j\,r(x,y_j)},\qquad s_i(\theta)=\Big(\frac{\pi_\theta(y_i\mid x)}{\pi_{\theta_{\text{old}}}(y_i\mid x)}\Big)^{1/|y_i|}$$
Test-time scaling 同时使用 thinking 模式（deep thinking）与 VisualPRM-v1.1 的 Best-of-N（parallel thinking），该组合仅用于推理类 benchmark。Flash 版本此后增加 ViCO 阶段，约 30B token。

<p align="center">
  <img src="assets/InternVL/internvl35_training.svg" alt="internvl35 training" width="794">
</p>

## 3 数据工程

| Model | SFT 规模 | 主要数据类型 | 主要数据工程方法 |
| --- | --- | --- | --- |
| InternVL 1.0 | 约 4M | 网页图文对（原始 6.03B，清洗后 4.98B；生成阶段 1.03B） | 过滤极低质量数据；LAION-multi 与 Wukong 提供多语言数据 |
| InternVL 1.5 | 5.1M | ==大规模 OCR 数据（Wukong 中文、LAION-COCO 英文，经 PaddleOCR 标注）== | ==PaddleOCR 构造中英 OCR 标注；翻译管线将英文数据译为中文；预训练配比 caption 53.9%、检测 5.2%、OCR 32.0%、OCR 小数据集 8.9%== |
| InternVL 2.0 / 2.5 | 7.3M / 16.3M | ==多图、视频、GUI、医疗、文档、图表== | ==2.5 引入三层过滤管线：文本数据走 LLM 质量打分、重复检测与启发式规则，多模态数据仅走后两者；随机 JPEG 压缩；样本打包；repeat factor $r\in(0,4]$== |
| InternVL3 | 21.7M | ==GUI、工具调用、3D 场景、长上下文== | ==沿用 2.5 预训练语料，总量不增加，改为全参数联合训练；文本与多模态 token 比 1 : 3== |
| InternVL3.5 | 56M（约 130B token） | ==thinking 模式推理数据、embodied、SVG== | ==推理过程按清晰度、冗余程度与格式过滤；SFT 文本与多模态约 1 : 3.5；online RL 按 0.2 至 0.8 的模型准确率筛选 query== |


## 4 核心能力

| Model | 文档与细粒度感知 | 多图、视频与长上下文 | Grounding 与 agent | 推理 |
| --- | --- | --- | --- | --- |
| InternVL 1.5 | 文档、图表、OCR，测试时最高 4K 输入；中英双语 | 零样本多图对话 | box grounding 与 referring |  |
| InternVL 2.5 | ==文档、图表、OCR；部分遮挡文本恢复（VCR），训练集加入约 22K VCR 样本，报告归因于指令遵循而非 OCR 能力== | ==多图与视频（测试最高 64 帧）== | ==GUI 数据纳入训练集== | ==CoT 提示与 majority voting 组合为 test-time scaling== |
| InternVL3 | 文档与图表 | ==序列长度 32K；V2PE 支持更长的多模态上下文== | ==工具调用、GUI agent、3D 场景与空间推理== | ==MPO 改善 CoT；VisualPRM 执行 Best-of-N 选优== |
| InternVL3.5 | 同上 | ==Flash 版 visual token 数减半== | ==GUI、embodied、SVG== | ==Cascade RL；thinking 与 parallel thinking== |


## 参考文献

- Chen et al. *InternVL: Scaling up Vision Foundation Models and Aligning for Generic Visual-Linguistic Tasks.* CVPR 2024. [arXiv:2312.14238](https://arxiv.org/abs/2312.14238)
- Chen et al. *How Far Are We to GPT-4V? Closing the Gap to Commercial Multimodal Models with Open-Source Suites*（InternVL 1.5）. 2024. [arXiv:2404.16821](https://arxiv.org/abs/2404.16821)
- InternVL Team. *InternVL2: Better than the Best*（blog）. 2024-07-04. [internvl.github.io/blog/2024-07-02-InternVL-2.0](https://internvl.github.io/blog/2024-07-02-InternVL-2.0/)
- Chen et al. *Expanding Performance Boundaries of Open-Source Multimodal Models with Model, Data, and Test-Time Scaling*（InternVL 2.5）. 2024. [arXiv:2412.05271](https://arxiv.org/abs/2412.05271)
- Wang et al. *Improving the Reasoning Ability of Multimodal Large Language Models via Mixed Preference Optimization*（MPO）. 2024. [arXiv:2411.10442](https://arxiv.org/abs/2411.10442)
- Zhu et al. *InternVL3: Exploring Advanced Training and Test-Time Recipes for Open-Source Multimodal Models.* 2025. [arXiv:2504.10479](https://arxiv.org/abs/2504.10479)
- Wang et al. *InternVL3.5: Advancing Open-Source Multimodal Models in Versatility, Reasoning, and Efficiency.* 2025. [arXiv:2508.18265](https://arxiv.org/abs/2508.18265)
- Ge et al. *V2PE: Improving Multimodal Long-Context Capability of Vision-Language Models with Variable Visual Position Encoding.* ICCV 2025. [arXiv:2412.09616](https://arxiv.org/abs/2412.09616)
