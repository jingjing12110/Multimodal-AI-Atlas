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
latest: Gemma 4
encoder:
  - SigLIP-So400m/14
  - MobileNet-V5
  - ViT/16
  - Encoder-free（Gemma 4 12B）
connector:
  - Linear Projection
  - RMSNorm + Linear + RMSNorm
  - Patch Projection + 2D Position Embedding + LayerNorm
backbone:
  - Gemma
  - Gemma 2
  - Gemma 3
  - Gemma 3n
  - Gemma 4
fusion: Token Concatenation
posenc:
  - 1D RoPE
  - Axial 2D-RoPE
  - pp-RoPE
resolution:
  - Fixed resolution
  - Pan & Scan
  - Dynamic resolution
tokens_1024: 1089
posttrain:
  - Task Transfer
  - Distillation
  - RL
  - QAT
status: draft
updated: 2026-12-15
note: 高亮表示该版本重点引入或改进的内容，— 表示未重点涉及或缺少明确依据。

---
# Gemma / PaliGemma 系列技术演进

[[#1 模型架构|模型架构]] · [[#2 训练范式|训练范式]] · [[#3 数据工程|数据工程]] · [[#4 核心能力|核心能力]] · [[#参考文献|文献]]

> [!summary] TL;DR
> PaliGemma 采用 **SigLIP + 线性投影 + Gemma** 的架构，通过**多任务联合预训练与下游任务微调**支持图像描述、目标检测和实例分割。此后演进的主线是**如何在保留图像细节的同时降低多模态推理开销**。Gemma 3 通过平均池化将每个视图的 4,096 个特征压缩为 256 个视觉 token，按需切片以保留局部细节。Gemma 3n 引入轻量视觉编码器和嵌套子模型，适配不同端侧设备。Gemma 4 允许按任务调整视觉 token 预算，其中 12B 直接将图像块和音频片段投影到语言模型的嵌入空间。训练也从单任务迁移扩展到指令蒸馏与强化学习。

```mermaid
timeline
    title Gemma / PaliGemma 版本线
    2024-05 : PaliGemma : SigLIP-So400m + Gemma 2B : 线性投影，视觉编码器可训练
    2024-12 : PaliGemma 2 : Gemma 2 2B / 9B / 27B : 224 / 448 / 896 三档
    2025-03 : Gemma 3 : 256 soft token : 局部与全局交替 : 冻结视觉编码器
    2025-06 : Gemma 3n : MatFormer E2B / E4B : MobileNet-V5 : PLE
    2026-03 : Gemma 4 : 受 Nmax 约束的连续缩放 : pp-RoPE : V=K
    2026-06 : Gemma 4 12B : encoder-free
```

## 1 模型架构

> [!abstract] 模型架构的主线
> **跨模态连接器**：PaliGemma 联合训练视觉编码器与语言模型，Gemma 3 冻结视觉编码器，Gemma 4 12B 直接投影原始图像块。
> **视觉 token 分配**：随输入分辨率增加 → 每个视图固定 256 个 → 按预算和长宽比分配。
> **长上下文与端侧部署**：局部注意力限制缓存长度，跨层共享减少重复缓存，嵌套子模型适配不同设备。

| 模型          | 视觉编码器                         | 连接器与特征压缩                      | 语言模型                                   |
| ----------- | ----------------------------- | ----------------------------- | -------------------------------------- |
| PaliGemma   | SigLIP-So400m/14              | 零初始化的线性投影                     | Gemma 2B                               |
| PaliGemma 2 | SigLIP-So400m/14              | 线性投影                          | ==Gemma 2 2B｜9B｜27B==（总参数量 3B｜10B｜28B） |
| Gemma 3     | ==冻结 SigLIP-So400m/14==（417M） | ==4×4 平均池化== + 线性投影           | 4B｜12B｜27B（1B 仅支持文本）                   |
| Gemma 3n    | ==MobileNet-V5==（300M）        | RMSNorm → 线性投影 → RMSNorm      | ==MatFormer 嵌套 E2B｜E4B==               |
| Gemma 4     | 冻结 ViT/16（端侧 150M，其余 550M）    | ==3×3 池化== + 线性投影             | E2B｜E4B｜26B-A4B｜31B                    |
| Gemma 4 12B | ==无独立视觉编码器==                  | 线性投影（35M）+ 二维坐标编码 + LayerNorm | 12B 稠密模型                               |

### 1.1 跨模态连接器

视觉输入最终都要映射到语言模型的词嵌入空间。各版本的区别在于，投影层接收的是编码器提取的特征，还是原始像素。

<p align="center">
  <img src="assets/Gemma/vision_paths.svg" alt="Gemma 3、Gemma 4 与 Gemma 4 12B 的视觉接入路径" width="900">
</p>

**PaliGemma 1/2：prefix-LM。** 图像与提示构成双向注意力的 prefix，回答部分施加因果掩码。设 prefix 长度为 $P$，注意力掩码为
$$
M_{ij}=\begin{cases}1,& j\le P\ \text{或}\ j\le i\\ 0,&\text{otherwise}\end{cases}
$$
Stage 1 不冻结 SigLIP，为避免未对齐 LLM 回传的梯度破坏视觉表征，编码器学习率采用慢速线性 warm-up。LLM 保持可训练，连接器取线性层而非 MLP。

**冻结视觉编码器。** Gemma 3 冻结 SigLIP 后，可以在训练前计算图像特征。Gemma 4 的 E2B、E4B、26B-A4B 和 31B 也冻结视觉编码器，先在空间上合并相邻特征，再将它们投影到语言模型的嵌入空间。

**视觉与音频的投影。** Gemma 3n 用 MobileNet-V5 提取图像特征，用 Conformer 提取音频特征。两种模态采用相同的投影结构，先用 RMSNorm 归一化，再通过无偏置线性层对齐语言模型的隐藏维度，最后再做一次归一化。

**直接投影图像块。** Gemma 4 12B 将每个 48×48 的 RGB 图像块展平为向量，经过线性投影后加上二维坐标编码，再做层归一化。
$$
\mathbf{E}=\mathrm{LN}\big(\mathbf{X}\mathbf{W}_{p}+\mathbf{P}_{\text{2D}}\big),\qquad \mathbf{X}\in\mathbb{R}^{N\times6912},\ \mathbf{W}_{p}\in\mathbb{R}^{6912\times d},\ |\text{proj}|=35\text{M}.
$$
其中 $6912=48\times48\times3$，$N$ 为 patch 数，$d$ 为 LLM 隐层宽度。

音频同样移除编码器，16 kHz 波形按 40 ms 分块（640 维）直接投影，不叠加位置编码。

### 1.2 视觉 token 的分配

> [!question] 同样输入一张 896×896 的图像，为什么视觉 token 数会相差 16 倍？
> PaliGemma 和 Gemma 3 都用 14×14 的图像块，得到 64×64 个特征。PaliGemma 将全部 4,096 个特征交给语言模型。Gemma 3 每 4×4 个特征取一次平均，只保留 16×16 个视觉 token。

#### 1.2.1 固定分辨率与动态切片

| 模型 | 分辨率策略 | 视觉 token 的计算方式 | 1024×1024 图像示例 |
| --- | --- | --- | --- |
| PaliGemma 1/2 | 固定方形 224 / 448 / 896 | patch 14，无压缩：256 / 1,024 / 4,096 | 缩放至 896²，4,096 |
| Gemma 3 | 896²，推理时可启用 Pan & Scan | 64×64 个特征经 ==4×4 平均池化==，每个视图 256 个 | 256（仅全图） |
| Gemma 3n | 256² / 512² / 768² 三档 | MobileNet-V5，每档 256 token | 256 |
| Gemma 4 | 受 $N_{\max}$ 约束的保长宽比==连续缩放== | 16² patch，3×3 池化，48×48 像素/token | 33×33 = 1,089（上限 1,120） |

**全图与局部视图。** Gemma 3 在推理时可开启 Pan & Scan。模型保留全图，并将长宽比较大的图像切成等大的局部视图。每个视图都缩放到 896×896。若额外切出 $n$ 个局部视图，总量为 $256(1+n)$。例如，保留全图再加入两个局部视图，共需 768 个视觉 token。

#### 1.2.2 可调的视觉 token 预算

**Gemma 4：连续缩放。** 设 $p=16$、$k=3$、$m=kp=48$。给定上限 $N_{\max}$，取标量缩放因子并向下取整到 $m$ 的整数倍：
$$
f=\sqrt{\frac{N_{\max}\,m^{2}}{HW}},\qquad N_{\text{vis}}=\left\lfloor \frac{fH}{m}\right\rfloor\left\lfloor \frac{fW}{m}\right\rfloor\le N_{\max},\qquad N_{\max}\in\{70,140,280,560,1{,}120\}.
$$
以 1024×1024 图像为例，取 $N_{\max}=1{,}120$，缩放系数约为 1.569。每边可排下 33 个完整的 48×48 区域，实际输入为 $33^2=1{,}089$ 个视觉 token。预算是上限，取整后可能有余量。Gemma 4 的同一组权重支持五档预算。

**相同的空间粒度。** Gemma 4 的 ViT 使用轴向二维 RoPE、二维绝对位置编码和双向注意力，再将相邻 3×3 个特征合并。12B 直接投影 48×48 的像素块。两条路径每个 token 对应的网格大小相同，区别在于投影前是否经过视觉编码器。

### 1.3 位置编码与长上下文

图像、视频帧和文本共用上下文。全局注意力需要缓存此前所有位置的键和值（KV）。局部注意力只保留最近一个窗口，因而可以控制长序列的缓存开销。

| 模型 | 位置编码 | 注意力结构 | 上下文 | KV 缓存策略 |
| --- | --- | --- | --- | --- |
| PaliGemma 1/2 | 1D RoPE | 全局注意力，prefix 双向 | — | — |
| Gemma 3 | 全局 base 1M，局部 10k，rescale ×8 | 局部与全局层之比为 5∶1，窗口 1,024 | 32K → 128K（1B 为 32K） | 局部层仅缓存窗口内 KV |
| Gemma 4 | 全局 pp-RoPE（$p=0.25$）+ 局部 RoPE | 5:1，E2B 为 4:1 | 128K；256K 仅 12B / 26B-A4B / 31B | ==全局层复用键投影==，E2B、E4B 采用跨层共享 |

<p align="center">
  <img src="assets/Gemma/gemma3_kv_layout.svg" alt="Gemma 3 每组五个局部层和一个全局层的 KV 缓存范围" width="920">
</p>

**Gemma 3：局部/全局交替。** 每 6 层为 5 层滑窗注意力加 1 层全局注意力，首层为局部层。全局层 RoPE base 由 10k 提至 1M，预训练末期以 ×8 rescaling 将 32K 扩展至 128K。设上下文长度 $L$、窗口 $w$，每 6 层的 KV 缓存量由 $6L$ 降为
$$
5\min(L,w)+L,\qquad w=1{,}024 .
$$

**部分旋转与缓存复用。** Gemma 4 的全局层采用 pp-RoPE，只旋转四分之一的维度。26B-A4B 和 31B 在全局层复用键投影作为值投影（$\mathbf V=\mathbf K$）。E2B 和 E4B 则让上层直接读取中间层的 KV 缓存。

### 1.4 端侧部署与推理加速

端侧推理既要为权重和 KV 缓存留出内存，也要控制生成每个 token 的延迟。Gemma 3n 允许同一组权重适配不同设备，Gemma 4 进一步用草稿模型加快解码。

| 机制 | 代表模型 | 实现方式 | 作用 |
| --- | --- | --- | --- |
| MatFormer | Gemma 3n | ==将 E2B 嵌套在 E4B 中联合训练==，按层选择前馈网络宽度或跳过部分层 | 按设备资源选取子模型 |
| 逐层嵌入（PLE） | Gemma 3n、Gemma 4 E2B/E4B | 在 CPU 上加载和计算逐层嵌入 | 减少加速器常驻权重 |
| 按需加载 | Gemma 3n | 仅加载任务需要的模态编码器 | 减少空闲模块的内存占用 |
| 跨层共享 KV | Gemma 3n、Gemma 4 E2B/E4B | 上层复用中间层的局部或全局 KV | 避免重复缓存 |
| 多 token 预测（MTP） | Gemma 4 | ==草稿模型读取主模型的 KV==，提前预测多个 token，由主模型一次验证 | 减少逐步解码的轮数 |

**量化感知训练（QAT）。** Gemma 3 用未量化模型的输出分布监督低精度语言模型。Gemma 4 的 E2B 和 E4B 将量化扩展到视觉与音频编码器。视觉编码器的权重和激活都用 8 位，音频编码器则按层选择 2、4 或 8 位权重。

---
> [!tip] 模型架构设计启示
> - **视觉开销**：池化发生在视觉编码之后。比较两个模型时，要分别计算视觉编码器处理的图像块数和语言模型接收的 token 数。
> - **缓存开销**：滑动窗口限制每层保留的位置数，跨层共享减少独立存储 KV 的层数。估算显存时需同时考虑这两个维度。
> - **端侧内存**：估算设备能否运行 E2B 时，还需确认每层嵌入表（PLE）放在哪里，以及是否加载视觉和音频模块。

## 2 训练范式

> [!abstract] 训练范式的主线
> **预训练**：从低分辨率图文联合训练扩展到高分辨率任务，Gemma 3 引入教师分布监督，Gemma 3n 联合训练不同规模的子模型。
> **后训练**：从单任务迁移扩展到指令蒸馏、强化学习与显式推理。

| 模型 | Pre-training | Post-training |
| --- | --- | --- |
| PaliGemma 1/2 | 224² 全参数联合训练 → ==448² / 896² 高分辨率续训== | 针对目标任务全参数微调 |
| Gemma 3 | 冻结视觉编码器，==蒸馏教师的输出分布== | 指令蒸馏 + 强化学习 |
| Gemma 3n | ==联合训练 MatFormer 嵌套子模型== | 沿用 Gemma 3 的后训练方法 |
| Gemma 4 | 沿用 Gemma 3 的训练方法，12B 从零训练 | ==推理模式==，端侧模型对视觉和音频编码器进行量化感知训练 |

### 2.1 Pre-training

#### 2.1.1 图文联合训练与高分辨率续训

> [!question] 为什么先用 224×224 的图像训练？
> PaliGemma 将输入边长从 224 提高到 896 时，每张图的视觉 token 数从 256 增至 4,096。先用低分辨率学习图文对应关系，再提高 OCR 等任务的采样权重，可以把高分辨率训练集中在需要局部细节的样本上。

PaliGemma 从已有的 SigLIP 和 Gemma 权重出发，PaliGemma 2 将语言骨干换成 Gemma 2。两代模型都分两步完成多模态预训练。

- **图文联合训练（Stage 1）。** 在 224×224 分辨率下更新全部参数，文本长度为 128。模型同时学习图像描述、视觉问答、OCR、检测与实例分割。
- **高分辨率续训（Stage 2）。** 将分辨率提高到 448×448 或 896×896，文本长度增至 512。训练时增加细粒度任务的采样比例，要求模型读出整页文字或列出全部标注对象。

为让语言模型直接生成区域和掩码，PaliGemma 在词表中加入 1,024 个位置 token 和 128 个分割 token。

#### 2.1.2 知识蒸馏与多模态预训练

**Gemma 3：logit 蒸馏。** 每个 token 从教师分布采样 256 个 logits，学生拟合重归一化的截断分布：
$$
\mathcal{L}_{\text{distill}}=-\sum_{v\in\mathcal{S}}\tilde p_{t}(v)\log p_{s}(v),\qquad |\mathcal{S}|=256,\quad \tilde p_{t}(v)=\frac{p_{t}(v)}{\sum_{u\in\mathcal{S}}p_{t}(u)}.
$$
预训练序列长度 32K，末期扩展至 128K，词表 262k。架构上以 QK-norm 取代 Gemma 2 的软截断。

**多模态预训练。** Gemma 4 沿用 Gemma 3 的训练方法。12B 从零训练图像块和音频片段的投影层，让语言模型在预训练时直接学习两种输入的表示。

### 2.2 Post-training

#### 2.2.1 任务迁移与指令微调

**任务迁移。** PaliGemma 在 Stage 3 根据目标任务选择 Stage 1 或 Stage 2 的权重，再用该任务的数据做全参数微调。

**指令微调。** Gemma 3 先从大型指令模型蒸馏。Gemma 4 还在指令数据中加入注明依据、表达不确定性和拒答的样本，以减少缺少依据的回答。

#### 2.2.2 强化学习与推理模式

**强化学习。** Gemma 3 使用 BOND、WARM 和 WARP 进一步优化回答。开放式回答由偏好奖励模型评价，代码和数学题还可以利用执行结果和标准答案提供反馈。

**推理模式。** Gemma 4 开启推理模式后，先生成推理过程，再给出最终回答。

---
> [!tip] 训练范式启示
> - **分辨率与输出长度**：整页 OCR 需要同时看清小字和输出全文。PaliGemma 将文本长度从 128 提高到 512，配合高分辨率续训。
> - **监督信号**：预训练蒸馏让学生拟合教师在每个位置的预测分布。后训练还可利用代码执行结果和数学题答案评价完整回答。

## 3 数据工程

> [!abstract] 数据工程的主线
> **数据覆盖**：多语言图文与区域标注 → 表格、分子与乐谱等专业任务 → 图像、文本与音频混合训练。
> **数据构造**：用任务前缀区分输出格式，按分辨率调整任务采样，再对多语言语料做质量筛选与去重。

| 模型 | 数据规模 | 数据构成 | 关键数据工程方法 |
| --- | --- | --- | --- |
| PaliGemma 1/2 | 224² 约 10 亿样本<br>448² / 896² 各 5,000 万 / 1,000 万 | WebLI（100 余种语言）、CC3M-35L、OCR、视觉问答与问题生成、检测、实例分割、区域描述 | ==任务前缀==区分输出格式，使用公开专用模型生成标签，移除与迁移任务近重复的图像 |
| Gemma 3 | 27B｜12B｜4B｜1B 分别为 14T｜12T｜4T｜2T tokens | 单语与多语平行语料，多模态版本混入图像 | ==UniMax 式语言采样==，按质量调整权重，排除评测集重叠样本、不安全内容与易记忆片段 |
| Gemma 3n | 约 11T tokens<br>截至 2024-06 | 140 余种语言，网页、代码、数学、图像与==音频== | 按质量筛选，过滤儿童性虐待材料、敏感与不安全内容 |
| Gemma 4 | —<br>截至 2025-01 | 网页、代码、图像与音频（仅 E2B、E4B、12B） | 沿用 Gemma 3 的文本处理方法，排除评测集重叠样本、不安全内容与易记忆片段 |

**图像增强。** PaliGemma 在预训练时随机改变缩放方法、JPEG 编码和裁剪范围。PaliGemma 2 在迁移到专业任务时，还要处理图像样式和标注来源的差异。

- **分子结构识别**：用 Indigo 将 PubChem 的分子结构渲染成约 100 万张图，改变绘图风格，使同一类结构具有多种视觉表现。
- **放射报告生成**：对 MIMIC-CXR 报告清理既往检查的描述，避免要求模型根据单张胸片推断前后变化。

---
> [!tip] 数据工程启示
> - **任务前缀**：同一张图可以对应描述、边界框或分割掩码。用前缀指明任务，模型才能区分预期的输出格式。
> - **数据去重**：PaliGemma 在预训练前排除与下游迁移任务图像近似的样本。即使图像的文字标注不同，也要检查图像本身是否重复。

## 4 核心能力

> [!abstract] 能力演进的主线
> **细粒度感知**：文字识别与区域定位 → 表格结构、分子结构和乐谱识别 → 按图像内容选择切片与分辨率。
> **输入场景**：面向单项任务的图像和短视频理解 → 长上下文图文问答 → 端侧图像、视频与音频理解。

| 模型 | 细粒度感知 | 多图与视频理解 | 空间理解与定位 | 音频理解 | 推理与指令遵循 |
| --- | --- | --- | --- | --- | --- |
| PaliGemma | 迁移后支持 OCR、图表与文档问答 | NLVR2 双图推理、16 帧短视频 | 检测与指代表达分割 | — | — |
| PaliGemma 2 | ==表格、乐谱、分子结构识别与放射报告生成== | 多图与短视频任务迁移 | 检测与指代表达分割 | — | — |
| Gemma 3 | ==Pan & Scan== 辅助文档与图中文字阅读 | 视频理解，多模态版本支持 128K 上下文 | — | — | 数学、代码与指令遵循 |
| Gemma 3n | 端侧图像理解 | 端侧视频理解 | — | ==端侧音频输入== | — |
| Gemma 4 | ==五档视觉预算==，上限为 1,120 个 token | E2B、E4B 支持 128K，其余三款支持 256K | — | E2B、E4B、12B | ==推理模式== |

---
> [!warning] 能力边界
> - **任务迁移**：PaliGemma 的专业任务结果来自相应数据集上的微调。评估开箱即用的能力时，应单独查看未经任务微调的结果。
> - **时空分配**：PaliGemma 处理 16 帧 224×224 图像与一张 896×896 图像都需要 4,096 个视觉 token。前者覆盖更多时刻，后者保留更多单帧细节。
> - **型号差异**：Gemma 4 的 256K 上下文与音频输入仅在 12B 上同时具备。选择型号时需分别核对两项能力。

---

## 参考文献

- Beyer et al. PaliGemma: A Versatile 3B VLM for Transfer. 2024. [arXiv:2407.07726](https://arxiv.org/abs/2407.07726)（v2）
- Steiner et al. PaliGemma 2: A Family of Versatile VLMs for Transfer. 2024. [arXiv:2412.03555](https://arxiv.org/abs/2412.03555)
- Gemma Team. Gemma 3 Technical Report. 2025. [arXiv:2503.19786](https://arxiv.org/abs/2503.19786)
- Gemma Team. Gemma 3n. 2025. [ai.google.dev/gemma/docs/gemma-3n](https://ai.google.dev/gemma/docs/gemma-3n)；模型卡 [google/gemma-3n-E4B-it](https://huggingface.co/google/gemma-3n-E4B-it)
- Gemma Team. Gemma 4 Technical Report. v2, 2026-07. [arXiv:2607.02770](https://arxiv.org/abs/2607.02770)
- Google DeepMind. Introducing Gemma 4 12B: a unified, encoder-free multimodal model. Blog, 2026-06. [blog.google](https://blog.google/innovation-and-ai/technology/developers-tools/introducing-gemma-4-12b/)
- Barbero et al. Round and Round We Go! What makes Rotary Positional Encodings useful? ICLR 2025.（Gemma 4 的 pp-RoPE 出处）
