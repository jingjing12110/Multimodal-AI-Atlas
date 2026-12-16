---
tags:
  - mllm/family
  - mllm/native-mm
aliases:
  - Native Multimodal
  - Natively Multimodal
  - 原生多模态
  - NEO
  - SenseNova-U1.5
  - JUICE
  - Intern Lumina U2
  - Gemma 4 12B
  - MiniMax-M4
family: Native Multimodal Models
classes:
  - A + T + O
  - A + T
  - T + O
  - A + O
  - 仅 A
  - 仅 T
  - 仅 O
org: 多机构（Meta、Google DeepMind、MiniMax、商汤、Shanghai AI Lab 等）
years: 2023–2026
latest: MiniMax-M4、WeGen2、Unified Continuous Diffusion
encoder:
  - VQ / FSQ Tokenizer
  - VAE
  - ViT / SigLIP2
  - AToken
  - Encoder-free（NEO、SenseNova-U1.5、Gemma 4 12B）
connector:
  - Shared Vocabulary
  - Linear Projection
  - MLP
  - Convolution
  - Multi-codebook Embedding + Linear Projection
backbone:
  - Dense Transformer
  - Mixture of Experts（MoE）
  - MM-RiT
  - LLaDA2.0-mini
fusion: Token Concatenation + Self-Attention（部分模型采用分模态投影与联合注意力）
posenc:
  - 1D RoPE
  - 2D Position Encoding（Gemma 4 12B）
  - Native-RoPE（时间、高度、宽度）
resolution:
  - 因模型而异
tokens_1024: —
posttrain:
  - SFT
  - Flow-GRPO
  - Multi-expert RL
  - On-policy Distillation
status: draft
updated: 2026-12-16
note: 高亮表示该版本重点引入或改进的内容，— 表示未重点涉及或缺少明确依据。
---
# 原生多模态大模型

[[#1 定义|定义]] · [[#2 现有原生多模态大模型|现有模型]] · [[#3 典型原生多模态大模型|典型模型]] · [[#参考文献|文献]]

> [!summary] TL;DR
> 原生多模态大模型强调**在统一的模型架构与训练框架下联合建模多种模态**。不同技术路线的主要区别在于**各模态的输入表示如何获得、主干如何初始化与训练，以及非文本输出端如何参与联合优化**。比如，SenseNova-U1.5 直接将像素块映射为视觉 token，主干沿用预训练语言模型的权重。JUICE 则保留预训练视觉编码器，从零训练主干，让图文在去噪过程中相互修正。Gemma 4 12B 直接投影图像块和音频片段，主干从零联合训练，预测目标仅限于文本 token。Transfusion 的主干同样从零训练，除了预测下一个文本 token，还与图像输出端共同学习在 VAE 潜空间中去噪。

<p align="center">
  <img src="assets/NativeMM/three_conditions.svg" alt="three conditions" width="1000">
</p>

## 1 定义

### 1.1 什么是原生多模态大模型

原生多模态大模型强调在统一的架构与训练框架下对文本、图像、音频等多种模态进行联合建模。因此，模型的原生性可具象化为 **架构原生（A）**、**训练原生（T）** 和 **输出原生（O）**。 记文本输入为 $x^{\text{txt}}$，图像、视频或音频等非文本输入为 $x^{m}$。前向过程分为三段。输入映射 $E_m(\cdot;\phi_m)$ 将各模态信号转为向量序列，参数为 $\theta$ 的 Transformer 主干 $F_\theta$ 对整条序列建模，输出端根据主干的隐状态预测离散单元或对连续表示去噪。
$$h^{(0)}=\big[\,E_{\text{txt}}(x^{\text{txt}};\phi_{\text{txt}})\,;\,E_{m}(x^{m};\phi_m)\,\big],\qquad h^{(L)}=F_\theta\big(h^{(0)}\big)$$
离散单元并回词表，由一次分类给出
$$p\big(y_{k}\mid y_{<k},x\big)=\mathrm{softmax}\big(W_{\text{out}}\,h^{(L)}_{k-1}\big).$$
连续单元由主干或与主干联合训练的去噪器沿噪声路径给出
$$\hat v=v_\psi\big(z_u,u\mid h^{(L)}\big),\qquad z_u=u\,z+(1-u)\,\epsilon,\qquad \epsilon\sim\mathcal{N}(0,I),$$
其中 $u\in[0,1]$ 为路径时间，$u=1$ 对应干净样本 $z$，$v_\psi$ 为速度场或噪声预测器。输出端参数 $\psi$ 包括 $W_{\text{out}}$ 与 $v_\psi$。采样得到的离散单元或 $z$ 再经解码器还原为像素或波形。记第 $s$ 个训练步的数据分布为 $\mathcal{D}_s$，可训练参数在同一目标下优化
$$(\phi,\theta,\psi)^{*}=\arg\min_{\phi,\theta,\psi}\ \mathbb{E}_{x\sim\mathcal{D}_s}\big[\mathcal{L}(x;\phi,\theta,\psi)\big].$$

**定义 1（架构原生，A）。** 若输入映射的参数 $\phi_m$ 不含以跨模态对齐目标预训练的权重，则称模型在架构上原生。与之相对的做法以 CLIP、SigLIP、Whisper 等语义编码器作为 $E_m$，主干接收的是编码器已提取好的语义特征。

**定义 2（训练原生，T）。** 若主干的初始参数 $\theta^{(0)}$ 为随机初始化，且 $\mathcal{D}_s$ 自 $s=1$ 起即含多模态样本，则称模型在训练上原生。与之相对的做法先在纯文本分布上得到语言模型的参数 $\theta_{\text{LLM}}$，再以 $\theta^{(0)}=\theta_{\text{LLM}}$ 继续训练多模态能力。

**定义 3（输出原生，O）。** 若非文本单元 $y^m$ 由输出端参数 $\psi_m$ 产生，且 $\psi_m$ 属于上式的优化变量，则称模型在输出上原生。与之相对的做法把非文本内容交给以主干表示为条件、单独预训练的生成器，例如外接扩散模型或独立的语音 Talker。

<p align="center">
  <img src="assets/NativeMM/native_vs_modular.svg" alt="native vs modular" width="1040">
</p>

> [!note] 原生性的判定边界
> **预训练编解码器。** 仅用于信号压缩与重建的预训练编解码器不影响架构原生与输出原生的判定。例如，Transfusion 使用预训练 VAE 压缩和还原图像，图像潜变量的生成仍由联合训练的模型完成。
> **模态融合位置。** 架构原生与早期融合（early fusion）、晚期融合（late fusion）相互独立。采用模态专属编码器的模型，只要其输入映射不依赖跨模态对齐预训练权重，仍可满足架构原生。

### 1.2 为什么需要原生多模态

**拼接式路线的三处限制。** 表示层面，视觉信息由独立编码器提取，主干只能接收编码器输出，视觉容量因此受编码器规模约束。SOLO 将其展开为四点：视觉容量受制于比 LLM 小一个数量级的编码器；异构结构使既有软硬件基础设施难以复用；缩放分析须同时计入编码器、connector 与 LLM 三个组件；编码器预设的预处理规格（如固定正方形分辨率）妨碍高分辨率与非常规长宽比输入。Chameleon 补充另一条：分模态的编码器与解码器难以在任意位置生成交错的图文文档。训练层面，多模态能力须经分阶段对齐获得，各组件按阶段解冻，且两模态的优化存在不对称（Scaling Native Multimodal Pre-Training From Scratch）。

**联合建模的作用。** 采用早期融合时，文本与视觉单元从第一层起就能交换信息。若模型同时学习预测两类单元，便可在同一序列中交错生成图文。主干从零联合训练时，多种模态从一开始就参与塑造共享表示。Gemma 4 12B 还省去了独立视觉编码器，减少了部署时的显存碎片。这些收益分别取决于融合方式、训练目标和输入架构。

**融合效率与训练代价。** 在 Scaling Laws for NMMs 对 457 个模型的比较中，早期融合以更少的参数达到了与晚期融合相近的验证损失。从零联合预训练要求大规模交错语料，且视觉对数据量的依赖强于语言（Beyond Language Modeling）。视觉输入的离散化有损，Chameleon 自述其图像 tokenizer 对文本密集图像的还原能力构成核心弱点，限制了重度 OCR 任务。两模态共用一套权重时容量相互竞争，训练后期出现 norm 增长与 loss 发散，需 QK-Norm、z-loss 与归一化重排加以约束（Chameleon）。

## 2 现有原生多模态大模型

按满足的原生性条件数量，模型可分为三组。判断输出原生性（O）时，需要区分两种情况。只输出文本的模型没有非文本预测目标，外接独立生成器的模型虽能生成非文本内容，但生成器未与主干联合训练。两者均不满足 O。

### 2.1 三个条件全部满足

下表中的模型满足 A、T、O 三项条件。按视觉单元的表示与训练目标，可分为两类，一类采用离散自回归，另一类采用连续扩散或流匹配。

| 模型                                                        | 时间      | 规模                | 视觉接口                                        | 输出单元     | 训练目标                                 | 输出模态              |
| --------------------------------------------------------- | ------- | ----------------- | ------------------------------------------- | -------- | ------------------------------------ | ----------------- |
| [CM3Leon](https://arxiv.org/abs/2309.02591)               | 2023-09 | 350M 至 7B         | Make-A-Scene VQ，256² 至 1,024 token，码本 8,192 | 码本索引     | 词表交叉熵                                | 文本 + 图像           |
| [Chameleon](https://arxiv.org/abs/2405.09818)             | 2024-05 | 7B 与 34B          | VQ tokenizer，512² 至 1,024 token，码本 8,192    | 码本索引     | 词表交叉熵                                | 文本 + 图像           |
| [Transfusion](https://arxiv.org/abs/2408.11039)           | 2024-08 | 7B，另加 0.27B U-Net | VAE 潜变量，线性层或 U-Net 投影                       | 潜变量      | 文本交叉熵 + 图像扩散                         | 文本 + 图像           |
| [JPEG-LM](https://arxiv.org/abs/2408.08459)               | 2024-08 | 7B                | JPEG 字节，BPE 扩充，无文本条件                        | 文件字节     | 字节交叉熵                                | 仅图像               |
| [Emu3](https://arxiv.org/abs/2409.18869)                  | 2024-09 | 8B                | SBER-MoVQGAN，512² 至 4,096 token，码本 32,768   | 码本索引     | 词表交叉熵，视觉项 0.5 权重                     | 文本 + 图像 + 视频      |
| [Lumina-mGPT 2.0](https://arxiv.org/abs/2507.17801)       | 2025-07 | 2B 与 7B           | SBER-MoVQGAN，8× 下采样                         | 码本索引     | 仅图像 token 交叉熵                        | 仅图像               |
| [ERNIE 5.0](https://arxiv.org/abs/2602.04705)             | 2026-02 | 万亿参数级超稀疏 MoE      | 自训因果 2D 多尺度 tokenizer，码率分档切换                | 码本索引     | next-group-of-tokens，音频另用 next-codec | 文本 + 图像 + 视频 + 音频 |
| [Halcyon](https://arxiv.org/abs/2610.26863)               | 2026-10 | 0.1B 至 4B         | FSQ tokenizer，256² 至 1,024 token，码本 64,000  | 码本索引     | 词表交叉熵，图像项 0.5 权重                     | 图像；I2T 变体出字幕      |
| [CoRe](https://arxiv.org/abs/2611.31397)                  | 2026-11 | 383M              | ViT-B/16 与文本 transformer，从零训练，无 VAE         | 连续表示     | 流匹配，输出头回归像素与 token，表示回归作辅助               | 文本 + 图像           |
| [Pixel is All You Need](https://arxiv.org/abs/2611.22820) | 2026-11 | 7.6M 至 458M       | 无 VAE 与 tokenizer，8×8 patch 的原始像素           | 像素 patch | 像素流匹配，x 预测配 v 损失                     | 仅图像，文字以像素绘制       |

**离散自回归。** 图像一旦被压成词表里的离散符号，主干不再特殊：图文共用一套参数、一个输出头和一个交叉熵。差异因而只出现在压缩这一步及其代价上。最直接的一处是损失配比。视觉 token 数常远超文本，同一批内视觉项会主导梯度，应对是给视觉项固定权重，或只对图像 token 计损失。更深的一处是容量上限。压缩一次完成且有损，语义粒度与重建保真在同一码本上此消彼长，密集文本最先受损，Chameleon 的 OCR 上限即这一权衡的极端情形。JPEG-LM 索性去掉学习的 tokenizer，直接对现成有损编解码器的输出字节建模，只是把同一权衡退到了端点，压缩率与由此而来的损失都由标准 JPEG 固定。压缩还引出序列长度：token 数随分辨率上升迅速膨胀，应对是分档切换码率，或改以码率可控的组为预测单元。分工也由此形成，高分辨率细节交由级联扩散精修器补齐，梯度不回传主干，主干只承担粗粒度的语义内容。

**连续扩散与流匹配。** 视觉 token 保持连续，输出端改以扩散或流匹配回归分布。主干因此承担两件事，对视觉去噪，对文本做下一 token 预测，两项损失在同一组参数上配平。组内分歧只在视觉 token 取自何处，三种做法的外部依赖依次递减。最重的一档以预训练 VAE 的潜变量为单元，投影入主干、去噪、再解码还原像素，代价是图像质量被封在 VAE 的重建上限内，如 Transfusion。中间一档省去自编码器，图像与文本各设编码器与去噪器，参数从零联合训练，瓶颈消失，现成的语义空间也不再提供，去噪只能以像素与 token 为锚点。最轻的一档连 tokenizer 一并取消，流匹配直接作用于 8×8 patch 的原始像素，文本以像素绘于画布，任务随之变成画布到画布的变换。Pixel is All You Need 的负结果即针对此型，画布上的生成模块不能对文字作符号推理，仅当提示层已给出答案时才成立。

### 2.2 满足两个条件

满足两项条件的模型按缺失的条件分为三类。

**A+T，缺 O。** 这一类模型只把视觉当作条件，不当作预测目标。图像切成 patch，经单层线性投影进入主干，与文本同处一条序列，预测目标只设在文本位置上。视觉表征因此没有独立的学习信号，全部梯度都经由文本损失回传。视觉能学到什么，便取决于文本监督的覆盖面与联合训练的规模。沿这一点，工作分出两个方向。一个方向追问规模，两篇 scaling 研究都不预测图像 token，损失只落在文本位置，分别比较 early fusion 与 late fusion 的算力最优配置，以及估计语言与多模态两个目标各自的算力前沿。另一个方向扩展模态，Gemma 4 12B 以 35M 的单层投影取代 550M ViT，又把音频按 40 ms 切成 640 维向量直接投入主干，取代 305M USM，同一种输入通路由此覆盖了第二个模态。

| 模型                                                                 | 时间      | 规模                     | 输入接口                                                       |
| ------------------------------------------------------------------ | ------- | ---------------------- | ---------------------------------------------------------- |
| [Scaling Laws for NMMs](https://arxiv.org/abs/2504.07951)          | 2025-04 | 0.3B 至 4B 激活           | 14×14 patch 线性投影                                           |
| [Gemma 4](https://arxiv.org/abs/2607.02770)                        | 2026-07 | 12B（该尺寸为 encoder-free） | 35M matmul 代 550M ViT（48×48×3 patch）；音频 640 维直投，代 305M USM |
| [Scaling Native MM Pre-Training](https://arxiv.org/abs/2607.22043) | 2026-07 | 71M 至 3B               | 32×32 patch 单层投影，无视觉编码器，损失仅计文本 token                       |

**T+O，缺 A。** 这一类模型的主干从零训练，也能生成非文本单元，但输入仍经过预训练的视觉或音频编码器。语义特征因此由编码器给出，主干只需学习模态间的联合分布与生成路径，输入的分辨率与规格则随编码器固定。编码器在组内承担的角色不同，做法由此分成两种。一种只把编码器当作输入通路，输出另用离散码本，Unified-IO 2 的图像与音频分别由 VQ-GAN 与 ViT-VQGAN 编码，LongCat-Next 的图像用基于 SAE 的 dNaViT 加 RVQ、音频用 Whisper encoder 加 RVQ。另一种把编码器空间本身当作生成目标，冻结的 SigLIP 2 等编码器同时提供条件与监督目标，主干在这一连续空间内做流匹配或扩散，再由另训并冻结的解码器还原像素。生成质量因而受编码器空间的表达能力约束。这一种内部的差别在序列组织与时间调度，JUICE 为每个模态各设一个时间变量，MF-1 把文本块与图像分别压成一个 hyperchunk，按块因果排列，Unified Continuous Diffusion 则让文本也成为连续扩散目标。

| 模型 | 时间 | 规模 | 输入接口 | 非文本输出 |
| --- | --- | --- | --- | --- |
| [Unified-IO 2](https://arxiv.org/abs/2312.17172) | 2023-12 | 7B | ViT 与 AST，预训练期冻结 | 图像 VQ-GAN；音频 ViT-VQGAN |
| [Gemini 1.0](https://arxiv.org/abs/2312.11805) | 2023-12 | 未公开 | 音频经 USM 特征 | 离散图像 token |
| [Beyond Language Modeling](https://arxiv.org/abs/2603.03276) | 2026-03 | 2.3B，1.5B 激活 | RAE，冻结 SigLIP 2 | 图像与视频帧，流匹配 |
| [LongCat-Next](https://arxiv.org/abs/2603.27538) | 2026-03 | 68.5B 总参，约 3B 激活 | 基于 SAE 的 dNaViT 加 RVQ；Whisper encoder 加 RVQ | 图像与音频，经解码器 |
| [MF-1](https://arxiv.org/abs/2609.40362) | 2026-09 | 0.6B 至 1.6B | 冻结 SigLIP 2 与 T5-small | 文本与图像均为 hyperchunk 流匹配 |
| [JUICE](https://arxiv.org/abs/2610.28801) | 2026-10 | 2.1B | 冻结 SigLIP2 与 Flan-T5-Small | 图像与文本均为流匹配，各有独立噪声级与并行文本解码器 |
| [Unified Continuous Diffusion](https://arxiv.org/abs/2612.06732) | 2026-12 | 1.3B | 冻结 SigLIP2 的 RAE 与 T5 编码器 | 文本与图像均为连续扩散 |

**A+O，缺 T。** 这一类模型的输入与输出都由低层变换或与主干联合训练的模块承担，主干却由既有模型初始化，多数是语言模型。主干的表示已由先前的训练塑形，新接入的视觉 token 与之并不对齐，训练因此要兼顾两件事，让主干适应视觉 token，同时不损失已有能力。应对的手段有两类。一类调节放开多少主干参数。冻结文本模块、只训图像专属通路，已有语言能力得以原样保留，视觉容量则限于这条通路，如 LMFusion 图像通路的 QKV、输出投影与前馈均由 Llama-3 复制后继续训练，另加 0.27B U-Net；Orthus 的收紧更彻底，冻结 Chameleon-7B 的其余部分，只训约 0.3B 的视觉通路与生成头。多数工作则放开主干继续联合训练。另一类改变视觉 token 本身。一种做法在训练中向 SigLIP 或 InternViT 蒸馏，为视觉 token 补入语义。另一种连编码器与 VAE 一并去掉，输入只用 patch 线性投影，输出改为像素流匹配，主干需要适应的只剩原始像素，Tuna-2、PixelUMM 与 WeGen2 均属此类。

| 模型 | 时间 | 规模 | 输入接口 | 主干初始化 | 非文本输出 |
| --- | --- | --- | --- | --- | --- |
| [LWM](https://arxiv.org/abs/2402.08268) | 2024-02 | 7B | aMUSEd VQGAN，256² 至 256 token | LLaMA-2 7B | 图像与视频，自回归 |
| [Show-o](https://arxiv.org/abs/2408.12528) | 2024-08 | 1.3B | MAGVIT-v2 lookup-free 量化 | Phi-1.5 | 图像与视频关键帧，掩码 token |
| [Moshi](https://arxiv.org/abs/2410.00037) | 2024-10 | 7B | Mimi codec，首层 RVQ 蒸馏自 WavLM | Helium 7B | 语音 codec token |
| [Orthus](https://arxiv.org/abs/2412.00127) | 2024-12 | 7B，可训 0.3B | Chameleon VQ 可微软化，码本随梯度更新 | Chameleon-7B，其余冻结 | 图像，扩散头逐 patch 预测 |
| [Liquid](https://arxiv.org/abs/2412.04332) | 2024-12 | 0.5B 至 32B | Chameleon VQGAN，码本 8,192 | Llama-3 1B、Gemma 2、Qwen2.5 | 图像 |
| [LMFusion](https://arxiv.org/abs/2412.15188) | 2024-12 | Llama-3 8B，另加 0.27B U-Net | 冻结 VAE，256² 至 256 token，U-Net 下采样 | Llama-3 8B，文本模块冻结 | 图像，DDPM 扩散 |
| [MMaDA](https://arxiv.org/abs/2505.15809) | 2025-05 | 8B | Show-o 的 MAGVIT-v2，码本 8,192，16× 下采样 | LLaDA-8B-Instruct | 图像，离散掩码扩散 |
| [OneCAT](https://arxiv.org/abs/2509.03498) | 2025-09 | 1.5B 与 3B，后者总参 9B | patch embedding，训练时经 InternViT 蒸馏，推理无 ViT | Qwen2.5-1.5B 与 3B-Instruct | 图像，多尺度自回归 + Infinity VAE |
| [Emu3.5](https://arxiv.org/abs/2510.26583) | 2025-10 | 34.1B | IBQ tokenizer，训练时经 SigLIP 蒸馏 | Qwen3 | 图像与视频，自回归，可选扩散解码 |
| [Ming-UniVision](https://arxiv.org/abs/2510.06590) | 2025-10 | 16B，2.8B 激活 | MingTok 三层连续 tokenizer，512² 至 256 token | Ling-lite | 图像，逐 token rectified flow |
| [Tuna-2](https://arxiv.org/abs/2604.24763) | 2026-04 | 7B | patch embedding，无视觉编码器 | Qwen2.5-7B-Instruct | 图像与视频，像素流匹配 |
| [SenseNova-U1](https://arxiv.org/abs/2605.12500) | 2026-05 | 8B 与 30B-A3B | NEO 两层卷积，无 encoder 与 VAE | 预训练 NEO | 像素流匹配，MLP 头 |
| [PixelUMM](https://arxiv.org/abs/2609.38597) | 2026-09 | 1.7B 与 8B | 16×16 patch 线性投影，MoT 双专家，无 encoder 与 VAE | Qwen3 | 图像与视频，像素流匹配 |
| [SenseNova-U1.5](https://arxiv.org/abs/2609.11929) | 2026-09 | 8B | 同 U1 | 理解分支预训练，生成分支随机初始化 | 像素流匹配，Pixel Shuffle 解码，至 4K |
| [WeGen2](https://arxiv.org/abs/2612.01618) | 2026-12 | 61B，7B 激活 | 干净与噪声输入各配 patchify，MLP unpatchify 解码 | Qwen3-VL 文本主干 | 图像，像素流匹配 |

### 2.3 仅满足一个条件

只满足一个条件的模型按满足的条件分为三类。

**仅 A，缺 T 与 O。** 这一类模型去掉了视觉编码器，图像经 patch 线性投影或浅层卷积直接进入主干，主干却继承自文本语言模型，输出也只有文本。继承的主干没有见过视觉输入，投影层本身又不携带语义，视觉表示因此缺少起点。最简的做法不作补偿，SOLO 只用 32×32 patch 线性投影，由后续训练让主干自行适应。多数工作则从三个方向补入语义。其一是蒸馏，EVE 与 HoVLE 在训练中分别向 CLIP 与 InternViT 对齐。其二是参数初始化，Mono-InternVL 新增视觉专家，并以 LLM 的 FFN 权重初始化。其三是结构设计，NEO 在主干前部加一段随机初始化的 pre-Buffer 承担早期视觉处理，并在注意力中为高与宽两个方向单独分配头维与频率基。

| 模型 | 时间 | 输入接口 | 主干初始化 |
| --- | --- | --- | --- |
| [EVE](https://arxiv.org/abs/2406.11832) | 2024-06 | patch embedding，训练时经 CLIP 蒸馏 | Vicuna-7B |
| [SOLO](https://arxiv.org/abs/2407.06438) | 2024-07 | 32×32 像素 patch 线性投影 | Mistral-7B |
| [Mono-InternVL](https://arxiv.org/abs/2410.08202) | 2024-10 | patch embedding 加 MLP | InternLM2-1.8B，视觉专家由 FFN 复制 |
| [HoVLE](https://arxiv.org/abs/2412.16158) | 2024-12 | holistic embedding，经 InternViT-300M 蒸馏 | InternLM2-1.8B |
| [EVEv2](https://arxiv.org/abs/2502.06788) | 2025-02 | 两层卷积 | Qwen2.5-7B |
| [NEO](https://arxiv.org/abs/2510.14979) | 2025-10 | 两层卷积 PEL，每 token 32 像素 | Qwen3-1.7B 与 8B，pre-Buffer 随机初始化 |
| [NEO-ov](https://arxiv.org/abs/2605.28820) | 2026-05 | 同 NEO | NEO |

**仅 T，缺 A 与 O。** 这一类模型的主干自随机初始化起就在文本、图像与视频上联合训练，输入却仍经预训练的 ViT，输出也只有文本。视觉语义已由 ViT 给出，主干要处理的主要是同一组参数如何在各模态之间分配。这类模型都是大规模 MoE，分配因此落在路由上。MiniMax-M4 在路由层按模态分开处理，文本与视觉各用一套路由规则。Youtu-VL 2.0 把分离推到 token 粒度，每个 token 的模态标签同时决定三件事，共享专家按模态切分而保留公共路由池，路由容量由文本与视觉各自的分位偏置调节，n-gram 查表记忆只在文本位置生效。

| 模型 | 时间 | 规模 | 输入接口 |
| --- | --- | --- | --- |
| [MiniMax-M3](https://huggingface.co/MiniMaxAI/MiniMax-M3) | 2026-06 | 428B，23B 激活 | 未公开，模型卡只载自训练第一步起即含混合模态 |
| [Youtu-VL 2.0](https://arxiv.org/abs/2611.40926) | 2026-11 | 32B，4B 激活 | Qwen3-VL ViT 初始化后先冻结，2×2 patch merger；主干 48 层、隐藏维 2,048 |
| [MiniMax-M4](https://github.com/MiniMax-AI/MiniMax-M4/blob/main/docs/MiniMax_M4_Technical_Report.pdf) | 2026-12 | 2.74T，66B 激活 | 631M ViT，CoCa 预训练后迁移；两级 MLP projector 从零训练 |

**仅 O，缺 A 与 T。** 这一类模型的非文本输出由与主干联合训练的模块给出，输入却仍经预训练编码器，主干也由既有模型初始化。理解所用的视觉表示来自语义编码器，生成所需的单元却要能还原像素，两者往往不是同一种表示，做法便按如何处理这一分歧分为三种。第一种让同一套离散单元兼顾两端，把语义编码器改造为量化器，单元并入词表后由主干直接预测，VILA-U 与 TokenFlow 的视觉塔均以 CLIP 初始化。第二种让两端各用一套表示，理解走 SigLIP，生成走 VQ 码本或 VAE，Janus-Pro 为生成另设输出头，BAGEL 则把主干复制为理解与生成两组专家。第三种完整保留既有 VLM 的视觉通路，只在输出端另加像素扩散头，HiUni 与 Beers 均从 Qwen3-VL-4B-Instruct 起步。

| 模型 | 时间 | 规模 | 输入接口 | 主干初始化 | 非文本输出 |
| --- | --- | --- | --- | --- | --- |
| [SEED](https://arxiv.org/abs/2307.08041) | 2023-07 | 2.7B | BLIP-2 ViT 加因果 Q-Former，VQ 码本 | OPT-2.7B，LoRA 微调 | 图像，离散码 |
| [AnyGPT](https://arxiv.org/abs/2402.12226) | 2024-02 | 7B | SEED，ViT 基、SpeechTokenizer、Encodec | LLaMA-2 7B | 图像、语音、音乐 |
| [VILA-U](https://arxiv.org/abs/2409.04429) | 2024-09 | 7B | CLIP 初始化的视觉塔，残差量化，码本 16,384 | LLaMA-2 7B | 图像，离散码 |
| [TokenFlow](https://arxiv.org/abs/2412.03069) | 2024-12 | 1B 至 14B | CLIP 初始化的语义编码器，双码本 | TinyLlama-1B、Llama-2 7B、Vicuna-13B | 图像，双码本索引 |
| [Janus-Pro](https://arxiv.org/abs/2501.17811) | 2025-01 | 1.5B 与 7B | SigLIP-Large-Patch16-384；生成用 VQ 码本 16,384 | DeepSeek-LLM 1.5B 与 7B | 图像，独立头出离散码 |
| [BAGEL](https://arxiv.org/abs/2505.14683) | 2025-05 | 7B 激活，14B 总参 | SigLIP2-so400m/14 与 VAE 双路 | Qwen2.5-7B，MoT 复制主干 | 图像，流匹配 |
| [Lavida-O](https://arxiv.org/abs/2509.19244) | 2025-09 | 8B 加 2.4B | SigLIP 视觉编码器，VQ-Encoder | LaViDa 8B，生成分支复制理解分支 | 图像，掩码扩散 |
| [HunyuanImage 3.0](https://arxiv.org/abs/2509.23951) | 2025-09 | 80B 总参，13B 激活 | 预训练 ViT 与 VAE 双路 | Hunyuan-A13B | 图像，扩散头 |
| [LLaDA2.0-Uni](https://arxiv.org/abs/2604.20796) | 2026-04 | 16B | SigLIP-VQ，码本 16,384 | LLaDA2.0-mini | 图像，扩散解码器 |
| [Rosetta](https://arxiv.org/abs/2607.00293) | 2026-07 | 3.77B，0.97B 激活 | 冻结的 Qwen3-VL ViT | Qwen3-0.6B 稀疏化升级 | 图像，连续扩散 |
| [Gestalt](https://arxiv.org/abs/2610.00576) | 2026-10 | 8B | IBQ 离散 token，码本 16,384，MRoPE | LLaDA-8B-Instruct | 图像，掩码扩散，另设 32 个 interplay token |
| [Intern Lumina U2](https://arxiv.org/abs/2610.20818) | 2026-10 | 16.9B，1.4B 激活 | 冻结 AToken，SigLIP2 初始化，8 码本各 4,096 项 | LLaDA2.0-mini | 图像、视频与 3D，多码本自回归头 |
| [HiUni](https://arxiv.org/abs/2611.26107) | 2026-11 | Qwen3-VL-4B 加 0.9B 生成头，另报 2B 共享与 2B MoT 对照 | Qwen3-VL 的语言对齐 ViT 与 patch merger，HiGate 另取未池化像素 | Qwen3-VL-4B-Instruct，理解通路复用 | 图像，像素扩散头 |
| [Beers](https://arxiv.org/abs/2612.03216) | 2026-12 | Qwen3-VL-4B 加 0.5B 解码头 | Qwen3-VL 的 ViT，浅层 patch embedding 另接门控残差 | Qwen3-VL-4B-Instruct | 图像，扩散头，含编辑 |

## 3 典型原生多模态大模型

| 模型 | A | T | O | 视觉单元 | 生成方式 |
|---|:---:|:---:|:---:|---|---|
| [Transfusion](https://arxiv.org/abs/2408.11039) | ✓ | ✓ | ✓ | VAE 潜变量块 | 文本自回归，图像扩散 |
| [SenseNova-U1.5](https://arxiv.org/abs/2609.11929) | ✓ | ✗ | ✓ | RGB 像素块 | 文本自回归，像素流匹配 |
| [JUICE](https://arxiv.org/abs/2610.28801) | ✗ | ✓ | ✓ | 连续语义特征 | 图文联合流匹配 |
| [Intern Lumina U2](https://arxiv.org/abs/2610.20818) | ✗ | ✗ | ✓ | 多码本索引 | 空间掩码扩散，位置内自回归 |

### 3.1 Transfusion

> [!question] 文本逐个 token 生成，图像的所有位置同时去噪。一个 Transformer 如何兼顾这两种生成方式？

<p align="center">
  <img src="assets/NativeMM/transfusion_fig1.png" alt="Transfusion 图 1，文本逐词预测与图像并行去噪" width="900">
</p>

**图文表示。** Transfusion 将文本 token 和图像块排在同一条序列中。文本保留离散的词表索引，图像先由 VAE 压缩为二维潜变量网格，再将相邻格点合成块，投影到主干的隐空间。每个图像块占据一个序列位置，保留连续取值。

**混合注意力。** 以一段文字、一幅图和后续文字为例，前文只能按顺序读取已有内容。图像去噪时，每个块都能看到前文和同一幅图的全部块，因而可以依据整幅图的布局修正局部细节。后文可以引用整幅图，图像却看不到后文。

训练时，文本位置预测下一个 token，图像位置预测加入潜变量的噪声。两项损失共同更新主干，$\lambda$ 控制图像损失的权重。
$$
\mathcal L=\mathcal L_{\mathrm{LM}}+\lambda\mathcal L_{\mathrm{Diff}}.
$$

> [!Summary] 原生性
> 预训练 VAE 负责图像压缩与重建，未使用跨模态对齐目标，满足 A。主干从第一步起就在图文数据上从零训练，图像去噪端随主干共同优化，因此也满足 T 和 O。

### 3.2 SenseNova-U1.5

> [!question] 去掉预训练视觉编码器和 VAE 后，模型如何从像素中学习视觉语义并生成图像？

<p align="center">
  <img src="assets/NativeMM/sensenova_u15_fig3.png" alt="SenseNova-U1.5 图 3，理解与生成分支" width="900">
</p>

**视觉输入。** SenseNova-U1.5 沿用 NEO 系列的 encoder-free 架构。原始图像经过两层步长分别为 16 和 2 的卷积，每个 $32\times32$ 像素块映射为一个视觉 token。以 $1024\times1024$ 的图像为例，主干接收 $32\times32$ 个视觉 token，与文本 token 拼接成一条序列。主干前部随机初始化的 Pre-Buffer 承担早期视觉处理。

**理解与生成。** 理解分支继承预训练权重，生成分支随机初始化，两者通过共享自注意力交换信息。文本沿用自回归预测，图像直接在 RGB 空间中做流匹配。生成端将隐状态排回二维网格，再由空间解码器逐级还原像素，使相邻块在确定边界像素时能利用彼此的信息。

> [!Summary] 原生性
> 视觉输入不依赖预训练语义编码器，像素生成端最终与主干联合优化，满足 A 和 O。理解分支继承了预训练语言模型的权重，因此不满足 T。

### 3.3 JUICE

> [!question] 同时生成一幅图和一段描述时，能否让尚未完成的图像与文字相互修正？

<p align="center">
  <img src="assets/NativeMM/juice_fig1.png" alt="JUICE 图 1，联合去噪架构与三类任务的时间设置" width="900">
</p>

**连续表示。** JUICE 用冻结的 SigLIP2 和 Flan-T5-Small 分别提取图像与文本特征。两种模态都在连续空间中去噪，同一份特征既可以作为已知条件，也可以作为生成目标。文本生成由此摆脱了逐词解码的顺序约束，但语义相近的句子也更难逐词区分。

**二维时间域。** 图像和文本各有一个去噪时间。时间为 1 的位置保持干净，为其他位置提供条件。时间小于 1 的位置仍需去噪。文生图时固定文本，图像描述时固定图像。视觉问答还可以在文本内部区分不同位置，固定图像和问题，只对答案去噪。

联合生成时，主干通过联合注意力读取当前的图文状态，先算出两种模态各自的更新方向，再同时推进两路。下一步，文字可以依据逐渐清晰的画面调整描述，图像也可以依据更新后的文字修正构图。

> [!Summary] 原生性
> 图像输入依赖经过图文对齐的 SigLIP2，不满足 A。主干 MM-RiT 从零联合训练，直接预测图像和文本的连续表示，满足 T 和 O。

### 3.4 Intern Lumina U2

> [!question] 每个视觉位置使用 8 个离散码，如何保留码间依赖，又不把主干序列拉长到原来的 8 倍？

<p align="center">
  <img src="assets/NativeMM/lumina_fig3.png" alt="Intern Lumina U2 图 3，掩码扩散主干与多码本自回归头" width="900">
</p>

**多码本输入。** 单个离散索引能区分的局部模式受码本容量限制。AToken 为每个视觉位置分配 8 个索引，每个索引取自容量为 4,096 的码本。U2 分别查表得到 8 个嵌入，将它们拼接后投影为一个向量。这样，一幅含 $N$ 个视觉位置的图像仍只占用主干的 $N$ 个序列位置。

**空间并行与位置内自回归。** 掩码扩散以视觉位置为单位，同一位置的 8 个码一起被掩盖。每轮去噪时，主干并行计算多个被掩位置的隐状态。对于其中一个位置，输出头以隐状态 $h$ 和已经生成的码为条件，依次预测其余各码。
$$
p(c\mid h)=\prod_{k=1}^{8}p(c_k\mid h,c_{<k}).
$$
因此，预测第 8 个码时可以利用前 7 个码，额外的串行计算只发生在输出头中，无须为每个码重新运行主干。

> [!Summary] 原生性
> AToken 由 SigLIP2 初始化，主干继承 LLaDA2.0-mini，因此不满足 A 和 T。多码本预测头从零初始化并随主干训练，满足 O。

---

## 参考文献

- Chameleon Team. Chameleon: Mixed-Modal Early-Fusion Foundation Models. 2024. [arXiv:2405.09818](https://arxiv.org/abs/2405.09818)
- Yu et al. Scaling Autoregressive Multi-Modal Models: Pretraining and Instruction Tuning（CM3Leon）. 2023. [arXiv:2309.02591](https://arxiv.org/abs/2309.02591)
- ERNIE Team. ERNIE 5.0 Technical Report. 2026. [arXiv:2602.04705](https://arxiv.org/abs/2602.04705)
- Zhou et al. Transfusion: Predict the Next Token and Diffuse Images with One Multi-Modal Model. 2024. [arXiv:2408.11039](https://arxiv.org/abs/2408.11039)
- Wang et al. Emu3: Next-Token Prediction is All You Need. 2024. [arXiv:2409.18869](https://arxiv.org/abs/2409.18869)
- Han et al. JPEG-LM: LLMs as Image Generators with Canonical Codec Representations. 2024. [arXiv:2408.08459](https://arxiv.org/abs/2408.08459)
- Lumina Team. Lumina-mGPT 2.0. 2025. [arXiv:2507.17801](https://arxiv.org/abs/2507.17801)
- CoRe. 2026. [arXiv:2611.31397](https://arxiv.org/abs/2611.31397)
- BAAI. Emu3.5: Native Multimodal Models are World Learners. 2025. [arXiv:2510.26583](https://arxiv.org/abs/2510.26583)
- Chandrasegaran et al. Text-to-Image Generative Modeling Without Language Pretraining（Halcyon）. 2026. [arXiv:2610.26863](https://arxiv.org/abs/2610.26863)
- Pixel is All You Need. 2026. [arXiv:2611.22820](https://arxiv.org/abs/2611.22820)
- Li et al. JUICE: Unified Multimodal Modeling in Pretrained Representation Spaces. 2026. [arXiv:2610.28801](https://arxiv.org/abs/2610.28801)
- Gestalt Team. Gestalt: Large Multimodal Interplay Model. 2026. [arXiv:2610.00576](https://arxiv.org/abs/2610.00576)
- Liu et al. Rosetta: Composable Native Multimodal Pretraining. 2026. [arXiv:2607.00293](https://arxiv.org/abs/2607.00293)
- Zhang et al. Youtu-VL 2.0: Unlocking Native Multimodal Intelligence with Modality-Aware Capacity, Routing, and Memory. 2026. [arXiv:2611.40926](https://arxiv.org/abs/2611.40926)
- Tao et al. Multimodal Flow: Unified Flow Modeling of Language and Vision in Embedding Spaces（MF-1）. 2026. [arXiv:2609.40362](https://arxiv.org/abs/2609.40362)
- Unified Continuous Diffusion for Multimodal Modeling. 2026. [arXiv:2612.06732](https://arxiv.org/abs/2612.06732)
- Yu et al. Intern Lumina U2: A Multi-Codebook Diffusion Large Language Model for Omni-Visual Understanding and Image Generation. 2026. [arXiv:2610.20818](https://arxiv.org/abs/2610.20818)
- Lu et al. AToken. 2026. [github.com/apple/ml-atoken](https://github.com/apple/ml-atoken)
- Shukor et al. Scaling Laws for Native Multimodal Models. ICCV 2025. [arXiv:2504.07951](https://arxiv.org/abs/2504.07951)
- Wu et al. Scaling Native Multimodal Pre-Training From Scratch. 2026. [arXiv:2607.22043](https://arxiv.org/abs/2607.22043)
- Wei et al. PixelUMM: Encoder-Free Unified Image and Video Understanding and Generation. 2026. [arXiv:2609.38597](https://arxiv.org/abs/2609.38597)
- Liu et al. Tuna-2: Pixel Embeddings Beat Vision Encoders for Multimodal Understanding and Generation. 2026. [arXiv:2604.24763](https://arxiv.org/abs/2604.24763)
- Zhuang et al. WeGen2: Native Pixel-Space Modeling for Unified Multimodal Creation. 2026. [arXiv:2612.01618](https://arxiv.org/abs/2612.01618)
- ERNIE Team. HiUni: Harmonizing Understanding and Generation in Shared Visual Space. 2026. [arXiv:2611.26107](https://arxiv.org/abs/2611.26107)
- Zhang et al. Beers: Unlocking Pixel-Space Generation in Pretrained Vision-Language Model. 2026. [arXiv:2612.03216](https://arxiv.org/abs/2612.03216)
- Tong et al. Beyond Language Modeling: An Exploration of Multimodal Pretraining. 2026. [arXiv:2603.03276](https://arxiv.org/abs/2603.03276)
- Lu et al. Unified-IO 2. 2023. [arXiv:2312.17172](https://arxiv.org/abs/2312.17172)
- Gemini Team. Gemini: A Family of Highly Capable Multimodal Models. 2023. [arXiv:2312.11805](https://arxiv.org/abs/2312.11805)
- Zhan et al. AnyGPT. 2024. [arXiv:2402.12226](https://arxiv.org/abs/2402.12226)
- Ge et al. Planting a SEED of Vision in Large Language Model. 2023. [arXiv:2307.08041](https://arxiv.org/abs/2307.08041)
- Wu et al. VILA-U: a Unified Foundation Model Integrating Visual Understanding and Generation. ICLR 2025. [arXiv:2409.04429](https://arxiv.org/abs/2409.04429)
- Dong et al. TokenFlow: Unified Image Tokenizer for Multimodal Understanding and Generation. CVPR 2025. [arXiv:2412.03069](https://arxiv.org/abs/2412.03069)
- Chen et al. Janus-Pro: Unified Multimodal Understanding and Generation with Data and Model Scaling. 2025. [arXiv:2501.17811](https://arxiv.org/abs/2501.17811)
- Deng et al. BAGEL: Emerging Properties in Unified Multimodal Pretraining. 2025. [arXiv:2505.14683](https://arxiv.org/abs/2505.14683)
- Xin et al. Lavida-O: Elastic Large Masked Diffusion Models for Unified Multimodal Understanding and Generation. ICLR 2026. [arXiv:2509.19244](https://arxiv.org/abs/2509.19244)
- HunyuanImage 3.0 Team. HunyuanImage 3.0 Technical Report. 2025. [arXiv:2509.23951](https://arxiv.org/abs/2509.23951)
- Défossez et al. Moshi. 2024. [arXiv:2410.00037](https://arxiv.org/abs/2410.00037)
- Liu et al. World Model on Million-Length Video and Language with Blockwise RingAttention（LWM）. 2024. [arXiv:2402.08268](https://arxiv.org/abs/2402.08268)
- Wu et al. Liquid. 2024. [arXiv:2412.04332](https://arxiv.org/abs/2412.04332)
- Xie et al. Show-o. ICLR 2025. [arXiv:2408.12528](https://arxiv.org/abs/2408.12528)
- Shi et al. LMFusion: Adapting Pretrained Language Models for Multimodal Generation. 2024. [arXiv:2412.15188](https://arxiv.org/abs/2412.15188)
- Kou et al. Orthus: Autoregressive Interleaved Image-Text Generation with Modality-Specific Heads. 2024. [arXiv:2412.00127](https://arxiv.org/abs/2412.00127)
- Yang et al. MMaDA: Multimodal Large Diffusion Language Models. 2025. [arXiv:2505.15809](https://arxiv.org/abs/2505.15809)
- Inclusion AI. Ming-UniVision: Joint Image Understanding and Generation with a Unified Continuous Tokenizer. 2025. [arXiv:2510.06590](https://arxiv.org/abs/2510.06590)
- Li et al. OneCAT: Decoder-Only Auto-Regressive Model for Unified Understanding and Generation. 2025. [arXiv:2509.03498](https://arxiv.org/abs/2509.03498)
- Diao et al. Unveiling Encoder-Free Vision-Language Models（EVE）. 2024. [arXiv:2406.11832](https://arxiv.org/abs/2406.11832)
- Diao et al. EVEv2. 2025. [arXiv:2502.06788](https://arxiv.org/abs/2502.06788)
- Chen et al. SOLO: A Single Transformer for Scalable Vision-Language Modeling. TMLR. [arXiv:2407.06438](https://arxiv.org/abs/2407.06438)
- Luo et al. Mono-InternVL. 2024. [arXiv:2410.08202](https://arxiv.org/abs/2410.08202)
- Tao et al. HoVLE. 2024. [arXiv:2412.16158](https://arxiv.org/abs/2412.16158)
- Diao et al. From Pixels to Words: Towards Native Vision-Language Primitives at Scale（NEO）. ICLR 2026. [arXiv:2510.14979](https://arxiv.org/abs/2510.14979)
- Diao et al. From Pixels to Words: Towards Native One-Vision Models at Scale（NEO-ov）. 2026. [arXiv:2605.28820](https://arxiv.org/abs/2605.28820)
- Diao et al. SenseNova-U1: Unifying Multimodal Understanding and Generation with NEO-unify Architecture. 2026. [arXiv:2605.12500](https://arxiv.org/abs/2605.12500)
- Diao et al. SenseNova-U1.5: Towards Native Unified Visual Intelligence. 2026. [arXiv:2609.11929](https://arxiv.org/abs/2609.11929)
- Meituan LongCat Team. LongCat-Next: Lexicalizing Modalities as Discrete Tokens. 2026. [arXiv:2603.27538](https://arxiv.org/abs/2603.27538)
- Inclusion AI. LLaDA2.0-Uni. 2026. [arXiv:2604.20796](https://arxiv.org/abs/2604.20796)
- Gemma Team. Gemma 4 Technical Report. v2, 2026-07. [arXiv:2607.02770](https://arxiv.org/abs/2607.02770)
- MiniMax. MiniMax-M3 模型卡. [huggingface.co/MiniMaxAI/MiniMax-M3](https://huggingface.co/MiniMaxAI/MiniMax-M3)
- MiniMax. MiniMax-M4: Scaling Model Intelligence Under Compute Constraints. Technical Report, 2026-12. [github.com/MiniMax-AI/MiniMax-M4](https://github.com/MiniMax-AI/MiniMax-M4/blob/main/docs/MiniMax_M4_Technical_Report.pdf)
