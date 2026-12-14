---
tags:
  - mllm/family
  - mllm/native-mm
aliases:
  - Native Multimodal
  - Natively Multimodal
  - 原生多模态
  - NEO
  - JUICE
  - Intern Lumina U2
  - Gemma 4 12B
  - MiniMax-M4
family: Native Multimodal Models
org: 多机构（Meta、Google DeepMind、MiniMax、商汤、Shanghai AI Lab 等）
years: 2023–2026
status: draft
updated: 2026-12-13
latest: MiniMax-M4、WeGen2、Unified Continuous Diffusion
encoder: 输入编码器不含语义预训练（patch 投影、卷积、VQ 或 FSQ tokenizer）；仅 T 与 T+O 类沿用 ViT 或冻结 SigLIP 2
connector: 无独立 connector（A 类）；MLP 投影（仅 T 类）
posenc: 1D RoPE 为主；T/H/W 解耦（NEO）；2D 坐标编码（Gemma 4 12B）
backbone: 随机初始化的 dense 或 MoE Transformer
fusion: early fusion 为主，A/T/O 三条件见定义
posttrain: SFT、Flow-GRPO、多专家 RL 加 on-policy 蒸馏
---
# 原生多模态大模型

> [!summary] TL;DR
> 原生多模态大模型要求**理解与生成所需的参数全部在多模态数据上从零联合训练**。这一要求可分解为三个可分别成立的条件，**A** 要求输入映射不含以跨模态对齐目标预训练的权重，**T** 要求主干随机初始化且自第一步起即含多模态数据，**O** 要求非文本单元由与主干联合优化的输出端产生。三项全满足的模型以研究线为主，按输出端分为**离散自回归**（Chameleon、Emu3）与**连续扩散与流匹配**（Transfusion、Pixel is All You Need）两条路线，工业界的例子是 ERNIE 5.0。encoder-free 输入由 EVE、NEO 发展而来，Gemma 4 12B 将其与从零训练结合。大规模模型多只满足 T，如 MiniMax-M4。2026 年的代表工作检验能否在冻结表示空间内对称联合生成（JUICE、MF-1）。

<p align="center">
  <img src="assets/NativeMM/three_conditions.svg" alt="three conditions" width="1000">
</p>

## 1 定义

### 1.1 什么是原生多模态大模型

原生多模态大模型指理解与生成所需的参数都在多模态数据上从零联合训练、不借助独立预训练的语义编码器或生成器的大模型。其定义分解为三个可分别成立的条件，依次约束输入映射、主干与输出端的参数。记文本输入为 $x^{\text{txt}}$，图像、视频或音频等非文本输入为 $x^{m}$。前向过程分为三段。输入映射 $E_m(\cdot;\phi_m)$ 将各模态信号转为向量序列，参数为 $\theta$ 的 Transformer 主干 $F_\theta$ 对整条序列建模，输出端以参数 $\psi$ 给出下一个单元的分布。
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

> 以重建为目标单独训练的模块不影响定义 1 与定义 3。输入端的 VQ、FSQ tokenizer 与 VAE 编码器即使单独训练并冻结，也不含以跨模态对齐目标预训练的权重，满足定义 1。输出端的 VQ、VAE、codec 解码器与级联精修器只把 $y^m$ 还原为信号，不计入 $\psi$；判据是精修器不改变 $y^m$ 所表达的内容，只补细节，如 ERNIE 5.0 的扩散精修器只提升分辨率。
> 定义 1 与融合位置无关。各模态在第一层即并入同一序列，称为 early fusion。先经模态专属编码器、再在深层合并，称为 late fusion。专属编码器若从零联合训练，模型仍满足定义 1。

### 1.2 为什么需要原生多模态

**拼接式路线的三处限制。** 表示层面，视觉信息由独立编码器提取，主干只能接收编码器输出，视觉容量因此受编码器规模约束。SOLO 将其展开为四点：视觉容量受制于比 LLM 小一个数量级的编码器；异构结构使既有软硬件基础设施难以复用；缩放分析须同时计入编码器、connector 与 LLM 三个组件；编码器预设的预处理规格（如固定正方形分辨率）妨碍高分辨率与非常规长宽比输入。Chameleon 补充另一条：分模态的编码器与解码器难以在任意位置生成交错的图文文档。训练层面，多模态能力须经分阶段对齐获得，各组件按阶段解冻，且两模态的优化存在不对称（Scaling Native Multimodal Pre-Training From Scratch）。

**原生结构消除了哪些。** 非文本信号与文本 token 自第一层起进入同一序列，视觉 token 与文本 token 可在任意位置交错，交错生成与交错理解不再需要额外的接口设计。主干与生成模块属同一个优化对象，缩放分析不必再拆分编码器、connector 与 LLM 三段，异构组件带来的基础设施与预处理规格约束随之消失。训练目标在同一个优化问题中给出，多项损失在同一组权重上配平，组件统一更新，不存在分阶段解冻。部署上，encoder-free 设计免去独立编码器并减少显存碎片（Gemma 4）。

**未被消除的部分与新增代价。** 同一预算下的对照表明 early fusion 与 late fusion 的验证损失接近，前者以更少参数达到，因此 late fusion 没有内在优势，early fusion 的收益也不在同等规模下的能力上限，而在较小参数量、训练效率与部署简单（Scaling Laws for NMMs，457 个模型）。从零联合预训练要求大规模交错语料，且视觉对数据量的依赖强于语言（Beyond Language Modeling）。视觉输入的离散化有损，Chameleon 自述其图像 tokenizer 对文本密集图像的还原能力构成核心弱点，限制了重度 OCR 任务。两模态共用一套权重时容量相互竞争，训练后期出现 norm 增长与 loss 发散，需 QK-Norm、z-loss 与归一化重排加以约束（Chameleon）。

## 2 现有原生多模态大模型

### 2.1 三个条件全部满足

下表中的模型满足全部三个条件。差异集中在输出端：生成单元取离散码本索引还是连续表示，监督取词表交叉熵还是扩散或流匹配。两个选择在多数模型上重合，故按离散自回归与连续扩散两条路线分述。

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

### 3.1 SenseNova-U1.5：encoder-free 输入与统一视觉生成

这一系列从 NEO 起把视觉输入从语义编码器中解放出来，主干继承预训练语言模型；NEO-ov 延续理解方向，NEO-unify 引入统一生成，SenseNova-U1 与 U1.5 在同一接口上扩展。本节以 U1.5 为主，输入通路的装置承自前代。它在三项条件里缺 T：理解分支来自预训练，生成分支随机初始化并只在冻结的理解分支上以像素流匹配训练，此后两流才联合优化。

<p align="center">
  <img src="assets/NativeMM/sensenova_u15_fig3.png" alt="sensenova u15 fig3" width="1140">
</p>

**视觉接口。** 视觉与文本走同一条序列，视觉 token 之间以 `<img>` 与 `</img>` 界定。像素经两层卷积进入主干，中间接 GELU，二维正弦位置编码加在两层之间：
$$x_v=\mathrm{Conv}_2\big(\mathrm{GELU}(\mathrm{Conv}_1(I))+\mathrm{PE}\big).$$
第一层步长 16，第二层步长 2，每个视觉 token 覆盖 32×32 像素。位置编码放在两层之间而非加在输入端，第一层先抽取局部 patch 特征，第二层再按 token 网格注入坐标并兼作像素重排。接口不做语义抽象，单个 token 的输出目标是 $3\times32\times32$ 个像素值，序列因此短而每个位置承载的信息多，这是 near-lossless 的字面含义，也决定了理解任务的空间精度要在主干内部重新学出来。

**位置编码。** 位置信息由 T/H/W 解耦的 Native-RoPE 给出，三个轴的频率基不同：
$$\Theta_T=\{\beta_T^{-2k/d}\}_{k},\quad \Theta_H=\{\beta_H^{-4i/d}\}_{i},\quad \Theta_W=\{\beta_W^{-4j/d}\}_{j},\qquad \beta_T=5\times10^{6},\ \beta_H=\beta_W=10^{4}.$$
文本只保留时间轴，高宽索引置零；同一图像的全部 token 共享一个时间值，高与宽自 (0,0) 起逐位置递增。单图、多图与视频因此落在同一套坐标里，由时间轴区分第几幅图、由高宽轴区分图像内位置，不必为每种输入改结构。时间轴频率基取 $5\times10^6$，为 U1 的设定，U1.5 未重述。在语言模型原有的 RoPE 通道里安置高宽，会使这些通道在文本位置上被置零，从而损害语言能力；语言模型的频率基又低于视觉编码器所需。

**主干接入。** 预训练语言主干承接新模态而不损原有能力，靠的是一组改动。前代在原有时间维之外新增高宽维，三个轴各配一套 Q/K 投影与归一化，head 维因此变长；U1 起把三轴的 Q/K 投影与归一化并成一套共享参数，QK 参数量减半，各轴频率缩放保持不变，head 维按 T/H/W 在原有维内重分为 64/32/32，接入空间坐标因此不新增参数。融合的代价用两段训练收回，先冻结其余部分只微调注意力相关层，精度回到融合前再放开全模型。主干前部另设一段随机初始化的 Pre-Buffer 承担早期视觉处理，后段继承预训练语言模型，预训练结束后两段合并。两流在同一主干中共存，共享 self-attention 是唯一的交换面，Q/K/V、输出投影、归一化与前馈按 token 类型分属；可见性单向截断，干净 token 不可见噪声 token。

**输出端。** 理解输出为词表上的线性头，生成由像素流匹配直接在 RGB 上给出，不经 VAE。轨迹与速度取
$$z_t=t\,x+(1-t)\,\sigma_R\,\epsilon,\qquad v_\theta=\frac{\hat x_\theta-z_t}{1-t},\qquad \sigma_R=\sigma_0\sqrt{N/N_0},\quad N=\frac{HW}{32^2}.$$
噪声尺度按 token 数的平方根增长。若沿用单位方差的先验，同一流时间在不同分辨率下对应的信噪比并不相同，平方根缩放使每个 token 的噪声能量大体不随分辨率漂移；$\sigma_R$ 归一化后经一个正弦 MLP 编码，与时间步嵌入相加，去噪器因此显式知道面对的分辨率。U1.5 把逐 patch 的 MLP 头换成空间解码器，隐状态先重排为 $B\times d\times h\times w$ 网格，按 2、2、8 三级 Pixel Shuffle 上采样，级间插入 3×3 卷积，使相邻 patch 在像素定型前交换信息，分辨率扩至 4K。换解码器的动机在逐 patch 独立输出这条路径本身，每个 token 单独回归自己的 $3\times32^2$ 个像素值，拼缝处的颜色、纹理与几何无法联合确定，低分辨率下只是轻微不连续，高分辨率下成为结构性缺陷。总损失为三项加权和，
$$\mathcal{L}=\lambda_{\text{AR}}\mathcal{L}_{\text{AR}}+\lambda_{\text{Flow}}\mathcal{L}_{\text{Flow}}+\lambda_{\text{Perc}}\mathcal{L}_{\text{Perc}},$$
感知项取 LPIPS，负责局部结构与纹理的一致性。后训练在监督微调之后加入多专家强化学习与 on-policy 蒸馏，前者按任务分专家，后者把多个专家蒸馏回单一生成分支。

### 3.2 JUICE：冻结表示空间中的对称联合生成

多数统一模型对两种模态非对称处理：语言模型生成文本，外接扩散头生成图像，同时含两者的输出按固定顺序产生，先出的一项无法依据后出的一项调整。把视觉接到已训好的语言模型上同样有代价，语言先验会压制视觉表征。JUICE 因此换个做法，让两个模态成为同一类对象，都先经冻结编码器变为连续状态，主干 MM-RiT 从零训练，输出经固定解码器还原。三项条件里它缺 A，从零训练换来的正是对称。两个模态地位相同，哪一个是条件、哪一个是目标由时间取值决定，顺序概念因此不存在。

<p align="center">
  <img src="assets/NativeMM/juice_fig1.png" alt="juice fig1" width="1180">
</p>

**表示接口。** 图像与文本的干净表示由冻结编码器给出，再逐模态归一化，使特征尺度与扩散噪声相匹配：
$$h_m=E_m(x_m),\qquad z^m=N_m(h_m),\qquad m\in\{i,t\},$$
默认编码器为 SigLIP2 与 Flan-T5-Small。编码器不动是整条路线的前提，同一份特征因此既可作生成目标，又可作条件，两种用途无须各建一套表示。解码端同样固定，图像用编码器自带的 Scale-RAE 解码器，文本用一个轻量并行解码器，一次前向把全部生成状态映射为 token，省去自回归的逐 token 解码。代价落在生成目标所选的表示空间上：相邻状态在语义上仍相近，从干净状态附近取回的状态仍表达同一内容，字面却已改变，文本因此能承担语义任务，逐词复现原文的能力则弱于离散基线。

**二维时间域。** 每个模态各持一个时间 $t_m\in[0,1]$，$t_m=1$ 表示该模态作为干净条件，$t_m<1$ 表示它仍待生成。一对时间 $(t_i,t_t)$ 落在单位方格内，一个任务即方格中的一条路径。$t_t=1$ 是文生图，$t_i=1$ 是图像描述或问答，两者都小于 1 是联合生成。联合生成穿过方格内部，两条边对应两个方向的条件任务。单个网络从一对带噪状态同时预测两个干净状态，
$$(\hat z^i,\hat z^t)=f_\theta\big(z^i_{t_i},z^t_{t_t};\,t_i,t_t\big).$$
粒度还能继续下推，视觉问答把图像与问题停在 1、答案位置置于小于 1。角色由时间取值区分，不靠掩码、可见性截断或另设标记，因为两个模态互不为因果，没有可截断的方向。

**模态专属噪声配置。** 两个表示空间的维度、尺度与几何不同，噪声配置因此各配一套。噪声尺度各设一个，$\sigma_i\neq\sigma_t$，默认 1 与 2，与归一化后两个空间各自的统计相匹配。噪声水平的分布也各自变换，
$$t_m=S_{\alpha_m}(u_m),\qquad S_\alpha(u)=\frac{u}{\alpha+(1-\alpha)u},$$
基础时间 $u_m$ 取自 logit-normal。图像取 $\alpha_i=\sqrt{n_id_i/4096}$，$n_i$ 为图像 token 数、$d_i$ 为其维度，移位把概率质量推向更噪的一端；文本取 $\alpha_t=1$ 不移位。理由是维度高的特征在中等噪声下仍保留大量信息，需要让模型更常看到以噪声为主的状态。采样时两条流按同一进度 $s$ 各自取 $t_m=S_{\alpha_m}(s)$，图像时间因此整条路径上都低于文本时间，更久停留在以噪声为主的状态。

**分模态投影与联合注意力。** 两路先投影到同一隐宽，位置编码各按本模态的维数给出，图像用二维 RoPE，文本用一维。块内分模态的 Q/K/V 投影从各自的归一化输出取出，两路拼接后在整条序列上做一次注意力，再由各自的输出投影送回原特征维度，前馈也各一套。共享的只有这一次注意力，它也是两个模态唯一的交换面。角色不占参数，由时间信号携带。每个模态另有四个可学的时间 token，各自加上本流平均时间的嵌入后一并接到文本流末尾，参与同一次注意力；每个 token 另按自己的时间取一个加性嵌入，$\boldsymbol h_j\leftarrow\boldsymbol h_j+W_m\mathrm{MLP}_m(\mathrm{emb}(t_j))$，条件位置取 $t_j=1$。时间只走这条加性通路，块内不作 AdaLN 式的尺度与移位调制，$W_m$ 零初始化使训练从没有时间条件的状态出发。

**混合去噪训练。** 加噪后的状态按线性插值 $z^m_\tau=(1-\tau)\epsilon+\tau z^m$ 给出，网络输出干净状态而非速度，因为输出位置与解码器的输入位置一致，采样末端无须再作变换；速度由 $\hat v_\theta=(\hat z^m-z^m_\tau)/d(\tau)$ 还原，$d(\tau)=\max(1-\tau,0.05)$ 在 $\tau$ 接近 1 时兜底分母。预测与目标的速度同除一个 $d(\tau)$，速度匹配因此等价于对干净状态加权的去噪损失，权重为 $1/d(\tau)^2$。损失只在被加噪的目标位置上平均，干净条件位置与文本补齐不计，两个模态的项按 $\lambda_i$ 与 $\lambda_t$ 加权后相加。训练在两类区域上混合：只训一个方向的模型在另一方向上失效，只训方格内部的模型从未见过推理时严格干净的条件。规则是在采样会经过的地方训练。

**引导与耦合采样。** 条件引导在速度空间做，强化条件所贡献的部分。训练时不丢弃条件，模型也就没有可学习的空 token，参照改为把条件替换成模型见过的无信息输入，图像条件置于它的噪声端，文本条件换成一句泛化字幕的干净状态。联合生成采用耦合采样，两个速度场都从当前联合状态算出之后才更新任一流，每一步因此都以对方正在演化的状态为条件。独立采样把另一支留在初始噪声上，生成的图像与文本便可能互不对应；顺序采样先跑完一支再以它为条件跑另一支，又回到固定次序。耦合是这一步最直接的写法，也是没有模态需要先走这一性质在推理端的全部实现。

### 3.3 Intern Lumina U2：多码本离散接口

统一多模态生成的路线各付一处代价：离散自回归与文本建模天然对齐，但单码本 tokenizer 把每个视觉位置的全部信息压成一个索引，容量不足；连续与混合路线保留更丰富的视觉表示，却让文本与图像分居两个表示空间、各配一个优化目标；离散掩码扩散让两种模态共用同一个掩码预测目标，理解与生成只差哪些位置被掩、哪些作条件，已训好的文本扩散主干可直接承接，剩下的仍是容量。Intern Lumina U2 把每个视觉位置表示为一组码本索引而非一个，理解与生成共用这一接口。三项条件里它只满足输出原生，输入用由 SigLIP2 初始化并冻结的 tokenizer，主干继承既有的文本扩散模型。

<p align="center">
  <img src="assets/NativeMM/lumina_fig3.png" alt="lumina fig3" width="1180">
</p>

**视觉位置。** 接口的单位是一个视觉位置，其内容是 $K$ 个码而非一个。AToken 把图像、视频与 3D 资产编码到同一 4D 潜空间，其离散配置对潜格每个位置做 FSQ，码本数 $K=8$、每本容量 4,096，一个位置因此由 $c=(c_1,\dots,c_K)$ 给出，即 visual token。AToken 由预训练 SigLIP2 初始化并联合优化重建与理解，码本身既带语义结构又支持还原，训练期间冻结。整套序列写成 $[L,K]$ 的张量，一列对应一个码本，视觉位置的一行就是它的 $K$ 个码，文本与结构 token 的一行由同一个 token 复制 $K$ 份填入、读出时只取第一列。图像按 $(t,h,w)=(4,16,16)$ 切 patch，行主序展平，每行末尾插入一个行分隔符，一张 256² 图像因此占 $16\times17$ 个位置，多出的一列即分隔符。视频与 3D 只保留非空位置。主干沿用一维 RoPE 而不引入二维或三维方案，以保留预训练所得的位置先验，空间与时空布局改由分隔 token 承担。

**输入接口。** 记一张图有 $N$ 个视觉位置。处理每位置的 $K$ 个码有三种做法，前两种各有代价。展平为 $K$ 个独立 token 使序列长度变为 $NK$；保留单 token 却独立预测 $K$ 个码则丢弃码间依赖。采用的做法把 $K$ 个码在进入主干前合成一个向量。每个码本各配一张嵌入表，表的前 4,096 项为码，其后为掩码项与各模态的行、帧、层分隔符；位置被掩时 $K$ 个码全部替换为该表的掩码项。$K$ 个嵌入拼接后经一次线性投影进入主干：
$$x=W_{\text{in}}\big[E_1(c_1);E_2(c_2);\dots;E_K(c_K)\big],\qquad W_{\text{in}}\in\mathbb{R}^{d\times Kd},$$
其中 $d=2048$，$W_{\text{in}}$ 将 $Kd=16384$ 维映射回 $d=2048$ 维。拼接先于主干，序列长度因此与 $K$ 无关；各本独立嵌入，视觉码无须并入文本词表，也不必用索引偏移区分码本。三种表组织的消融支持这一点，各本独立的 next-code top-1 高出逾十个标准误且差距随码本序扩大，相对偏移方案只多 1.9% 接口参数，共用文本词表的分类器则需 2.35 倍峰值显存。

**输出接口。** 记该位置的主干末层隐状态为 $h\in\mathbb{R}^{d}$，码间依赖按码本序自回归分解：
$$p(c\mid h)=\prod_{k=1}^{K}p\big(c_k\mid h,c_{<k}\big).$$
分解由一个 6 层、宽 $d$ 的因果 Transformer 实现，沿码本维工作，其输入称深度序列，长度固定为 $K$。首元素为 $q+s_1$，$q=W_qh+b_q$ 是主干隐状态的线性投影，$s_k$ 为可学的位置嵌入；$k\ge2$ 的元素为 $e_{k-1}+s_k$，即前一个码的嵌入加该位置嵌入，嵌入直接复用输入的码本表。每个块另经 adaLN 以 $q+u_k$ 为条件，主干输出因此在每一步都直接调制预测。第 $k$ 位的输出由该码本专属的分类器 $W^{\text{out}}_k\in\mathbb{R}^{4096\times d}$ 映射为 logits。训练用 teacher forcing，深度序列由真值码构成 $[q+s_1,e^{\text{gt}}_1+s_2,\dots,e^{\text{gt}}_{K-1}+s_K]$，因头部因果，一次前向即得全部 $K$ 个码的 logits。推理时真值不可得，逐个采样再回填嵌入，$K$ 步完成一个位置，不同位置之间始终并行。

**与掩码扩散的耦合。** 头部沿码本维串行，主干在空间维并行，两者的代价随之分开。主干承担 $\mathcal{O}(N)$ 个位置的建模，头部只处理长度为 $K$ 的序列，序列长度不随 $K$ 增长。监督的形状也分开。视觉目标的全位置共用一个掩码率 $\rho=\cos(\pi u/2)$，被掩位置的 $K$ 个码全部受监督，该位置的损失取各码交叉熵的均值，
$$\ell_{\text{vis}}(j)=\frac{1}{K}\sum_{k=1}^{K}-\log p\big(c^{\text{gt}}_k\mid h,c^{\text{gt}}_{<k}\big),$$
除以 $K$ 使一个视觉位置与一个文本 token 等权。文本的做法相反，按 $B=32$ 分块后每块独立取掩码率，块内位置各自加掩。总损失在文本与视觉的受监督位置上统一平均，另加 $10^{-3}$ 的 MoE 负载均衡项。采样时一个位置的置信度取 $K$ 个码概率的均值，$\sigma=K^{-1}\sum_k\pi_k(\hat c_k)$，其中 $\pi_k$ 为第 $k$ 个码本上的类别分布，余弦调度 $n_t=\lfloor N\cos(\pi t/2T)\rfloor$ 决定第 $t$ 步之后保留多少位置未定，其余位置在本步确定后不再改写。

**主干与训练。** 主干为 LLaDA2.0-mini，16B 总参、每 token 激活 1.4B，20 层中首层为 dense 前馈，其余 19 层各含 256 个路由专家与 1 个共享专家，每 token 选 8 个；它本身是经块扩散生成文本的语言模型，故文本能力无须再做自回归到扩散的转换。视觉接口共 0.65B 参数，含 8 张嵌入表、输入投影与多码本自回归头，全部从零训练，AToken 冻结，其余参数继承。另一处改动是把注意力掩码换成任务感知掩码，每个 token 带类型、轮次、噪声状态、块号与位置编号五个标注，由它们决定可见性。训练按分辨率分五阶段推进，先对齐视觉模块，再扩到 OCR 与文档等感知任务，随后只换分辨率而不加模态，稳定后引入编辑、视频与 3D，最后指令微调。

## 参考文献

- Chameleon Team. *Chameleon: Mixed-Modal Early-Fusion Foundation Models.* 2024. [arXiv:2405.09818](https://arxiv.org/abs/2405.09818)
- Yu et al. *Scaling Autoregressive Multi-Modal Models: Pretraining and Instruction Tuning*（CM3Leon）. 2023. [arXiv:2309.02591](https://arxiv.org/abs/2309.02591)
- ERNIE Team. *ERNIE 5.0 Technical Report.* 2026. [arXiv:2602.04705](https://arxiv.org/abs/2602.04705)
- Zhou et al. *Transfusion: Predict the Next Token and Diffuse Images with One Multi-Modal Model.* 2024. [arXiv:2408.11039](https://arxiv.org/abs/2408.11039)
- Wang et al. *Emu3: Next-Token Prediction is All You Need.* 2024. [arXiv:2409.18869](https://arxiv.org/abs/2409.18869)
- Han et al. *JPEG-LM: LLMs as Image Generators with Canonical Codec Representations.* 2024. [arXiv:2408.08459](https://arxiv.org/abs/2408.08459)
- Lumina Team. *Lumina-mGPT 2.0.* 2025. [arXiv:2507.17801](https://arxiv.org/abs/2507.17801)
- *CoRe.* 2026. [arXiv:2611.31397](https://arxiv.org/abs/2611.31397)
- BAAI. *Emu3.5: Native Multimodal Models are World Learners.* 2025. [arXiv:2510.26583](https://arxiv.org/abs/2510.26583)
- Chandrasegaran et al. *Text-to-Image Generative Modeling Without Language Pretraining*（Halcyon）. 2026. [arXiv:2610.26863](https://arxiv.org/abs/2610.26863)
- *Pixel is All You Need.* 2026. [arXiv:2611.22820](https://arxiv.org/abs/2611.22820)
- Li et al. *JUICE: Unified Multimodal Modeling in Pretrained Representation Spaces.* 2026. [arXiv:2610.28801](https://arxiv.org/abs/2610.28801)
- Gestalt Team. *Gestalt: Large Multimodal Interplay Model.* 2026. [arXiv:2610.00576](https://arxiv.org/abs/2610.00576)
- Liu et al. *Rosetta: Composable Native Multimodal Pretraining.* 2026. [arXiv:2607.00293](https://arxiv.org/abs/2607.00293)
- Zhang et al. *Youtu-VL 2.0: Unlocking Native Multimodal Intelligence with Modality-Aware Capacity, Routing, and Memory.* 2026. [arXiv:2611.40926](https://arxiv.org/abs/2611.40926)
- Tao et al. *Multimodal Flow: Unified Flow Modeling of Language and Vision in Embedding Spaces*（MF-1）. 2026. [arXiv:2609.40362](https://arxiv.org/abs/2609.40362)
- *Unified Continuous Diffusion for Multimodal Modeling.* 2026. [arXiv:2612.06732](https://arxiv.org/abs/2612.06732)
- Yu et al. *Intern Lumina U2: A Multi-Codebook Diffusion Large Language Model for Omni-Visual Understanding and Image Generation.* 2026. [arXiv:2610.20818](https://arxiv.org/abs/2610.20818)
- Lu et al. *AToken.* 2026. [github.com/apple/ml-atoken](https://github.com/apple/ml-atoken)
- Shukor et al. *Scaling Laws for Native Multimodal Models.* ICCV 2025. [arXiv:2504.07951](https://arxiv.org/abs/2504.07951)
- Wu et al. *Scaling Native Multimodal Pre-Training From Scratch.* 2026. [arXiv:2607.22043](https://arxiv.org/abs/2607.22043)
- Wei et al. *PixelUMM: Encoder-Free Unified Image and Video Understanding and Generation.* 2026. [arXiv:2609.38597](https://arxiv.org/abs/2609.38597)
- Liu et al. *Tuna-2: Pixel Embeddings Beat Vision Encoders for Multimodal Understanding and Generation.* 2026. [arXiv:2604.24763](https://arxiv.org/abs/2604.24763)
- Zhuang et al. *WeGen2: Native Pixel-Space Modeling for Unified Multimodal Creation.* 2026. [arXiv:2612.01618](https://arxiv.org/abs/2612.01618)
- ERNIE Team. *HiUni: Harmonizing Understanding and Generation in Shared Visual Space.* 2026. [arXiv:2611.26107](https://arxiv.org/abs/2611.26107)
- Zhang et al. *Beers: Unlocking Pixel-Space Generation in Pretrained Vision-Language Model.* 2026. [arXiv:2612.03216](https://arxiv.org/abs/2612.03216)
- Tong et al. *Beyond Language Modeling: An Exploration of Multimodal Pretraining.* 2026. [arXiv:2603.03276](https://arxiv.org/abs/2603.03276)
- Lu et al. *Unified-IO 2.* 2023. [arXiv:2312.17172](https://arxiv.org/abs/2312.17172)
- Gemini Team. *Gemini: A Family of Highly Capable Multimodal Models.* 2023. [arXiv:2312.11805](https://arxiv.org/abs/2312.11805)
- Zhan et al. *AnyGPT.* 2024. [arXiv:2402.12226](https://arxiv.org/abs/2402.12226)
- Ge et al. *Planting a SEED of Vision in Large Language Model.* 2023. [arXiv:2307.08041](https://arxiv.org/abs/2307.08041)
- Wu et al. *VILA-U: a Unified Foundation Model Integrating Visual Understanding and Generation.* ICLR 2025. [arXiv:2409.04429](https://arxiv.org/abs/2409.04429)
- Dong et al. *TokenFlow: Unified Image Tokenizer for Multimodal Understanding and Generation.* CVPR 2025. [arXiv:2412.03069](https://arxiv.org/abs/2412.03069)
- Chen et al. *Janus-Pro: Unified Multimodal Understanding and Generation with Data and Model Scaling.* 2025. [arXiv:2501.17811](https://arxiv.org/abs/2501.17811)
- Deng et al. *BAGEL: Emerging Properties in Unified Multimodal Pretraining.* 2025. [arXiv:2505.14683](https://arxiv.org/abs/2505.14683)
- Xin et al. *Lavida-O: Elastic Large Masked Diffusion Models for Unified Multimodal Understanding and Generation.* ICLR 2026. [arXiv:2509.19244](https://arxiv.org/abs/2509.19244)
- HunyuanImage 3.0 Team. *HunyuanImage 3.0 Technical Report.* 2025. [arXiv:2509.23951](https://arxiv.org/abs/2509.23951)
- Défossez et al. *Moshi.* 2024. [arXiv:2410.00037](https://arxiv.org/abs/2410.00037)
- Liu et al. *World Model on Million-Length Video and Language with Blockwise RingAttention*（LWM）. 2024. [arXiv:2402.08268](https://arxiv.org/abs/2402.08268)
- Wu et al. *Liquid.* 2024. [arXiv:2412.04332](https://arxiv.org/abs/2412.04332)
- Xie et al. *Show-o.* ICLR 2025. [arXiv:2408.12528](https://arxiv.org/abs/2408.12528)
- Shi et al. *LMFusion: Adapting Pretrained Language Models for Multimodal Generation.* 2024. [arXiv:2412.15188](https://arxiv.org/abs/2412.15188)
- Kou et al. *Orthus: Autoregressive Interleaved Image-Text Generation with Modality-Specific Heads.* 2024. [arXiv:2412.00127](https://arxiv.org/abs/2412.00127)
- Yang et al. *MMaDA: Multimodal Large Diffusion Language Models.* 2025. [arXiv:2505.15809](https://arxiv.org/abs/2505.15809)
- Inclusion AI. *Ming-UniVision: Joint Image Understanding and Generation with a Unified Continuous Tokenizer.* 2025. [arXiv:2510.06590](https://arxiv.org/abs/2510.06590)
- Li et al. *OneCAT: Decoder-Only Auto-Regressive Model for Unified Understanding and Generation.* 2025. [arXiv:2509.03498](https://arxiv.org/abs/2509.03498)
- Diao et al. *Unveiling Encoder-Free Vision-Language Models*（EVE）. 2024. [arXiv:2406.11832](https://arxiv.org/abs/2406.11832)
- Diao et al. *EVEv2.* 2025. [arXiv:2502.06788](https://arxiv.org/abs/2502.06788)
- Chen et al. *SOLO: A Single Transformer for Scalable Vision-Language Modeling.* TMLR. [arXiv:2407.06438](https://arxiv.org/abs/2407.06438)
- Luo et al. *Mono-InternVL.* 2024. [arXiv:2410.08202](https://arxiv.org/abs/2410.08202)
- Tao et al. *HoVLE.* 2024. [arXiv:2412.16158](https://arxiv.org/abs/2412.16158)
- Diao et al. *From Pixels to Words: Towards Native Vision-Language Primitives at Scale*（NEO）. ICLR 2026. [arXiv:2510.14979](https://arxiv.org/abs/2510.14979)
- Diao et al. *From Pixels to Words: Towards Native One-Vision Models at Scale*（NEO-ov）. 2026. [arXiv:2605.28820](https://arxiv.org/abs/2605.28820)
- Diao et al. *SenseNova-U1: Unifying Multimodal Understanding and Generation with NEO-unify Architecture.* 2026. [arXiv:2605.12500](https://arxiv.org/abs/2605.12500)
- Diao et al. *SenseNova-U1.5: Towards Native Unified Visual Intelligence.* 2026. [arXiv:2609.11929](https://arxiv.org/abs/2609.11929)
- Meituan LongCat Team. *LongCat-Next: Lexicalizing Modalities as Discrete Tokens.* 2026. [arXiv:2603.27538](https://arxiv.org/abs/2603.27538)
- Inclusion AI. *LLaDA2.0-Uni.* 2026. [arXiv:2604.20796](https://arxiv.org/abs/2604.20796)
- Gemma Team. *Gemma 4 Technical Report.* v2, 2026-07. [arXiv:2607.02770](https://arxiv.org/abs/2607.02770)
- MiniMax. *MiniMax-M3* 模型卡. [huggingface.co/MiniMaxAI/MiniMax-M3](https://huggingface.co/MiniMaxAI/MiniMax-M3)
- MiniMax. *MiniMax-M4: Scaling Model Intelligence Under Compute Constraints.* Technical Report, 2026-12. [github.com/MiniMax-AI/MiniMax-M4](https://github.com/MiniMax-AI/MiniMax-M4/blob/main/docs/MiniMax_M4_Technical_Report.pdf)
