---
tags:
  - mllm/family
  - mllm/unified-gen
aliases:
  - 统一理解与生成
  - Unified Understanding & Generation
  - Unified Multimodal Model
  - Chameleon
  - Emu3
  - Show-o
  - Transfusion
  - BAGEL
family: Unified Understanding & Generation
classes:
  - 离散自回归
  - 连续自回归
  - 离散扩散
  - 连续扩散
  - 像素扩散
  - 外接扩散
org: 多机构（Meta FAIR、MSRA、BAAI、上海 AI Lab、字节 Seed 等）
years: 2023–2026
latest: Beers、WeGen2、Fuxi、Unified Continuous Diffusion
encoder:
  - VQ-VAE / RQ-VAE
  - VAE
  - CLIP / SigLIP
  - Pixel Patch Embedding
connector:
  - Shared Vocabulary
  - Linear Projection
  - MLP
  - Convolution
  - Learnable Queries
backbone:
  - Chameleon
  - Llama
  - Qwen2.5
  - Qwen3
  - Qwen3-VL
  - Mixture of Transformers（MoT）
  - Mixture of Experts（MoE）
fusion: Token Concatenation + Self-Attention（外接扩散通过条件映射连接独立生成器）
posenc:
  - 1D RoPE
  - 2D Position Encoding（Vision）
  - 3D Position Encoding（Vision）
resolution:
  - 因模型而异
tokens_1024: —
posttrain:
  - SFT
  - Preference Optimization
  - Policy Gradient
  - Distillation
status: draft
updated: 2026-12-16
note: 高亮表示该版本重点引入或改进的内容，— 表示未重点涉及或缺少明确依据。
---
# 统一理解与生成模型演进

[[#1 定义|定义]] · [[#2 离散自回归|离散自回归]] · [[#3 连续自回归|连续自回归]] · [[#4 离散扩散|离散扩散]] · [[#5 连续扩散|连续扩散]] · [[#6 像素扩散|像素扩散]] · [[#7 外接扩散|外接扩散]] · [[#8 横向对比|横向对比]] · [[#参考文献|文献]]

> [!summary] TL;DR
> 统一理解与生成模型用**同一主干**处理图像理解与生成任务。多数模型在理解时仍逐个生成文本 token，各条技术路线的主要区别在于**用什么表示图像，以及如何生成这些视觉表示**。Chameleon 将图像索引与文本 token 纳入同一词表，按位置逐个预测，Emu 则沿用自回归方式，直接预测连续视觉向量。扩散模型通过多轮更新生成图像。Show-o 逐轮恢复被掩码的离散索引，Transfusion 在连续潜空间中对整幅图像去噪，Tuna-2 直接在像素 patch 上去噪。GILL 等模型的主干只提供生成条件，图像由**外接扩散模型**生成。

<p align="center">
  <img src="assets/Unified-Gen/ug_quadrants.svg" alt="ug quadrants" width="1069">
</p>

## 1 定义

统一理解与生成模型以同一主干承担两类任务。理解任务以文本 $c$ 与图像 $I$ 为输入、输出文本 $y$，建模 $p_\theta(y\mid c,I)$；生成任务以文本 $c$ 为条件、输出图像，建模视觉 token 序列 $x=(x_1,\dots,x_N)$ 的条件分布 $p_\theta(x\mid c)$，$N$ 为序列长度。视觉 token 是图像经切分与 tokenizer 后进入主干序列的基本单元，一个 token 占一个位置。多数方法的理解任务与常规 MLLM 一致，即文本按自回归逐 token 生成；2026 年起出现文本与图像同用连续扩散的做法，理解任务的建模随之改变。但目前大多数统一模型的差别仍集中在生成任务，即 $p_\theta(x\mid c)$ 由谁分解、$x_j$ 取什么值。

### 1.1 图像生成的形式

图像生成的形式指 $p_\theta(x\mid c)$ 由哪组参数承担、按哪个变量逐项展开，分为自回归、扩散与外接扩散三种。自回归与扩散都由主干的参数承担，二者的区别在展开的变量。自回归逐位置或逐组展开，每项只决定一个位置或一组位置，其余位置作为条件；扩散按破坏程度展开 $T$ 项（连续情形为噪声级，离散情形为掩码轮次），每项对整个序列给出联合转移，$T$ 由调度给定。外接扩散改由两组参数分担，主干只提供条件，图像由参数为 $\phi$ 的独立扩散模型给出。

**定义 1（自回归）。** 若模型按给定次序把序列的位置分为 $G_1,\dots,G_L$，逐组生成，每组以文本条件与更早各组为条件，则称生成形式为自回归。
$$p_\theta(x\mid c)=\prod_{j=1}^{L}p_\theta\!\left(x_{G_j}\mid x_{G_{<j}},\,c\right)$$
链式分解本身对任意次序成立，给定次序只决定各组的先后，而非分解能否进行，次序也不必取光栅序。逐位置分解时每组一个位置，$L=N$；逐尺度分解把同一尺度的位置并为一组，$L$ 为尺度数；解码期的行扫描一步覆盖整行，$L$ 为行数。

**定义 2（扩散）。** 若模型先定义一条从数据到噪声的路径 $x^{(0)}\to x^{(1)}\to\cdots\to x^{(T)}$，再学习沿该路径的逆过程：每一步以当前整段状态与破坏程度为条件，给出下一状态的联合转移，可只改变部分位置、其余取恒等转移，则称生成形式为扩散。
$$p_\theta(x\mid c)=\int p\!\left(x^{(T)}\right)\prod_{t=1}^{T}p_\theta\!\left(x^{(t-1)}\mid x^{(t)},\,c\right)\mathrm{d}x^{(1:T)},\qquad x\equiv x^{(0)}$$
上式是连续状态空间上的形式，前向路径逐级加入高斯噪声，终点为 $x^{(T)}\sim\mathcal{N}(0,I)$。流匹配把该路径改写为噪声与数据的插值并回归速度场，逆过程为确定性 ODE，此时上式退化为确定性转移。离散状态空间上的对应形式逐位置把 token 替换为掩码符号，终点为全掩序列，称为掩码扩散，其似然同样写成逐项分类分布的乘积，只是每一步只确定一部分位置。

**外接扩散。** 定义 1 与定义 2 都由主干的参数承担生成，外接扩散把 $p_\theta(x\mid c)$ 交给另一组参数，与二者的区别不在展开的变量，而在承担者。若主干在生成时不向序列写入视觉 token，只输出经 $g_\omega$ 映射的条件表示 $z=g_\omega\big(F_\theta(c)\big)$，图像由参数为 $\phi$ 的独立扩散模型按 $p_\phi(x\mid z)$ 生成，则称生成形式为外接扩散。$\phi$ 与 $\theta$ 分离，主干本身因此不建模该分布，展开的变量由 $p_\phi$ 决定。

### 1.2 视觉 token 化

原图 $I$ 经视觉 tokenizer 编码或直接切分得到上述序列 $x$，生成结束后由 detokenizer 映射回像素，$\hat I=D(x)$，其中 $D$ 的形态随取值而异。视觉 token 有三种取值，即码本索引 $x_j\in\{1,\dots,K\}$、连续向量 $x_j\in\mathbb{R}^{d}$ 与像素 patch $x_j\in\mathbb{R}^{3p^2}$，其中 $K$ 为码本大小，$d$ 为向量维度，$p$ 为 patch 边长。

**码本索引（codebook index）。** 视觉 token 取码本索引时，编码器把图像映射为连续向量序列，每个位置的向量经最近邻查表替换为欧氏距离最近的码字。
$$\mathrm{Enc}(I)=u_{1:N},\qquad x_j=\arg\min_{k}\big\|u_j-e_k\big\|_2,\qquad \hat I=D\big(e_{x_{1:N}}\big)$$
式中 $u_j$ 为第 $j$ 个位置的编码输出，$\{e_k\}_{k=1}^{K}$ 为码本，$e_k\in\mathbb{R}^{d}$，$e_{x_{1:N}}$ 为按索引取出的码字序列。tokenizer 由编码器、码本与解码器联合训练得到，训练完成后冻结，接入主干时不再更新，目标为
$$\mathcal{L}_{\text{VQ}}=\|I-\hat{I}\|^2+\|\mathrm{sg}[u]-e\|^2+\beta\,\|u-\mathrm{sg}[e]\|^2$$
式中 $e$ 为选中码字，$\mathrm{sg}[\cdot]$ 为停止梯度算子，$\beta$ 为承诺损失（commitment loss）的权重。三项依次使解码输出逼近原图、使码字靠近编码器输出、使编码器输出不偏离所选码字。

> [!Tip] 码本按训练目标
> 重建型以像素重建为目标，语义信息不被显式监督，实践中多另接语义编码器作理解输入，比如，Janus；
> 语义型把目标换成视觉编码器特征，码字自带语义，可直接读入主干，如 LLaDA2.0-Uni，此类码本没有配套解码器，像素由另训的扩散解码器生成。

**连续向量（continuous vector）。** 连续向量与码本索引的差别在取值不是有限的码字编号，与像素 patch 的差别在取值不是原始像素，$d$ 由设计给定。
$$x_{1:N}=\mathrm{Enc}(I),\qquad \mathrm{Enc}=S\circ Q\circ E$$
式中 $N$ 为位置数，$E$ 把图像映射为连续特征，$Q$ 为量化步骤，$S$ 为语义扩张，无该步骤时取恒等映射。常见的获取方式有四种。前两种取 $\mathrm{Enc}=E$，差别在 $E$ 的训练方式与有无配套解码器；后两种在 $E$ 之后分别接上量化与语义扩张。VAE 的潜变量取 $\mathrm{Enc}=E$，$E$ 与解码器以像素重建为目标联合训练，语义信息不被显式监督。预训练视觉编码器特征取 $\mathrm{Enc}=E$，$E$ 取自 CLIP 或 SigLIP 一类视觉语言预训练模型，语义由该模型直接提供。软量化所得的码字嵌入取 $\mathrm{Enc}=Q\circ E$，$Q$ 以全部码字的加权和代替最近邻，权重按编码输出与各码字的相似度经 softmax 给出，取值集合因此是 $K$ 个码字的凸包。连续潜空间 tokenizer 取 $\mathrm{Enc}=S\circ E$，$S$ 把紧凑潜变量扩张为高维语义特征，压缩与语义分两级。

>[!Tip] 连续向量的解码随获取方式而异。
> VAE 与连续潜空间 tokenizer 有与编码器一同训练的解码器，其中连续潜空间 tokenizer 一项的编码器与解码器在 MingTok 中分为低层编码、语义扩张与像素重建三段；软量化继承并微调原 VQ 码本的解码器；预训练视觉编码器特征没有配套解码器，像素由另训的扩散解码器生成，以特征回归为训练目标时，它决定可恢复细节的上限。

**像素 patch（pixel patch）。** 像素 patch 与连续向量的差别在取值是原始像素，未经可学习变换，$x_j\in\mathbb{R}^{3p^{2}}$ 为一块 $p\times p$ 补丁展平后的结果，维数 $3p^{2}$ 由 patch 边长给定。
$$\mathbf{x}=\mathrm{Patch}(I)\in\mathbb{R}^{N\times 3p^{2}},\qquad \mathbf{h}=\mathbf{x}W$$
式中 $N=hw$ 为位置数，$h=H/p$，$w=W/p$，$\mathrm{Patch}(\cdot)$ 按网格切分并展平，$W\in\mathbb{R}^{3p^{2}\times d}$ 为投影矩阵，$\mathbf{h}$ 为进入主干的隐状态序列。实现上可取无参数的切分加一层线性投影，也可取卷积与线性投影，或预训练 ViT 与 patch merger，后者在进入主干前已做一次可学习变换，与连续向量的边界因此不严格。patch 边长 $p$ 同时决定序列长度与单位置输出维度，$p$ 翻倍则 token 数降为四分之一，但每个位置要输出的像素增至四倍。

> 像素 patch 的解码由主干的视觉 output head 承担，把隐状态投影回 $3p^{2}$ 维再按网格拼合，不经独立的解码器模块，代价是语义与像素细节由同一组权重承担。


## 2 离散自回归

离散自回归指视觉 token 取离散码本索引、视觉 token 序列按定义 1 逐位置生成的统一模型。通常，把文本词表 $\mathcal{V}_{\text{txt}}$ 与大小为 $K$ 的视觉码本 $\mathcal{V}_{\text{img}}$ 合并为单一词表 $\mathcal{V}$，文本 token 与图像索引排成一条序列 $s=(s_1,\dots,s_M)$，由一个因果 Transformer 在全部位置上做下一 token 预测，
$$\mathcal{L}_{\text{AR}}=-\sum_{k=1}^{M}\log p_\theta\!\left(s_k\mid s_{<k}\right),\qquad s_k\in\mathcal{V}$$
两项任务共用这一目标与 $\mathcal{V}$ 上的同一个分类分布，差别只在受监督的位置。生成时视觉 token 序列接在文本条件 $c$ 之后，损失落在图像位置；理解时视觉 token 序列在前、文本回答在后，损失落在文本位置。序列也允许图文交错，段边界由起止标记划定，交错生成中新出现的文本位置同样受监督。主干的嵌入表、输出投影与训练目标因此只有一套。

**模型架构。** 统一模型按数据流分三段，视觉 tokenizer、主干与 detokenizer $D$，下图按此顺序展开。tokenizer 把图像换成码本索引、把文本分词为 token，两路 token 混排为一条序列。主干是合并词表上的因果 Transformer，为每个位置给出下一 token 的分类分布。解码时，图像索引经 $D$ 还原像素，文本 token 经分词器还原字符串。训练分两次完成，tokenizer 与 $D$ 先联合训练并冻结，主干随后或从零训练，或继承预训练 LLM 续训，理解与生成之间因此没有单独的投影对齐阶段，对齐由合并词表内的联合预测承担。

<p align="center">
  <img src="assets/Unified-Gen/dar_arch.svg" alt="dar arch" width="1180">
</p>

下表列出了一些离散自回归式统一理解与生成的代表工作。

| 模型                                                                                        | 时间                | tokenizer                              | 主干                                     | detokenizer                    |
| ----------------------------------------------------------------------------------------- | ----------------- | -------------------------------------- | -------------------------------------- | ------------------------------ |
| [CM3Leon](https://arxiv.org/abs/2309.02591)                                               | 2023-09           | VQ，$K$=8,192                            | 350M 至 7B，从零                            | VQ 解码器                         |
| [LaVIT](https://arxiv.org/abs/2309.04669)                                                 | 2023-09           | VQ（动态 token 选择与合并），$K$=16,384         | 7B，继承 LLaMA-7B                          | 特征解码器加扩散 UNet                   |
| [SEED-LLaMA](https://arxiv.org/abs/2310.01218)                                            | 2023-10           | VQ（前置因果 Q-Former），$K$=8,192            | 8B 与 14B，继承 Vicuna-7B 与 Llama2-chat-13B | unCLIP 扩散 UNet                  |
| [LWM](https://arxiv.org/abs/2402.08268)                                                   | 2024-02           | VQGAN（aMUSEd）                           | 7B，继承 LLaMA-2-7B                        | VQGAN 解码器                       |
| [Chameleon](https://arxiv.org/abs/2405.09818)                                             | 2024-05           | VQ，$K$=8,192                            | 7B 与 34B，从零                             | VQ 解码器                         |
| [VILA-U](https://arxiv.org/abs/2409.04429)                                                | 2024-09           | 残差 VQ，$K$=16,384                        | 7B，继承 LLaMA-2-7B                        | RQ-VAE 解码器                     |
| [Emu3](https://arxiv.org/abs/2409.18869)                                                  | 2024-09           | VQGAN（SBER-MoVQGAN），$K$=32,768          | 8B，从零                                   | MoVQGAN 解码器                    |
| [Janus](https://arxiv.org/abs/2410.13848) / [Janus-Pro](https://arxiv.org/abs/2501.17811) † | 2024-10 / 2025-01 | VQ，$K$=16,384                           | 1.3B / 1B 与 7B，继承 DeepSeek-LLM          | VQ 解码器                         |
| [TokenFlow](https://arxiv.org/abs/2412.03069)                                             | 2024-12           | 双码本（语义与像素，共享索引），$K$=32,768            | 生成 7B，继承 Llama-2-7B                     | 双解码器（语义，像素）                    |
| [Emu3.5](https://arxiv.org/abs/2510.26583)                                                | 2025-10           | IBQ，$K$=131,072                         | 34.1B，继承 Qwen3                          | 常规解码器，可选扩散解码器                  |
| [ERNIE 5.0](https://arxiv.org/abs/2602.04705) † | 2026-02           | 按位量化（因果多尺度，训练中位宽渐增）                    | 万亿参数级稀疏 MoE，从零                          | 视觉解码器（另可选扩散精修） |

† 理解任务不读码本索引。Janus 用 SigLIP 连续特征，ERNIE 5.0 用量化前的 CNN 与 ViT 特征，其余各行理解与生成同取码本索引。

---

## 3 连续自回归

连续自回归指视觉 token 取连续向量、主干按定义 1 的链式分解逐位置生成视觉序列的统一模型。视觉向量不占词表条目，输出不在词表上做 softmax，由视觉 output head 直接在 $\mathbb{R}^{d}$ 上给出下一个向量的分布。连续向量可取自预训练视觉编码器，也可来自专门训练的连续 tokenizer。记主干 $F_\theta$ 最后一层在图文混排序列第 $i$ 个位置的隐状态为 $f_i$，视觉 output head 为 $h_\xi$。若首个视觉向量之前的前缀 $c$（含可能的图像起始标记）占据 $m$ 个位置，生成分布写为
$$p_{\theta,\xi}(x\mid c)=\prod_{j=1}^{N}p_\xi\!\left(x_j\mid f_{m+j-1}\right),\qquad f_{m+j-1}=F_\theta(c,x_{<j})_{m+j-1}$$
式中 $p_\xi$ 为 $h_\xi$ 给出的条件分布，直接回归时取集中在预测向量上的点质量。首个视觉 token 由前缀末位的 $f_m$ 预测，此后每个新生成的向量都作为后续预测的输入。理解与生成共用主干。

**模型架构。** 模型由视觉 tokenizer、主干 Transformer、output head 与图像解码器组成，如下图所示。视觉 tokenizer $\mathrm{Enc}_\eta$ 将训练中的目标图像编码为连续序列 $x=\mathrm{Enc}_\eta(I)$。主干读取文本条件与已有的视觉向量，视觉 output head 将主干隐状态映射为下一个向量的分布。采用扩散头或流匹配头时，单个向量的多步去噪在 head 内完成，各步共用该位置的主干状态，主干不随去噪步重复前向。采样所得向量经输入投影接回序列，整段生成完毕后由解码器 $D$ 还原为像素。理解时，输入图像的特征与问题共同构成前缀。输入投影与视觉 output head 可先于主干训练。比如，Ming-UniVision 在预热阶段冻结 MingTok 和语言模型，同时训练两者之间的 MLP 与预测紧凑潜变量的视觉 output head，随后联合训练理解与生成任务。

<p align="center">
  <img src="assets/Unified-Gen/car_arch.svg" alt="car arch" width="1180">
</p>

下表列出了一些连续自回归式统一理解与生成的代表工作。

| 模型 | 时间 | tokenizer | 主干 | output head | detokenizer |
| --- | --- | --- | --- | --- | --- |
| [Emu](https://arxiv.org/abs/2307.05222) | 2023-07 | EVA-01-CLIP 特征（因果 Transformer 聚合） | LLaMA-13B | regression head（$\ell_2$） | Stable Diffusion v1.5（微调 U-Net） |
| [VL-GPT](https://arxiv.org/abs/2312.09251) | 2023-12 | CLIP-L 特征（因果 Transformer 聚合） | LLaMA-7B（以 LoRA 微调） | regression head（MSE） | Transformer decoder 与冻结的 IP-Adapter 扩散解码器 |
| [Emu2](https://arxiv.org/abs/2312.13286) | 2023-12 | EVA-02-CLIP-E-plus 特征（平均池化为 64 个 token） | LLaMA-33B | regression head | SDXL-base（微调 U-Net） |
| [Orthus](https://arxiv.org/abs/2412.00127) | 2024-12 | Chameleon VQ-VAE 的连续编码特征（去除量化） | Chameleon-7B | diffusion head | 微调的 VQ-VAE 解码器（直接接收连续特征） |
| [MetaMorph](https://arxiv.org/abs/2412.14164) | 2024-12 | SigLIP SO400M-14@384 特征（插值为 64 个 token） | LLaMA-3.1-8B | regression head（余弦损失） | 扩散解码器（以 SigLIP 特征为条件） |
| [UniFluid](https://arxiv.org/abs/2503.13436)† | 2025-03 | VAE 潜变量（合并相邻位置） | Gemma-2 2B | diffusion head | VAE 解码器 |
| [Ming-UniVision](https://arxiv.org/abs/2510.06590) | 2025-10 | MingTok（紧凑潜变量） | Ling-lite（MoE） | flow matching head | 因果语义解码器与像素解码器 |

**†** UniFluid 在理解时另用 SigLIP 编码图像。

---

## 4 离散扩散

离散扩散指视觉 token 取离散码本索引、视觉序列按掩码扩散生成的统一模型。掩码扩散是定义 2 在离散状态空间的形式，每轮只确定一部分位置。与离散自回归的区别在于按轮次解掩，而非按位置逐个采样。解掩可按整段进行，也可按块进行。以整段并行解掩、先采样再重掩的做法为例，图像段从全掩状态开始。以 $r$ 表示剩余解掩轮数，给定文本条件 $c$ 与当前序列 $x^{(r)}$，在仍被掩的位置独立采样候选索引，候选的联合分布为
$$p_\theta\!\left(\tilde{x}_{\mathcal{M}_r}\mid x^{(r)},c\right)=\prod_{j\in\mathcal{M}_r}p_\theta\!\left(\tilde{x}_j\mid x^{(r)},c\right)$$
式中 $\mathcal{M}_r$ 为本轮开始时的掩码位置集合，$\tilde{x}_j$ 为位置 $j$ 的候选索引。采样器比较各位置的置信度，按调度保留候选，将其余位置重新置为掩码，得到 $x^{(r-1)}$。每个候选能否保留取决于同轮其他候选的得分，所以上式只描述候选采样。理解与生成共用全部或部分主干参数，生成时在被掩的图像位置监督原索引，理解时在回答段监督下一文本 token 或被掩的文本 token。

**模型架构。** 与离散自回归相同，模型由视觉 tokenizer、主干 Transformer 与 detokenizer 三个部件组成，下图以两项任务共用码本索引的情形为例。视觉 tokenizer 将图像编码为索引序列，理解时整段送入主干，生成训练时将其中一部分索引替换为掩码。主干在整段图像或当前块内采用双向注意力，由被掩位置的隐状态预测原位置的索引。分块时，当前块还可读取前序块已确定的索引。解码时，每轮确定的索引随序列重新进入主干，待整段索引齐备后，detokenizer 将其映射回像素。主干分设理解与生成分支时，两项任务可分阶段训练。比如，Lavida-O 先在理解任务上续训 LaViDa，再预训练图像生成分支，最后联合训练两个分支。

<p align="center">
  <img src="assets/Unified-Gen/dd_arch.svg" alt="dd arch" width="1180">
</p>

下表列出了一些离散扩散式统一理解与生成的代表工作。

| 模型 | 时间 | tokenizer | 主干 | 文本目标 | 图像解掩方式 | detokenizer |
| --- | --- | --- | --- | --- | --- | --- |
| [Show-o](https://arxiv.org/abs/2408.12528) | 2024-08 | MAGVIT-v2（无查表量化），$K$=8,192 | Phi-1.5（1.3B） | 自回归 | 按置信度重掩 | MAGVIT-v2 解码器 |
| [MMaDA](https://arxiv.org/abs/2505.15809) | 2025-05 | MAGVIT-v2（沿用 Show-o），$K$=8,192 | LLaDA-8B-Instruct | 掩码扩散 | 按置信度重掩（余弦调度） | 配套图像解码器 |
| [Lavida-O](https://arxiv.org/abs/2509.19244)† | 2025-09 | VQ（Meissonic 编码器） | ElasticMoT（LaViDa 理解分支 8B，生成分支 2.4B） | 掩码扩散 | 分层随机采样 | VQ-VAE 解码器 |
| [Lumina-DiMOO](https://arxiv.org/abs/2510.06308) | 2025-10 | aMUSEd-VQ，$K$=8,192 | LLaDA-Base | 掩码扩散 | 按置信度重掩（余弦调度） | 配套图像解码器 |
| [Omni-Diffusion](https://arxiv.org/abs/2603.06577) | 2026-03 | MAGVIT-v2，$K$=8,192 | Dream-7B-Instruct | 掩码扩散 | 优先解掩低熵位置 | 配套图像解码器 |
| [LLaDA2.0-Uni](https://arxiv.org/abs/2604.20796)† | 2026-04 | SigLIP-VQ，$K$=16,384 | LLaDA2.0-mini（16B MoE） | 掩码扩散（块级） | 逐块推进，块内并行 | 扩散解码器（基于 Z-Image-Base） |

**†** Lavida-O 在理解时输入 SigLIP 连续特征，生成时预测离散索引。LLaDA2.0-Uni 在块内做掩码扩散。

---

## 5 连续扩散

连续扩散指视觉 token 取连续向量、主干按定义 2 的逆过程并行更新整段视觉 token 的统一模型。与连续自回归的区别在于每个时间步处理整幅含噪图像，而非只对一个向量去噪。以离散时间的去噪过程为例，采样从高斯噪声出发，主干每步读取文本条件 $c$、时间步 $t$ 与当前图像的全部含噪向量，给出整段序列的条件转移，
$$x^{(t-1)}_{1:N}\sim p_\theta\!\left(\,\cdot\mid x^{(t)}_{1:N},t,c\right),\qquad t=T,\ldots,1$$
每步更新后，新的视觉序列在原位置替换上一步的输入，直至得到 $x^{(0)}$。理解与生成共用图文序列与主干的全部或部分参数，典型的训练目标在回答位置以交叉熵监督下一文本 token，在待生成图像的各位置以均方误差监督噪声、速度或由干净向量换算的速度。

**模型架构。** 模型由视觉 tokenizer、主干 Transformer、两种模态的 output head 与图像解码器组成，如下图所示。视觉 tokenizer 把目标图像编码为连续向量，训练时对这些向量加噪，再经投影与文本嵌入拼接。与连续自回归中由 output head 对下一个向量去噪的做法不同，此处主干在每个时间步都处理含噪图像。图中采用文本因果、图像段内双向的注意力，含噪、干净与 ViT 三组 token 的安排以 BAGEL 为例。LM head 从文本位置的隐状态给出下一 token 的分布，图像位置的隐状态经视觉 output head 给出本步去噪所需的预测量。采样器据此更新视觉序列，最后一步的结果交给 $D$ 还原为像素。主干按模态分设参数时，两部分可分别训练。比如，LMFusion 以同一预训练语言模型初始化图文模块，冻结文本模块，只训练图像模块。

<p align="center">
  <img src="assets/Unified-Gen/cd_arch.svg" alt="cd arch" width="1180">
</p>

下表列出了一些连续扩散式统一理解与生成的代表工作。

| 模型 | 时间 | tokenizer | 主干 | 图像段内的可见性 | detokenizer |
| --- | --- | --- | --- | --- | --- |
| [Transfusion](https://arxiv.org/abs/2408.11039) | 2024-08 | VAE 潜变量 | Transformer（从零训练，最大 7B） | 双向 | VAE |
| [JanusFlow](https://arxiv.org/abs/2411.07975)† | 2024-11 | SDXL VAE 潜变量（理解用 SigLIP） | DeepSeek-LLM（1.3B） | 因果 | SDXL VAE |
| [LMFusion](https://arxiv.org/abs/2412.15188) | 2024-12 | VAE 潜变量 | Llama-3 8B（按模态分设参数） | 双向 | VAE |
| [BAGEL](https://arxiv.org/abs/2505.14683) | 2025-05 | FLUX VAE 潜变量（理解用 SigLIP2） | Qwen2.5（MoT） | 双向（可扩至同组图像） | FLUX VAE |
| [Show-o2](https://arxiv.org/abs/2506.15564) | 2025-06 | Wan2.1 因果 VAE 潜变量（融合语义与低层特征） | Qwen2.5-Instruct（1.5B、7B） | 双向 | Wan2.1 VAE |
| [HunyuanImage 3.0](https://arxiv.org/abs/2509.23951) | 2025-09 | VAE 潜变量（理解另用视觉编码器特征） | Hunyuan-A13B（MoE） | 双向 | VAE |
| [TUNA](https://arxiv.org/abs/2512.02014) | 2025-12 | Wan2.2 因果 VAE 潜变量（串接改造的 SigLIP 2） | Qwen2.5-Instruct（1.5B、7B） | 双向 | Wan2.2 VAE |
| [Cheers](https://arxiv.org/abs/2603.12793) | 2026-03 | VAE 潜变量（解码后经 SigLIP2 提取语义特征） | Qwen2.5-1.5B-Instruct | 语义 token 之间双向 | VAE |
| [UniSpark](https://arxiv.org/abs/2611.16517)† | 2026-11 | Wan2.2 VAE 潜变量（理解用 Qwen3.5 视觉编码器） | Qwen3.5（Hybrid MoT） | 全注意力层块内双向，线性注意力层因果 | Wan2.2 VAE |
| [Fuxi](https://arxiv.org/abs/2612.09674) | 2026-12 | Wan2.2 VAE 潜变量（串接表示编码器） | Qwen2.5-1.5B（Base）或 Qwen3.5-9B（Pro），按角色分设专家池 | 双向 | Wan2.2 VAE |
| [Unified Continuous Diffusion](https://arxiv.org/abs/2612.06732)† | 2026-12 | RAE 潜变量（SigLIP2 特征） | 图文共用的 Transformer | 双向 | RAE |

**†** JanusFlow 的主干在图像段内也用因果注意力。UniSpark 仅在全注意力层允许同一图像块内的 token 双向可见。Unified Continuous Diffusion 的文本段也按连续扩散生成。

---

## 6 像素扩散

像素扩散指视觉 token 取原始像素 patch、主干按定义 2 的连续形式并行更新整幅图像的统一模型。图像由主干直接给出，不经独立的解码器。典型形态在高斯噪声与干净图像之间取直线插值，模型通常以文本条件 $c$、含噪图像和时间步为输入，预测干净像素，再将预测值换算为速度。以 Tuna-2 从噪声到数据的时间方向为例，
$$\mathbf{z}_t=t\mathbf{x}+(1-t)\boldsymbol{\epsilon},\qquad \mathbf{v}_\theta(\mathbf{z}_t,t,c)=\frac{\hat{\mathbf{x}}_\theta(\mathbf{z}_t,t,c)-\mathbf{z}_t}{1-t},\qquad 0\leq t<1$$
式中 $\mathbf{z}_t$ 为当前的含噪像素序列，$\hat{\mathbf{x}}_\theta$ 为干净像素预测，$\mathbf{v}_\theta$ 为据此得到的速度场。理解与生成在同一主干中处理图文序列，回答位置以交叉熵监督下一文本 token，目标图像位置以均方误差监督预测速度与 $\mathbf{x}-\boldsymbol{\epsilon}$ 的差异。

**模型架构。** 模型由 patch 输入层、主干 Transformer 与图文各自的 output head 组成。下图汇集了几种代表性设计，其中，共用主干权重、最后只做一次时间步调制两点以 HiUni 为例。输入层将干净的条件图像或含噪的目标图像切分为 patch，经投影或视觉编码器变换后与文本嵌入拼接。主干在图文混排序列上计算注意力，文本位置的隐状态交给 LM head，目标图像位置的隐状态交给视觉 output head。后者直接给出 RGB 像素，按网格拼合后参与本步更新，采样结束时得到的图像无须再经独立解码器。继承预训练视觉语言模型时，可先训练从主干特征到像素的映射。比如，HiUni 在生成预热阶段冻结视觉编码器和语言主干，只训练 Pixel Diffusion Head 与 HiGate，随后解冻全模型，联合训练文本建模、图像理解与图像生成。

<p align="center">
  <img src="assets/Unified-Gen/pd_arch.svg" alt="pd arch" width="1180">
</p>

下表列出了一些像素扩散式统一理解与生成的代表工作。

| 模型 | 时间 | patch 尺寸与切分 | 主干 | output head |
| --- | --- | --- | --- | --- |
| [Tuna-2](https://arxiv.org/abs/2604.24763) | 2026-04 | $16\times16$（patch embedding） | Qwen2.5-7B-Instruct | flow matching head |
| [SenseNova-U1](https://arxiv.org/abs/2605.12500) | 2026-05 | $32\times32$（两层卷积） | MoT（8B-MoT、A3B-MoT） | MLP head |
| [PixelUMM](https://arxiv.org/abs/2609.38597)† | 2026-09 | $16\times16$（按任务分设线性投影） | Qwen3（MoT） | linear head（RMSNorm 后接线性投影） |
| [HiUni](https://arxiv.org/abs/2611.26107) | 2026-11 | $16\times16$（ViT 后合并 $2\times2$ 个位置） | Qwen3-VL-4B-Instruct | Pixel Diffusion Head（HiGate 融合像素特征） |
| [WeGen2](https://arxiv.org/abs/2612.01618) | 2026-12 | 卷积切分（干净图像与含噪图像分设卷积层） | Qwen3-VL 文本主干（A-MoT） | MLP unpatchify head |
| [Beers](https://arxiv.org/abs/2612.03216) | 2026-12 | $16\times16$（视觉编码器合并相邻位置） | Qwen3-VL-4B-Instruct | Pixel Prediction Head（分两级预测，再联合精修） |

**†** PixelUMM 的去噪网络不接收显式时间步，训练目标的构造与推理时的采样仍使用时间步。

---

## 7 外接扩散

外接扩散指主干只为图像生成提供条件表示，由独立扩散模型在该条件下生成图像的统一模型。主干不读取含噪图像，含噪状态只进入独立模型。典型形态在图文上下文后加入一组可学习的查询，查询位置的隐状态经映射后作为扩散模型的输入条件，纯文本条件下图像的生成分布写为
$$p(x\mid c)=p_\phi\!\left(x\mid z\right),\qquad z=g_\omega\!\left(F_\theta(c)\right)$$
理解与生成共用主干对图文上下文的表示，主干本身可训练也可冻结。理解时在回答位置监督下一文本 token，生成时可用预训练编码器的输出监督条件映射，也可在独立扩散模型中计算去噪损失，或同时采用两种监督。

**模型架构。** 模型由多模态主干、connector 与独立扩散模型组成，下图按主干提供条件的位置区分三种路径。输入图像经视觉编码器与投影层变换后，同文本嵌入一起进入主干。回答位置的隐状态交给 LM head，connector 则从查询、模态信号 token 或文本位置提取隐状态，映射为扩散模型所需的条件（部分工作称 mapper 或输出投影）。与连续扩散中主干逐步处理含噪图像的做法不同，外接扩散在采样前算出条件，随后由扩散模型读取当前含噪状态与时间步，反复使用同一条件。主干与扩散模型可分开训练。

<p align="center">
  <img src="assets/Unified-Gen/ed_arch.svg" alt="ed arch" width="1180">
</p>

下表列出了一些外接扩散式统一理解与生成的代表工作。

| 模型 | 时间 | 主干 | 映射模块 | 生成监督 | detokenizer |
| --- | --- | --- | --- | --- | --- |
| [GILL](https://arxiv.org/abs/2305.17216) | 2023-05 | OPT-6.7B | GILLMapper（8 个图像标记的状态，77 个查询） | 回归文本编码器的条件嵌入 | Stable Diffusion v1.5 |
| [NExT-GPT](https://arxiv.org/abs/2309.05519) | 2023-09 | Vicuna-7B | 模态信号 token 经 Transformer 投影 | 信号 token 预测、条件对齐与潜变量去噪 | Stable Diffusion v1.5（图像） |
| [DreamLLM](https://arxiv.org/abs/2309.11499) | 2023-09 | Vicuna-7B | 64 个 dream query 经线性投影 | 潜变量空间中的噪声回归 | Stable Diffusion v2.1 |
| [SEED-X](https://arxiv.org/abs/2404.14396) | 2024-04 | Llama2-chat-13B（以 LoRA 微调） | 64 个可学习查询，经交叉注意力映射为 ViT 特征 | 查询输出与目标 ViT 特征的均方误差 | SDXL（以 ViT 特征为条件） |
| [MetaQueries](https://arxiv.org/abs/2504.06256) | 2025-04 | LLaVA-OneVision（0.5B）或 Qwen2.5-VL（3B、7B） | 256 个查询经 24 层 connector 映射 | 沿用扩散模型的去噪目标 | Stable Diffusion v1.5 或 Sana-1.6B |
| [BLIP3-o](https://arxiv.org/abs/2505.09568)† | 2025-05 | Qwen2.5-VL-Instruct（3B、7B） | 可学习查询经主干提取条件特征 | CLIP 特征空间中的速度回归 | 扩散 Transformer 与扩散图像解码器串接 |
| [OmniGen2](https://arxiv.org/abs/2506.18871) | 2025-06 | Qwen2.5-VL-3B | 文本位置的隐状态（变长条件） | rectified flow 速度回归 | 扩散 Transformer（Lumina-Image 2.0 架构） |

**†** BLIP3-o 在图像解码前另有一次扩散采样，先生成作为解码条件的 CLIP 特征。

---

## 8 横向对比

**模型架构。** 六类统一模型共用同一套骨架，即视觉 tokenizer（或切分）、图文混排的共用主干与输出部分。下表按数据流逐段对比。

| 组件           | 离散自回归        | 连续自回归                       | 离散扩散           | 连续扩散                      | 像素扩散                | 外接扩散           |
| ------------ | ------------ | --------------------------- | -------------- | ------------------------- | ------------------- | -------------- |
| 视觉 tokenizer | 码本索引（VQ、RQ）  | 连续向量（VAE、语义特征、专用 tokenizer） | 码本索引           | 连续向量（VAE 潜变量）             | 像素 patch（网格切分）      | 无（视觉编码器）       |
| 理解：文本条件      | 问题文本嵌入       | 问题文本嵌入                      | 问题文本嵌入         | 问题文本嵌入                    | 问题文本嵌入              | 问题文本嵌入         |
| 理解：图像条件      | 与生成共用码本索引    | 与生成共用连续特征                   | 与生成共用码本索引      | 与生成共用潜变量                  | 与生成共用 patch 序列      | 视觉编码器特征，作上下文   |
| 生成：文本条件      | 提示文本嵌入       | 提示文本嵌入                      | 提示文本嵌入         | 提示文本嵌入                    | 提示文本嵌入              | 提示文本嵌入         |
| 生成：图像条件      | 参考图同取码本索引    | 参考图同取连续向量                   | 参考图同取码本索引      | 参考图同取 VAE 潜变量             | 参考图同取像素 patch       | 参考图经视觉编码器或 VAE |
| 位置编码         | 1D           | 1D                          | 1D             | 1D，图像段可加 2D/3D            | 2D/3D（行列坐标）         | 1D             |
| 主干           | Transformer  | Transformer                 | Transformer    | Transformer               | Transformer         | 视觉语言主干         |
| 注意力掩码        | 因果           | 因果，前缀双向                     | 图像双向，文本因果或双向   | 文本因果，图像双向                 | 文本因果，图像双向           | 因果             |
| 主干参数共享       | 全共享          | 全共享                         | 全共享，或双分支       | 全共享，或按模态分设参数（MoT、专家池）     | 全共享，或 MoT           | 主干全共享，生成器分离    |
| 文本输出         | 文本 token（LM head，合并词表） | 文本 token（LM head，文本词表） | 文本 token（LM head，合并词表） | 文本 token（LM head，文本词表） | 文本 token（LM head，文本词表） | 文本 token（LM head，文本词表） |
| 图像输出         | 码本 token（LM head，合并词表） | 下一向量（视觉 output head，回归/扩散/流匹配） | 被掩位置的码本 token（LM head，合并词表） | 噪声、速度或干净向量（视觉 output head） | 干净像素（视觉 output head） | 条件向量（无图像头，交外部模型） |
| 图文交错输出       | token 块（定长） | 向量块（定长） | token 块（占位符展开） | 噪声段（序列尾） | 像素段（标签对内） | 图像不入序列（查询取条件） |
| 文本解码         | 自回归          | 自回归                         | 自回归或分块解掩       | 自回归；UCD 非自回归              | 自回归                 | 自回归            |
| 图像解码         | VQ 解码，可换扩散解码 | VAE、语义或扩散解码 | 码本解码，语义码本走扩散解码 | VAE 或 RAE 解码 | 无，主干直出 | 外部扩散解码 |

> 注：分块解掩即半自回归解码，块内多轮解掩、块间保持顺序；UCD 为非自回归，给定长度后整段去噪、逐位映射。

**训练范式。** 训练范式不随类固定，类内差异与类间差异相当：Chameleon 从零训练而 LaVIT 继承 LLaMA，Transfusion 从零而 BAGEL 继承 Qwen2.5，SEED-X 以 LoRA 更新主干而 OmniGen2 在大部分阶段保持主干冻结。下表给出各类的典型倾向与例外。

| 维度              | 离散自回归        | 连续自回归             | 离散扩散            | 连续扩散            | 像素扩散                     | 外接扩散                |
| --------------- | ------------ | ----------------- | --------------- | --------------- | ------------------------ | ------------------- |
| 视觉 tokenizer 训练 | 预训后冻结        | 预训后冻结，或随主干训练后冻结   | 预训后冻结           | 预训后冻结，或与主干联合训练  | 无独立 tokenizer，视觉编码器随主干训练 | 无生成专用 tokenizer      |
| 主干初始化           | 从零或继承预训练 LLM | 继承预训练 LLM 或已有统一模型 | 继承自回归 LM 或扩散 LM | 从零或继承预训练 LLM    | 继承预训练 LLM 或 VLM          | 继承预训练 LLM 或 MLLM    |
| 训练目标            | 交叉熵          | 回归、扩散或流匹配损失       | 交叉熵             | 噪声、速度或干净向量的 MSE | 速度 MSE                   | 特征回归或去噪损失           |
| 参数更新范围          | 全参           | 全参或 LoRA          | 全参              | 全参，或冻结部分模块      | 全参                       | 主干冻结或 LoRA          |
| 训练阶段            | 单阶段          | 单阶段，或 warm-up 后联合   | 单阶段，或分阶段训练分支    | 单阶段             | 单阶段，或 warm-up 后联合          | connector 与生成器分阶段训练 |

> 注：warm-up 指冻结预训练部件，先训练新增的投影与输出模块，再解冻联合训练；connector 指主干到扩散模型的条件映射模块（即 $g_\omega$），部分工作称 mapper 或输出投影。


---

## 参考文献

**离散自回归**

- Yu et al. Scaling Autoregressive Multi-Modal Models: Pretraining and Instruction Tuning（CM3Leon）. 2023-09. [arXiv:2309.02591](https://arxiv.org/abs/2309.02591)
- Jin et al. Unified Language-Vision Pretraining in LLM with Dynamic Discrete Visual Tokenization（LaVIT）. ICLR 2024. [arXiv:2309.04669](https://arxiv.org/abs/2309.04669)
- Ge et al. Making LLaMA SEE and Draw with SEED Tokenizer（SEED-LLaMA）. 2023-10. [arXiv:2310.01218](https://arxiv.org/abs/2310.01218)
- Liu et al. World Model on Million-Length Video And Language With Blockwise RingAttention（LWM）. 2024-02. [arXiv:2402.08268](https://arxiv.org/abs/2402.08268)
- Chameleon Team. Chameleon: Mixed-Modal Early-Fusion Foundation Models. 2024-05. [arXiv:2405.09818](https://arxiv.org/abs/2405.09818)
- Wu et al. VILA-U: a Unified Foundation Model Integrating Visual Understanding and Generation. ICLR 2025. [arXiv:2409.04429](https://arxiv.org/abs/2409.04429)
- Wang et al. Emu3: Next-Token Prediction is All You Need. 2024-09. [arXiv:2409.18869](https://arxiv.org/abs/2409.18869)
- Wu et al. Janus: Decoupling Visual Encoding for Unified Multimodal Understanding and Generation. 2024-10. [arXiv:2410.13848](https://arxiv.org/abs/2410.13848)
- Dong et al. TokenFlow: Unified Image Tokenizer for Multimodal Understanding and Generation. CVPR 2025. [arXiv:2412.03069](https://arxiv.org/abs/2412.03069)
- Chen et al. Janus-Pro: Unified Multimodal Understanding and Generation with Data and Model Scaling. 2025-01. [arXiv:2501.17811](https://arxiv.org/abs/2501.17811)
- Cui et al. Emu3.5: Native Multimodal Models are World Learners. 2025-10. [arXiv:2510.26583](https://arxiv.org/abs/2510.26583)
- ERNIE Team. ERNIE 5.0 Technical Report. 2026-02. [arXiv:2602.04705](https://arxiv.org/abs/2602.04705)

**连续自回归**

- Sun et al. Emu: Generative Pretraining in Multimodality. ICLR 2024. [arXiv:2307.05222](https://arxiv.org/abs/2307.05222)
- Zhu et al. VL-GPT: A Generative Pre-trained Transformer for Vision and Language Understanding and Generation. 2023-12. [arXiv:2312.09251](https://arxiv.org/abs/2312.09251)
- Sun et al. Generative Multimodal Models are In-Context Learners（Emu2）. CVPR 2024. [arXiv:2312.13286](https://arxiv.org/abs/2312.13286)
- Kou et al. Orthus: Autoregressive Interleaved Image-Text Generation with Modality-Specific Heads. 2024. [arXiv:2412.00127](https://arxiv.org/abs/2412.00127)
- Tong et al. MetaMorph: Multimodal Understanding and Generation via Instruction Tuning. 2024-12. [arXiv:2412.14164](https://arxiv.org/abs/2412.14164)
- Fan et al. Unified Autoregressive Visual Generation and Understanding with Continuous Tokens（UniFluid）. 2025-03. [arXiv:2503.13436](https://arxiv.org/abs/2503.13436)
- Huang et al. Ming-UniVision: Joint Image Understanding and Generation with a Unified Continuous Tokenizer. 2025-10. [arXiv:2510.06590](https://arxiv.org/abs/2510.06590)

**离散扩散**

- Xie et al. Show-o: One Single Transformer to Unify Multimodal Understanding and Generation. ICLR 2025. [arXiv:2408.12528](https://arxiv.org/abs/2408.12528)
- Yang et al. MMaDA: Multimodal Large Diffusion Language Models. 2025-05. [arXiv:2505.15809](https://arxiv.org/abs/2505.15809)
- Xin et al. Lavida-O: Elastic Large Masked Diffusion Models for Unified Multimodal Understanding and Generation. ICLR 2026. [arXiv:2509.19244](https://arxiv.org/abs/2509.19244)
- Xin et al. Lumina-DiMOO: An Omni Diffusion Large Language Model for Multi-Modal Generation and Understanding. 2025-10. [arXiv:2510.06308](https://arxiv.org/abs/2510.06308)
- Li et al. Omni-Diffusion: Unified Multimodal Understanding and Generation with Masked Discrete Diffusion. ICML 2026. [arXiv:2603.06577](https://arxiv.org/abs/2603.06577)
- LLaDA2.0-Uni Team. LLaDA2.0-Uni: Unifying Multimodal Understanding and Generation with Diffusion Large Language Model. 2026-04. [arXiv:2604.20796](https://arxiv.org/abs/2604.20796)

**连续扩散**

- Zhou et al. Transfusion: Predict the Next Token and Diffuse Images with One Multi-Modal Model. 2024-08. [arXiv:2408.11039](https://arxiv.org/abs/2408.11039)
- Ma et al. JanusFlow: Harmonizing Autoregression and Rectified Flow for Unified Multimodal Understanding and Generation. CVPR 2025. [arXiv:2411.07975](https://arxiv.org/abs/2411.07975)
- Shi et al. LMFusion: Adapting Pretrained Language Models for Multimodal Generation. 2024-12. [arXiv:2412.15188](https://arxiv.org/abs/2412.15188)
- Deng et al. BAGEL: Emerging Properties in Unified Multimodal Pretraining. 2025-05. [arXiv:2505.14683](https://arxiv.org/abs/2505.14683)；超参见 [BAGEL-7B-MoT config.json](https://huggingface.co/ByteDance-Seed/BAGEL-7B-MoT/blob/main/config.json)
- Xie et al. Show-o2: Improved Native Unified Multimodal Models. 2025-06. [arXiv:2506.15564](https://arxiv.org/abs/2506.15564)
- HunyuanImage 3.0 Team. HunyuanImage 3.0 Technical Report. 2025-09. [arXiv:2509.23951](https://arxiv.org/abs/2509.23951)
- Liu et al. TUNA: Taming Unified Visual Representations for Native Unified Multimodal Models. 2025-12. [arXiv:2512.02014](https://arxiv.org/abs/2512.02014)
- Zhang et al. Cheers: Decoupling Patch Details from Semantic Representations Enables Unified Multimodal Comprehension and Generation. 2026-03. [arXiv:2603.12793](https://arxiv.org/abs/2603.12793)
- Pan et al. UniSpark: Exploring Hybrid Attention for Multimodal Understanding and Generation. 2026-11. [arXiv:2611.16517](https://arxiv.org/abs/2611.16517)
- Ji et al. Fuxi: Conflict-Aware Tri-Level Coordination for Unified Multimodal Understanding and Generation. 2026-12. [arXiv:2612.09674](https://arxiv.org/abs/2612.09674)
- Park et al. Unified Continuous Diffusion for Multimodal Modeling. 2026-12. [arXiv:2612.06732](https://arxiv.org/abs/2612.06732)

**像素扩散**

- Liu et al. Tuna-2: Pixel Embeddings Beat Vision Encoders for Multimodal Understanding and Generation. 2026-04. [arXiv:2604.24763](https://arxiv.org/abs/2604.24763)
- Diao et al. SenseNova-U1: Unifying Multimodal Understanding and Generation with NEO-unify Architecture. 2026-05. [arXiv:2605.12500](https://arxiv.org/abs/2605.12500)
- Wei et al. PixelUMM: Encoder-Free Unified Image and Video Understanding and Generation. 2026-09. [arXiv:2609.38597](https://arxiv.org/abs/2609.38597)
- Hu et al. HiUni: Harmonizing Understanding and Generation in Shared Visual Space. 2026-11. [arXiv:2611.26107](https://arxiv.org/abs/2611.26107)
- Zhang et al. Beers: Unlocking Pixel-Space Generation in Pretrained Vision-Language Model. 2026-12. [arXiv:2612.03216](https://arxiv.org/abs/2612.03216)
- Zhuang et al. WeGen2: Native Pixel-Space Modeling for Unified Multimodal Creation. 2026-12. [arXiv:2612.01618](https://arxiv.org/abs/2612.01618)

**外接扩散**

- Koh et al. Generating Images with Multimodal Language Models（GILL）. NeurIPS 2023. [arXiv:2305.17216](https://arxiv.org/abs/2305.17216)
- Dong et al. DreamLLM: Synergistic Multimodal Comprehension and Creation. ICLR 2024 Spotlight. [arXiv:2309.11499](https://arxiv.org/abs/2309.11499)
- Wu et al. NExT-GPT: Any-to-Any Multimodal LLM. ICML 2024 Oral. [arXiv:2309.05519](https://arxiv.org/abs/2309.05519)
- Ge et al. SEED-X: Multimodal Models with Unified Multi-granularity Comprehension and Generation. 2024-04. [arXiv:2404.14396](https://arxiv.org/abs/2404.14396)
- Pan et al. Transfer between Modalities with MetaQueries. 2025-04. [arXiv:2504.06256](https://arxiv.org/abs/2504.06256)
- Chen et al. BLIP3-o: A Family of Fully Open Unified Multimodal Models-Architecture, Training and Dataset. 2025-05. [arXiv:2505.09568](https://arxiv.org/abs/2505.09568)
- Wu et al. OmniGen2: Towards Instruction-Aligned Multimodal Generation. 2025-06. [arXiv:2506.18871](https://arxiv.org/abs/2506.18871)
