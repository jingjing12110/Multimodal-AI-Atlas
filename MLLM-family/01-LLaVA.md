---
tags:
  - mllm/family
  - mllm/llava
aliases:
  - LLaVA-NeXT
  - LLaVA-OneVision
  - LLaVA-OneVision-1.5
  - LLaVA-OneVision-2
family: LLaVA
org: LLaVA 社区（UW-Madison、ByteDance、NTU 等）
years: 2023–2026
status: draft
updated: 2026-12-14
latest: LLaVA-OneVision-2
encoder: OneVision-Encoder，native resolution + codec patchification
connector: 2×2 merge + 2 层 MLP
posenc: ViT/encoder 中的 2D 或共享 3D RoPE；LLM 中的 1D RoPE
backbone: Qwen3-8B（OV-2）；OneVision 为 Qwen2 0.5B/7B/72B
tokens_1024: 1369
fusion: late adapter，课程式多阶段训练
posttrain: 分阶段 SFT；OneVision-1.5 在 SFT 后加 GRPO
note: 表格中 ==高亮== 表示相对上一版本新增的能力。
---
# LLaVA 系列技术演进

> [!summary] TL;DR
> LLaVA 确立了 **ViT + 单层线性投影 + LLM** 的最简连接范式，并给出**视觉指令微调数据构造方法**。此后演进的主线是**视觉 token 的分配**，训练数据与训练范式同步更新：分辨率由固定值走向 native resolution；token 预算由固定值转为随 crop 数增长、按场景分配；OneVision-Encoder 的 codec patchification 与 OV-2 的 codec-stream 进一步决定哪些证据进入 encoder。

```mermaid
timeline
    title LLaVA 版本线
    2023-04 : LLaVA : linear projector : 158K GPT-4 数据
    2023-10 : LLaVA-1.5 : MLP projector : 665K 学术数据
    2024-01 : LLaVA-NeXT : AnyRes tiling : 672² : 34B
    2024-08 : LLaVA-OneVision : 单图 多图 视频统一
    2024-10 : LLaVA-Video : SlowFast : LLaVA-Video-178K
    2025-09 : LLaVA-OneVision-1.5 : RICE-ViT : 全开放 : GRPO
    2026-02 : OneVision-Encoder : codec patchification
    2026-05 : LLaVA-OneVision-2 : codec-stream : 共享 3D RoPE
```

## 1 模型架构

LLaVA 系列均为 vision encoder、connector 与 LLM decoder 的串行结构，这一结构在历次版本中保持不变。架构上的变化集中在两处：**视觉 token 的分配**，以及**位置编码与时空建模**。

| Model | Vision Encoder | Connector | LLM decoder | 位置编码 |
| --- | --- | --- | --- | --- |
| LLaVA | CLIP ViT-L/14，fixed 224 | 单层线性投影 | Vicuna-13B | 1D RoPE |
| LLaVA-1.5 | CLIP ViT-L/14，==fixed 336== | ==2 层 MLP（GELU）== | ==Vicuna-7B / 13B== | 1D RoPE |
| LLaVA-NeXT | 同上，==AnyRes 336×{2×2, 1×{2,3,4}, {2,3,4}×1}== | 同上 | ==Vicuna-7B/13B、Mistral-7B、Nous-Hermes-2-Yi-34B== | 1D RoPE |
| LLaVA-OneVision | ==SigLIP-SO400M，fixed 384，每 tile 729 token== | 同上 | ==Qwen2 0.5B / 7B / 72B== | 1D RoPE |
| LLaVA-Video | 同上 | 同上 | 同上 | 1D RoPE（帧序列） |
| LLaVA-OneVision-1.5 | ==RICE-ViT，native resolution，region-aware attention== | ==2×2 merge + 2 层 MLP== | ==Qwen3-4B / 8B== | ==ViT 中的 2D RoPE== |
| LLaVA-OneVision-2 | ==OneVision-Encoder（24 层，hidden 1024，patch 14），window + group-visible attention== | 同上 | Qwen3-8B | ==encoder 中共享 3D RoPE== |
OneVision-Encoder 的层数、宽度与 patch 大小取自 OV-2 公开 checkpoint 的 `config.json`。

### 1.1 视觉 token 的分配

> **Motivation**
> **LLaVA** 输入图像统一缩放到 224×224，ViT-L/14 产生 16×16 个 patch，即固定 256 个视觉 token，与图像内容无关。缩放同时改变长宽比，文档与小字号文本的细节随之丢失。视觉特征经单层线性投影映射到 LLM 的词嵌入空间，模型没有为高信息密度图像分配更多 token 的机制。

**LLaVA-1.5：线性 → 2 层 MLP。** connector 改为两个线性层加 GELU，输出映射到 LLM 的词嵌入维度。encoder 换为 CLIP-ViT-L-336px，分辨率由 224² 提至 336²，token 数由 256 增至 576。

**LLaVA-NeXT：AnyRes。** 图像按长宽比匹配到候选网格 {2×2, 1×{2,3,4}, {2,3,4}×1}，每个 crop 编码为 576 token，另加整图在 336² 的 base 编码，token 数随 crop 数线性增长：
$$N_{\text{vis}} = (1+k)\cdot 576,\qquad N_{\text{vis}}\le 2{,}880$$
其中 k 为 crop 数，最大为 4。由此最高支持 672×672、336×1344 与 1344×336 三种分辨率。以 1024×1024 单图为例，匹配 2×2 网格，图像缩放到 672² 后切分为 4 个 tile，连同 base 共 5×576 = 2,880 token。

**LLaVA-OneVision：按场景分配 token。** SigLIP-SO400M 在 384² 输入下产生 27×27 = 729 个 token，AnyRes 网格扩展至 6×6。设单图 token 预算为 τ；AnyRes 展开后超出预算时，以双线性插值缩减每个 crop 的 token 数，使总数回落到 τ。训练中 τ 取 729×5（Stage-1.5）与 729×10（Stage-2）。多图每张图像仅取 base 分辨率（729 token）。视频每帧取 base 分辨率，再插值压缩至 196 token，以缩减每帧 token 预算扩展帧数。三种场景的最大 token 数被设计为同一量级。多图与多视图的训练配方及 560K 多图数据沿用 LLaVA-NeXT-Interleave，后者将 AnyRes 扩展至多图、多视图与视频。

<p align="center">
  <img src="assets/LLaVA/llava_token_allocation.svg" alt="llava token allocation" width="880">
</p>

---

**LLaVA-Video：帧间 SlowFast 分配。** 视频表示参数化为 $\mathcal{V}=(T, M, s, p)$，T 为帧数，M 为每帧 token 数，s 为 slow 帧间隔，p 为池化率。每 s 帧取 1 帧为 slow 组，以 $p\times p$ 池化，其余帧为 fast 组，以 $2p\times 2p$ 池化。token 总数为
$$\#\text{tokens} = \left\lfloor \frac{T}{s} \right\rfloor \left\lfloor \frac{M}{p^{2}} \right\rfloor + \left( T - \left\lfloor \frac{T}{s} \right\rfloor \right) \left\lfloor \frac{M}{4p^{2}} \right\rfloor$$
7B 与 72B 均取 T = 64、M = 729、p = 2，s 分别为 1 与 3。在显存约束下，该表示的帧数至多为每帧等额 token 分配时的 3 倍。

<p align="center">
  <img src="assets/LLaVA/llava_video_slowfast.svg" alt="llava video slowfast" width="880">
</p>

**LLaVA-OneVision-1.5：RICE-ViT 与 2×2 合并。** RICE-ViT 以 region cluster discrimination 为目标训练，覆盖 450M 图像与 2.4B 候选区域。region-aware attention 与 2D RoPE 支持可变分辨率输入，图像不再经过 tiling，token 数随图像尺寸变化。connector 改为 2×2 合并加 2 层 MLP：相邻 2×2 个 patch 特征在通道维拼接为 4D_v，经 2 层 MLP 映射到 LLM 的 hidden 维度，token 数降为 1/4。

**OneVision-Encoder：codec patchification。** 该 encoder 以 HEVC 的运动矢量与残差选择高熵区域执行 patch 化，处理区域占全图的 3.1% 至 25%；共享 3D RoPE 将不规则的时空 token 置于统一坐标系。OV-2 在 native resolution 下为大部分视觉层启用 window attention。

**LLaVA-OneVision-2：codec-stream tokenization。** 将压缩视频视为 bit-cost 流，按预测代价分配证据。时间上，自适应 GOP 边界由 P/B 包的字节数决定：按时间分桶累积 P/B 包大小，累积量达到配额 θ 后在局部谷底切分，高变化区间形成短组，可预测区间形成长组。空间上，组内以 motion-residual 分数（运动矢量稠密化与亮度残差，按分位数归一化）叠加 patch 级 bit-cost 先验，在 2×2 patch block 粒度选择证据，与 encoder 的 2×2 merge 对齐。选中 block 由 canvas packing 分层打包至 I-canvas 与 P-canvas：同一帧的候选按排名衰减权重，峰值项单独加权，再按累积帧级权重把 P-canvas 分配到组内各帧。patch 14 与 2×2 merge 下每个 token 覆盖 28×28 像素，1024×1024 输入对应的 token 数为
$$N_{\text{vis}} = \left\lceil \frac{H}{28} \right\rceil \left\lceil \frac{W}{28} \right\rceil \quad\Rightarrow\quad 37\times 37 = 1{,}369$$
connector 仍为 2 层 MLP；三种输入共享 encoder 输出格式，codec-stream 只改变证据选择与分组，不引入额外的适配器或解码分支。

<p align="center">
  <img src="assets/LLaVA/ov2_codec_stream.svg" alt="ov2 codec stream" width="880">
</p>

> 遗留局限：对细节敏感查询，codec-stream 不如密集抽帧。codec-stream 只作用于第 4 阶段的长视频 caption 语料，其余输入仍采用均匀抽帧。训练帧预算不超过 768 帧，小时级输入属于外推。

### 1.2 位置编码与时空建模

> **Motivation（基线：LLM 的 1D RoPE）**
> 图像与视频都以 token 序列进入 LLM，位置由 1D RoPE 的顺序编号表示。一张 h × w 个 token 的图像按行优先展开，行列关系只能由序号间接表示。视频将各帧的 token 按帧序拼接，时间关系只由帧的先后隐含，绝对时间不进入位置编码。

**LLaVA 至 LLaVA-Video：1D RoPE。** 视觉 token 与文本共用一维位置索引，图像与视频的 token 依次接续，位置增量恒为 $\Delta p = 1$。

**LLaVA-OneVision-1.5：ViT 中的 2D RoPE。** 2D RoPE 处理图像内部的行列坐标，使 ViT 直接接受可变分辨率，不涉及时间维，LLM 仍为 1D RoPE。

**LLaVA-OneVision-2：共享 3D RoPE 与 group-visible attention。** 3D RoPE 为 codec canvas、采样帧与图像提供统一的时空坐标系。可见性由 group-visible mask 决定：采样帧与 IPPP 式输入按固定 4 帧槽分组（checkpoint 中 `frame_windows_size` 为 4）；静态图像退化为单个 temporal group；codec-stream 以 bit-cost 划分的 GOP id 分组，同一 GOP 的 token 跨 P-canvas 互相可见。注意力为非因果形式，视频按 1 fps 采样。

<p align="center">
  <img src="assets/LLaVA/llava_posenc.svg" alt="llava posenc" width="880">
</p>

> 遗留局限：LLM 仍以 1D RoPE 表示顺序，时间维只存在于 encoder 的位置编码中。

## 2 训练范式

LLaVA 1.0 至 NeXT 采用两阶段训练，先进行视觉语言对齐，再进行指令微调。OneVision 起，指令微调按场景拆分为课程阶段；OneVision-1.5 在 SFT 前插入 85M 规模的 mid-training，并在 SFT 后加入 GRPO；OneVision-2 以四阶段视频课程组织训练。

<p align="center">
  <img src="assets/LLaVA/llava_training_stages.svg" alt="llava training stages" width="880">
</p>

### 2.1 Pre-training

**LLaVA / LLaVA-1.5 / LLaVA-NeXT：两阶段。** 对齐阶段冻结 ViT 与 LLM，仅训练 projector；指令阶段训练 projector 与 LLM，LLaVA 与 LLaVA-1.5 冻结 ViT，LLaVA-NeXT 起解冻 ViT 做全参数训练。超参数如下：

| 模型 | 阶段 | 数据 | 可训练参数 | epoch | 学习率 | 全局 batch |
| --- | --- | --- | --- | --- | --- | --- |
| LLaVA | S1 对齐 | 595K CC3M | projector | 1 | 2e-3 | 128 |
| LLaVA | S2 指令 | 158K 指令 | projector + LLM（ViT 冻结） | 3 | 2e-5 | 32 |
| LLaVA-1.5 | S1 对齐 | 558K | projector | 1 | 1e-3 | 256 |
| LLaVA-1.5 | S2 指令 | 665K 学术指令 | projector + LLM（ViT 冻结） | 1 | 2e-5 | 128 |

LLaVA-NeXT 第一阶段同为 558K 并复用 1.5 的 projector，第二阶段 760K 全参数。

**LLaVA-OneVision：四个课程阶段。** Stage-1 以 558K 对齐数据仅训练 projector。Stage-1.5 以约 4M 高质量知识数据全参数训练，分辨率至 384×{2×2, 1×{2,3}, {2,3}×1}，token 上限 729×5。Stage-2 单图阶段以 3.2M 指令数据训练，分辨率至 6×6 网格，token 上限 729×10，任务组按固定顺序调度。其后的混合阶段以 1.6M 单图、多图与视频数据，在前一 checkpoint 上继续全参数训练。vision encoder 的学习率取 LLM 的 1/5（2e-6 对 1e-5），0.5B 模型 batch 512，7B 与 72B 为 256。

**LLaVA-Video：从单图阶段继续。** 在 OneVision 单图阶段的 checkpoint 上联合视频与图像数据全参数微调，样本为 LLaVA-Video-178K 加 4 个公开视频数据集（1.6M）与 1.1M 图像样本，训练与推理使用相同的视频表示。

**LLaVA-OneVision-1.5：mid-training 扩到 85M。** 三阶段，依次为 558K 对齐（训练 projector）→ 85M 概念均衡语料（全参数，native resolution，8K 上下文，128 张 A800 训练 3.7 天）→ 22M 指令加 FineVision（全参数）。仅扩展 mid-training 数据即可与开源模型水平相当，无需额外的训练范式。85M 预训练样本经离线并行数据打包压缩约 11 倍。

**LLaVA-OneVision-2：四阶段视频课程。** 从 OneVision-1.5 的 8B 图像 checkpoint 出发，逐阶段扩大帧预算与视频时长：

1. S1：85M 图文加 4.2M 30 秒视频 caption（1 fps，至多 30 帧），视频采用标准抽帧。
2. S2：加入 22M 指令、24M FineVision、2.7M 30 至 60 秒 caption（至多 60 帧）与 700K 60 至 180 秒 caption（至多 90 帧）。
3. S3：加入 LLaVA-Video-178K、VideoChat-Flash 训练数据与 350K 10 至 15 分钟 caption（至多 384 帧）。
4. S4：对 10 至 15 分钟语料执行 codec 重编码（384 与 768 帧两档，同一 caption 对应更密的可见 patch 索引），加入 4M 空间 QA 与 Molmo 2 的 tracking、pointing 数据。

训练步按约 50% codec patchified 视频、37.5% 均匀抽帧视频与 12.5% 图像混合；三种输入共享 patch embedding、3D RoPE 与可见性接口，混合不引入额外的路由或参数。

### 2.2 Post-training

**LLaVA 至 LLaVA-NeXT：指令微调即 post-training。** post-training 就是 Stage-2 的指令微调，没有偏好优化或 RL。

**LLaVA-OneVision / LLaVA-Video：课程式 SFT。** OneVision 的混合阶段与 LLaVA-Video 的视频微调都是 SFT，无额外 post-training。

**LLaVA-OneVision-1.5：SFT → GRPO。**

1. 数据选择：比较同一任务的 Pass@N 与 Pass@1，保留模型能采样出正确解但概率质量不足的样本。随后以 reward-based sampling 保留候选平均奖励处于中等区间的样本。
2. RL 语料约 67K：STEM 38.9K、grounding 15K、spatial 4.2K、counting 2.8K、coding 4K、OCR 2K、diagram 0.2K，全部使用规则化奖励。
3. 算法为 GRPO，采用 AReaL 异步框架。目标函数移除 KL 惩罚（β = 0），仅保留 PPO 式 clip，不使用 format reward：
$$\mathcal{J}(\theta)=\mathbb{E}\left[\min\left(\rho_\theta\hat{A},\ \operatorname{clip}(\rho_\theta,1-\varepsilon,1+\varepsilon)\hat{A}\right)\right],\qquad \rho_\theta=\frac{\pi_\theta(y\mid x)}{\pi_{\theta_{\mathrm{old}}}(y\mid x)}$$
其中 $\hat{A}$ 为组内归一化优势。

4. 两阶段课程：先在 answer-only 数据上训练，仅要求 `<answer>` 内的最终答案；再在 long CoT 数据上训练，推理写入 `<think>`，奖励仅由 `<answer>` 内内容计算。第二阶段混入小比例 answer-only 样本，防止短程感知能力遗忘。

**LLaVA-OneVision-2：无独立 RL 阶段。** 第 2 至 4 阶段包含指令微调；空间与跟踪能力来自 S4 的空间 QA 与 Molmo 2 数据。

## 3 数据工程

| Model | 主要数据类型 | 主要数据工程方法 |
| --- | --- | --- |
| LLaVA | 595K CC3M 图文对；158K 指令样本（58K 对话、23K 详细描述、77K 复杂推理） | 清洗 CC3M；以 COCO 标注与 GPT-4 生成三类指令数据 |
| LLaVA-1.5 | 558K 对齐数据；==665K 混合数据（VQAv2、GQA、OKVQA、A-OKVQA、OCR-VQA、TextCaps、Visual Genome、RefCOCO、ShareGPT 与 LLaVA-Instruct）== | ==统一回答格式模板（短答案、多选、OCR 等）== |
| LLaVA-NeXT | ==760K，新增 GPT-4V 数据（LAION-GPT-V、ShareGPT-4V、15K demo 真实请求）与 DocVQA、SynDog-EN、ChartQA、DVQA、AI2D== | ==移除 TextCaps（与 TextVQA 共用图像），替换为 DocVQA 与 SynDog-EN== |
| LLaVA-OneVision | 高质量知识约 4M；单图 3.2M；混合 1.6M（560K 多图、350K 视频、800K 单图） | ==NeXT-34B 重写 3.5M caption；GPT-4V 生成 92K 中文 caption；按 vision/instruction/response 三级分类维护技能分布；固定形式答案经人工校正== |
| LLaVA-Video | ==178K 视频、1.3M 样本（178K caption、960K 开放 QA、196K 多选 QA）== | ==10 个视频源按场景数、时长、分辨率筛选动态未裁剪视频；GPT-4o 以 1 fps 稠密采样生成三级循环 caption（10 秒/30 秒/整段）；16 类问题生成，去重并过滤否定式回答== |
| LLaVA-OneVision-1.5 | ==85M 概念均衡图文（65M 英文、20M 中文）；22M 指令（Caption、Chart/Table、Code/Math、Domain、General VQA、Grounding/Counting、OCR、Science 八类）== | ==MetaCLIP-H/14 嵌入空间 top-k 概念匹配与逆频率采样实现概念均衡；重写中英 caption；离线并行打包== |
| LLaVA-OneVision-2 | ==长度分层 caption（30s 4.2M、30 至 60s 2.7M、60 至 180s 700K、10 至 15min 350K）；4M 空间 QA== | ==长度分层使各阶段帧预算可扩 2 至 4 倍；S4 对长视频执行 codec 重编码；空间 QA 覆盖大小、方向、计数、距离与出现顺序== |

## 4 核心能力

| Model               | 文档与细粒度感知                                   | 多图、视频与长上下文                                                 | Grounding 与 agent                                | 推理                                |
| ------------------- | ------------------------------------------ | ---------------------------------------------------------- | ------------------------------------------------ | --------------------------------- |
| LLaVA               | 224 固定分辨率                                  | 未涉及                                                        | 未涉及                                              | 77K 复杂推理数据（GPT-4 生成）              |
| LLaVA-1.5           | ==336 分辨率；学术 OCR 数据（OCR-VQA、TextCaps）==    | 未涉及                                                        | 未涉及                                              | 学术 VQA（VQAv2、GQA、OKVQA）           |
| LLaVA-NeXT          | ==像素增至 4 倍；DocVQA、ChartQA、SynDog-EN 进入训练== | 未涉及（单图模型，多图见 NeXT-Interleave）                              | 未涉及                                              | ==GPT-4V 对话数据扩充==                 |
| LLaVA-OneVision     | 文档、图表与数学题的密集解析                             | ==单个模型统一单图、多图与视频；图像到视频的任务迁移==                              | 指代理解（RefCOCO 数据）                                 | 数学与多学科推理数据                        |
| LLaVA-Video         | 继承 OneVision                               | ==至多 64 帧、3 分钟视频；稠密帧标注==                                   | 未涉及                                              | 视频开放 QA 与多选 QA                    |
| LLaVA-OneVision-1.5 | ==RICE-ViT 区域级表示支撑 OCR 与文档==               | 未涉及（图像模型）                                                  | ==RL 语料含 grounding（Ref-L4、VigoRL-SA）与 counting== | ==GRPO 激发 CoT 推理==                |
| LLaVA-OneVision-2   | 文档、图表（继承 1.5 语料）                           | ==10 至 15 分钟长视频；384/768 帧；高频重复动作的 cycle 级时间定位（JumpScore）== | ==2D/3D 空间定位、RVOS 跟踪、pointing==                  | ==空间 QA 与 manipulation trace 推理== |


## 参考文献

- Liu et al. *Visual Instruction Tuning.* NeurIPS 2023. [arXiv:2304.08485](https://arxiv.org/abs/2304.08485)
- Liu et al. *Improved Baselines with Visual Instruction Tuning*（LLaVA-1.5）. CVPR 2024. [arXiv:2310.03744](https://arxiv.org/abs/2310.03744)
- Liu et al. *LLaVA-NeXT: Improved reasoning, OCR, and world knowledge.* Blog, 2024-01. [llava-vl.github.io](https://llava-vl.github.io/blog/2024-01-30-llava-next/)
- Li et al. *LLaVA-NeXT-Interleave: Tackling Multi-image, Video, and 3D in Large Multimodal Models.* 2024. [arXiv:2407.07895](https://arxiv.org/abs/2407.07895)
- Li et al. *LLaVA-OneVision: Easy Visual Task Transfer.* 2024. [arXiv:2408.03326](https://arxiv.org/abs/2408.03326)
- Zhang et al. *Video Instruction Tuning with Synthetic Data*（LLaVA-Video）. TMLR 2025. [arXiv:2410.02713](https://arxiv.org/abs/2410.02713)
- An et al. *LLaVA-OneVision-1.5: Fully Open Framework for Democratized Multimodal Training.* 2025. [arXiv:2509.23661](https://arxiv.org/abs/2509.23661)
- Tang et al. *OneVision-Encoder: Codec-Aligned Sparsity as a Foundational Principle for Multimodal Intelligence.* NeurIPS 2026. [arXiv:2602.08683](https://arxiv.org/abs/2602.08683)
- An et al. *LLaVA-OneVision-2: Towards Next-Generation Perceptual Intelligence.* 2026. [arXiv:2605.25979](https://arxiv.org/abs/2605.25979)。`patch_size` 14、`spatial_merge_size` 2、`frame_windows_size` 4 见 [LLaVA-OneVision-2-8B config.json](https://huggingface.co/lmms-lab-encoder/LLaVA-OneVision-2-8B-Instruct/blob/main/config.json)
