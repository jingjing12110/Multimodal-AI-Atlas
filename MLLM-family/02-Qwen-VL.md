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
status: draft
updated: 2026-12-13
latest: Qwen4-35B-A3B（2026-12-04）
encoder: Qwen3-ViT（SigLIP2 初始化，全层 full attention，结构自 Qwen3-VL 起不变，Qwen4 沿用），Naive Dynamic Resolution
connector: 2×2 MLP merger（DeepStack 自 Qwen3.5 移除，此后未恢复）
posenc: Interleaved MRoPE（partial rotary 0.25，Qwen3.5 起仅作用于全注意力层）
backbone: Gated DeltaNet 与全注意力按 3:1 混合 + MoE；Qwen4 以 Qwen Sparse Attention 取代 Gated Attention，35B-A3B
tokens_1024: 1024
fusion: early fusion（模型卡表述）
posttrain: 大规模 agent RL；thinking 可控。Qwen3.5 起训练配方未公开，Qwen4 至多披露接口层面
note: 表格中 ==高亮== 表示相对上一版新增的能力。
---
# Qwen-VL 系列技术演进

> [!summary] TL;DR
> Qwen-VL 以 box 坐标文本化与 image-caption-box 三元组对齐训练，在保持通用能力的同时提升细粒度视觉感知、多语言文本识别与视觉定位。此后演进的主线是**visual token 预算与多模态位置编码的联合设计**。token 预算由固定 448 下的定值转为随图像面积增长，每个 visual token 覆盖的像素由 patch 步长与 2×2 merger 共同决定；ViT 注意力在 Qwen2.5-VL 以 window attention 替代大部分 full attention 层，Qwen3-VL 换用 SigLIP2 初始化后又回到全层 full attention。位置编码由 1D RoPE 拆为 t/h/w 三元 ID，时间维先由帧序号改为对齐绝对时间的 ID，再改为文本 timestamp，频率分配由连续分块改为 t/h/w 交错。ViT 与 merger 自 Qwen3-VL 起不再变动，Qwen3.5、Qwen3.8 与 Qwen4 沿用；此后的改动集中在 LLM：先用 Gated DeltaNet 与全注意力按 3:1 混合，再将全注意力层换为 Qwen Sparse Attention。

```mermaid
timeline
    title Qwen-VL 版本线
    2023-08 : Qwen-VL : fixed 448 + adapter
    2024-09 : Qwen2-VL : Naive Dynamic Resolution : M-RoPE
    2025-02 : Qwen2.5-VL : window attention ViT : 绝对时间 M-RoPE
    2025-11 : Qwen3-VL : SigLIP2 + DeepStack : Interleaved MRoPE : MoE + thinking
    2026-02 : Qwen3.5 : VL 并入主线 : 移除 DeepStack : GDN 混合注意力
    2026-08 : Qwen3.8 : 27B 沿用 Qwen3.5 : Qwen3.8-Next（125B-A6B）报告不涉视觉
    2026-12 : Qwen4-35B-A3B : Qwen Sparse Attention : n-gram embedding : 1M 上下文
```


## 1 模型架构

Qwen-VL 系列沿用 vision encoder、connector、LLM decoder 的三模块结构。图像与视频经 ViT 编码，由 connector 压缩并投影后与文本 token 拼接送入 LLM，LLM 跟随同代 Qwen 文本模型。技术分歧集中在三处：Naive Dynamic Resolution 与 ViT 的注意力配比（encoder），多模态位置编码与时间建模（LLM 的 RoPE），多层视觉特征注入（connector 与 LLM 前三层）。自 Qwen3.5 起 decoder 换成混合注意力，位置编码的作用范围随之收缩。

| Model | Vision Encoder | Connector | LLM decoder | 位置编码 |
| --- | --- | --- | --- | --- |
| Qwen-VL | ViT-bigG，固定 448 | cross-attention adapter，256 query | Qwen-7B | 1D RoPE |
| Qwen2-VL | ==675M ViT（DFN 初始化），patch 14，2D-RoPE，Naive Dynamic Resolution== | ==2×2 MLP merger== | Qwen2 | ==M-RoPE，[16, 24, 24]== |
| Qwen2.5-VL | ==从零训练，32 层，28 层 window + 4 层 full attention== | 同上 | Qwen2.5 | ==M-RoPE 对齐绝对时间== |
| Qwen3-VL | ==SigLIP2 初始化，patch 16；SO400M 27 层 hidden 1152（2B/4B 用 Large，24 层 hidden 1024）==；==全层 full attention==；恢复绝对位置编码（按尺寸插值） | ==+ DeepStack== | Qwen3，==+ MoE== | ==Interleaved MRoPE，[24, 20, 20] + 文本 timestamp== |
| Qwen3.5 | 同 Qwen3-VL SO400M 版（27B 公开配置一致） | ==移除 DeepStack== | ==48 Gated DeltaNet + 16 Gated Attention（27B 配置）；397B-A17B 为 MoE 版== | ==[11, 11, 10]，仅 Gated Attention 层的 64/256 维旋转== |
| Qwen3.8 | 同上 | 同上 | 同 Qwen3.5（另设 `output_gate_type: swish`） | 同上 |
| Qwen4-35B-A3B | 同 Qwen3.5 SO400M 版（`vision_config` 逐字段相同，`deepstack_visual_indexes` 为空） | 同上 | ==40 层，hidden 2048，10 ×（3 ×（GDN → MoE）→ 1 ×（QSA → MoE）），即 30 层线性注意力与 10 层 Qwen Sparse Attention==；256 专家激活 8 加 1 共享；n-gram embedding 挂第 2 层 | ==Interleaved MRoPE，[11, 11, 10]，partial rotary 0.25，`rope_theta` 1e7，作用于 QSA 层== |

Qwen3.5、Qwen3.8 与 Qwen4 没有覆盖视觉部分的技术报告，这三行取自 Hugging Face 公开 checkpoint 的 `config.json` 与模型卡。Qwen4-35B-A3B 的视觉部分未作改动，代际差异全部落在 LLM。visual token 数由 patch 网格决定，
$$
N_{\text{vis}} = \left\lfloor \frac{H'}{s} \right\rfloor \left\lfloor \frac{W'}{s} \right\rfloor + 2, \qquad s = p \cdot m,
$$
其中 $H'$、$W'$ 为缩放后的高宽，$p$ 为 patch 边长，$m = 2$ 为 merge 边长，$+2$ 为 `<|vision_start|>` 与 `<|vision_end|>`。缩放由 `smart_resize` 完成：高宽先各自 round 到最近的 $s$ 的倍数，得到 $H'$、$W'$（不是向上取整）；若 $H' W'$ 超出像素区间，再按比例缩放，收缩时向下取整、放大时向上取整到 $s$ 的倍数。Qwen2-VL 与 Qwen2.5-VL 的 $s = 28$，1,024² 输入得到 $37^2 + 2 = 1{,}371$ 个 token；Qwen3-VL 的 $s = 32$，1,024² 输入得到 $32^2 + 2 = 1{,}026$ 个（frontmatter 的 `tokens_1024` 取 Qwen3-VL 的 1,024，不含特殊 token）。

> [!note] Qwen4-Max
> Qwen4 这一代另有闭源旗舰 Qwen4-Max：主干参数 2.4 万亿，输入支持文本、图像与视频，输出为文本，上下文 1M；权重与配置未公开。

### 1.1 Naive Dynamic Resolution

> **Motivation（基线：Qwen-VL）**
> 所有图像缩放到 448×448，经单层 cross-attention adapter（position-aware vision-language adapter，256 个可学习 query）压成固定 256 个 token。缩放改变长宽比并损失文档、小字号文本等细粒度信息；token 数与图像信息量无关。

**Qwen2-VL：Naive Dynamic Resolution。** 图像保持长宽比，高宽各缩放到 28 的整数倍，按 14×14 patch 编码，visual token 数随面积变化。ViT 为 675M 参数，由 DFN 的 ViT 初始化。结构上对应三处改动：

1. ViT 移除绝对位置编码，改用 2D-RoPE。绝对位置编码绑定预训练时的固定 patch 网格，更换分辨率只能插值；2D-RoPE 按 patch 的行、列坐标旋转，适用于任意网格。
2. ViT 之后接 2×2 MLP merger：相邻 4 个 token 沿通道维拼接，经两层 MLP 投影到 LLM 的 hidden 维度，token 数降为 1/4。取整到 28 的倍数正是为了让 14×14 patch 网格被 2×2 整除；224×224 图像由此得到 $16 \times 16 = 256$ 个 patch，合并后 64 个，加 2 个特殊 token 共 66 个。
3. 单图总像素数限制在 `min_pixels` 与 `max_pixels` 之间，超出范围按比例缩放。发布配置为 3,136 至 12,845,056 像素，即每图 4 至 16,384 个 token。推理时不同分辨率的图像打包进同一序列，以打包长度限制显存。

<p align="center">
  <img src="assets/Qwen-VL/qwen_native_resolution.svg" alt="qwen native resolution" width="760">
</p>

**Qwen2.5-VL：full attention 平方开销 → window attention。** Naive Dynamic Resolution 下 patch 数随面积增长，ViT 中 full attention 的每层开销为 $O(N^2)$（$N$ 为 patch 数）。Qwen2.5-VL 的 ViT 改为从零训练，32 层中只保留 4 层 full attention（第 7、15、23、31 层），其余 28 层使用最大 112×112（8×8 patch）的 window attention，边缘不足一个窗口的区域按实际尺寸计算，不做 padding。window 层每层开销为 $O(64N)$，平方项只来自 4 层 full attention。ViT 同时向 LLM 结构看齐，改用 RMSNorm 与 SwiGLU。

<p align="center">
  <img src="assets/Qwen-VL/qwen25vl_window_attention.svg" alt="qwen25vl window attention" width="760">
</p>

**Qwen3-VL：ViT 由从零训练改为 SigLIP2 初始化。** ViT 以 SigLIP2 为起点继续训练（默认 SigLIP2-SO400M，2B/4B 模型用 SigLIP2-Large 300M），得到 Qwen3-ViT，伴随三处变化：

1. patch 由 14 改为 16，2×2 合并后每个 token 覆盖 32×32 像素，高宽取整到 32 的倍数；preprocessor 配置为每图 65,536 至 16,777,216 像素，即 64 至 16,384 个 token。
2. 重新引入绝对位置编码：沿用 SigLIP2 自带的绝对位置编码，按输入尺寸插值，与 2D-RoPE 并用（方法沿用 CoMP）。配置中 `num_position_embeddings` 为 2304，即 48×48 的基准网格，插值时以此为基准尺寸。
3. window attention 取消，ViT 回到 27 层全层 full attention（`config.json` 无 `window_size` 与 `fullatt_block_indexes`），激活函数随 SigLIP2 改为 `gelu_pytorch_tanh` 而非 SwiGLU。Qwen2.5-VL 为压平方开销做的 ViT 改造在这一代撤回。

**Qwen3.5 / Qwen3.8：配置不变。** 两代 27B 的 ViT 超参与 Qwen3-VL SO400M 版相同，权重训练细节未公开。

**Qwen4-35B-A3B：视觉部分沿用。** 像素配置与 Qwen3-VL 相同（`min_pixels` 65,536、`max_pixels` 16,777,216），`temporal_patch_size` 为 2，视频仍将相邻两帧合成一个 temporal patch。视频处理器的 `max_pixels` 另取 25,165,824，模型卡建议在此口径下取 224K 视频 token 以支持小时级输入。

> 遗留局限：visual token 数随图像面积线性增长；超过 `max_pixels` 的输入只能整体缩小，细粒度信息随之损失。ViT 自 Qwen3-VL 起为全层 full attention，计算开销重新随 patch 数平方增长。

### 1.2 多模态位置编码与时间建模

> **Motivation（基线：LLM 的 1D RoPE）**
> Naive Dynamic Resolution 下每张图像是尺寸可变的二维 token 网格，视频另有一个时间维。1D RoPE 按序编号，网格的行列关系与帧间关系只能由序号间接表达，一张 $h \times w$ 的图像占用 $h \times w$ 个连续位置 ID，长视频的位置 ID 随 token 数线性增长。Qwen-VL 无此问题：每图固定 256 个 token，空间位置由 adapter 中 query-key 上的 2D 绝对位置编码处理。

**Qwen2-VL：M-RoPE。** 将 rotary embedding 按频率拆为 temporal、height、width 三组，每个 token 携带三元位置 ID $(t, h, w)$：

| 模态 | temporal $t$ | height $h$ | width $w$ |
| --- | --- | --- | --- |
| 文本 | 序号 $k$ | $k$ | $k$ |
| 图像 | 常量 | 行坐标 | 列坐标 |
| 视频 | 帧的 temporal ID | 行坐标 | 列坐标 |

多模态拼接时，后一模态的起始 ID 等于前一模态的最大 ID 加 1。图像的 t 为常量、h 与 w 分别取行、列坐标，位置 ID 的取值不受图像 token 数 $h \times w$ 支配；以位置 ID 取值的降低解释长度外推能力。head_dim 128 对应 64 个 rotary 频率，按 `mrope_section` [16, 24, 24] 连续分给 t、h、w。视频以 2 fps 采样，ViT 端用深度为 2 的 3D conv 将相邻两帧合成一个 temporal patch，图像按两帧相同的视频处理，从而统一图像与视频的输入形式；训练时单个视频的 token 总数不超过 16,384。

<p align="center">
  <img src="assets/Qwen-VL/qwen2vl_mrope.png" alt="qwen2vl mrope" width="650">
</p>

时间编码与频率分配的差异如下表。

| 世代 | 时间维编码 | 频率分配 | RoPE 作用范围 |
| --- | --- | --- | --- |
| Qwen2-VL | 帧序号 | [16, 24, 24]，连续分块 | 全部 attention 层，64 个频率 |
| Qwen2.5-VL | ==绝对时间，1 s 对应 2 个 ID== | 同上 | 同上 |
| Qwen3-VL | ==文本 timestamp（秒与 HMS 两种格式）== | ==[24, 20, 20]，交错排列== | 同上 |
| Qwen3.5 / Qwen3.8 | 未公开 | ==[11, 11, 10]，32 个频率== | ==仅 Gated Attention 层== |
| Qwen4-35B-A3B | 未公开 | 同 [11, 11, 10]，32 个频率 | ==仅 Qwen Sparse Attention 层== |

**Qwen2.5-VL：temporal ID 对齐绝对时间。** Qwen2-VL 的 temporal ID 只随帧序号递增，不反映内容变化的快慢与事件的绝对时刻。Qwen2.5-VL 令 temporal ID 与绝对时间成正比，processor 的 `tokens_per_second` 取 2，即每秒 2 个 ID；不同帧率下相邻 temporal patch 的 ID 间隔不同，模型据间隔感知时间节奏。比如，同一段 8 s 视频在 0.5、1、2 FPS 下的 temporal ID 分别为 (0, 15)、(0, 5, 10, 15)、(0, 2, 4, 6, 9, 11, 13, 15)。该方案配合 dynamic FPS 训练，不增加额外计算；报告明确将其与插入文本 timestamp、增加额外输出头的做法相区分。

**Qwen3-VL：绝对时间 ID 稀疏 → 文本 timestamp。** 绝对时间 ID 的缺陷有二：(i) 长视频下 temporal ID 取值过大且稀疏，削弱长程时间建模；(ii) 有效学习需要在多种 fps 下大量均匀采样的数据，构造成本高。Qwen3-VL 改为在每个 video temporal patch 前插入文本 timestamp，如 `<3.0 seconds>`，训练时混用秒与 HMS（时:分:秒）两种格式。代价是上下文长度随视频时长线性增长。Qwen3.5-Omni 以同样的两条理由改用文本 timestamp，同时在音视频对齐中保留锚定绝对时间的 temporal ID，每个 ID 对应 160 ms。

**Qwen3-VL：频率分配不均衡 → Interleaved MRoPE。** Qwen2-VL 的 [16, 24, 24] 连续分块使 t 只占最高频的 16 个频率、w 只占最低频的 24 个。Qwen3-VL 引 Huang et al. (2025) 指出这种不均衡的频谱损害长视频理解，改为把 t、h、w 在频率维上交错排列（[24, 20, 20]），使三个轴均覆盖高低频全域。

<p align="center">
  <img src="assets/Qwen-VL/qwen_mrope_freq.svg" alt="qwen mrope freq" width="760">
</p>

**Qwen3.5 / Qwen3.8：LLM 改为混合注意力 → RoPE 只作用于部分层和部分维度。** Qwen3.5-27B 的 LLM 共 64 层，48 层 Gated DeltaNet 与 16 层 Gated Attention 按 3:1 交替。Gated DeltaNet 为线性递归层，将前缀压缩为定长状态，计算量随序列长度线性增长；Gated Attention 层保留全注意力，每个 4 层组中占 1 层。Interleaved MRoPE 只作用于 Gated Attention 层：head_dim 256 中仅 64 维参与旋转（`partial_rotary_factor` 0.25），对应 32 个频率，`mrope_section` 相应改为 [11, 11, 10]。Qwen3.8-27B 的层结构与 RoPE 配置与 Qwen3.5-27B 相同，另设 `output_gate_type: swish`。

> 遗留局限：文本 timestamp 使每个 video temporal patch 多占一个时间戳 token，上下文长度随视频时长线性增长。

**Qwen4-35B-A3B：全注意力层由 Gated Attention 换为 Qwen Sparse Attention。** 层配比仍为 3 比 1，共 40 层：10 ×（3 ×（GDN → MoE）→ 1 ×（QSA → MoE）），即 30 层线性注意力与 10 层 QSA。QSA 在保留全注意力的同时引入一个压缩 indexer，以 micro-block 粒度选取重要上下文。indexer 为 MQA 结构，4 个 query 头与 1 个共享 key 头，head_dim 128；它把每 4 个 token 编为一组并对组内 key 取均值，每条 query 至多选 512 组，注意力层随后读取所选组内的逐个 token 以及末尾未满一组的至多 3 个 token，合计至多 2,048 个。`indexer_compress_ratio` 为 4，`indexer_budget` 为 2048 token，与上述两组数字对应。RoPE 配置与 Qwen3.5 相同，`mrope_interleaved` 为真，仅作用于 QSA 层。

**Qwen4-35B-A3B：LLM 另增三项结构。** 一是 n-gram embedding：per-layer embedding 表约 20B 参数，`ngram_vocab_size_base` 为 10,000,000，`ngram_size` 为 3，挂在第 2 层（`ple_layer_ids` 为 [2]），`ple_embed_dim` 2048。每个 token 只读 16 行，其中 8 行编码最后两个 token、8 行编码最后三个 token；16 个嵌入拼接后经门控分配至各残差流，再由一个短卷积混入邻近模式。该表可卸载到主机内存并异步预取，不与主干计算争用显存。二是 Gated Residual：每个 token 的 2048 维嵌入复制为 4 条残差流（`hc_count` 4），每个注意力或 MoE 块之前由学习到的门把 4 条流混合为单一输入，8 个路由专家与共享专家的合并输出按各流的缩放加回，瓶颈秩 256。三是 MTP：1 层，与主干同用 `full_attention`，多步训练，权重 2B，可作草稿模型做投机解码。

Qwen4 的激活参数量两个官方来源不一致：模型卡记每 token 激活 3B，Hugging Face 官方博客记约 3.8B；总参数按主干 35B、PLE 20B、MTP 2B 计约 57B，博客记约 56B。

### 1.3 多层视觉特征注入（DeepStack）

> **Motivation（基线：Qwen-VL 至 Qwen2.5-VL）**
> 视觉信息只有一个入口：ViT 最后一层的输出经 connector 投影后作为 visual token 进入 LLM 输入序列，中间层表示不直接进入 LLM。Qwen3-VL 引入多层注入，使低层到高层的视觉表示都能进入 LLM，以增强细粒度视觉理解。

**Qwen3-VL：DeepStack。** 在主 merger 之外，从 ViT 的三个中间层各取一份特征，经独立的 DeepStack merger 投影成 visual token，加到 LLM 前三层对应 visual token 位置的 hidden states 上：

1. 取哪三层：公开配置的 `deepstack_visual_indexes` 在 27 层 ViT（8B 等）上为 [8, 16, 24]，在 2B/4B 的 24 层 ViT 上为 [5, 11, 17]，层号从 0 计；主 merger 仍取最后一层。
2. 怎么投影：DeepStack merger 与主 merger 同为 2×2 合并加两层 MLP，输出 LLM 的 hidden 维度，故三份特征的 token 数与主 merger 输出一致。两者在 LayerNorm 的位置上不同：主 merger 的 norm 作用在 2×2 合并前、维度为 ViT hidden，DeepStack merger 的 norm 作用在合并后、维度为 4 倍 ViT hidden（transformers 实现里对应 `use_postshuffle_norm` 的 True / False）。
3. 加在哪里：三层特征依次加到 LLM 前三个 decoder layer 的输入 hidden states 上，仅修改 visual token 位置，文本位置不变。逐位置相加而非拼接，序列长度不变。

原始 DeepStack 堆叠多尺度输入图像的 token，Qwen3-VL 将来源改为 ViT 中间层。

<p align="center">
  <img src="assets/Qwen-VL/deepstack_qwen3vl.svg" alt="deepstack qwen3vl" width="720">
</p>

**Qwen3.5 / Qwen3.8 / Qwen4：移除。** 三代公开 checkpoint 的 `deepstack_visual_indexes` 均为空列表，视觉信息重新只从 ViT 最后一层经主 merger 进入 LLM 输入序列。

## 2 训练范式

训练分为 pre-training 与 post-training。Pre-training 从视觉语言对齐过渡到全参数联合训练，Qwen2.5-VL 起追加长上下文阶段；post-training 从单一 SFT 发展为 SFT、偏好优化、蒸馏与 RL 的组合。Qwen3.5 起的训练配方均未公开，表中记为未公开。

| Model | 多模态介入时机 | Pre-training | Post-training |
| --- | --- | --- | --- |
| Qwen-VL | 文本 LLM 预训练后接入 | 2 阶段：冻结 LLM（224，500B）→ 全参数（448，76.8M 样本，token 数未报告） | SFT（冻结 ViT），得 Qwen-VL-Chat |
| Qwen2-VL | 同上 | 2 阶段：只训 ViT（600B）→ 全参数（800B），共 1.4T | SFT（冻结 ViT） |
| Qwen2.5-VL | 同上 | 3 阶段：只训 ViT → 全参数 → ==全参数长上下文（32K）==，共 4.1T | SFT ==→ DPO==（均冻结 ViT） |
| Qwen3-VL | 同上；另经 DeepStack 注入 LLM 前三层内部 | 4 阶段：==只训 merger（67B）== → 全参数（1T）→ 长上下文（1T）→ ==超长上下文（256K，100B）== | ==SFT → strong-to-weak distillation → RL==；thinking 与 non-thinking 分别发布 |
| Qwen3.5 | ==预训练起即多模态（模型卡称 early fusion）== | 未公开 | ==RL 扩展至百万级 agent 环境==；thinking 模式并入单一模型 |
| Qwen3.8 | 同上 | 未公开 | ==新增 `reasoning_effort` 与 `preserve_thinking`== |
| Qwen4-35B-A3B | 未公开 | 未公开 | 未公开；thinking 由 `reasoning_effort` 控制（四档） |

token 数为各阶段报告值；Qwen-VL 第二阶段只报告样本数（Table 3 合计 76.8M），无 token 总量。前三代与 Qwen3-VL 在架构上都是 ViT 加 connector 接入 LLM 输入序列，区别只在 LLM 预训练阶段是否已见到多模态 token；Qwen3-VL 的 DeepStack 另把视觉特征注入 LLM 内部三层，故"接入时机"一列不足以概括其融合方式。

<p align="center">
  <img src="assets/Qwen-VL/qwen_training_stages.svg" alt="qwen training stages" width="860">
</p>

### 2.1 Pre-training

**Qwen-VL：两阶段，第一阶段冻结 LLM。** 第一阶段在 224×224 下冻结 LLM，只训练 ViT 与 adapter，数据为清洗后约 14 亿条弱标注图文对，训练约 15 亿个样本、500B tokens。第二阶段将分辨率提到 448×448，解冻 LLM 并训练全部参数，同时训练 7 类任务：caption、VQA、grounding、referring grounding、grounded caption、OCR 与纯文本生成，同任务的样本拼接成长度 2048 的序列；纯文本生成使用内部语料，用于维持 LLM 的语言能力。

**Qwen2-VL：沿用两阶段结构。** 第一阶段只训练 ViT（约 600B tokens），第二阶段训练全参数（约 800B tokens），合计 1.4T。

**Qwen2.5-VL：追加长上下文阶段。** ViT 从零训练，训练数据为 DataComp 与内部数据；LLM 由 Qwen2.5 初始化。Pre-training 扩为三个阶段：

| 阶段 | 可训练模块 | 主要数据 | Tokens | 序列长度 |
| --- | --- | --- | --- | --- |
| 视觉 pre-training | ViT | image caption、视觉知识、OCR | 1.5T | 8,192 |
| 多模态 pre-training | 全部 | 图文交错、多任务、VQA、多模态数学、agent、视频、grounding、纯文本 | 2T | 8,192 |
| 长上下文 pre-training | 全部 | 长视频、长 agent、长文档 | 0.6T | 32,768 |

图像尺寸与文本长度不一会造成各 GPU 负载不均；由于 ViT 参数量小且已用 window attention 降本，训练时只对 LLM 输入做负载均衡：按输入 LLM 的序列长度动态打包样本，前两阶段统一打包到 8,192，第三阶段打包到 32,768。

**Qwen3-VL：第一阶段只训 merger，长上下文扩为两个阶段。** ViT 先以 SigLIP2 为起点、以动态分辨率单独续训，再进入四阶段 pre-training：

| 阶段 | 可训练模块 | 主要数据 | Tokens | 序列长度 |
| --- | --- | --- | --- | --- |
| S0 视觉语言对齐 | Merger | 高质量 image caption、视觉知识、OCR | 67B | 8,192 |
| S1 多模态 pre-training | 全部 | 图文交错、visual grounding、VQA、STEM、少量视频、纯文本 | ~1T | 8,192 |
| S2 长上下文 pre-training | 全部 | 提高纯文本比例；大幅增加视频与 agent 指令数据 | ~1T | 32,768 |
| S3 超长上下文适配 | 全部 | 长视频、长文档 | 100B | 262,144 |

四阶段合计约 2.2T tokens（67B + 1T + 1T + 100B）。S0 冻结 ViT 与 LLM、只训练 merger，用于弥合视觉编码器与 LLM 的模态差距；S1 混入纯文本以维持语言能力。优化目标上，per-sample loss 改为按样本 token 数平方根归一化的 per-token loss，以平衡纯文本与多模态数据的贡献。

**Qwen3.5：VL 并入主线，模型卡称 early fusion。** Hugging Face 上没有单独的 Qwen3.5-VL 模型；Qwen3.5-27B 的公开 checkpoint 带 vision encoder，模型卡称在多模态 token 上做 early fusion 训练。Qwen3.8-27B 的公开配置相同，同样带 vision encoder。

### 2.2 Post-training

| Model | SFT | 偏好优化 / 蒸馏 | RL |
| --- | --- | --- | --- |
| Qwen-VL | 冻结 ViT，训 LLM 与 adapter，混入纯文本对话 | 无 | 无 |
| Qwen2-VL | 冻结 ViT，仅指令数据 | 无 | 无 |
| Qwen2.5-VL | 冻结 ViT，数据含通用 VQA、拒绝采样、文档与 OCR、grounding、视频、agent 专项 | DPO，仅图文与纯文本偏好数据，每样本训练一次 | 无 |
| Qwen3-VL | 32K → 256K 两段；标准格式用于 non-thinking，CoT 格式用于 thinking | strong-to-weak 蒸馏，只用纯文本；off-policy response 蒸馏 + on-policy KL 对齐 | Reasoning RL + General RL |
| Qwen3.5 | 未公开 | 未公开 | 百万级 agent 环境，任务难度逐步提升 |
| Qwen3.8 | 未公开 | 未公开 | 未公开；thinking 控制细化 |
| Qwen4-35B-A3B | 未公开 | 未公开 | 未公开；`reasoning_effort` 四档 |

**Qwen3-VL 的 RL** 分为两部分。Reasoning RL 覆盖数学、代码、逻辑推理、visual grounding、视觉谜题等可由规则或代码执行器确定性验证的任务，约 30K 条 query，算法为 SAPO。General RL 以 SFT 阶段的任务（VQA、caption、OCR、文档解析、grounding、时钟读数等）构建多任务奖励，优化指令遵循与偏好对齐；另用专门构造的可验证任务（反直觉计数、复杂时钟读数）纠正 SFT 形成的错误先验，并对语言混杂、过度重复、格式错误施加惩罚。

**Thinking with images** 沿两阶段训练：

| 阶段 | 基座 | 数据 | 方法 |
| --- | --- | --- | --- |
| 1 | Qwen2.5-VL-32B | 约 10k 合成 grounding cold-start 数据（属性识别等两轮 VQA） | cold-start SFT，再作多轮工具调用 RL |
| 2 | Qwen3-VL | 阶段 1 的 agent 蒸馏出约 120k 条多轮交互，与合成数据合并 | 同样的 cold-start SFT 与工具调用 RL |

两阶段的目标行为一致：think → act → analyze feedback → answer。

**Qwen3.5：thinking 模式并入单一模型。** Hugging Face 上 Qwen3.5 各尺寸的官方仓库只有一个 post-trained 版本（另有 `-Base`），没有 Instruct 与 Thinking 两个仓库；thinking 默认开启，可通过 `enable_thinking` 关闭，模型卡注明不再支持 Qwen3 的 `/think` 与 `/nothink` 软切换。**Qwen3.8：thinking 控制细化。** 在默认开启、可按请求关闭的基础上，`reasoning_effort` 取 xhigh（默认）、medium、low 三档调节推理深度，`preserve_thinking` 保留历史消息中的推理内容（默认开启）。

**Qwen4-35B-A3B：档位改为四档并调整默认。** `reasoning_effort` 取 xhigh、high、low、off，默认 high，`enable_thinking=False` 等价于 `off`；模型卡注明即使取非 off 档位，模型也可能判定任务简单而直接作答。`preserve_thinking` 默认开启，指多轮对话中保留历史消息里的推理内容。模型卡另建议在 1M 上下文内把推理与最终回答的输出上限分别设为 262,144 与 131,072 token。训练配方未公开。

## 3 数据工程

| Model | 新增数据类型 | 数据工程方法 |
| --- | --- | --- |
| Qwen-VL | caption、VQA、grounding、OCR、纯文本生成 | 清洗网页图文对（50 亿 → 14 亿条）；合成中英文 OCR；grounding 坐标归一化到 [0, 1000) |
| Qwen2-VL | ==视频对话、视觉知识、图文交错文章== | 报告只说明来源：清洗网页、开源数据与合成数据；grounding 坐标同上 |
| Qwen2.5-VL | ==文档 omni-parsing、图表与表格、长视频 caption、agent 轨迹== | ==交错数据四维打分过滤（文本质量、图文相关性、互补性、信息密度均衡）；SFT 多级过滤；拒绝采样；grounding 改用绝对像素坐标== |
| Qwen3-VL | ==3D grounding、空间理解、多模态代码、STEM 与 long CoT、function calling、搜索== | ==以微调的 Qwen2.5-VL-32B 作 recaptioner 重写 caption；OCR 伪标签由专用 OCR 模型与 Qwen2.5-VL 精炼、无人工标注；long CoT 数据作多模态必要性过滤；grounding 坐标改回归一化 [0, 1000]（报告写闭区间）== |
| Qwen4-35B-A3B | 未公开 | 未公开；模型卡只说明数据覆盖知识工作流程与专业工具场景 |

规模上，报告给出的 pre-training token 总量是 Qwen2.5-VL 4.1T、Qwen3-VL 约 2.2T，两者口径不同：4.1T 含 1.5T 只训练 ViT 的视觉 pre-training，2.2T 不含 SigLIP2 续训，只计进入 LLM 的四个阶段；扣除只训 ViT 的阶段后，Qwen2.5-VL 为 2.6T。数据类型逐代向文档解析、agent 轨迹、空间理解与长 CoT 扩展，标注中模型参与的比重上升：caption 由微调的 Qwen2.5-VL-32B 重写，OCR 伪标签不经人工，GUI 等数据仍保留人工标注与审核。grounding 坐标在 Qwen3-VL 改回归一化 [0, 1000]，报告称该口径对分辨率与长宽比的变化更稳健，也简化后处理。

## 4 核心能力

| Model | 文档与细粒度感知 | 多图、视频与长上下文 | Grounding 与 agent | 推理 |
| --- | --- | --- | --- | --- |
| Qwen-VL | 文字识别（448 分辨率） | 多图对话 | box grounding、referring 与 grounded caption | 未列为目标 |
| Qwen2-VL | ==任意分辨率与长宽比的文档理解；图内多语种文字== | ==20 分钟以上视频== | ==手机、机器人等设备操作 agent== | ==数学与代码推理== |
| Qwen2.5-VL | ==omni-document parsing（表格、图表、公式、乐谱、化学式）；发票、表单的结构化抽取== | ==小时级视频，秒级事件定位== | ==point grounding；手机、网页、桌面的 GUI agent== | ==数学、代码、领域 VQA 的多步 CoT== |
| Qwen3-VL | ==OCR 新增 29 种语言；多页长文档理解== | ==原生 256K 上下文== | ==3D grounding、计数、空间推理；function calling 与搜索== | ==thinking 变体；thinking with images== |
| Qwen4-35B-A3B | 未单独披露 | ==原生 1,048,576 token；模型卡建议把视频处理器的 `longest_edge` 放宽以取至 224K 视频 token，支持小时级输入== | ==模型卡称强化长程 agentic 任务与专业工具调用，含前端、3D 建模与游戏开发== | ==thinking 四档可调，模型卡称同等档位下思考更简洁== |


## 参考文献

- Bai et al. *Qwen-VL: A Versatile Vision-Language Model for Understanding, Localization, Text Reading, and Beyond.* 2023. [arXiv:2308.12966](https://arxiv.org/abs/2308.12966)
- Wang et al. *Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution.* 2024. [arXiv:2409.12191](https://arxiv.org/abs/2409.12191)
- Bai et al. *Qwen2.5-VL Technical Report.* 2025. [arXiv:2502.13923](https://arxiv.org/abs/2502.13923)
- Bai et al. *Qwen3-VL Technical Report.* 2025. [arXiv:2511.21631](https://arxiv.org/abs/2511.21631)；DeepStack 层号见 [Qwen3-VL-8B-Instruct config.json](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/blob/main/config.json)；token 范围见 [preprocessor_config.json](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/blob/main/preprocessor_config.json)
- Meng et al. *DeepStack: Deeply Stacking Visual Tokens is Surprisingly Simple and Effective for LMMs.* NeurIPS 2024. [arXiv:2406.04334](https://arxiv.org/abs/2406.04334)
- Qwen Team. *Qwen3.5: Accelerating Productivity with Native Multimodal Agents.* Blog, 2026-02. [qwen.ai/blog?id=qwen3.5](https://qwen.ai/blog?id=qwen3.5)；模型卡 [Qwen3.5-397B-A17B](https://huggingface.co/Qwen/Qwen3.5-397B-A17B)；配置 [Qwen3.5-27B config.json](https://huggingface.co/Qwen/Qwen3.5-27B/blob/main/config.json)
- Qwen Team. *Qwen3.5-Omni Technical Report.* 2026. [arXiv:2604.15804](https://arxiv.org/abs/2604.15804)
- Huang et al. *Revisiting Multimodal Positional Encoding in Vision-Language Models.* 2025.
- Qwen Team. *On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability.* 2026. [arXiv:2608.30320](https://arxiv.org/abs/2608.30320)
- Qwen Team. Qwen3.8 模型卡与配置：[Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)、[Qwen3.8-27B config.json](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)
- Qwen Team. *Qwen4.* 2026-12-04. [GitHub](https://github.com/QwenLM/Qwen4)；模型卡 [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)；配置 [config.json](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json)、[preprocessor_config.json](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/preprocessor_config.json)、[video_preprocessor_config.json](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/video_preprocessor_config.json)
