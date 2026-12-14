---
tags:
  - mllm/family
  - mllm/minicpm
aliases:
  - MiniCPM-Llama3-V 2.5
  - MiniCPM-V 2.6
  - MiniCPM-V 4.0
  - MiniCPM-V 4.5
  - MiniCPM-V 4.6
  - MiniCPM-V 4.7
family: MiniCPM-V
org: OpenBMB / 清华 NLP / ModelBest
years: 2024–2026
status: draft
updated: 2026-12-13
latest: MiniCPM-V 4.7
encoder: SigLIP-400M（1.0 至 2.6）→ SigLIP2-400M（4.0 起），LLaVA-UHD 切片
connector: perceiver resampler 64/96 query（1.0 至 4.5）→ 4.6 起 MLP 下采样 + ViT 内 window merger，4×/16× 双档
posenc: resampler query 带 2D sincos 位置编码，LLM 为 1D RoPE，4.7 起 interleaved mRoPE（canvas）
backbone: MiniCPM-2.4B → Llama3-8B → Qwen2-7B → MiniCPM4-3B → Qwen3-8B → Qwen3.5 0.8B dense 与 35B-A3B MoE
tokens_1024: 424
fusion: late adapter
posttrain: SFT → RLAIF-V（DPO），4.5 起混合 GRPO
note: 表格中 ==高亮== 表示相对上一版新增的能力。
---
# MiniCPM-V 系列技术演进

> [!summary] TL;DR
> MiniCPM-V 1.0 用 2.4B 参数把 MLLM 部署到端侧，visual token 开销远少于同期模型，支持中英双语，多模态性能对标近 10B 参数模型。此后演进的主线是**visual token 数的分配粒度与压缩点位置**。分配粒度由整图细化至切片、再至时间维的 package，1.8M 像素切为 3×3 网格加 thumbnail、共 640 个 token，6 帧则共享 64 个 token、压缩率达 96×。压缩点由 ViT 之后的 resampler 前移至 4.6 的 ViT 第 7 层之后，压缩率随之在 4× 与 16× 间切换。

```mermaid
timeline
    title MiniCPM-V 版本线
    2024-02 : MiniCPM-V 1.0 : SigLIP-400M + MiniCPM-2.4B : 64 query
    2024-04 : MiniCPM-V 2.0 : LLaVA-UHD 切片 : 1.8M 像素
    2024-05 : MiniCPM-Llama3-V 2.5 : Llama3-8B : 96 query
    2024-08 : MiniCPM-V 2.6 : Qwen2-7B : 多图与视频
    2025-08 : MiniCPM-V 4.0 : 4.1B : SigLIP2 + MiniCPM4-3B
    2025-08 : MiniCPM-V 4.5 : 3D-Resampler : 混合快速与深度推理
    2026-05 : MiniCPM-V 4.6 : 1.3B : ViT 内压缩 : 4×/16× 双档
    2026-10 : MiniCPM-V 4.7 : 35B-A3B MoE 与 1B
```

## 1 模型架构

架构由 vision encoder、connector 与 LLM decoder 三部分组成，1.0 至 4.5 均为 SigLIP 系编码器、perceiver resampler 与预训练 LLM 的组合。架构改动集中于三处：1.1 高分辨率输入与二维 token 压缩，涉及切片策略、connector 与 ViT 内部结构；1.2 视频输入与时间维建模；1.3 LLM 的每 token 解码成本。

| Model | Vision Encoder | Connector | LLM decoder | 位置编码 |
| --- | --- | --- | --- | --- |
| MiniCPM-V 1.0 | SigLIP SoViT-400m/14，27 层（`drop_vision_last_layer`=true，用前 26 层），fixed 448 | perceiver resampler，单层 cross-attn，64 query | MiniCPM-2.4B（40 层 × 2304，ctx 4K） | 1D RoPE |
| MiniCPM-V 2.0 | 同上 | ==+ LLaVA-UHD 切片，默认至多 9 slice + thumbnail== | 同上 | 1D RoPE |
| MiniCPM-Llama3-V 2.5 | SigLIP SoViT-400m/14，27 层全用（`drop_vision_last_layer`=false） | ==96 query/slice== | ==Llama3-8B-Instruct（32 层 × 4096，GQA 32/8，ctx 8K）== | 1D RoPE |
| MiniCPM-V 2.6 | 同上 | ==64 query/slice== | ==Qwen2-7B（28 层 × 3584，GQA 28/4，ctx 32K）== | 1D RoPE |
| MiniCPM-V 4.0 | ==SigLIP2-400M== | 同上 | ==MiniCPM4-3B（32 层 × 2560，GQA 32/2，ctx 32K）== | 1D RoPE |
| MiniCPM-V 4.5 | 同上 | ==3D-Resampler，视频 6 帧/package 共享 64 query== | ==Qwen3-8B（36 层 × 4096，GQA 32/8，ctx 40K）== | 1D RoPE |
| MiniCPM-V 4.6 | 同上 | ==MLP 下采样 + ViT 第 7 层（`insert_layer_id`=6）后 window merger，4×/16×== | ==Qwen3.5-0.8B（24 层 × 1024，3:1 线性/全注意力，ctx 262K）== | ==partial rotary 0.25== |
| MiniCPM-V 4.7 | 同上 | 同上 | ==Qwen3.5 MoE 结构（40 层 × 2048，256 专家激活 8，ctx 262K）与 1B dense（24 层 × 1024）== | ==Interleaved mRoPE（canvas），partial rotary 0.25== |

4.0 沿用 2.6 的视觉结构，LLaVA-UHD 切片、至多 9 slice 与 64 query resampler 均未变，改动在于底座换代：ViT 换为 SigLIP2，LLM 换为 MiniCPM4-3B，总参数由 8.1B 降至 4.1B。4.5 沿用同一 ViT。

### 1.1 高分辨率输入与二维 token 压缩

> **Motivation（基线：fixed 分辨率 + 固定 query）**
> 1.0 将输入缩放到 448×448 后送入 ViT，再经 64 个 query 压缩为 64 个 token。缩放改变长宽比，小字号文本与细粒度结构随之丢失。提高分辨率仅增加 ViT 的 patch 数，不改变送入 LLM 的序列长度。若改走全局编码，全部 patch 需通过完整 ViT，自注意力代价随分辨率平方增长。压缩若置于 ViT 之后，ViT 前向的计算量不随 query 数下降。

**MiniCPM-V 2.0：LLaVA-UHD 切片，token 预算与分辨率解耦。** 设输入分辨率 $(W_I, H_I)$、ViT 预训练分辨率 $(W_v, H_v)$、切片上限 $M$（默认 9），理想切片数 $N$ 与网格 $(m, n)$ 由下式确定
$$
N = \min\left(\left\lceil \frac{W_I H_I}{W_v H_v} \right\rceil,\; M\right), \qquad
S(m,n) = -\left|\log\frac{W_I/m}{H_I/n} - \log\frac{W_v}{H_v}\right|,
$$
$(m,n)$ 遍历 $N-1$、$N$、$N+1$ 中不超过 $M$ 者的全部因数分解（$m$ 为列数、$n$ 为行数），取 $S$ 最大者。$N$ 为质数时，乘积为 $N$ 的分解只有 $(N,1)$ 与 $(1,N)$ 两种退化解，补入相邻值后候选集不再受限。每个切片按长宽比缩放至面积接近 $448^2$，边长取整到 patch 边长 $p=14$ 的倍数（4.6 起在 16× 档取整到 $4p$），ViT 的绝对位置编码经二维插值适配长宽比。原图另编码一次以提供全局视图。切片间以 `<slice>` 标记，行间以换行符分隔。

每个切片经 resampler 输出 $q$ 个 token，故
$$
N_{\text{tok}} = q \cdot (1 + n_{\text{slice}}), \qquad
r = \frac{H_v W_v / p^2}{q} = \frac{32 \times 32}{64} = 16\times,
$$
其中 $32 \times 32 = 1{,}024$ 为 448² 切片的 patch 数。$r$ 为同期 MLP 方案（448² 对应 256 个 token，$r=4\times$）的 4 倍，即 token 数为其 $1/4$。

<p align="center">
  <img src="assets/MiniCPM-V/mcpm25_arch.png" alt="mcpm25 arch" width="760">
</p>

**MiniCPM-V 2.6：token density 作为效率指标。** 2.6 的模型卡以 token density（每个 visual token 承载的像素数）衡量编码效率，1.8M 像素输入仅产生 640 个 token。各代在 1024² 与 1344² 下的 token 数如下。

| Model | 每份的 token 数 | 1024²（2×3 + thumbnail，7 份） | 1344²（3×3 + thumbnail，10 份） |
| --- | --- | --- | --- |
| MiniCPM-V 2.0 | 64（64 query） | 448 | 640 |
| MiniCPM-Llama3-V 2.5 | 96（96 query） | 672 | 960 |
| MiniCPM-V 2.6 / 4.0 / 4.5 | 64（64 query） | 448 | 640 |
| MiniCPM-V 4.6 / 4.7，16× | 64（每 16 个 patch 折 1 个） | 424 | 640 |
| MiniCPM-V 4.6 / 4.7，4× | 256（每 4 个 patch 折 1 个） | 1,696 或 1,816 | 2,560 |

2.0 至 4.5 的 token 数与切片 patch 数无关，表中数值为 $q \times (1 + n_{\text{slice}})$ 的精确值。4.6 起 token 数等于 patch 总数除以压缩率。16× 档在 1024² 下共 6,784 个 patch（thumbnail 32×32，6 个切片各 40×24），得 424。1344² 下共 10,240 个 patch（thumbnail 32×32，9 个切片各 32×32），得 640。4× 档的差异源于切片边长的取整单位。`find_best_resize` 在 transformers v5.21 与 v5.22 之间引入 `merge_factor`，4× 档的取整单位由 $4p=56$ 改为 $2p=28$。取 56 时 1024² 的切片为 560×336，patch 总数 6,784，得 1,696。取 28 时切片为 560×364，patch 总数 7,264，得 1,816。4.6 的官方文档要求 `transformers>=5.7.0`，该版本取 56，故为 1,696，v5.22 起为 1,816。1344² 在两版下均为 2,560。

**MiniCPM-V 4.6：resampler 换为 MLP，压缩前移至 ViT 内部。** 压缩方案改为 pixel-unshuffle 式的空间合并，以保留 patch 的二维邻接；resampler 的 query 与空间位置则没有固定对应。4.6 的结构分两段：

| 段 | 位置 | 操作 | token | 宽度 |
| --- | --- | --- | --- | --- |
| 第一段 | ViT 第 7 层（`insert_layer_id`=6）之后 | 2×2 窗口内 self-attention（带残差），窗口内 4 个 token 通道拼接为 4,608 维，经 LayerNorm 与两层 MLP 投影回 1,152，再与 4 个 token 的逐通道均值相加 | 降为 1/4 | 1,152（不变） |
| 第二段 | ViT 之后的 merger | 2×2 通道拼接（4,608），经 LayerNorm 与两层 MLP 投影至 $d_{\text{LLM}}$ | 降为 1/4 | 4,608 → $d_{\text{LLM}}$（4.6 为 1,024，4.7-1B 为 1,024，4.7-35B-A3B 为 2,048） |

第一段的窗口 FFN 第一层（4,608 → 4×intermediate）采用块对角初始化，使窗口内 4 个 patch 在初始化时各自独立投影，训练后再学习跨 patch 混合。插入点为 `insert_layer_id`=6（0-based，即第 7 层之后），其后 20 层（共 27 层）以 1/4 的 token 数计算。两段合计 $4 \times 4 = 16\times$，为默认档。`downsample_mode` 设为 `4x` 时跳过第一段，仅保留 ViT 之后的合并，1.8M 像素输入下由 640 升至 2,560。两档共用同一组权重。

<p align="center">
  <img src="assets/MiniCPM-V/mcpm_intravit.svg" alt="mcpm intravit" width="900">
</p>
<p align="center">
  <img src="assets/MiniCPM-V/uhdv4_paradigm.png" alt="uhdv4 paradigm" width="860">
</p>

> 遗留局限：4× 档的 token 数随切片像素数线性增长，1.8M 像素时为 2,560，与 MLP 式方案（9 tile + thumbnail，每份 256 token）持平。window merger 仅作用于 2×2 邻域，跨切片的全局关系由 LLM 承担。

### 1.2 视频与时间建模

> **Motivation（基线：2.5 及以前仅支持单图）**
> 2.6 起支持多图与视频，但视频按帧列表拼接，帧间冗余未被利用，token 数随帧数线性增长。提升帧率或延长时长，只能以降低分辨率为代价。

**MiniCPM-V 2.6：帧列表输入。** 视频以帧列表送入，每帧独立经过切片与 resampler，无时间维合并。官方示例按 1 FPS 采样、至多 64 帧，每帧 `max_slice_nums` 取 2，帧面积超过 448² 时取 2 切片加 thumbnail 共 3 份、192 个 token，不足 448² 时 `get_sliced_grid` 返回 None，仅编码 1 份、64 个 token。上下文长度由 8,192 增至 32,768，为多图与视频提供序列空间。

**MiniCPM-V 4.5：3D-Resampler，按 package 联合压缩。** 4.5 沿时间维切分 package，每包包含相邻帧，query 在 2D sincos 位置编码之外增加 temporal 位置编码，经同一组 cross-attention 读取包内全部帧的特征，输出 64 个 token，各包的输出按时间序拼接。设帧数 $T$、每包帧数 $k$（论文示例 $k=6$），
$$
N_{\text{tok}} = 64 \cdot \left\lceil T/k \right\rceil, \qquad
r_{\text{vid}} = k \times 16 = 96\times .
$$
6 秒、2 FPS、448² 的视频共 12 帧，编码为 128 个 token，同等输入在 Qwen2.5-VL 为 1,536、在 InternVL3 为 3,072。采样上限定为 1,080 帧、10 FPS，训练时对 package 大小与帧率施加随机增强。图像与视频共用同一 resampler 的架构与权重，2D 到 3D 的扩展在 SFT 第二阶段完成，所需视频数据量较少。论文报告由此实现图像到视频的知识迁移，未采集视频 OCR 数据即具备视频内文字识别能力。

<p align="center">
  <img src="assets/MiniCPM-V/mcpm45_arch.png" alt="mcpm45 arch" width="820">
</p>

**MiniCPM-V 4.6：帧级压缩。** 4.6 不含时间维合并，视频帧按 NaViT 格式（`pixel_values` 与 `target_sizes` 逐帧拼接）打包，逐帧经过与图像相同的合并流程，`max_num_frames` 默认 128。亚秒级时间分辨率由 `stack_frames` 承担：取 $N$ 时每秒 1 个主帧加 $N-1$ 个次帧，次帧拼成网格图像后与主帧交错送入，推荐取值 3 或 5。官方示例对图像取 `max_slice_nums` 36、对视频取 1，即视频不切片。

**MiniCPM-V 4.7：位置编码接管时间维。** 4.7 的 LLM 采用 interleaved mRoPE，`mrope_section` 为 $[11, 11, 10]$，`mrope_mode` 设 `canvas`，旋转频率按时间、行、列三个轴交错分配。`head_dim` 256 与 `partial_rotary_factor` 0.25 决定 64 维旋转维度，对应 32 个频率，故三段之和为 32
$$
11 + 11 + 10 = \frac{0.25 \times 256}{2} = 32 .
$$
4.6 的文本配置不含 mRoPE，时间关系仅由 token 顺序表示。

各代视频 token 预算汇总如下，2.6 取官方示例参数。

| Model | 压缩机制 | 每帧或每包 token | 12 帧示例 |
| --- | --- | --- | --- |
| 2.6（官方示例） | 帧列表，每帧走切片 + resampler | 448² 帧不切片，每帧 64。帧面积超过 448² 时 $64 \times 3 = 192$ | 768（448² 帧） |
| 4.5 | package 内 6 帧联合 cross-attention | 每包 64 | 128 |
| 4.6 / 4.7 | 帧级 MLP 合并，无时间维合并 | 每帧 64（16×）或 256（4×） | 768 或 3,072 |

> 遗留局限：4.6 与 4.7 的帧级方案回到线性 token 增长，开销仅由单帧 16× 压缩与 4×/16× 档位切换控制，不利用帧间冗余。

### 1.3 LLM 的解码成本

> **Motivation（基线：1.0 至 4.5 的逐层全注意力与 dense 前馈）**
> 视觉 token 的压缩仅决定送入 LLM 的序列长度，解码成本由 LLM 的每层结构决定。1,080 帧经 3D-Resampler 折算为 $64 \times 180 = 11{,}520$ 个 token，全注意力对 KV cache 的读写与 dense 前馈的参数量构成端侧的第二处瓶颈。

**4.5 及以前：LLM 内部结构不参与压缩。** 注意力为逐层全注意力，解码成本仅由视觉 token 压缩与 LLM 规模共同决定。

**4.6：混合线性注意力。** Qwen3.5-0.8B 共 24 层，按 3:1 交替排列线性注意力层与全注意力层，`full_attention_interval` 为 4。线性层将前缀压缩为固定大小的状态，计算量随序列长度线性增长，每 4 层保留一层全注意力以维持全局交互。`head_dim` 256，`partial_rotary_factor` 0.25，上下文 262,144。

**4.7：同一配比加 MoE。** 35B-A3B 沿用 3:1 配比，40 层 × 2,048，256 个专家每 token 激活 8 个，专家中间维 512，另设同宽共享专家。1B 版本为 dense，24 层 × 1,024。两者上下文均为 262,144。

**4.7：MoE 的端侧调度。** MoE 总参数超出设备内存，专家权重需按需自存储载入，载入停顿使解码速度不足以支持实时交互。Lookahead Expert Scheduling 以跨层路由预测预取下一层可能需要的专家，并在 router 实际选中的专家中优先计算已预取者。计算仍遵循模型原本的 token 级路由，预测仅影响预取与调度，预测本身无需额外训练。配合分层混合精度量化与 DSpark 推测解码，35B-A3B 在 iPhone 17 Pro Max 上以 3 GB 内存达到 13 token/s 以上的解码速度。

## 2 训练范式

| Model | 融合方式 | Pre-training | Post-training |
| --- | --- | --- | --- |
| MiniCPM-V 1.0 | late adapter | ==stage-1 与 stage-2，未启用切片== | SFT（全参数），未使用 RLAIF-V |
| MiniCPM-V 2.0 | late adapter | ==stage-1 至 stage-3，含切片== | ==SFT → RLHF-V（DDPO）== |
| MiniCPM-Llama3-V 2.5 | late adapter | ==3 阶段，LLM 全程冻结== | SFT（全参数，+ Cauldron 与 90K 多语言）→ RLAIF-V |
| MiniCPM-V 4.5 | late adapter | 3 阶段，第 3 阶段全参数（WSD 学习率） | ==SFT 2 阶段 → 混合 GRPO + RLAIF-V== |

2.6、4.0、4.6 与 4.7 没有公开的技术报告，训练配方不可查，不列入本表。

<p align="center">
  <img src="assets/MiniCPM-V/mcpm_training_pipeline.svg" alt="mcpm training pipeline" width="900">
</p>


### 2.1 Pre-training

**各代三阶段，逐级解冻可训练模块。** 1.0 采用前两阶段，2.0 起三个阶段全部启用。4.5 沿用三阶段划分，冻结策略与数据不同。

| 阶段 | 2.5 可训练模块 | 2.5 数据 | 4.5 可训练模块 | 4.5 数据 |
| --- | --- | --- | --- | --- |
| stage-1 | resampler | 200M 图文对，ViT 分辨率 224 | 2D-Resampler | 图文对 |
| stage-2 | ViT，分辨率升至 448 | 200M 图文对 | ViT，LLM 冻结 | OCR 密集数据 + 图文对 |
| stage-3 | ViT + resampler，动态切片 | 图文对 + OCR | 全部参数 | 纯文本、图文交错、视频、高质量子集 |

stage-1 建立 resampler 与 LLM 词嵌入空间之间的初始连接。2.5 在 stage-3 保持 LLM 冻结，以避免网页规模数据的低质量损害语言能力。4.5 在 stage-2 冻结 LLM，理由是此阶段数据缺少语言建模所需的流畅度。stage-3 解冻全部参数并采用 Warmup-Stable-Decay 学习率，decay 阶段提高指令与知识密集数据的比例。

2.5 的预训练语料为 520M 图文对（英文 410M、中文 110M）与 50M OCR 与知识数据。网页 caption 经改写模型转为问答对，改写模型先以 GPT-4 标注小样本再微调；样本按固定长度打包，位置索引与 attention mask 按样本隔离，预训练提速 2 至 3 倍。

**4.5：文档知识与 OCR 的统一学习目标。** 现有方法依赖外部解析器将 PDF 转成交错图文序列，复杂版面上易出错。OCR 增强过强时文字不可辨，强制模型输出原文会诱发幻觉，故以往仅做小幅增强。4.5 将两者合并为同一目标，即从被破坏的文档图像预测原文。文档的每个文本区域按随机强度施加破坏：

| 破坏强度 | 文字可辨识性 | 模型依赖 | 对应能力 |
| --- | --- | --- | --- |
| 轻 | 可辨识 | 文字识别 | 增强 OCR |
| 中 | 单字高度模糊 | 局部视觉线索 + 文档上下文 | 综合推断 |
| 重 | 完全遮挡 | 其他文字、版面、图表与内部知识 | 文档级理解 |

同一批次可混合三种强度，知识学习与 OCR 共用一份数据，无需解析管线。

### 2.2 Post-training

**2.0 至 2.5：SFT 后接反馈对齐。** SFT 解冻全部参数，数据按两部分顺序拼接：Part-1 为短回答的识别类数据，Part-2 为长回答的交互类数据，越靠近训练末尾影响越大，故交互数据在后。2.5 另引入 Cauldron 的 2M 数据与 36 种语言的 90K 数据。

对齐阶段处理幻觉。2.0 起使用 RLHF-V，以人工标注的段落级修正对齐幻觉片段，优化器为密集 DPO（DDPO）。2.5 改用 RLAIF-V，分三步：

| 步骤 | 操作 | 设计理由 |
| --- | --- | --- |
| 响应采样 | 由策略模型以高温采样 10 条响应 | 反馈集中于当前模型分布，避免跨模型文风造成的分布偏移 |
| 反馈收集 | Llama-3 8B 拆原子论断，逐条转为是/否问题，由开源 MLLM 判定，得分为否定论断数的相反数 | 开源模型整体判别能力弱于闭源模型，拆成原子论断后单条判定难度下降 |
| 偏好学习 | 按得分构造偏好对，以 3K 张图像的 6K 对执行 DPO | 偏好对由同一 prompt 的采样响应构成 |

**4.5：混合快速与深度推理的 RL。**

| 阶段 | 数据与目标 |
| --- | --- |
| SFT-1 通用 | 高质量指令数据，混入 10% 纯文本以防止文本能力退化 |
| SFT-2 专项 | Long-CoT 预热指令，resampler 由 2D 升级为 3D，加入高帧率与长视频数据 |
| RL | GRPO，去掉 KL 与熵损失。短推理与长推理两种模式由提示词切换，rollout 随机交替、联合优化 |

奖励为四项加权和，其中偏好奖励仅评估最终答案，不评估思考过程。直接对长推理链施加 RM 会因分布外输入导致对齐退化与训练不稳定：
$$
R = R_{\text{acc}} + R_{\text{format}} + R_{\text{rep}} + \tfrac{1}{2}\tilde{R}_{\text{rm}}, \qquad
\tilde{R}_{\text{rm}} = \frac{R_{\text{rm}} - \bar{R}_{\text{rm}}}{\sigma(R_{\text{rm}})} .
$$
答案仅含少量 token 时采用规则校验，校验准确率 98%。复杂自然语言答案采用 RLPR 的概率型奖励。RLAIF-V 在 4.5 扩展至视频输入，图像与视频的偏好数据合并后以 DPO 训练。

## 3 数据工程

| Model                  | 主要数据类型                                                                             | 主要数据工程方法                                                                                         |
| ---------------------- | ---------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| MiniCPM-V 1.0 / 2.0    | SFT 含 VQA、grounding、OCR、数学、对话                                                      | 按相关性清洗图文对，改写模型将 caption 转为问答对                                                                    |
| MiniCPM-Llama3-V 2.5   | ==520M 图文对（英 410M、中 110M）、50M OCR 与知识数据、SFT 新增 Cauldron 2M 与 36 语言 90K==           | ==按相关性清洗、caption 改写、数据打包加速 2 至 3 倍、多语言经 LLM 枢轴迁移==                                               |
| MiniCPM-V 4.5 图文与交错    | ==LAION-2B、COYO、中文网页图文。Common Crawl、OmniCorpus、MINT-1T 交错数据==                      | ==CLIP 过滤低分辨率与错配、Capsfusion 重写 caption、概念标注保证语种与长尾均衡、按相关性与知识密度过滤交错数据==                           |
| MiniCPM-V 4.5 文档与视频    | ==论文、学术报告与教材。WebVid、Vript、OpenVid==                                                | ==文档图像按三级破坏构造统一任务，视频补充详细 caption==                                                               |
| MiniCPM-V 4.5 SFT 与 RL | ==STEM 题、Wikipedia 长尾知识、Long-CoT（OpenThoughts 与自建管线）、四域 RL 数据（数学、文档图表、通用推理、指令遵循）== | ==STEM 按视觉依赖性与答案一致性两段过滤，以拒绝采样收集推理过程。Long-CoT 筛出难样本，经正确性校验、RLAIF-V 逐条核验、重复检测与重写增广。RL 数据经人工清洗与去重== |


## 4 核心能力

| Model | 文档与细粒度感知 | 多图、视频与长上下文 | Grounding 与 agent | 推理 |
| --- | --- | --- | --- | --- |
| MiniCPM-V 1.0 | 448 固定分辨率 | 单图 | SFT Part-1 含 RefCOCO | SFT Part-1 含推理数据 |
| MiniCPM-V 2.0 | ==1.8M 像素任意长宽比== | 单图 | 同上 | 同上 |
| MiniCPM-Llama3-V 2.5 | ==全文本 OCR、表格转 Markdown== | 单图 | 同上 | 同上 |
| MiniCPM-V 2.6 | 同上 | ==多图对话与上下文学习、视频对话与稠密描述== | 同上 | 同上 |
| MiniCPM-V 4.0 | 同上 | 同上 | 同上 | 同上 |
| MiniCPM-V 4.5 | ==OmniDocBench 文档解析、直接从文档图像学习== | ==10 FPS、1,080 帧== | 同上 | ==快速与深度两档推理，由提示词切换== |
| MiniCPM-V 4.6 | 同上 | ==128 帧、亚秒级帧由 `stack_frames` 合成== | ==OpenCompass、RefCOCO、HallusionBench、MUIRBench、OCRBench 达到 Qwen3.5 2B 同级== | ==独立 Thinking 版本== |
| MiniCPM-V 4.7 | 同上 | 同上 | 同上 | ==单一权重，思考模式由 `enable_thinking` 切换，不再单独发布 Thinking 版本== |


## 参考文献

- Yao et al. *MiniCPM-V: A GPT-4V Level MLLM on Your Phone.* 2024. [arXiv:2408.01800](https://arxiv.org/abs/2408.01800)
- Yu et al. *MiniCPM-V 4.5: Cooking Efficient MLLMs via Architecture, Data, and Training Recipe.* CVPR 2026. [arXiv:2509.18154](https://arxiv.org/abs/2509.18154)
- Fang et al. *LLaVA-UHD v4: What Makes Efficient Visual Encoding in MLLMs?* 2026. [arXiv:2605.08985](https://arxiv.org/abs/2605.08985)
- Xu et al. *LLaVA-UHD: an LMM Perceiving Any Aspect Ratio and High-Resolution Images.* ECCV 2024. [arXiv:2403.11703](https://arxiv.org/abs/2403.11703)
- Yu et al. *RLAIF-V: Open-Source AI Feedback Leads to Super GPT-4V Trustworthiness.* CVPR 2025. [arXiv:2405.17220](https://arxiv.org/abs/2405.17220)
- Yu et al. *RLHF-V: Towards Trustworthy MLLMs via Behavior Alignment from Fine-grained Correctional Human Feedback.* CVPR 2024. [arXiv:2312.00849](https://arxiv.org/abs/2312.00849)
- Hu et al. *MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies.* 2024. [arXiv:2404.06395](https://arxiv.org/abs/2404.06395)
- OpenBMB. MiniCPM-V 文档：[README](https://github.com/OpenBMB/MiniCPM-V)、[2.6](https://github.com/OpenBMB/MiniCPM-V/blob/main/docs/minicpm_v2dot6_en.md)、[4.0](https://github.com/OpenBMB/MiniCPM-V/blob/main/docs/minicpm_v4_en.md)、[4.5](https://github.com/OpenBMB/MiniCPM-V/blob/main/docs/minicpm_v4dot5_en.md)、[4.6](https://github.com/OpenBMB/MiniCPM-V/blob/main/docs/minicpm_v4dot6_en.md)、[4.7](https://github.com/OpenBMB/MiniCPM-V/blob/main/docs/minicpm_v4dot7_en.md)
- OpenBMB. 权重配置：[MiniCPM-V](https://huggingface.co/openbmb/MiniCPM-V/blob/main/config.json)、[MiniCPM-Llama3-V-2_5](https://huggingface.co/openbmb/MiniCPM-Llama3-V-2_5/blob/main/config.json)、[MiniCPM-V-4](https://huggingface.co/openbmb/MiniCPM-V-4/blob/main/config.json)、[MiniCPM-V-4.5](https://huggingface.co/openbmb/MiniCPM-V-4_5/blob/main/config.json)、[MiniCPM-V-4.6](https://huggingface.co/openbmb/MiniCPM-V-4.6/blob/main/config.json)、[MiniCPM-V-4.7-35B-A3B](https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B/blob/main/config.json)、[MiniCPM-V-4.7-1B](https://huggingface.co/openbmb/MiniCPM-V-4.7-1B/blob/main/config.json)。window merger、merger 与切片预处理实现见 [modeling_minicpmv4_6.py](https://github.com/huggingface/transformers/blob/main/src/transformers/models/minicpmv4_6/modeling_minicpmv4_6.py) 与 [image_processing_minicpmv4_6.py](https://github.com/huggingface/transformers/blob/main/src/transformers/models/minicpmv4_6/image_processing_minicpmv4_6.py)
- Lookahead Expert Scheduling 与 DSpark：[llama.cpp-omni](https://github.com/OpenBMB/llama.cpp-omni/blob/main/docs/les/lookahead-expert-scheduling.md)
