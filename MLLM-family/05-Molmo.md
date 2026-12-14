---
tags:
  - mllm/family
  - mllm/molmo
aliases:
  - Molmo
  - PixMo
  - Molmo 2
  - Molmo 3
  - MolmoPoint
  - MolmoAct
  - MolmoAct2
  - MolmoWeb
  - MolmoWeb 2
  - MolmoMotion
  - RoboTrack
family: Molmo
org: Allen Institute for AI
years: 2024–2026
status: draft
updated: 2026-12-13
latest: Molmo 3
encoder: CLIP ViT-L/14-336（Molmo）；SigLIP2-SO400M-384（Molmo 2/3）；重叠多裁剪
connector: 2×2 注意力池化（视频帧 3×3）+ MLP
posenc: 1D RoPE + column token 标记网格行结构；Molmo 3 在 ViT 中加 3D (t,h,w) 正弦位置 id
backbone: Qwen2-7B/72B、OLMo；Molmo 2 用 Qwen3-4B/8B 与 OLMo 3-7B；Molmo 3 用 Qwen3-4B-Instruct-2507 与 Qwen3-8B
tokens_1024: 725
fusion: late adapter
posttrain: SFT；Molmo 2 追加长上下文阶段；Molmo 3 两阶段、无长上下文阶段；主线均无 RL（MolmoWeb 2 分支用 GRPO）
note: 表格中 ==高亮== 表示相对上一版新增或变化。
---
# Molmo 系列技术演进

> [!summary] TL;DR
> Molmo 以**重叠多裁剪 + 注意力池化 connector + column token** 桥接 ViT 与 LLM，并依托**人工标注数据集 PixMo** 实现权重、数据与代码的全栈开源。此后演进的主线是 **grounding 的表示形式与作用空间**，训练阶段与数据配比同步调整。表示形式由文本坐标走向 MolmoPoint 的 `<PATCH><SUBPATCH><LOCATION>` 三级指向 token；作用空间由 2D 图像点扩展到 Molmo 2 的视频时空 pointing 与 tracking，再到 Molmo 3 的分割、3D 框、深度与法向，派生分支进一步接入机器人动作、浏览器动作与 3D 运动。

```mermaid
timeline
    title Molmo 版本线
    2024-09 : Molmo : PixMo 开放数据 : 2D pointing
    2025-08 : MolmoAct : 深度感知 token : VLA 分支
    2025-12 : Molmo 2 : 视频 pointing 与 tracking
    2026-03 : MolmoPoint : 三级指向 token
    2026-03 : MolmoWeb : Molmo 2 底座 : 视觉 web agent
    2026-05 : MolmoAct2 : Molmo2-ER 底座 : flow-matching 动作专家
    2026-06 : MolmoMotion : Molmo2 底座 : 米制 3D 点轨迹
    2026-11 : RoboTrack : MolmoSpaces 数据 : 非 Molmo 主干
    2026-12 : Molmo 3 : 分割、3D 框、深度与法向
    2026-12 : MolmoWeb 2 : Qwen3.5 底座 : GRPO
```

## 1 模型架构

Molmo 系列由 vision encoder、connector 与 LLM decoder 构成，三代沿用同一拓扑。LLM 直接沿用同代文本模型，未作系列内改动。架构分歧集中在三处：视觉 token 的构造与压缩、序列组织与位置信息、grounding 输出接口。

| Model | Vision Encoder | Connector | LLM decoder | 位置编码 |
| --- | --- | --- | --- | --- |
| Molmo（MolmoE-1B、7B-O、7B-D、72B） | CLIP ViT-L/14-336，crop 336，重叠多裁剪，训练与推理默认各 12 crop；另有 36 crop 高分辨率微调变体 | 2×2 注意力池化 + MLP，每 crop 144 token | OLMoE-1B-7B（1.2B 激活，6.9B 总参数）、OLMo-7B-1024-preview、Qwen2-7B、Qwen2-72B | 1D RoPE + column token |
| Molmo 2（4B、8B、O-7B） | ==SigLIP2-SO400M-384==，crop 378，==训练 8 crop、推理 24 crop== | 同 Molmo，==图像 2×2、视频帧 3×3==，每 crop 196 token | ==Qwen3-4B、Qwen3-8B、OLMo 3-7B== | ==+ 文本 timestamp、image index 与 vision token 双向注意力== |
| Molmo 3（4B、8B） | SigLIP 2 so400m，crop 378，训练 8 crop、推理 24 crop（HF 默认 `max_crops=8`），==可选深度图输入== | 同 Molmo 2，池化维度 2304，SwiGLU MLP（4B 55M、8B 87M） | ==Qwen3-4B-Instruct-2507、Qwen3-8B（post-trained）== | ==ViT 中 3D (t,h,w) 正弦 id；双向注意力限于同一图像或同一帧内== |

crop 尺寸、池化窗口与 crop 上限取自 Hugging Face checkpoint 的 preprocessor 配置。

### 1.1 视觉 token 的构造与压缩

> **Motivation（基线：CLIP ViT-L/14 的固定 336 输入）**
> ViT 仅在 336×336 的方形输入上预训练，单尺度输入将文档与小字号文本压入 24×24 个 patch，token 数与图像信息量脱钩。平铺分块可恢复分辨率，但 crop 边界的 patch 缺失邻域上下文，跨边界的文字与物体被截断。压缩环节同样受限：patch 特征数随分辨率增长而 LLM 输入长度固定，逐 patch 线性投影不减少 token 数，窗口特征直接拼接又不区分窗口内各 patch 的贡献。

**裁剪：重叠多分辨率。** Molmo 的预处理生成一张 336² 全局图与至多 12 个高分辨率 crop。网格 $i \times j$ 按输入长宽比在候选集 $\{(i,j): ij \le K\}$ 内选取，相邻 crop 每侧重叠 4 个 patch（56 像素）。重叠区的 patch 特征不送入 LLM，非重叠部分拼成完整的高分辨率网格。非方形图像补黑边，长宽比由 padding 与行列数共同表达。

**池化：注意力池化 connector。** 设 $X_c$ 为第 $c$ 个池化窗口内的 patch 特征集合，由 ViT 倒数第三层与倒数第十层按通道维拼接得到。窗口均值作 query，池化结果经 MLP 映射到 LLM 的 embedding 维度：
$$
\mathbf{z}_{c}=\mathrm{MLP}\Big(\mathrm{MHA}\big(\bar{\mathbf{x}}_{c},\,X_{c},\,X_{c}\big)\Big),\qquad \bar{\mathbf{x}}_{c}=\frac{1}{|X_{c}|}\sum_{\mathbf{x}\in X_{c}}\mathbf{x}.
$$
Molmo 的池化窗口为 2×2。Molmo 2 与 Molmo 3 的图像窗口同为 2×2、视频帧为 3×3；同一模型内图像与视频帧共用一套池化与投影参数。Molmo 2 的特征层改为倒数第三层与倒数第九层。三代 connector 均为单注意力层加 MLP。

**Molmo 2：crop 378 与视频帧约束。** 高分辨率 crop 改为 378²，训练至多 8 个，推理放宽至 24 个。视频按 2 fps 采样，每帧为单 crop，训练上限 128 帧、长上下文阶段 384 帧；超出上限时均匀采样，且始终保留最后一帧。视频帧不附加全局图，以控制长视频的 token 总量。

**Molmo 3：ViT 注入位置与深度。** 裁剪、层选择与池化沿用 Molmo 2，改动集中在池化之前。每个 ViT patch 携带一个 3D 位置 id $(t,h,w)$，全局图取 $t=0$、高分辨率 crop 取 $t=1$，重叠 crop 在同一像素位置共享 id。三轴各取 512 维正弦编码，拼接后经线性层映射到 2304 维：
$$
\mathbf{e}^{\text{pos}}_{t,h,w}=W_{p}\big[\phi_{512}(t);\,\phi_{512}(h);\,\phi_{512}(w)\big],\qquad W_{p}\in\mathbb{R}^{2304\times1536},
$$
其中 $\phi_{512}$ 为 512 维正弦编码，$W_{p}$ 零初始化，结果加到池化前的 ViT 特征上（App. B.5）。

**深度图为可选输入**。深度值在 0.1–250 m 内按对数划分为 255 个 bin，code 0 标记无效像素，缩放采用最近邻插值。每个 patch 的 196 个像素各取（深度值，有效位）两通道，展平为 392 维后经零初始化线性层映射到 2304 维：
$$
\mathbf{e}^{\text{dep}} = W_{d}\,\big[\,b_{uv};\,m_{uv}\,\big]_{(u,v)\in 14\times14},\qquad W_{d}\in\mathbb{R}^{2304\times392},
$$
$b_{uv}$ 为像素 $(u,v)$ 的深度 bin 编号（0 表示无效），$m_{uv}$ 为有效位，Table 26 记该投影为 $2\cdot14^{2}\to2304$。训练以真值深度执行 point-to-depth、以深度图为输入执行 captioning，避免模型只看深度通道而忽略 RGB。

**token 计数。** 单张输入的视觉 token 数由全局图与裁剪网格决定，视频帧按单 crop 计：
$$
N_{\text{vis}} = N_{\text{global}} + \left\lceil \frac{h}{2} \right\rceil \left\lceil \frac{w}{2} \right\rceil,\qquad N_{\text{frame}} = \left\lceil \frac{27}{3} \right\rceil^{2} = 81,
$$
$h$、$w$ 为裁剪网格拼接并重采样后的行、列 patch 数，$N_{\text{global}}$ 为全局图的 token 数。各量取值见下表。

| 指标 | Molmo | Molmo 2 | Molmo 3 |
| --- | --- | --- | --- |
| crop 尺寸与 patch 网格 | 336²，24×24 | 378²，27×27 | 同 Molmo 2 |
| 每 crop token | 144 | 196 | 196 |
| 全局图 token | 144 | 196 | 196 |
| 视频帧池化与每帧 token | 无视频输入 | 3×3，81 | 3×3，81 |
| max_crops（训练 / 推理） | 12 / 12（36 crop 仅见于高分辨率微调变体） | 8 / 24 | 8 / 24 |
| 1024² 输入选中的网格与 visual token | 3×3，928 | 2×2，725 | 2×2，725（默认 8 crop）；4×4，1,960（推理 24 crop） |

<p align="center">
  <img src="assets/Molmo/molmo_crops.svg" alt="molmo crops" width="800">
</p>

> 遗留局限：visual token 数随 crop 数线性增长，crop 上限决定可保留的分辨率，超出部分被整体降采样。pointing 对推理与训练 crop 数的不一致较敏感，Molmo 在计数评测中固定 12 crop，并以少量高分辨率后训练缓解。压缩率固定，高、低信息密度区域使用同一比例。

### 1.2 序列组织与位置信息

> **Motivation（基线：LLM 的 1D RoPE）**
> 二维网格与视频帧按 raster 顺序展平后，1D RoPE 只表达 token 的先后，无法区分行、列与帧的边界，图像长宽比也不进入位置编码。

**机制：标记表达结构。** 网格结构由 token 流中的标记承载，视觉 token 与文本共用一维位置索引，不引入二维位置编码。全局图在前、各 crop 按行优先在后，两段分别以 image start 与 image end 包裹；每行 patch 之后插入 column token，行内 token 数即该行宽度，非方形图像的黑边由此与有效宽度区分。

| 标记 | Molmo | Molmo 2 | Molmo 3 |
| --- | --- | --- | --- |
| 行结构与长宽比 | column token | column token，仅用于多 crop 图像 | 同 Molmo 2 |
| 图像边界 | image start / image end，低分辨率与高分辨率分别成段 | 同左，低分辨率段另设起始标记，视频帧另设 frame special token | 同 Molmo 2 |
| 时间 | 无 | 视觉 token 之间交错文本 timestamp，字幕带时间戳 | 同 Molmo 2 |
| 多图 | 无 | image index 文本 | 同 Molmo 2 |
| ViT 位置编码 | 无 | 无 | 3D (t,h,w) 正弦 id（见 1.1） |
| 注意力 | 因果遮罩 | vision token 之间双向可见，文本 token 保持因果 | ==双向可见限于同一图像（含全部 crop）或同一帧内==，跨图、跨帧为因果 |
Molmo 3 把双向注意力收窄到同一图像或同一帧内，吞吐显著高于 Molmo 2 的全双向设置。

> 遗留局限：时间信息以文本 timestamp 进入上下文，上下文长度随视频时长增长。Molmo 3 跨帧注意力为因果且不设长上下文阶段，单序列视频帧上限为 128。

### 1.3 Grounding 输出接口

> **Motivation（基线：文本坐标）**
> Molmo 与 Molmo 2 以纯文本输出点坐标，精度受刻度（0–100 或 0–1000）约束：Molmo 2 的每点约 8 个 token，即 6 位数字与 2 个空格，输出位置与视觉 token 之间也无显式对应。分割、3D 框与深度等稠密或度量输出难以由文本坐标高效表达。

**Molmo 与 Molmo 2：文本坐标。** 两代的字段约定如下表。

| 字段 | Molmo | Molmo 2 |
| --- | --- | --- |
| 坐标刻度 | 0–100 | 0–1000（按公开代码解码） |
| 排序 | 自上而下、自左向右 | 先时间或 image index，后 x、y |
| 附加字段 | 点编号 | 帧号或 image index、对象 ID |
| 训练点上限 | 未报告 | 视频 pointing 至多 60 点 |
| 派生任务 | point-then-count、解释性点选 | track、首末帧预测、由查询点续接 |

Molmo 的计数以点的 chain-of-thought 实现，点数即答案；数据集包含目标不存在的样本与以点作解释的问答。Molmo 2 的对象 ID 使同一目标的连续点构成 track，跨遮挡与重新出现时保持同一 ID；辅助任务包括预测目标出现的首末帧，以及由给定查询点续接轨迹。

<p align="center">
  <img src="assets/Molmo/molmo_pointing.svg" alt="molmo pointing" width="800">
</p>

**MolmoPoint → Molmo 3：三级指向 token。** MolmoPoint（2026-03）将每个点表示为一组 `<PATCH><SUBPATCH><LOCATION>` 特殊 token，Molmo 3 沿用并扩展。每级的 query 由该级 token 的隐状态 $h$ 经线性层得到，与该级候选 key 取点积后 argmax，下一级仅在上一级选中的区域内选择：
$$
\hat{i}_{\ell}=\arg\max_{i\in\mathcal{C}_{\ell}(\hat{i}_{\ell-1})}\big\langle W_{\ell}\,h_{\ell},\,k^{(\ell)}_{i}\big\rangle,\qquad \ell\in\{\text{patch},\text{subpatch},\text{location}\},
$$
$\mathcal{C}_{\ell}$ 为第 $\ell$ 级在上一级选中区域内的候选集，$h_{\ell}$ 为该级特殊 token 自身的隐状态。训练时对分数取 softmax 后计 CE loss，并直接累加到对应 token 的 CE 上。

<p align="center">
  <img src="assets/Molmo/molmo_pointing_head.svg" alt="molmo pointing head" width="812">
</p>

三级粒度如下表。下表为 Molmo 3 的取值；MolmoPoint 原文的 location 级为 3×3 网格，精度约 4.7 px。

| 级        | 覆盖                          | key 来源                                            | key 维度 | 输入嵌入                   |
| -------- | --------------------------- | ------------------------------------------------- | ------ | ---------------------- |
| patch    | 28×28 px，即一个池化后的视觉 token    | 视觉 token 隐状态经线性层，加 1D RoPE（θ=50k）                 | 512    | 所选视觉 token 的 embedding |
| subpatch | 14×14 px，即一个 ViT patch      | 视觉 token 隐状态的线性投影与 ViT 特征上的 3×3 卷积相加，经 SwiGLU MLP | 512    | ViT 特征经两层线性压缩          |
| location | subpatch 内 4×4 网格，每格 3.5 px | 同一 MLP 一次产出 16 个 location 向量                      | 32     | 每个位置一个学习嵌入             |

patch query 旋转至上一个 `<PATCH>` 的位置，以约束点的输出顺序并抑制重复指向。patch 级候选集另含一个分数恒为 0 的 stop 类，选中即结束点列表；subpatch 与 location 级无 stop 类。输入中的点以同一组 token 表示，并由 point-to-point 回显任务训练。

**Molmo 3：分割、度量与 3D 输出。** 各输出共享指向头的 key，以不同的特殊 token 与文本字段组合而成。

| 输出 | 序列格式 | 机制 |
| --- | --- | --- |
| 点与计数 | `<points coords="P S L id …">label</points>` | 末尾 `<PATCH>` 选中 stop 类即结束 |
| 视频轨迹 | `<tracks>` | 点附帧号与对象 ID |
| 分割 mask | `<seg>`：anchor `<PATCH>` + `<SEG_MASK>` | anchor 以 OR 型 region loss 训练，选中任一被 mask 完全覆盖的 patch 即判对；不存在完全覆盖的 patch 时改取覆盖比例最高的 patch。`<SEG_MASK>` 以三组 query 对复用的 key 打分，三级分数相加得到 3.5 px 分辨率的 logit，再经两步学习扩散细化：3×3 卷积为每个位置预测 8 个邻居权重，权重只依赖图像，可缓存。loss 为 focal（权重 20，α=0.25，γ=2）与 Dice（权重 5）之和 |
| 点深度 | `<points3d>`：点、id、有效位，有效时附米制深度 | 以文本数值输出 |
| 表面法向 | `<pointsn>`：点、id、有效位，附单位法向 $(n_x,n_y,n_z)$ | 以文本数值输出；表面无定义（如天空）时有效位为 0 |
| 运动方向 | `<dopoints>`：点附单位运动向量 | 取值于相机坐标系，x 右、y 下、z 向内 |
| 3D 框 `<box3d>` | 2D anchor 点 + `<CENTER>` + 文本 | `<CENTER>` 选取投影后的 3D 中心，不推进后续 RoPE。文本输出 $\log$ 中心深度、三维尺寸（米）与 6D 旋转，按 WildDet3D 归一化 |
| 相机内参 | 文本 | 输出水平与垂直 FoV，单位为度 |

Molmo 3 只在第一个 grounding 元素（点或 anchor）处计算存在置信度 $p=1-P(\text{stop})$；阈值默认 0.50，用户可调（App. B.7）：

$$
p>0.50\;\Rightarrow\;\text{强制不选 stop，输出至少一个结果},\qquad p<0.50\;\Rightarrow\;\text{强制选 stop，返回无匹配}.
$$

## 2 训练范式

三代均以全参数预训练起步，阶段划分逐代调整。Molmo 的预训练只用 PixMo-Cap 一套数据，多任务能力全部由 SFT 引入。Molmo 2 将视频与多图并入联合 SFT，另设短阶段扩展上下文。Molmo 3 归并为两阶段，图像阶段同时承担 caption 与几何、指向的基础能力。主线三代均无 RL。

<p align="center">
  <img src="assets/Molmo/molmo_training_stages.svg" alt="molmo training stages" width="748">
</p>

| 项目 | Molmo | Molmo 2 | Molmo 3 |
| --- | --- | --- | --- |
| 阶段数 | 2 | ==3== | ==2== |
| 预训练数据与配比 | PixMo-Cap 单套 | caption 60%、pointing 30%、纯文本 10% | caption 27.7%、相机内参 21.0%、pointing 13.1%、表面法向 11.7%、point-to-depth 8.2%、OCR 7.7%、纯文本 7.6%、point-to-point 2.7%、带深度图 caption 0.2% |
| 预训练步数、batch 与序列 | 22.3k 步、4 epoch、batch 128、seq 2,304 | 32k 步、batch 128、seq 2,560 | 32,322 步、batch 128、seq 4,096 |
| 联合阶段数据 | PixMo 七套与 16 个学术数据集 | 七类，采样率见数据工程 | 11 组，配比见数据工程 |
| 联合阶段步数与序列 | 20k–32k 步（随模型而异，Table 6）、batch 256、seq 2,304 | 30k 步、batch 128、seq 16,384 | 57,437 步、batch 128、seq 16,384 |
| 长上下文阶段 | 无 | 2k 步、seq 36,864，帧上限 384 | 无 |

### 2.1 Pre-training

三代均按参数组分设学习率。Molmo 的 ViT、LLM 取小值，connector 取大值，Molmo 3 Stage 1 沿用这一格局；Molmo 2 的 LLM 与 connector 同为 2e-4，ViT 仍取 6e-6。Molmo 不设仅训练 connector 的预热阶段。各参数组的取值与 warmup 步数见下表，同时列出 Molmo 3 联合阶段（Stage 2）的值。

| 参数组 | Molmo | Molmo 2 | Molmo 3 Stage 1 | Molmo 3 Stage 2 |
| --- | --- | --- | --- | --- |
| ViT 学习率（warmup 步数） | 6e-6（2,000） | 6e-6（2,000） | 1e-5（2,000） | 1e-5（200） |
| connector 学习率（warmup 步数） | 2e-4（200） | 2e-4（200） | 2e-4（200） | 1e-5（200） |
| LLM 学习率（warmup 步数） | 2e-5（2,000） | ==2e-4==（2,000） | 2e-5（2,000） | 1e-5（200） |
| 指向与分割头学习率（warmup 步数） | 无该模块 | 无该模块 | 2e-4（1,000） | 1e-4（200） |

Molmo 3 使用 AdamW（β=0.9/0.95），weight decay 为 0，学习率按 cosine 衰减至峰值的 10%，z-loss 权重 1e-4。

**Molmo：训练目标与 dropout 范围。** 训练目标是生成 caption 或某条原始口述转写，90% 的样本附带长度提示，模型由此学会按提示控制输出长度。dropout 只施加于文本 token，图像与 connector 不施加，促使模型依赖编码后的图像而非语言先验。

**Molmo：多标注打包。** 同一图像的多个标注编码进一条序列，以 attention mask 相互隔离，图像只编码一次。处理图像数减少约 2/3，训练时间缩短一半以上，序列长度增加约 25%。

**Molmo 2：pointing 进入预训练。** pointing 由 SFT 前移至预训练，表现更好且更稳定。纯文本取 Tulu 的 SFT 数据，过滤非英文与代码，用以保持语言能力。

**Molmo 3：图像阶段并入几何任务。** 共 12.9M 样本。Stage 1 每图至多 8 crop，合成 GUI pointing 数据用 16 crop。训练只冻结输入 embedding 中原有的 151,936 行，新增特殊 token 的嵌入保持可训练。4B 的输入输出嵌入共享，原词表的输出层随之不更新。

### 2.2 Post-training

**Molmo：混合 SFT。** 训练数据为 PixMo 七套与 16 个学术数据集。采样率与数据集规模的平方根成正比；PlotQA、FigureQA、DVQA、PixMo-Clocks 等大规模合成数据被手动降权，pointing 收敛较慢则上调权重。学术数据集以 style tag 区分答案风格（如 `vqa2:`），简短、格式化的答案只在该数据集对应的请求下出现，不影响面向用户的回答风格。

**Molmo 2：联合 SFT 与长上下文 SFT。** 联合 SFT 的类别级采样率见数据工程，类别内按数据集规模的平方根采样，并对大型合成数据局部重平衡。含 pointing 标注的图像有 30% 使用 24 crop 而非 8 crop，使 pointing 泛化到高分辨率输入。长上下文阶段沿用同一数据混合，LLM 以 8 卡 context parallelism 与 Ulysses attention 并行，视觉编码与池化也在组内分摊。

**Molmo 2：token weighting。** 输出长度从单个 token 的选择题到数千 token 的视频 caption 不等，长输出样本占据大部分 loss token。各样本的 loss 权重按下式设定，其中 $n_i$ 为该样本的答案 token 数：
$$
w_i = \begin{cases}
0.1, & \text{video caption}\\
0.2, & \text{pointing}\\
4/\sqrt{n_i}, & \text{其他任务}
\end{cases}
$$
**Molmo 2：packing 与 message tree。** 短样本实时打包为定长序列。同一图像或视频的多个标注编码为 message tree，视觉输入作根消息，各标注作分支，以自定义 attention mask 阻断分支间注意力。样本平均含 4 条标注，16,384 长度的序列可容纳 3.8 个样本，训练效率提升约 15 倍。

**Molmo 3：联合阶段与 2D→3D 增强。** 每序列至多 8 张图或 128 帧，视频帧以 3×3 池化，3D 检测与空间 QA 至多 32 帧，含 pointing 的数据有 30% 使用 24 crop。共抽样 40.49M 次，覆盖 22.32M 个不重复样本，构成是 Molmo 2 SFT 数据（去掉图像 pointing）34.9%、Stage 1 回放 20.5%、新数据 44.6%，三部分依次对应下表的第 1 行、图像 pointing 至相机共五组、具身至可供性共五组；每条序列平均打包 22.4 条标注。loss 在 Molmo 2 长度加权的基础上，为每个 grounding 组设固定 per-token 权重，3D 框另设每样本最小权重。

2D→3D 增强给仅含 2D 标注的样本填充占位 3D 值；另有 10% 的 pointing 与 tracking 答案被复制为 3D 格式，随机生成的 3D 字段不计 loss。模型由此从多样的 2D 数据学习定位，从带几何标注的数据学习 3D 属性。

## 3 数据工程

Molmo 的 16 个学术数据集为 VQA v2、TextVQA、OK-VQA、ChartQA、DocVQA、InfoVQA、AI2D、A-OKVQA、AndroidControl、ScienceQA、TabMWP、ST-VQA、TallyQA、DVQA、FigureQA 与 PlotQA。三代自建数据见下表。

| Molmo：PixMo 七套 | 规模 | 构造 |
| --- | --- | --- |
| PixMo-Cap | 712k 图、1.3M 条口述转写，caption 平均 196 词（COCO 为 11 词） | 语音口述采集，时长下限由 60 s 提高至 90 s；经标准语音转写系统转写后由 LLM 合并；保留录音作为未使用 VLM 的凭证；配七个引导问题 |
| PixMo-AskModelAnything | 162k QA（73k 图） | 用户向模型提问 |
| PixMo-Points | 2.3M 问答点对（223k 图）、79k 解释性点选 | 人工点击标注，覆盖图内全部实例 |
| PixMo-CapQA | 214k | 由 caption 构造 QA |
| PixMo-Docs | 2.3M QA（255k 图） | 先由 LLM 生成绘图代码，再由代码渲染并生成 QA |
| PixMo-Clocks | 826k 合成样本 | 合成钟表读数样本 |
| PixMo-Count | 36k（另 540 验证、540 测试） | 计数 |

| Molmo 2：新增九个数据集 | 规模 | 构造 |
| --- | --- | --- |
| Cap（视频） | 104k 视频、431k 片段 caption，平均 924 词 | 口述分两级结构，以 Whisper-1 转写，帧级细节由 Molmo 补充后再经 LLM 合并 |
| AskModelAnything | 140k | 纯文本 LLM 依据 caption 给出初答，标注员予以接受或逐轮修改 |
| CapQA / SubtitleQA | 1M / 300k | SubtitleQA 的音频先以 Whisper-1 转写，再构造需要画面与语言联合推理的问题 |
| VideoPoint | 650k | 在 2 fps 取帧上人工点击标注 |
| VideoTrack | 15k 查询（3.6k 片段） | 标注员改写既有轨迹标注的查询语句 |
| MultiImageQA / MultiImagePoint / SynMultiImageQA | 72k / 470k / 188k | MultiImageQA 按 caption 相似度组 2–5 图集后人工问答；MultiImagePoint 对 PixMo-Points 作软聚类并按统一标签迁移；SynMultiImageQA 由 CoSyn 改造，含图表、表格与文档 |

Molmo 2 的 AcademicVideoTrack 以 SAM-2 将 11 个 bbox 跟踪集转为点轨迹；Molmo 2 的全部数据未经闭源 VLM 生成或蒸馏。

Molmo 2 联合 SFT 的类别级采样率：

| 类别 | 采样率 | 数据集数 | 样本数 |
| --- | --- | --- | --- |
| Captions / Long QA | 13.6% | 6 | 1.2M |
| Image QA | 22.7% | 32 | 2.4M |
| Video QA | 18.2% | 32 | 2.4M |
| Image Pointing | 9.1% | 4 | 1.1M |
| Video Pointing | 13.6% | 7 | 0.37M |
| Video Tracking | 13.6% | 22 | 0.80M |
| NLP | 9.1% | 1 | 0.99M |

| Molmo 3：新增 11 个数据集 | 类别 | 规模 | 构造与校验 |
| --- | --- | --- | --- |
| DepthPoints | 筛选加合成标签 | 340K 指代表达（180K 图） | 点级几何校验 |
| NormPoints | 筛选加合成标签 | 1.44M | 点级几何校验 |
| MultiViewPoints | 筛选加合成标签 | 1.5M 查询点（372K 源样本） | 点级几何校验 |
| CamIntr | 筛选加合成标签 | 678K（494K 渲染 + 184K 网图） | 由全景与 3D 场景的透视渲染生成，FoV 在 11°–127° 内随机，pitch 与 roll 在 ±45° 内随机；网图内参由 SfM 估计；校验 FoV 与来源、场景、长宽比、倾斜及清晰度均不相关 |
| ObjectAffordance | 改造开放数据 | 170K QA（62K 图） | 由 HOVA-500K 与 ReasonAff 的部件掩码转换；LLM 逐轮删去部件名与物体名以提高难度；经 VLM 判定目标部件后保留 |
| DoPoints | 人工标注 | 24K 渲染物体共 75K 点、23K 任务帧共 66K 点 | VLM 生成步骤，552 名标注员标注点与运动类型（握持、平移、按压、拉出），模型复核后由人工裁决 |
| Molmo3-SR | 改造开放数据 | 3.05M 行、7.16M QA | 距离与可见性由 3D 场景几何直接算出，LLM 只负责改写问句 |
| Molmo3-ER | 改造开放数据 | 3.9M（自 12.9M 筛选） | 自公开具身数据蒸馏得到，覆盖指令指向、空间指代、2D 轨迹、空间关系、规划与任务进度 |
| PixMo-Points-V2 | 合成 | 未报告 | 以 VLM 校验标签、以 SAM 3 补 mask，并生成含相关词而目标缺失的难负样本 |
| PixMo-Count-V2 | 合成 | 未报告 | 同 PixMo-Points-V2 |
| Molmo3-synOCR | 合成 | 未报告 | 由 code-to-image 管线生成 |

点级几何校验在 30 余个 RGB-D、LiDAR、SLAM、立体视频、机器人与仿真源上逐点提出候选，再以局部深度、标定多视角观测与独立估计器的一致性验证，通过者保留。

Molmo 3 第二阶段的组别构成：

| 组 | 主要数据 | 占比 | 不重复样本 |
| --- | --- | --- | --- |
| Molmo 2 SFT | 去掉图像 pointing | 34.9% | 7.89M |
| 图像 pointing | PixMo-Points-V2、Count-V2 等 | 5.6% | 1.98M |
| OCR | synOCR | 1.2% | 1.59M |
| 深度 | DepthPoints | 5.6% | 0.25M |
| 法向 | NormPoints | 4.1% | 0.67M |
| 相机 | CamIntr | 3.9% | 0.68M |
| 具身 | ER | 11.8% | 3.90M |
| 多视角 | MultiViewPoints | 9.3% | 0.51M |
| 3D 框 | 改造后的开放 3D 检测数据 | 10.4% | 1.59M |
| 空间 QA | Molmo3-SR | 9.9% | 3.05M |
| 可供性 | ObjectAffordance 与 DoPoints | 3.2% | 0.22M |

## 4 核心能力

| Model | 文档与细粒度感知 | 多图、视频与长上下文 | Grounding 与 agent | 推理 |
| --- | --- | --- | --- | --- |
| Molmo | 密集 caption；文档、图表与表格（PixMo-Docs）；合成钟表读数 | 单图输入 | 2D pointing、point-then-count 计数、解释性点选；AndroidControl 界面操作 | 无推理专项训练数据 |
| Molmo 2 | 继承 Molmo 语料；==文本密集图像上的多图问答== | ==128 帧视频（≤2 fps）；长上下文阶段 384 帧；2 至 5 张多图输入== | ==视频 pointing、tracking（对象 ID 跨遮挡）；grounded CoT== | ==视频问答与 grounded CoT== |
| Molmo 3 | 继承 Molmo 2；==点深度、表面法向、相机 FoV、可选深度图输入== | 128 帧视频；==多视角对应点与可见性判定==；无长上下文阶段 | ==三级指向 token；文本查询分割；3D 框；带运动方向的可供性点；presence 阈值拒答== | ==空间与具身问答== |

## 5 派生分支

三条分支把 Molmo 的视觉编码与 pointing 接口接到图像之外的输出空间：机器人动作、浏览器动作与 3D 运动。MolmoAct 沿用 Molmo 的 VLM 架构与 dense caption 配方；MolmoAct2、MolmoWeb 与 MolmoMotion 衍生自 Molmo 2。MolmoWeb 2 是例外，直接在 Qwen3.5 上全参数微调，不含 Molmo 的 encoder 与 connector，只延续 MolmoWeb 的数据与生成管线，动作格式改为 Qwen 原生 tool-call。

<p align="center">
  <img src="assets/Molmo/molmo_lineage.svg" alt="molmo lineage" width="880">
</p>

### 5.1 VLA：MolmoAct 与 MolmoAct2

> **Motivation（基线：VLM 直接回归动作）**
> 从图像与指令直接映射到低层动作，中间不保留可检查的空间表示，用户无法在执行前修正规划。Molmo 的 2D pointing 只给出图像平面位置，缺深度，也不描述末端执行器的运动路径。

| Model | 底座 | 中间表示 | 动作输出 |
| --- | --- | --- | --- |
| MolmoAct（2025-08；7B-D、7B-O） | 7B-D：SigLIP2-SO400M/14-384 + Qwen2.5-7B；7B-O：CLIP ViT-L/14-336 + OLMo2-7B；Molmo 架构，先按 Molmo dense caption 配方预训练 | 深度 token（100 个）→ 2D 末端轨迹（1–5 点） | 每维 256 bin 的离散 token，post-training 的 chunk 取 $N=8$ |
| MolmoAct2（2026-05；含 -Think） | ==Molmo2-ER（自 Molmo2-4B mid-training checkpoint 继续训练）==：SigLIP2 380M + connector 57M + 4.0B LLM | 默认不使用；==-Think 变体保留 100 个深度 code，按网格自适应重预测== | ==FAST 离散 token（自回归）+ 621M flow-matching 动作专家（连续）== |

**MolmoAct：三段自回归。** 输出顺序固定为深度、轨迹与动作，每段以前段为条件：
$$
p(\mathbf{d},\boldsymbol{\tau},\mathbf{a}\mid I,T)=p(\mathbf{d}\mid I,T)\;p(\boldsymbol{\tau}\mid \mathbf{d},I,T)\;p(\mathbf{a}\mid \boldsymbol{\tau},\mathbf{d},I,T),
$$
$I$ 为观测图像，$T$ 为指令。三段构造见下表。整条序列以 next-token 预测训练，loss 只计动作 token。

| 段                      | 构造                                                                                                                                                                           |
| ---------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 深度 $\mathbf{d}$        | VQ-VAE 在 10M 张深度图上训练 20 epoch，深度图由 Depth Anything V2 从 RT-1、BridgeData V2 与 BC-Z 的图像估计。码本 128，输入 320²，下采样 32 倍，每图 10×10 = 100 个 token，两端以 `<DEPTH_START>` 与 `<DEPTH_END>` 包裹 |
| 轨迹 $\boldsymbol{\tau}$ | 末端执行器的折线，取 $1\le L\le 5$ 点，$(u,v)$ 归一化为 0–255 的整数。含当前点与终止时刻的点，中间至多 3 个均匀间隔的取样点，$L=1$ 时只有当前点。标签由 Molmo 逐帧指向夹爪生成，双臂各一条                                                         |
| 动作 $\mathbf{a}$        | 每维按数据集的 1%–99% 分位划分 256 个等宽 bin，单调映射到 tokenizer 的最后 256 个 token（以 Qwen2 为例，即 7B-D），相邻 bin 对应相邻 BPE 符号                                                                        |

可编辑性来自 trajectory-conditioned 数据：用户在图像上绘制轨迹得到 $I^{+}$，模型按 $p(\mathbf{a}\mid I^{+},T)$ 直接生成动作，并在每步闭环中重复。三阶段的数据与超参见下表。

| 阶段 | 数据构成 | 训练设定 |
| --- | --- | --- |
| 预训练 | OXE 子集（RT-1、BridgeData V2、BC-Z）的 10.5M action reasoning 样本，另有 1.5M 深度、1.5M 轨迹、10.5M trajectory-conditioned 动作与 2M 多模态网页数据 | 100k 步，batch 512 |
| mid-training | MolmoAct Dataset（单臂 Franka，>10,000 条轨迹，93 个任务，家居与桌面场景）转化为 1M action reasoning 与 1M trajectory-conditioned 样本 | 50k 步，batch 128 |
| post-training | 每任务 30–50 条示教 | 采用 LoRA |

**MolmoAct2：离散预训练，连续动作专家。** 底座 Molmo2-ER 按 specialize-then-rehearse 训练（先在具身数据上专训，再与通用数据混训）：Stage 1 在 embodied 推理语料上训练 20K 步（序列 4,200，batch 64，混入 8% Tulu-3 文本）；Stage 2 以 $p=0.5$ 与 Molmo2 原 mid-training 数据混合，训练 1.5K 步（序列 16,384）。语料构成见下表。

| embodied 推理语料 | 规模 |
| --- | --- |
| 图像 embodied QA | 1.3M |
| 图像 pointing | 780K |
| 检测 | 100K |
| 视频 embodied QA | 703K |
| 多图与 ego-exo | 700K |
| 抽象推理 | 150K |

动作模块的组件与训练超参见下表。

| 组件 | 设计 |
| --- | --- |
| MolmoAct2-FAST tokenizer | 先做频域变换与量化，再执行 BPE，动作词表 2,048；输入为 1 秒动作 chunk，补齐至 32 维，按 1%–99% 分位归一化，夹爪单独处理；在 1M 条动作序列上训练（YAM、SO-100/101、DROID 各 30%，Fractal、BC-Z、Bridge 各 3.33%）。机器人状态每维 256 个离散 token |
| 动作专家 | DiT 式，36 层（与 VLM 同深），宽 768，8 头，621M；每块依次为 self-attention、cross-attention 与 MLP，时间嵌入经 AdaRMS 给出 shift、scale 与 gate；第 $\ell$ 块 cross-attend 第 $\ell$ 层 VLM 的 KV（8 个 KV 头 × 128 = 1,024 维，线性投影至 768），真值离散动作 token 段对专家不可见；推理取 10 步 Euler，缓存 cross-attention KV 并使用 CUDA Graphs |
| 训练 | 预训练为纯 FAST 自回归，10% 多模态、90% 机器人数据，200K 步，序列 4,200，batch 128。post-training 的目标为 $\mathcal{L}_{\text{LM}}+\mathcal{L}_{\text{flow}}$，每样本取 $K=4$ 个 flow 采样，以 knowledge insulation 阻断 flow loss 回传 VLM，共 100K 步。机型微调取 $K=8$，取消 knowledge insulation，只用机器人数据 |
| 机型 | 每个 chunk 覆盖 1 秒：Bimanual YAM 为关节空间 30 步 / 30 Hz，DROID 为关节空间 15 步 / 15 Hz，SO-100/101 为关节空间 30 步 / 30 Hz，LIBERO 为相对末端位姿 10 步 / 10 Hz |
| MolmoAct2-Think | 沿用 100 个深度 code（码本 128）。图像划为 10×10 个 32×32 网格，与上一帧余弦相似度低于 0.996 的格重新预测深度，其余格复用缓存的 code。post-training 自 MolmoAct2-Pretrain 出发，均匀采样仅动作、仅深度与深度→动作三类任务；微调时随机替换 10% 的深度前缀 token，深度 KV 上逐层门控的 bias 初始化为 −4 |

机器人数据构成如下：BimanualYAM 含 34.5k 条示教（超过 720 h，28+ 任务）；SO-100/101 取自 377 名用户的 1,222 个 LeRobot 数据集（38,059 条、184 h，经 TOPReward 过滤）；DROID 取 75k 条成功 episode 并重新标注语言。

> 遗留局限：MolmoAct 的深度 token 每步全量生成，推理延迟随控制频率累积，MolmoAct2-Think 以网格级缓存缓解。MolmoAct2 默认路径不再显式生成轨迹，MolmoAct 的轨迹编辑接口在下一代中没有对应物。

### 5.2 Web agent：MolmoWeb 与 MolmoWeb 2

> **Motivation（基线：accessibility tree 文本 agent）**
> 文本 agent 读取序列化的 DOM 或 accessibility tree，单页可达数万 token，页面结构一变即失效。开源视觉 web agent 多从闭源视觉 agent 蒸馏，训练数据不可复现。

| Model | 底座 | 观测输入 | 训练 |
| --- | --- | --- | --- |
| MolmoWeb（blog 2026-03-24，arXiv 2026-04-09；4B、8B） | Molmo 2 的 single-image checkpoint，三个组件全部可训练 | 当前视口截图（1280×720，`max_crops=8` 为代码默认值）、任务指令、前 10 步动作历史、当前 URL 与标题 | 单阶段 SFT，混合全部数据，至多 50K 步、batch 128（约 3.2 epoch） |
| MolmoWeb 2（2026-12；4B、9B、27B） | ==Qwen3.5，全参数微调（含视觉编码器）；HF 上三个尺寸的 `architectures` 均为 `Qwen3_5ForConditionalGeneration`== | ==1 张 1280×720 截图，30 步动作历史；system prompt 只有 "molmoweb"== | ==两阶段 SFT → 在线网站上的异步 GRPO== |

两代动作空间形式不同，取值见下表（MolmoWeb Table 3、MolmoWeb 2 代码 `agent/actions.py`）。

| 项 | MolmoWeb | MolmoWeb 2 |
| --- | --- | --- |
| 输出结构 | JSON，含 `thought` 与 `action` 两个字段 | 单次 `computer_use` 工具调用 |
| `action` 取值 | `goto`、`mouse_click`、`mouse_drag_and_drop`、`scroll`、`scroll_at`、`hover_at`、`keyboard_type`、`keyboard_press`、`go_back`、`new_tab`、`tab_focus`、`noop`、`send_msg_to_user` | `key`、`type`、`mouse_move`、`left_click`、`left_click_drag`、`right_click`、`double_click`、`triple_click`、`scroll`、`hscroll`、`visit_url`、`history_back`、`web_search`、`read_page_answer_question`、`pause_and_memorize_fact`、`ask_user_question`、`wait`、`terminate` |
| 坐标 | 在 `action` 内直接给出，归一化到 0–100 | 由 `coordinate` 字段给出，归一化到 0–1000 |
| 特有参数 | 不适用 | `scroll` 以正负像素值表示方向，`terminate` 附带 `answer` 字段 |

**MolmoWeb：不经视觉 agent 蒸馏的数据构造。** MolmoWebMix-Traj 共 278.5K 条轨迹、2.2M 步（Table 2 的总计行，与该表六个轨迹子集的步数之和不等），合成部分由读取 accessibility tree 的文本 agent 生成，再与截图配对。

| 子集 | 轨迹 | 步数 | 混合比例 | 构造 |
| --- | --- | --- | --- | --- |
| AxTree 单 agent | 70K | 793K | 0.35 | 由 Gemini-3-Flash-Preview 的 AxTree agent 生成，以 WebVoyager judge 过滤出成功轨迹 |
| AxTree 多 agent | 35K | 438K | 0.18 | Planner（Gemini-2.5-Flash）、Verifier（GPT-4o，读取最近 5 张截图）与 Operator（AxTree agent）协作分解子目标 |
| AxTree 原子技能 | 5.5K | 68.7K | 0.02 | 将人工轨迹按带序的子任务切分，取各段末状态为起点，另由 AxTree agent 补充 |
| Node-Traversal | 16K | 151K | 0.02 | 在 500 个站点上做 BFS，深度为 4 |
| Human | 36K | 623K | 0.18 | 由 Chrome 插件记录众包动作与截图，覆盖 1.1K 个域名 |
| Human Skills | 116K | 781K | 0.05 | 人工子任务示教 |
| Perception | 不适用 | 10.5M | 0.20 | Grounding 8.3M（模板 3.4M、GPT-5 生成 3.8M、PixMo-Points 1.1M）；ScreenshotQA 2,237,252 条，覆盖 395 个站点，其中 OCR 占 54%、affordance 占 26%、summary 占 20% |

**MolmoWeb 2：难任务数据与在线 RL 流水线。** MolmoWebMix 2 新增 33K 条轨迹、589K 步。另以 GPT-6 Luna 重新判定 MolmoWebMix，108.4K 条中保留 35.7K，剔除分辨率非 1280×720 的截图后余 29.3K。

| 子集 | 轨迹 | 步数 | 平均步长 | 构造 |
| --- | --- | --- | --- | --- |
| Diverse websites | 11.9K | 144K | 12 | 从 CrUX 前 1,000 个站点中保留 579 个，teacher 为 Gemini-3-Flash |
| Harder tasks | 14.3K | 346K | 24 | 由 GLM-5.3-Flash（320B-A18B MoE，以截图为输入）重新生成原 teacher 失败的任务 |
| Multi-website | 3.3K | 93K | 28 | 跨站收集并合并信息，由 GLM-5.3-Flash 生成 |
| Safety | 3.4K | 6K | 2 | 3.1K 条一步拒绝样本与 319 条良性请求 |

两阶段 SFT 与异步 GRPO 的设定见下表：

| 阶段 | 设定 |
| --- | --- |
| SFT Stage 1 | 过滤后的 MolmoWebMix、Diverse 与 Harder；行占比为轨迹 88%、grounding 6%、VQA 6%；第 $k$ 步的样本权重取 $w=k+1$，839K 行重采样为 2.93M 行；26,000 步 |
| SFT Stage 2 | Harder 与 Multi-website，去掉 VQA、加入 Safety；轨迹 93%、grounding 6%、safety 1%；1 epoch，3,521 步，并重置优化器 |
| SFT 超参 | AdamW（β=0.9/0.95，ε=1e-6，无 weight decay），学习率 3e-6，10% warmup 后 cosine 衰减至 10%，gradient clip 1.0，batch 128，序列 16,384 |
| RL 算法 | GRPO，组内归一化优势；以截断重要性采样（TIS，$C=2$）校正 rollout 与训练策略之间的偏差；KL 系数与熵系数均为 0；按 DAPO 丢弃零方差组 |
| RL rollout | 在 OpenWebRL 基础上改为异步，策略滞后至多 6 个版本，replay buffer 为 24 组；每个任务发起 18 个 rollout，取最先完成的 16 个；每步 20 组（320 个 episode）；每个 episode 至多 50 个动作、540 秒；温度 0.8；上下文 32,768；任务取自 WebGym 的 20K 个 |
| 奖励 | 任务成功为二值信号，赋给轨迹的每一轮；GPT-6 Luna 一次调用评完整条轨迹，输入为任务、完整动作历史与轨迹末尾 8 张截图 |
| RL 优化 | Adam（β=0.9/0.98），weight decay 0.1，学习率恒为 5e-7；32×GB300（24 卡训练、8 卡 rollout），40 小时 |

> 遗留局限：MolmoWeb 与 MolmoWeb 2 均未训练需要登录或金融交易的任务。MolmoWeb 2 的奖励依赖闭源 judge，在线网站随时间变化，RL 任务分布与评测结果难以复现。

### 5.3 3D 运动预测：MolmoMotion

> **Motivation（基线：逐帧 2D 跟踪）**
> Molmo 2 的 tracking 在一次生成内输出按帧号排序的二维点序列，坐标限于已观测帧的图像平面，不含深度，也不预测未来时刻的位置。机器人操作与场景重建需要查询点在米制三维空间中的未来轨迹。

MolmoMotion 自 Molmo2-4B-Pretrain 初始化，为 4B 单尺寸，主干全部参数参与训练：视觉编码器为 SigLIP2（378²，patch 14，27×27 网格），connector 为 3×3 池化加 MLP，LLM 为 Qwen3-4B（36 层，hidden 2,560）。输入为 $H$ 帧 RGB 历史、动作文本与 $N=8$ 个查询点，每个查询点在 anchor 帧的特征图上以双线性插值取一个 point token；输出为各时刻的四元组 $(n,q_x,q_y,q_z)$。坐标为相对首个查询点的偏移 $\delta^{n}_{t}=p^{n}_{t}-p^{1}_{t_0}$，单位米，参考系为以 $t_0$ 时刻相机为原点的世界系。公开两个 checkpoint，均为自回归变体：`MolmoMotion-4B-H3-F30`（$H=3$，$F=30$，约 2 s @ 15 fps）与 `MolmoMotion-4B-H1-F32`（$H=1$，$F=32$）。

两条解码路径共享同一 LLM 主干，区别只在输出头的参数化方式：

| 解码器 | 参数化 | 监督与推理 |
| --- | --- | --- |
| 自回归 | 坐标按毫米分箱为离散 token，逐时刻生成 | 只在答案段计 CE，贪心解码，遮挡点不予补全 |
| Flow-matching | DiT 共 36 个 block，与 LLM 层一一对应。自注意力作用于 $(N,H+F,3)$ 的轨迹 token，cross-attention 取对应层的 LLM 隐状态，点轴与时间轴各一套 RoPE | 推理取 10 步 Euler |

训练分两阶段拉长预测跨度：Stage 1 取 $N=8$ 点、$F=8$ 帧（15 fps，64 个目标）、$H=3$，训练 40K 步；Stage 2 将预测跨度提到 32 帧，再训 10K 步，分别得到 $H=3$ 与 $H=1$ 两个变体。

| 训练项 | 取值 |
| --- | --- |
| 优化器 | AdamW（β=0.9/0.95），weight decay 为 0.1 |
| 学习率调度 | warmup 1K 步后 cosine 衰减至峰值的 0.1 |
| batch | 单卡 16，全局 256；梯度裁剪 1.0 |
| 硬件与并行 | 16×H100，采用 FSDP2 |
| 采样权重 | 各来源按 clip 数的平方根加权 |

MolmoMotion-1M 含 1.16M 源视频、约 1M 带运动 clip，736 个动作动词、5,692 个物体；每 clip 查询点中位 88 个，训练只取 8 个。来源构成见下表：

| 来源 | clip 数 | 来源 | clip 数 |
| --- | --- | --- | --- |
| Xperience | ~500K | DROID | ~27K |
| MolmoSpaces | ~185K | HD-EPIC | ~21K |
| EgoDex | ~160K | YT-VIS | ~2K |
| Stereo4D | ~70K | | |

标注流水线分四段：文本定位、掩码与采样、跨帧几何化、切分。几何化输出世界坐标系下的米制点轨迹，模型预测的则是相机锚定参考系下相对 anchor 点的偏移。

<p align="center">
  <img src="assets/Molmo/molmo_motion_pipeline.svg" alt="molmo motion pipeline" width="920">
</p>

Molmo 在数据构造中只作标注工具：2D 定位用 MolmoPoint，clip 的一句话视觉描述由 Molmo2-8B 生成。下游策略 MolmoBot 以 MolmoMotion 自回归版初始化，底座为 Molmo2-4B 加 ActionExpert（36 个 cross-attention block，动作维为 7 关节加 1 夹爪，horizon 16），在 MolmoSpaces 上按 lift、preplace、place、retreat 四阶段、以 20K episode 训练 100K 步。

> 遗留局限：训练只用 8 个查询点，而标注每 clip 有 60–100 个点，稠密查询需多次前向。视频源覆盖第一人称与仿真，第三视角真实操作场景主要由 DROID 的 27K clip 承担。

**RoboTrack：无 Molmo 主干。** RoboTrack 的点跟踪模型以 AllTracker（17M）与 CoWTracker（约 1B）为底座，不含 Molmo 的 encoder、connector 或 LLM，输入输出为 TAP 格式的 2D 像素坐标与可见性，无文本与三维量。它与 Molmo 生态的交集在数据：

| 项 | 内容 |
| --- | --- |
| 训练集 RoboTrack-15M | MolmoSpaces 与 ProcTHOR 场景经 MuJoCo 渲染，含 300 个 house、1,500 个 episode、3,000 段视频，每段 5,000 条 track，共 15M；平均 70 帧、624×352、15 fps，track 只在可动物体与机械臂上采集 |
| 评测集 RoboTrack-Bench | 307 段 clip，其中 48 段取自 MolmoAct2 的数据 |

## 参考文献

- Deitke et al. *Molmo and PixMo: Open Weights and Open Data for State-of-the-Art Vision-Language Models.* 2024. [arXiv:2409.17146](https://arxiv.org/abs/2409.17146)
- Lee et al. *MolmoAct: Action Reasoning Models that can Reason in Space.* 2025. [arXiv:2508.07917](https://arxiv.org/abs/2508.07917)
- Clark et al. *Molmo2: Open Weights and Data for Vision-Language Models with Video Understanding and Grounding.* CVPR 2026. [arXiv:2601.10611](https://arxiv.org/abs/2601.10611)；Ai2 blog，2025-12-11. [allenai.org/blog/molmo2](https://allenai.org/blog/molmo2)
- Fang et al. *MolmoAct2: Action Reasoning Models for Real-world Deployment.* 2026. [arXiv:2605.02881](https://arxiv.org/abs/2605.02881)
- Clark et al. *MolmoPoint: Better Pointing for VLMs with Grounding Tokens.* ECCV 2026. [arXiv:2603.28069](https://arxiv.org/abs/2603.28069)；blog，2026-03-18. [allenai.org/blog/molmopoint](https://allenai.org/blog/molmopoint)
- Gupta et al. *MolmoWeb: Open Visual Web Agent and Open Data for the Open Web.* 2026. [arXiv:2604.08516](https://arxiv.org/abs/2604.08516)；blog，2026-03-24. [allenai.org/blog/molmoweb](https://allenai.org/blog/molmoweb)
- Sushko et al. *MolmoWeb2: Advancing Open Visual Web Agents with Reinforcement Learning.* 2026. [allenai.org/papers/molmoweb2](https://allenai.org/papers/molmoweb2)；blog，2026-12-02. [huggingface.co/blog/allenai/molmoweb2](https://huggingface.co/blog/allenai/molmoweb2)
- Ai2. *MolmoMotion* technical report. 2026. [arXiv:2606.18558](https://arxiv.org/abs/2606.18558)；blog，2026-06-17. [huggingface.co/blog/allenai/molmomotion](https://huggingface.co/blog/allenai/molmomotion)
- Ai2. *RoboTrack* technical report. 2026. [arXiv:2611.35306](https://arxiv.org/abs/2611.35306)；blog，2026-11-23. [huggingface.co/blog/allenai/robotrack](https://huggingface.co/blog/allenai/robotrack)
- Ai2. *Molmo 3: Bringing 3D Understanding and Grounding to an Open Vision-Language Model.* Technical report，2026. [allenai.org/papers/molmo3](https://allenai.org/papers/molmo3)；blog，2026-12-03. [huggingface.co/blog/allenai/molmo3](https://huggingface.co/blog/allenai/molmo3)；代码 [processing_molmo3.py](https://huggingface.co/allenai/Molmo3-8B)
- Molmo 配置与模型卡：[Molmo-7B-D-0924 preprocessor_config.json](https://huggingface.co/allenai/Molmo-7B-D-0924/blob/main/preprocessor_config.json)、[Molmo2-8B preprocessor_config.json](https://huggingface.co/allenai/Molmo2-8B/blob/main/preprocessor_config.json)、[Molmo2-8B](https://huggingface.co/allenai/Molmo2-8B)、[Molmo2-O-7B](https://huggingface.co/allenai/Molmo2-O-7B)
