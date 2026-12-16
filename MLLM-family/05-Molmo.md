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
latest: Molmo 3
encoder:
  - CLIP ViT-L/14-336
  - SigLIP2-SO400M-384
connector:
  - Attention Pooling
  - MLP
backbone:
  - OLMoE
  - OLMo
  - Qwen2
  - Qwen3
  - OLMo 3
fusion: Token Concatenation
posenc:
  - 1D RoPE（LLM）
  - 3D Sinusoidal（Vision）
resolution:
  - Overlapping Crops
tokens_1024: 725
posttrain:
  - SFT
  - Long-context SFT
status: draft
updated: 2026-12-15
note: 高亮表示该版本重点引入或改进的内容，— 表示未重点涉及或缺少明确依据。

---
# Molmo 系列技术演进

[[#1 模型架构|模型架构]] · [[#2 训练范式|训练范式]] · [[#3 数据工程|数据工程]] · [[#4 核心能力|核心能力]] · [[#5 派生模型|派生模型]] · [[#参考文献|文献]]

> [!summary] TL;DR
> Molmo 采用 **ViT + 注意力池化连接器 + LLM** 的架构，通过重叠切片保留图像细节，利用 **PixMo 的图像描述与点标注**建立文字与图像位置的对应关系。此后演进的主线是**如何从单图中的点定位扩展到跨帧跟踪与三维空间理解**。Molmo 将点坐标写成文本，Molmo 2 加入帧号和对象 ID，将不同帧中属于同一目标的点连成轨迹。Molmo 3 沿用 MolmoPoint 的三级定位方法，逐级缩小候选区域，并以点为锚点预测分割掩码、深度和三维框。训练也从单图描述与多任务微调扩展到多图与视频联合训练，进一步引入多视角对应和三维几何监督。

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

> [!abstract] 模型架构的主线
> **跨模态连接器**：拼接 ViT 两层特征，在局部窗口内做注意力池化，再映射到语言模型的嵌入空间。
> **视觉 token 分配**：单图保留全局图和局部切片，视频每帧只编码一张图，并扩大池化窗口。
> **位置编码**：行末标记保留网格结构，文本时间戳标明帧间间隔，Molmo 3 进一步在池化前加入三维位置编码。
> **目标定位**：文本坐标 → 带对象 ID 的点轨迹 → 分层定位与几何属性预测。

Molmo 系列沿用**视觉编码器 → 连接器 → 语言模型**的串行结构。

| 模型 | 视觉编码器 | 连接器 | 语言模型 |
| --- | --- | --- | --- |
| Molmo | CLIP ViT-L/14-336 | 2×2 注意力池化 + MLP | OLMoE-1B-7B｜OLMo-7B-1024-preview<br>Qwen2-7B｜72B |
| Molmo 2 | ==SigLIP2-SO400M-384== | 图像 2×2，==视频帧 3×3== | ==Qwen3-4B｜8B、OLMo 3-7B== |
| Molmo 3 | SigLIP2-SO400M-384<br>==可选深度图输入== | 图像 2×2，视频帧 3×3<br>SwiGLU MLP | ==Qwen3-4B-Instruct-2507==<br>Qwen3-8B（经过后训练） |

### 1.1 跨模态连接器

**局部注意力池化。** 设 $X_c$ 为第 $c$ 个池化窗口内的 patch 特征集合，由 ViT 倒数第三层与倒数第十层按通道维拼接得到。以窗口均值 $\bar{\mathbf{x}}_c$ 作为查询向量，窗口内各个 patch 作为键和值。MLP 将池化结果投影到语言模型的词嵌入空间，得到视觉 token $\mathbf{z}_c$。
$$
\mathbf{z}_{c}=\mathrm{MLP}\Big(\mathrm{MHA}\big(\bar{\mathbf{x}}_{c},\,X_{c},\,X_{c}\big)\Big)
$$

**图像与视频共享连接器。** Molmo 2 将特征提取层改为倒数第三层和倒数第九层。图像沿用 2×2 窗口，每个视觉 token 汇集 4 个 patch 的信息。视频将窗口扩大到 3×3，每个 token 汇集 9 个 patch 的信息。两种输入共用池化和投影参数。Molmo 3 沿用这一设计，池化特征为 2,304 维，4B 和 8B 版本的投影层分别有 55M 和 87M 参数。

### 1.2 视觉 token 的分配

#### 1.2.1 全局图与重叠切片

> [!question] 把整张图缩小到 336×336，文档里的小字还能看清吗？

**重叠切片。** Molmo 的预处理生成一张 336² 全局图与至多 12 个高分辨率切片。网格 $i \times j$ 按输入长宽比在候选集 $\{(i,j): ij \le K\}$ 内选取，相邻切片每侧重叠 4 个 patch（56 像素）。重叠区的 patch 特征不送入 LLM，非重叠部分拼成完整的高分辨率网格。非方形图像补黑边，长宽比由 padding 与行列数共同表达。

<p align="center">
  <img src="assets/Molmo/molmo_crops.svg" alt="molmo crops" width="800">
</p>

#### 1.2.2 单图与视频的预算分配

**视频采样。** Molmo 2 的高分辨率切片改为 378²，训练至多 8 个，推理放宽至 24 个。视频按 2 fps 采样，每帧为单张切片，训练上限 128 帧、长上下文阶段 384 帧；超出上限时均匀采样，且始终保留最后一帧。视频帧不附加全局图，以控制长视频的 token 总量。

**视觉 token 计数。** 设全局图占 $N_{\text{global}}$ 个 token，局部切片拼接并重采样后的网格有 $h$ 行、$w$ 列 patch。按 2×2 窗口池化时，行列数分别减半并向上取整。
$$
N_{\text{vis}} = N_{\text{global}} + \left\lceil \frac{h}{2} \right\rceil \left\lceil \frac{w}{2} \right\rceil
$$

视频每帧只有一个 27×27 的 patch 网格，按 3×3 窗口池化后得到 9×9，即每帧 81 个视觉 token。

| 指标                      | Molmo                        | Molmo 2    | Molmo 3                                  |
| ----------------------- | ---------------------------- | ---------- | ---------------------------------------- |
| 切片尺寸与 patch 网格          | 336²，24×24                   | 378²，27×27 | 378²，27×27                               |
| 单张完整切片的 token 数         | 144                          | 196        | 196                                      |
| 全局图 token               | 144                          | 196        | 196                                      |
| 视频帧池化与每帧 token          | 无视频输入                        | 3×3，81     | 3×3，81                                   |
| max_crops（训练 / 推理）      | 12 / 12（36 crop 仅见于高分辨率微调变体） | 8 / 24     | 8 / 24                                   |
| 1024² 输入选中的网格与 视觉 token | 3×3，928                      | 2×2，725    | 2×2，725（默认 8 crop）；4×4，1,960（推理 24 crop） |

以 Molmo 3 的 1,024×1,024 输入为例，Hugging Face 预处理器默认设置 `max_crops=8`，实际选中 2×2 的切片网格。全局图占 196 个 token，局部网格占 23×23 个，合计 **725 个视觉 token**。将切片上限提高到 24 后，同一张图选中 4×4 网格，合计 1,960 个。

> [!warning] 切片上限与定位精度
> 切片达到上限后，继续增大原图需要整体缩小图像。训练和推理使用不同的切片数也会影响点定位。Molmo 在计数评测中固定使用 12 张切片，另有使用 36 张切片进行高分辨率微调的版本。

### 1.3 位置编码与时空建模

#### 1.3.1 行末标记与时间戳

**网格展平。** 语言模型对文本和视觉 token 统一使用一维 RoPE。Molmo 先放全局图，再按行展开局部网格，两段各有起止标记。每行末尾插入一个 column token，相邻标记之间的视觉 token 数给出该行宽度。

| 项目 | Molmo | Molmo 2 | Molmo 3 |
| --- | --- | --- | --- |
| 行末标记 | column token | column token（仅多切片） | column token（仅多切片） |
| 图像边界 | 全局图与局部图分段标记 | 分段标记，全局图单设起始标记 | 分段标记，全局图单设起始标记 |
| 视频帧边界 | — | 专用帧标记 | 专用帧标记 |
| 时间信息 | — | 帧间文本时间戳、字幕时间戳 | 帧间文本时间戳、字幕时间戳 |
| 多图区分 | — | 图像编号 | 图像编号 |
| 三维位置编码 | — | — | ==三维正弦编码== |
| 注意力 | 全序列因果 | 视觉双向，文本因果 | ==图内或帧内双向==，其余因果 |

**帧间注意力。** Molmo 2 允许不同帧的视觉 token 双向交互。Molmo 3 将双向注意力限制在同一张图或同一帧内。后面的帧可以读取前面的帧，前面的帧无法读取未来帧。

#### 1.3.2 三维位置编码与深度输入

**跨切片的位置对齐。** Molmo 3 用 $(t,h,w)$ 标记每个 patch 的位置。$t$ 区分全局图（0）和高分辨率切片（1），$h$ 和 $w$ 表示行、列。相邻切片的重叠区域共用同一套坐标。模型将三轴的正弦编码拼接并投影到视觉特征维度，在池化前加到 ViT 特征上（附录 B.5）。

**可选的深度图输入。** Molmo 3 将 0.1–250 米的深度按对数间隔划分为 255 档。每个像素同时记录深度档位和有效标记，模型将同一 patch 内的这些信息一起投影到视觉特征维度。训练时，点深度预测任务用真实深度作为监督信号，图像描述任务则可以把深度图作为输入，避免模型过度依赖深度通道。

### 1.4 目标定位与三维输出

| 模型 | 点的位置如何表示 | 如何关联目标 | 典型任务 |
| --- | --- | --- | --- |
| Molmo | 0–100 的文本坐标 | 按空间顺序编号 | 逐点计数、解释性点选 |
| Molmo 2 | 0–1000 的文本坐标 | ==图像编号或帧号 + 对象 ID== | 多图定位、视频跟踪 |
| Molmo 3 | ==区域、子区域、格内位置三级选择== | 以点为锚点，关联掩码或几何属性 | 分割、深度估计、三维框 |

#### 1.4.1 文本坐标与对象 ID

Molmo 先逐个标出目标，再以点数作为计数答案。数据集包含目标不存在的样本与以点作解释的问答。Molmo 2 的对象 ID 使同一目标的连续点构成 track，跨遮挡与重新出现时保持同一 ID；辅助任务包括预测目标出现的首末帧，以及由给定查询点续接轨迹。

<p align="center">
  <img src="assets/Molmo/molmo_pointing.svg" alt="molmo pointing" width="800">
</p>

> [!question] 如果两个目标只相隔几个像素，模型如何直接在视觉特征上选点？

#### 1.4.2 三级点定位

**逐级缩小候选区域。** MolmoPoint 用 `<PATCH><SUBPATCH><LOCATION>` 三个特殊 token 表示一个点。Molmo 3 沿用这一设计。第 $\ell$ 级将对应 token 的隐状态线性投影为查询向量 $\mathbf{q}_\ell$，与各候选位置的键向量 $\mathbf{k}^{(\ell)}_i$ 做点积，选出得分最高的位置。
$$
\hat{i}_{\ell}=\arg\max_{i\in\mathcal{C}_{\ell}(\hat{i}_{\ell-1})}
\mathbf{q}_{\ell}^{\top}\mathbf{k}_{i}^{(\ell)}
$$
第一级在全部视觉 token 中选择区域。后两级的候选集 $\mathcal{C}_{\ell}$ 只包含上一级选中区域内的位置。训练时，各级定位的交叉熵损失加到对应特殊 token 的损失上。

<p align="center">
  <img src="assets/Molmo/molmo_pointing_head.svg" alt="molmo pointing head" width="812">
</p>


以 Molmo 3 为例，模型先选一个覆盖 28×28 像素的视觉 token，再从中选一个 14×14 像素的 ViT patch，最后在 4×4 网格内选定位置。MolmoPoint 的最后一级使用 3×3 网格，Molmo 3 将每格宽度从约 4.7 像素缩小到 3.5 像素。

patch query 旋转至上一个 `<PATCH>` 的位置，以约束点的输出顺序并抑制重复指向。patch 级候选集另含一个分数恒为 0 的 stop 类，选中即结束点列表；subpatch 与 location 级无 stop 类。输入中的点以同一组 token 表示，并由 point-to-point 回显任务训练。

#### 1.4.3 分割与几何属性

**从点到区域。** 给定文本描述，Molmo 3 先选中目标内部的一个 patch 作为锚点，再用 `<SEG_MASK>` 对各位置打分。分割头合并三级定位得分，利用相邻位置的图像特征细化边界。

**从点到三维空间。** 对同一个点，模型可以输出米制深度、表面法向或运动方向。预测三维框时，模型还要定位三维中心在图像上的投影，再给出中心深度、物体尺寸和旋转。

**目标是否存在？** Molmo 3 只在生成第一个点或锚点时计算目标存在的置信度 $p=1-P(\text{stop})$。高于阈值时，模型至少输出一个结果。低于阈值时，模型停止生成，返回无匹配。默认阈值为 0.50，可按需调整（附录 B.7）。

---
> [!tip] 模型架构设计启示
> - **计算视觉序列长度**：重叠切片共享部分像素，计数时要先确定拼接后网格的大小，再将行列数分别除以窗口边长并向上取整。
> - **区分两种位置**：三维位置编码中的 $t$ 可以标记全局图和局部切片。目标离相机多远则需要深度信息。
> - **保留定位依据**：三级定位先选池化后的区域，再回到更细的 patch 和网格，便于检查误差出在哪一级。

## 2 训练范式

> [!abstract] 训练范式的主线
> **预训练**：图像描述 → 加入点定位与纯文本 → 加入深度、法向与相机内参
> **后训练**：单图多任务微调 → 多图与视频联合微调、长上下文微调 → 二维与三维任务联合训练

| 模型 | Pre-training | Post-training |
| --- | --- | --- |
| Molmo | PixMo-Cap 图像描述 | 单图多任务 SFT（问答、点定位与计数） |
| Molmo 2 | 图像描述、==点定位==与纯文本 | 单图、多图与视频联合 SFT → ==长上下文 SFT== |
| Molmo 3 | 图像描述、点定位与==几何监督== | ==二维与三维任务联合训练==，覆盖单图、多图与视频 |


### 2.1 Pre-training

#### 2.1.1 视觉语言对齐

**分组学习率。** 三代模型从预训练开始就联合更新视觉编码器、连接器和语言模型。初代 Molmo 将连接器的学习率设为语言模型的 10 倍。Molmo 2 将语言模型的学习率提高到与连接器相同，视觉编码器仍保持较小的更新幅度。Molmo 3 第一阶段恢复了较低的语言模型学习率。

**Molmo：训练目标与 dropout 范围。** 训练目标是生成 caption 或某条原始口述转写，90% 的样本附带长度提示，模型由此学会按提示控制输出长度。dropout 只施加于文本 token，图像与 connector 不施加，促使模型依赖编码后的图像而非语言先验。

**Molmo：多标注打包。** 同一图像的多个标注编码进一条序列，以 attention mask 相互隔离，图像只编码一次。处理图像数减少约 2/3，训练时间缩短一半以上，序列长度增加约 25%。

#### 2.1.2 点定位与几何监督

**点定位前移。** Molmo 2 将点定位从监督微调提前到预训练，图像描述、点定位和纯文本的采样比例分别为 60%、30% 和 10%。纯文本取 Tulu 的 SFT 数据，过滤非英文与代码，用以保持语言能力。

**Molmo 3：图像阶段并入几何任务。** 共 12.9M 样本。Stage 1 每图至多 8 crop，合成 GUI pointing 数据用 16 crop。训练只冻结输入 embedding 中原有的 151,936 行，新增特殊 token 的嵌入保持可训练。4B 的输入输出嵌入共享，原词表的输出层随之不更新。

### 2.2 Post-training

#### 2.2.1 多任务监督微调（SFT）

**Molmo：混合 SFT。** 训练序列长度为 2,304，训练数据为 PixMo 七套与 16 个学术数据集。采样率与数据集规模的平方根成正比；PlotQA、FigureQA、DVQA、PixMo-Clocks 等大规模合成数据被手动降权，pointing 收敛较慢则上调权重。学术数据集以 style tag 区分答案风格（如 `vqa2:`），简短、格式化的答案只在该数据集对应的请求下出现，不影响面向用户的回答风格。

**Molmo 2 的联合微调。** 训练按七类任务分配采样比例，类别内按数据集规模的平方根采样，再调整大型合成数据的权重。含点标注的图像有 30% 将切片上限从 8 提高到 24，让模型在训练时接触更高分辨率的输入。

> [!question] 一道选择题只需输出一个 token，一段视频描述可能长达数千个 token。怎样避免长答案主导训练？

**按答案长度加权。** 为减小长答案对训练损失的影响，Molmo 2 对视频描述和点定位分别使用固定权重。其他任务中，每个 token 的损失权重与答案长度的平方根成反比。例如，答案长度增加到原来的 4 倍，每个 token 的权重就减半。

**样本打包与消息树。** 短样本实时打包为定长序列。同一图像或视频的多个标注编码为 message tree，视觉输入作根消息，各标注作分支，以自定义 attention mask 阻断分支间注意力。样本平均含 4 条标注，16,384 长度的序列可容纳 3.8 个样本，训练效率提升约 15 倍。

#### 2.2.2 长上下文监督微调

Molmo 2 用额外 2,000 步将序列长度从 16,384 扩展到 36,864，视频帧上限从 128 提高到 384。数据配比沿用联合微调阶段的设置。语言模型通过 Ulysses 注意力在 8 张 GPU 上并行处理长序列，视觉编码和池化也在组内分摊。

#### 2.2.3 二维与三维联合训练

**Molmo 3 的数据混合。** 联合训练的序列长度为 16,384，保留了 Molmo 2 的多图与视频任务，同时回放第一阶段的图像样本，加入多视角对应、三维检测和空间问答。一般视频最多输入 128 帧，三维检测与空间问答最多输入 32 帧。

**缺失的三维标注如何处理？** Molmo 3 为只有二维标注的样本填入三维占位值，另将 10% 的点定位与跟踪答案复制为三维格式。随机填入的三维字段不参与损失计算。这样，二维样本仍能监督点的位置，深度等属性则由带几何标注的样本监督。

---
> [!tip] 训练范式启示
> - **安排监督任务**：Molmo 2 将点定位提前到预训练阶段，进入视频微调时，模型已经学过如何在单图上选点。
> - **控制任务权重**：采样率决定模型读到某类样本的频率，答案长度和逐 token 权重共同影响这类样本对损失的贡献。

## 3 数据工程

> [!abstract] 数据工程的主线
> **标注单位**：整图描述与单点 → 视频片段与跨帧轨迹 → 多视角对应点与几何属性。
> **质量控制**：人工口述与点击 → 轨迹改写与掩码转换 → 跨视角几何一致性校验。

| 模型 | 数据规模 | 数据构成 | 关键数据工程方法 |
| --- | --- | --- | --- |
| Molmo | PixMo-Cap 覆盖 712K 张图像，含 1.3M 条转写 | PixMo 七个数据集与 16 个学术数据集 | ==口述图像细节、逐个点击目标==，从描述派生问答 |
| Molmo 2 | 视频描述覆盖 104K 个视频、431K 个片段 | 新增九个视频与多图数据集 | ==按帧标点、关联对象 ID==，结合字幕构造问答 |
| Molmo 3 | 第一阶段 12.9M 个样本，第二阶段 22.32M 个不重复样本 | 新增 11 个数据集，覆盖几何、具身推理与 OCR 等任务 | ==逐点验证深度与多视角对应关系==，复用开放数据 |

**单图描述与计数。** PixMo-Cap 把标注员对整张图的口述转成文字，PixMo-CapQA 再从描述中构造问答。PixMo-Points 保留每个对象的位置。同样是回答“有几辆车”，点标注还能用来检查漏数或重复计数。

**视频轨迹。** Molmo 2 的 AcademicVideoTrack 以 SAM-2 将 11 个 bbox 跟踪集转为点轨迹；Molmo 2 的全部数据未经闭源 VLM 生成或蒸馏。

**点级几何校验。** Molmo 3 从 RGB-D、激光雷达、立体视频、机器人和仿真等 30 多个来源提取候选点，再检查局部深度、已标定的多视角观测和独立估计器的结果是否一致，只保留通过校验的点。

---
> [!tip] 数据工程启示
> - **沿用已有标注**：图像描述可以派生问答，点标注可以派生计数。跨帧跟踪还需要额外标明哪些点属于同一对象。
> - **分清统计单位**：Molmo 3 第二阶段从 22.32M 个不重复样本中抽样 40.49M 次。同一图像还可以对应多条标注，这些数量不能直接相加。

## 4 核心能力

> [!abstract] 能力演进的主线
> **目标定位**：单图点选与计数 → 视频跟踪与跨遮挡识别 → 多视角对应、分割与三维定位。
> **推理与交互**：图像问答与界面操作 → 用点标明推理依据 → 空间与具身问答。

| 模型 | 细粒度感知 | 多图与视频理解 | 空间理解与定位 | 推理与交互 |
| --- | --- | --- | --- | --- |
| Molmo | 详细描述、文档与图表问答、钟表读数 | — | ==逐点计数、用点解释答案== | AndroidControl 界面操作 |
| Molmo 2 | 文字密集图像问答 | ==2–5 张图像、视频问答==，长上下文阶段最多 384 帧 | ==视频点定位、跨遮挡跟踪== | 用点标明推理依据 |
| Molmo 3 | ==点深度、表面法向、相机视场角== | 128 帧视频，==多视角对应与可见性判断== | ==文本指引分割、三维框、可供性点与运动方向== | 空间与具身问答 |

---
> [!warning] 能力边界
> - **点定位**：Molmo 3 的存在置信度只在生成第一个点或锚点时计算。通过阈值说明模型认为存在匹配目标，后续各点的准确性仍需单独检查。
> - **视频理解**：Molmo 2 的 384 帧来自单独的长上下文阶段。Molmo 3 联合训练的上限为 128 帧，比较跟踪能力时需要同时看采样间隔和覆盖时长。

## 5 派生模型

> [!abstract] 派生模型的技术主线
> **机器人控制**：指出目标位置 → 估计深度与规划夹爪路径 → 生成连续动作
> **网页智能体**：定位界面元素 → 根据截图执行操作 → 通过多轮交互优化策略
> **三维运动预测**：跟踪二维点 → 恢复米制三维轨迹 → 预测动作发生后各点的位置

<p align="center">
  <img src="assets/Molmo/molmo_lineage.svg" alt="molmo lineage" width="880">
</p>

### 5.1 视觉语言动作模型（VLA）

> [!question] MolmoAct 如何让用户修改夹爪路径？MolmoAct2 又如何直接生成连续动作？

<p align="center">
  <img src="assets/Molmo/molmo_act_paths.svg" alt="MolmoAct 的可编辑轨迹与 MolmoAct2 的离散预训练、连续执行路径" width="900">
</p>

**MolmoAct 的显式空间推理。** 给定图像 $I$ 和指令 $T$，模型先预测场景深度 $d$，再规划夹爪的二维轨迹 $\tau$，最后结合深度与轨迹生成低层动作 $a$。
$$
p(d,\tau,a\mid I,T)
= p(d\mid I,T)\,
p(\tau\mid I,T,d)\,
p(a\mid I,T,d,\tau)
$$

训练时，Depth Anything V2 估计示范图像的深度，VQ-VAE 将深度图编码为离散 token。Molmo 逐帧定位夹爪，生成轨迹标注。同一段示范既能训练模型预测轨迹，也能把轨迹画在输入图像上，训练模型沿指定路径执行动作。因此，用户修改折线后可以让模型重新生成动作。

**MolmoAct2 的连续动作生成。** 预训练时，FAST 分词器利用相邻时刻动作的相关性，对一秒内的动作序列做频域变换、量化和压缩，让语言模型学习离散动作序列。执行时，流匹配动作专家通过交叉注意力读取视觉语言主干各层的特征，从噪声出发联合生成一段连续动作，无须逐时刻、逐关节解码。

| 设计维度 | MolmoAct | MolmoAct2 |
| --- | --- | --- |
| 空间表示 | 显式深度与夹爪轨迹 | 默认省去显式轨迹，Think 变体预测深度 |
| 动作编码 | 每维离散为 256 档 | ==FAST 压缩整段动作== |
| 动作生成 | 自回归预测离散值 | ==流匹配专家生成连续动作== |
| 训练目标 | 自回归预测 | 离散预训练 → 语言建模与流匹配联合优化 |
| 轨迹编辑 | 可指定二维路径 | 默认路径不支持 |

**联合训练与梯度隔离。** MolmoAct2 在具身推理底座 Molmo2-ER 上联合优化离散动作预测与流匹配。为减少连续控制训练对视觉语言能力的影响，后训练时只让流匹配损失更新动作专家。适配具体机型时再解除梯度隔离，联合更新主干与专家。

> [!warning] 显式深度的计算开销
> 初代每一步都重新生成全部深度 token。MolmoAct2-Think 只更新帧间变化较大区域的深度，能复用多少缓存取决于画面变化范围。

### 5.2 网页智能体（Web Agent）

> [!question] 网页的无障碍树能提供按钮名称和元素角色，如何利用这些信息训练一个只靠截图定位控件的智能体？

<p align="center">
  <img src="assets/Molmo/molmo_web_training.svg" alt="无障碍树操作与截图配对生成示范，MolmoWeb 和 MolmoWeb 2 分别训练" width="900">
</p>

**基于截图的视觉交互。** MolmoWeb 根据任务指令、当前视口截图和操作历史确定目标位置。浏览器执行操作后返回新截图，模型再根据页面变化选择下一步。MolmoWeb 2 将底座从 Molmo 2 换为 Qwen3.5，沿用了初代构造视觉示范的方法。

**操作轨迹的构造。** MolmoWebMix 将人工示范与合成轨迹混合。生成合成轨迹时，文本智能体依据无障碍树中的元素名称和角色执行操作，再将成功轨迹的每一步与操作前的截图配对。复杂任务由规划器拆分子目标，执行器操作页面，验证器根据截图检查进度。MolmoWebMix 2 还让视觉教师模型重试原教师未能完成的任务，补充初代成功示范中缺少的困难样本。

| 模型 | 训练数据 | 监督微调 | 强化学习 |
| --- | --- | --- | --- |
| MolmoWeb | 人工示范、无障碍树智能体合成轨迹 | 单阶段行为克隆 | — |
| MolmoWeb 2 | 重筛初代轨迹，==重试困难任务、补充跨站任务== | 操作与感知混训 → 困难任务、跨站任务与安全响应 | ==在线异步 GRPO== |

**从行为克隆到在线强化学习。** 一旦某一步偏离示范，模型可能进入训练轨迹未覆盖的页面状态，后续错误也会累积。MolmoWeb 2 在真实网站上多次尝试同一任务，以最终成败为整条轨迹赋予奖励，再用 GRPO 比较组内不同路径的表现。网页响应速度不一，采样与训练异步进行。采集轨迹的策略可能落后于当前策略，因此训练时用截断重要性采样校正偏差，并限制单条样本对更新的影响。

> [!warning] 评测与复现
> 两代训练均未覆盖需要登录或金融交易的任务。在线网站的内容和布局会变化，MolmoWeb 2 又依赖闭源模型判定任务成败。复现实验时，即使任务描述相同，页面状态和奖励也可能发生变化。

### 5.3 三维运动预测（MolmoMotion）

> [!question] 如何从二维跟踪数据中分离相机运动，得到预测物体未来位置所需的三维监督信号？

| 维度 | Molmo 2 | MolmoMotion |
| --- | --- | --- |
| 任务 | 跟踪目标 | ==预测未来运动== |
| 输入 | 已观测视频与文本查询 | 历史画面、动作描述与查询点 |
| 时间范围 | 已观测帧 | 未来帧 |
| 输出 | 图像平面上的二维坐标与对象 ID | ==以米为单位的三维相对位移== |

**三维运动表示。** MolmoMotion 在参考帧的特征图上做双线性插值，为每个查询点提取一个视觉 token。模型以参考帧相机确定坐标轴方向，以第一个查询点在参考时刻的位置为原点，预测各点的米制偏移 $\delta_t^n=p_t^n-p_{t_0}^1$。所有点共用一个原点，既能描述物体的整体移动，也保留了各点之间的相对位置。

**未来轨迹的生成。** 两种解码器共享视觉语言主干，分别按时间顺序预测坐标或联合生成整段轨迹。训练先用 3 帧历史画面预测未来 8 帧，再将预测跨度扩展到 32 帧。公开版本均采用自回归解码，下游模型 MolmoBot 在此基础上接入动作专家，进一步预测关节与夹爪的控制量。

| 解码方式 | 轨迹表示 | 生成过程 |
| --- | --- | --- |
| 自回归 | 将三维坐标按毫米离散化为 token | 按时间顺序贪心解码，遮挡点不补全 |
| 流匹配 | 将整段连续轨迹表示为一组 token，分别编码点编号和时间 | DiT 通过交叉注意力读取主干对应层的特征，用 10 步欧拉法联合更新轨迹 |

<p align="center">
  <img src="assets/Molmo/molmo_motion_pipeline.svg" alt="从视频描述和二维跟踪生成三维运动轨迹" width="920">
</p>

**三维监督信号的构造。** AllTracker 给出二维轨迹和可见性，ViPE 估计深度与相机位姿。利用深度和相机内参将像素反投影为三维点，再按每帧的相机位姿把各点变换到统一的世界坐标系。这样，即使相机移动，静止物体上的点也应落在近似固定的位置。按物体运动量重新切分后，MolmoMotion-1M 得到约 100 万个含运动的片段。

> [!warning] 查询密度与场景覆盖
> 每个片段的标注点数中位数为 88，模型每次只预测 8 个点，密集查询需要分批推理。数据主要覆盖第一人称视角和仿真场景，真实第三人称操作视频主要来自 DROID。

---
> [!tip] 派生模型设计启示
> - **按任务选择输出形式**：显式轨迹便于人在执行前修改路径。需要同时生成多个时刻的连续值时，可以让动作专家或轨迹解码器联合建模。
> - **让监督信号对应任务目标**：机器人示范提供动作，深度与相机位姿让二维轨迹具有实际尺度。网页任务还可以利用最终成败，奖励偏离示范但成功完成任务的策略。

---
## 参考文献

- Deitke et al. Molmo and PixMo: Open Weights and Open Data for State-of-the-Art Vision-Language Models. 2024. [arXiv:2409.17146](https://arxiv.org/abs/2409.17146)
- Lee et al. MolmoAct: Action Reasoning Models that can Reason in Space. 2025. [arXiv:2508.07917](https://arxiv.org/abs/2508.07917)
- Clark et al. Molmo2: Open Weights and Data for Vision-Language Models with Video Understanding and Grounding. CVPR 2026. [arXiv:2601.10611](https://arxiv.org/abs/2601.10611)；Ai2 blog，2025-12-11. [allenai.org/blog/molmo2](https://allenai.org/blog/molmo2)
- Fang et al. MolmoAct2: Action Reasoning Models for Real-world Deployment. 2026. [arXiv:2605.02881](https://arxiv.org/abs/2605.02881)
- Clark et al. MolmoPoint: Better Pointing for VLMs with Grounding Tokens. ECCV 2026. [arXiv:2603.28069](https://arxiv.org/abs/2603.28069)；blog，2026-03-18. [allenai.org/blog/molmopoint](https://allenai.org/blog/molmopoint)
- Gupta et al. MolmoWeb: Open Visual Web Agent and Open Data for the Open Web. 2026. [arXiv:2604.08516](https://arxiv.org/abs/2604.08516)；blog，2026-03-24. [allenai.org/blog/molmoweb](https://allenai.org/blog/molmoweb)
- Sushko et al. MolmoWeb2: Advancing Open Visual Web Agents with Reinforcement Learning. 2026. [allenai.org/papers/molmoweb2](https://allenai.org/papers/molmoweb2)；blog，2026-12-02. [huggingface.co/blog/allenai/molmoweb2](https://huggingface.co/blog/allenai/molmoweb2)
- Ai2. MolmoMotion technical report. 2026. [arXiv:2606.18558](https://arxiv.org/abs/2606.18558)；blog，2026-06-17. [huggingface.co/blog/allenai/molmomotion](https://huggingface.co/blog/allenai/molmomotion)
- Ai2. RoboTrack technical report. 2026. [arXiv:2611.35306](https://arxiv.org/abs/2611.35306)；blog，2026-11-23. [huggingface.co/blog/allenai/robotrack](https://huggingface.co/blog/allenai/robotrack)
- Ai2. Molmo 3: Bringing 3D Understanding and Grounding to an Open Vision-Language Model. Technical report，2026. [allenai.org/papers/molmo3](https://allenai.org/papers/molmo3)；blog，2026-12-03. [huggingface.co/blog/allenai/molmo3](https://huggingface.co/blog/allenai/molmo3)；代码 [processing_molmo3.py](https://huggingface.co/allenai/Molmo3-8B)
- Molmo 配置与模型卡：[Molmo-7B-D-0924 preprocessor_config.json](https://huggingface.co/allenai/Molmo-7B-D-0924/blob/main/preprocessor_config.json)、[Molmo2-8B preprocessor_config.json](https://huggingface.co/allenai/Molmo2-8B/blob/main/preprocessor_config.json)、[Molmo2-8B](https://huggingface.co/allenai/Molmo2-8B)、[Molmo2-O-7B](https://huggingface.co/allenai/Molmo2-O-7B)
