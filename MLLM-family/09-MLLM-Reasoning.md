---
tags:
  - mllm/family
  - mllm/reasoning
aliases:
  - 推理技术
  - MM-Reasoning
  - Multimodal Reasoning
  - RLVR
  - Thinking with Images
  - Latent Reasoning
  - 视觉信用分配
family: Reasoning
classes:
  - 模仿式 CoT
  - 视觉中间态外化
  - o1 式长链
  - R1 式结果验证
  - PRM 式过程验证
  - o3 式主动感知
  - 自进化
  - 隐式 latent
  - 视觉归因
org: 多机构（DeepSeek、北大、上海 AI Lab、阿里 Qwen、字节 Seed、智谱、Moonshot 等）
years: 2023–2026
status: draft
updated: 2026-12-14
latest: 视觉归因（HiCCR、ViCARD、VC-OPD、PRFT）与隐式 latent 推理（AnchorSim、LIFE-VLR、QL-VLM），2026-11
space: 文本 token、显式视觉操作、连续隐状态
signal: 教师推理链、可验证奖励、步级评分、模型自身裁判；视觉归因在既定来源内按视觉依赖重分配
compute: 串行长链为主；PRM 用并行采样，主动感知用多轮工具，latent 省去解码
backbone: 沿用 Qwen2.5-VL、Qwen3-VL、InternVL3/3.5 等；本专题不改主干架构
posttrain: CoT SFT → 蒸馏 long CoT → 规则奖励 RLVR（GRPO）→ 自博弈、视觉信用分配、latent 推理；test-time 为 Best-of-N、PRM、SWIRES、多轮工具调用
---
# MLLM 推理技术演进

> [!summary] TL;DR
> 推理技术让模型在给出最终答案之前产生中间计算过程，并对该过程施加训练。记中间产物序列为 $r$，各方法的差别集中在三个维度。一是推理空间，即 $r$ 的取值落在文本 token、显式视觉操作还是连续隐状态。二是监督信号，即训练时评价 $r$ 与 $y$ 的信号来自教师写出的推理链、程序对最终答案的判定、对中间步骤的评分，还是模型自身充当的裁判。三是计算分配，即算力以单次前向、串行长链、并行采样还是多轮工具调用的形态投入。按三者的组合，文献中的方法归入九类，即模仿式 CoT、视觉中间态外化、o1 式长链、R1 式结果验证、PRM 式过程验证、o3 式主动感知、自进化、隐式 latent 与视觉归因。

## 1 定义

推理技术研究模型在给出最终答案之前产生的中间计算过程。记查询为 $x$，输入图像为 $I$，答案为 $y$，中间产物序列为 $r=(r_1,\dots,r_K)$，长度 $K$ 由训练日程或模型决定，各元素可取自文本、视觉操作或连续向量。条件生成写为以 $r$ 为中间变量的边缘化分布
$$p_\theta(y\mid x,I)=\sum_{r}p_\theta(r\mid x,I)\,p_\theta(y\mid x,I,r),$$
当 $r$ 取连续值时求和记为积分。常规 MLLM 的训练目标只含 $y$，直接建模 $p_\theta(y\mid x,I)$，中间计算不显式暴露，也没有对应的训练信号。因此，各类推理技术都做三件事：使 $r$ 显式存在，给出训练它的信号，决定算力投在哪里。三者可独立取值，个别组合存在内在约束，分别对应下文的推理空间、监督信号与计算分配三个维度。

- **推理空间。** 中间产物 $r_k$ 取值所在的空间称推理空间，取值分三类。文本 token 上的中间产物可读、可单独标注，代价是视觉信息每进入一步推理都须先语言化。显式视觉操作指 $r_k$ 含图像区域的坐标、掩膜、重新编码的区域或新绘制的图像，可带回编码阶段之后的新像素，代价是上下文随步数增长。连续隐状态指 $r_k$ 取连续向量且不经解码器还原为可读单元，复用 KV cache 条目的中间态亦属此类，免去解码，代价是中间态不可读。
- **监督信号。** 训练时对 $r$ 与 $y$ 施加的评价函数来源称监督信号。四类来源分别是教师写出的推理链、程序对最终答案的判定 $v(x,I,y)$、对中间步骤的评分 $\mathrm{PRM}(x,I,r_{\le t})$，以及模型自身充当的裁判 $J_\phi$。教师链可读而正确性取决于教师；程序判定精确但覆盖有限；步级评分与自裁判依赖估计，最易扩展也最不可靠。各类方法在其中各取一值。
- **计算分配。** 推理期算力投入的位置与形态称计算分配。单次前向把 $r$ 与 $y$ 放在同一次生成中，不额外投入算力；串行长链把算力投入链长 $\lvert r\rvert$ 的生成；并行采样把算力投入候选数 $N$；多轮工具调用把算力投入交互轮数 $T$，且每轮追加的视觉 token 使上下文随 $T$ 增长。前三者共用同一输出接口，第四者要求动作与观测进入上下文。

三个维度的取值组合对应下表九类典型的推理范式。

| 类 | 核心问题 | 推理空间 | 监督信号 | 计算分配 | 核心技术 |
| --- | --- | --- | --- | --- | --- |
| 模仿式 CoT 推理 | 推理过程不可检查、不受监督 | 文本 token | 教师写出的推理链 | 单次前向，可加阶段级搜索 | Rationale 数据构造、结构化 CoT、阶段级搜索 |
| 视觉中间态外化推理 | 图像只编码一次，细节无法回看 | 文本加 bbox、检索区域、绘图或图像 token | 提示词或弱 SFT；视觉步骤早期由外部程序决定，后期与策略联合训练 | 单次前向为主，外加模块调用或多轮重编码 | 视觉中间态载体、视觉操作触发、Grounded CoT 数据 |
| o1 式长链推理 | 链长由模板固定，不随难度扩展 | 文本 token | 教师写出的推理链，经搜索或蒸馏取得 | 串行 long CoT | Long CoT 数据来源、反思轨迹构造、跨模态迁移 |
| R1 式结果验证推理 | 模仿教师限制能力上限 | 文本 token | 最终答案的程序判定 | 串行 long CoT | 可验证奖励、难度过滤、冷启动、长度控制 |
| PRM 式过程验证推理 | 结果奖励无法定位出错步骤 | 文本 token，按步切分 | 中间步骤的步级评分 | 并行采样后择优 | 步级标签来源、过程奖励用法、并行测试时扩展 |
| o3 式主动感知推理 | 策略倾向跳过视觉操作直接作答 | 文本加显式视觉动作 | 最终答案判定加工具调用塑形项 | 串行，多轮工具调用 | 视觉动作空间、工具调用奖励塑形、动作格式冷启动、交互成本 |
| 自进化推理 | 标注与外部裁判无法随能力扩展 | 文本 token 为主 | 模型自身充当的裁判 | 串行 | 任务自生成、自验证可信度、与 RLVR 交替 |
| 隐式 latent 推理 | 文本 token 空间是推理瓶颈 | 连续隐状态或 KV cache | 显式推理链、RL 或蒸馏，作用于连续状态 | 串行，无解码开销 | Latent 载体与监督、旁路诊断与修正 |
| 视觉归因推理 | 同一奖励无法区分看错与想错 | 文本 token | 同源信号内按视觉依赖度重分配，另加特权信息 | 训练期付出，推理期不变 | 视觉依赖度度量、信用分配粒度、特权信息蒸馏 |

---

## 2 模仿式 CoT 推理

模仿式 CoT 将教师示范或人工标注的推理过程 $r$ 与答案 $y$ 一并作为监督目标。给定问题 $x$ 和图像 $I$，联合生成时的损失为
$$\mathcal{L}_{\text{SFT}}=-\log p_\theta(r,y\mid x,I),$$
由 $p_\theta(r,y\mid x,I)=p_\theta(r\mid x,I)p_\theta(y\mid x,I,r)$ 可见，即使两个样本的答案相同，中间过程也能提供不同的监督。例如，读图题可以先指出对应的图例，再读取数值并计算差值。只有最终差值时，模型很难从标签中区分读错图例和算错差值。该损失只对齐学生的输出分布与教师给出的链：链是否正确取决于教师，学生是否真的沿链作答也没有约束。

**监督数据的构造与筛选。** 分步监督扩大到多源 VQA 时，首先遇到原始数据只有短答案。将其改写成带依据的回答，可以复用已有图文对（MAmmoTH-VL）。同一题能生成多条解释后，筛选还会改变学生接触到的题目分布。只保留教师答对的样本容易偏向简单题；联合考虑答案质量、难度和任务标签，才能控制不同能力所占的训练比例（OmniThoughtVis）。

**推理链的结构形态。** 链的组织问题可归结为切分问题：将步骤下标集划为若干段，切分施加在何处决定各段能否被单独评价。现有做法在三个位置切分：生成过程之间，解释与作答拆成两次推断，中间产物可脱离最终答案单独检查（Multimodal-CoT）；单次序列之内，问题复述、视觉描述、推理和结论以阶段标签划界，各段可解析、可截断（LLaVA-CoT）；训练日程之上，先学习概括解题思路和描述图像，再加入详细推理与作答的监督（LlamaV-o1）。段边界由此同时充当检查、切分与训练的单位。

**阶段边界的推理期利用。** 阶段边界为推理时搜索提供切分点。每一阶段生成多个候选，有候选越过奖励阈值时取前若干进入下一阶段，否则回溯至上一阶段重新生成，回溯次数设有上限（LLaVA-CoT 的 SWIRES）。算力由此投入生成过程中的搜索，与 §6 的事后 Best-of-N 重排序构成两种不同的测试时用法。

**忠实性失效与检验。** 教师把答案写在末尾，学生仍可能过早确定答案，再补写与之相符的解释。检查阶段是否齐全无法判断解释是否依赖图像，需要改变图像中的关键证据，观察答案是否随之改变；这一反事实干预与 §10 估计教师分歧的原理相同。缓解做法是在分步监督中加入注意力约束，鼓励模型在生成解释时持续读取视觉 token（Att-CoT）。注意力分布只说明模型看向何处，要确认解释真正依赖图像，仍需反事实检验。

**编码瓶颈与推理空间转换。** 上述检验都假定链有机会修正误读。若关键细节在首次编码时已经丢失，延长解释、增加阶段或回溯都无法恢复它，而文本链的每一步还要求视觉信息先语言化。§3 因而将视觉操作引入推理过程。

| 工作                                                 | 时间      | 阶段结构                              | 关键设定                                              |
| -------------------------------------------------- | ------- | --------------------------------- | ------------------------------------------------- |
| [Multimodal-CoT](https://arxiv.org/abs/2302.00923) | 2023-02 | 两阶段：先生成 rationale，再据其作答，两段都注入视觉特征 | 中间产物与答案解耦，可单独检查                                   |
| [LLaVA-CoT](https://arxiv.org/abs/2411.10440)      | 2024-11 | 四阶段标签：复述、描述、推理、结论                 | 附带 SWIRES 阶段级回溯搜索                                 |
| [MAmmoTH-VL](https://arxiv.org/abs/2412.05237)     | 2024-12 | 完整回答单序列，无阶段划分                   | 用开放模型把短答案改写为含中间推理过程的回答并筛选，比较过滤前后的训练效果             |
| [LlamaV-o1](https://arxiv.org/abs/2501.06186)      | 2025-01 | 第一阶段学习解题思路摘要与图像描述，第二阶段加入分步推理和最终答案 | 按输出结构逐步增加监督内容，推理时用束搜索比较候选路径                       |
| [OmniThoughtVis](https://arxiv.org/abs/2605.11629) | 2026-05 | 教师分段生成推理链和答案，学生联合学习两段输出           | 按答案质量、难度和任务标签筛选出 180 万条样本，用于蒸馏 2B 至 8B 的 Qwen3-VL |
| [Att-CoT](https://arxiv.org/abs/2606.01558)        | 2026-06 | 先生成推理链，再输出答案，两段联合监督               | 在 CoT-SFT 中加入注意力约束，延缓模型过早确定答案，促使推理过程中持续关注图像 token |

---

## 3 视觉中间态外化推理

**定义。** 视觉中间态外化指模型在推理过程中显式给出区域坐标、重新编码的局部图像或新生成的图示，供后续步骤使用。记第 $k$ 个视觉中间态为 $v_k$，文本与视觉交替的过程可写为
$$r=(r_1,v_1,\dots,r_K,v_K),\qquad y\sim p_\theta(y\mid x,I,r),$$
其中 $r_k$ 为第 $k$ 段文本推理。

**补取细节与构造关系。** 文本链难以处理的视觉信息有两类。第一类在原图中可见，却因缩放而难以辨认，例如图表上的小字号刻度。第二类所需像素已经可见，但待比较的对象相距较远，或需要先作辅助线才能显出几何关系。前者需要重新取样，后者可以通过绘图改变已有证据的呈现方式。

**视觉中间态的来源。** 重新取样时，定位决定了哪些细节能进入下一步。区域可由独立搜索模块检索并写入视觉工作记忆（V\*），也可由模型预测边界框，再由固定程序裁剪、重编码（Visual CoT）。构造关系时，程序可按模型生成的代码绘制辅助图（Visual Sketchpad），模型也可直接生成图像 token（MVoT）。这类图像表达的是模型对当前问题的推演，不能直接当作从原图取得的独立证据。

**从绘图到纠错。** 辅助线画错后，后续推理即使完全遵循图示也可能答错。把标注图送回模型，使下一步能够检查上一步画在何处。进一步把绘图动作作为评分单位，便可区分位置选错和后续计算出错。图表标记可以逐笔打分（SketchVL），多种工具交替使用时还需分别定义评分规则，让模型在后续轮次修正草图（InterSketch）。这里关注的是中间图表示了什么、能否纠正。若研究的是何时值得再取一次观测，同一条轨迹还可从 §7 的主动感知角度分析。

| 工作 | 时间 | 中间态载体 | 区域由谁给出 | 回注方式 | 与策略联合训练 |
| --- | --- | --- | --- | --- | --- |
| [V\*/SEAL](https://arxiv.org/abs/2312.14135) | 2023-12 | 高分辨率区域检索 | 独立搜索模块 | 命中区域写入视觉工作记忆 | 否 |
| [Visual CoT](https://arxiv.org/abs/2403.16999) | 2024-03 | 多轮区域重编码 | 策略输出 bbox | 固定 sampler 裁出区域，下一轮重新编码 | 否 |
| [Visual Sketchpad](https://arxiv.org/abs/2406.09403) | 2024-06 | 代码绘制的辅助图 | 外部代码与视觉专家 | 绘制图像并入上下文 | 否 |
| [MVoT](https://arxiv.org/abs/2501.07542) | 2025-01 | 模型自身生成的图像 token | 策略本身 | image token 直接写入序列 | 是，以 token discrepancy loss 约束 |
| [SketchVL](https://arxiv.org/abs/2601.05688) | 2026-01 | 图表上的辅助标记 | 策略预测绘制位置 | 将标注后的图表送回模型，继续推理 | 是，FinePRM 逐次评价绘图动作，FinePO 据此更新策略 |
| [InterSketch](https://arxiv.org/abs/2605.26520) | 2026-05 | 可迭代修正的草图 | 策略指定绘图操作与参数 | 外部工具执行后将草图插入文本推理链，供下一步检查和修改 | 是，冷启动后按工具调用类型分别计算步级奖励，更新策略 |

---

## 4 o1 式长链推理

**定义。** o1 式长链推理允许模型在给出答案前展开候选解、检验中间结论并回退到较早的步骤。以长链示范做冷启动时，目标与 §2 相同，
$$\mathcal{L}_{\text{SFT}}=-\log p_\theta(r,y\mid x,I),$$
区别在于训练轨迹保留了哪些决策。阶段模板规定先描述、再推导，长链还要示范何时放弃当前假设、回到哪一步以及何时停止。链长 $\lvert r\rvert$ 是这些决策共同产生的结果。评估额外计算的价值时，应关注它能否纠正原先的错误。

**长链如何产生。** 构造数据时，可以先沿多条路径展开，再按局部步骤和整体解答筛选。若只保留成功路径，学生能学到如何解题，却看不到何时需要改道。搜索树保留了分支之间的关系，可据此定位错误并把修正片段编入示范（Mulberry）。另一种分工是将展开推理和判断、归纳候选结果交给不同模型，分别训练探索与取舍能力（Insight-V）。

**长链如何迁移到图像。** 纯文本长链可以向多模态模型示范检验与回溯，Virgo 的实验说明部分行为能够跨模态迁移。若希望示范针对具体图像，还可先将图像转述为文字，让文本推理模型结合问题生成长链。转述决定了教师能接触到哪些事实。若图例与曲线的对应关系在转述时已被写反，教师反复验算也难以发现起点有误。

**蒸馏与自主探索的分工。** 图像转述带来的误差使示范的使用时机尤为重要。少量示范可帮助模型掌握推理格式，随后让模型直接看图采样，并将经验证的解法用于下一轮训练（OpenVLThinker）。但示范也可能把反复犹豫一并传给学生。VLAA-Thinking 的对照实验发现，在其训练设置下，先做长链 SFT 可能削弱后续 RL 的效果。因此，比较冷启动方案时需要在相同生成预算下同时考察初始正确率与后续探索收益。

| 工作 | 时间 | 长链来源 | 说明 |
| --- | --- | --- | --- |
| [Insight-V](https://arxiv.org/abs/2411.14432) | 2024-11 | 渐进式生成多条长链，在不同粒度上评估和筛选 | 推理模型展开长链，摘要模型判断并归纳推理结果，再用迭代 DPO 优化 |
| [QVQ-72B-Preview](https://qwen.ai/blog?id=qvq-72b-preview) | 2024-12 | 未公开 | 以开放权重给出 o1 式形态 |
| [Mulberry](https://arxiv.org/abs/2412.18319) | 2024-12 | 搜索造链（CoMCTS） | 数据构造期搜索，保留错误加修正片段 |
| [Virgo](https://arxiv.org/abs/2501.01904) | 2025-01 | 纯文本 long-thought 数据 | 支持能力驻留 LLM 组件的结论 |
| [OpenVLThinker](https://arxiv.org/abs/2503.17352) | 2025-03 | 由目标模型描述图像，DeepSeek-R1 据描述和问题生成长链 | 先用少量示范蒸馏推理格式，再交替进行课程式 GRPO 与 SFT，减轻图像描述遗漏对蒸馏的影响 |
| [VLAA-Thinking（SFT 对照）](https://arxiv.org/abs/2504.11468) | 2025-04 | 将图像描述与问题交给 DeepSeek-R1，改写推理链并用 GPT 核验答案 | 对照实验发现，模仿长链可能引入冗长、低信息量的步骤，影响后续 RL |

---

## 5 R1 式结果验证推理

**定义。** R1 式结果验证以可核验的任务结果作为主要奖励。训练者给出判定标准，策略自行采样通向答案的路径。与 §4 的长链蒸馏相比，这种训练允许同一问题出现多种有效解法，但验证器能区分哪些结果，直接限制了模型能从中学到什么。

**从结果到优势。** 以 GRPO 为例，对问题与图像 $(x,I)$，旧策略 $\pi_{\theta_{\mathrm{old}}}$ 采样 $G$ 条完整响应 $y_i$，其中包含推理过程和最终答案。验证器给出 $R_i=v(x,I,y_i)$。当组内奖励方差非零时，以同题其他响应为参照估计优势，
$$\hat A_i=\frac{R_i-\operatorname{mean}_{j=1}^{G}R_j}{\operatorname{std}_{j=1}^{G}R_j},\qquad
\mathcal{J}(\theta)=\mathbb{E}\Big[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|y_i|}\sum_{t=1}^{|y_i|}\Big(\min\big(\rho_{i,t}\hat A_i,\ \operatorname{clip}(\rho_{i,t},1-\varepsilon,1+\varepsilon)\hat A_i\big)-\beta\,D_{\mathrm{KL}}\big(\pi_\theta\,\|\,\pi_{\mathrm{ref}}\big)\Big)\Big],$$
其中 $R_i$ 为第 $i$ 条响应的标量奖励，$\rho_{i,t}=\pi_\theta(y_{i,t}\mid x,I,y_{i,<t})/\pi_{\theta_{\mathrm{old}}}(y_{i,t}\mid x,I,y_{i,<t})$，$\hat A_i$ 为轨迹级标量、在序列内逐 token 广播。下图给出单个问题的组采样与优势计算过程。

<p align="center">
  <img src="assets/Reasoning-Agent/ra_grpo.svg" alt="ra grpo" width="1060">
</p>

同题采样提供了相对比较的基准，也带来两个限制。其一，若总奖励完全相同，标准差为零，实际实现通常在分母加小量或跳过该组，此时没有来自组内差异的策略梯度。其二，每条响应内的 token 共享同一优势。即使读图正确、计算出错，两段也会收到同方向的更新信号。前一个问题影响采样效率，后一个问题引出 §6 的过程验证与 §10 的视觉归因。

**验证器能判定什么。** 答案匹配适用于结果可规范化的任务。检测任务可用 $R_{\text{geo}}=\mathrm{IoU}(\hat b,b)$ 衡量预测框与标注框的重合度，使部分命中也有反馈。视频问答还可比较有序帧与乱序帧下的正确率，在有序组表现不低于乱序组时，给有序组的正确响应追加奖励（Video-R1 的 T-GRPO）。这种对照引入了时间顺序信息，但组间差异不能确定某条回答具体使用了哪一帧。

**采样预算与稳定性。** 给定总采样量，每题多采一条就会减少能覆盖的问题数。组采样适合模型偶尔能解出、但尚不能稳定答对的题。训练前可依据通过率或 $\mathrm{Pass@}N-\mathrm{Pass@}1$ 选择这类问题，训练中也可随策略变化剔除奖励相同的组。两者分别节省无效采样和无效更新。另一条路线把预算分给更多问题，每题仅采一条响应，再依据策略熵调节优势幅度以稳定训练（MSSR）。单次采样失去了同题比较的基准，不能直接在上式中令 $G=1$。

**探索从哪里开始。** 若初始策略已能生成可判定的答案，可以直接从指令模型开始 RL。若正确轨迹极少，可先用少量长链示范提高采到有效解的概率，或先在纯文本任务上学习可迁移的推理步骤，再转向图文任务。前者改变策略起点，后者改变训练任务的顺序。把图像转写成形式化表示又是另一种选择，它简化了后续推导，但转写遗漏可能一直传到最终答案。

**长度与策略约束。** 长链冷启动有时也会引入冗余自检。训练中逐步调整长度限制（Vision-R1 的 PTST）控制了探索预算，§10 的前缀筛选则直接改变学生模仿的片段。两者还需与策略更新幅度区分开。上式的裁剪限制单次更新的概率比，KL 项约束策略偏离参考模型的程度，实际训练可分阶段引入或省略后者。

下表列出本类的代表工作。

| 工作 | 时间 | 初始策略 | 奖励 | 数据与稳定性处理 |
| --- | --- | --- | --- | --- |
| [Visual-RFT](https://arxiv.org/abs/2503.01785) | 2025-03 | instruct 直接 RL | 答案匹配加几何 IoU | — |
| [MM-Eureka](https://arxiv.org/abs/2503.07365) | 2025-03 | instruct 直接 RL | 答案匹配与格式 | 在线丢弃全对全错组；KL 分阶段启用 |
| [Vision-R1](https://arxiv.org/abs/2503.06749) | 2025-03 | long CoT 冷启动（教师蒸馏） | 答案匹配 | PTST 渐进长度日程 |
| [R1-Onevision](https://arxiv.org/abs/2503.10615) | 2025-03 | instruct 直接 RL | 答案匹配 | 图像转写为形式化文本再推理 |
| [LMM-R1](https://arxiv.org/abs/2503.07536) | 2025-03 | 纯文本 RL 取代 SFT 初始化 | 答案匹配 | 模态课程 |
| [Video-R1](https://arxiv.org/abs/2503.21776) | 2025-03 | instruct 直接 RL | 答案匹配加证据对照（T-GRPO） | — |
| [VLM-R1](https://arxiv.org/abs/2504.07615) | 2025-04 | instruct 直接 RL | 答案匹配加几何 IoU | — |
| [InternVL3.5](https://arxiv.org/abs/2508.18265) | 2025-08 | 冷启动（reasoning 数据并入 SFT） | 答案匹配 | — |
| [LLaVA-OneVision-1.5](https://arxiv.org/abs/2509.23661) | 2025-09 | instruct 直接 RL | 答案匹配 | 差异筛选；省略 KL 项 |
| [Qwen3-VL](https://arxiv.org/abs/2511.21631) | 2025-11 | Long-CoT 冷启动 | 答案匹配 | 离线剔除高通过率 query |
| [MSSR](https://arxiv.org/abs/2512.18215) | 2025-12 | Qwen2.5-VL-3B/7B | 按规定格式提取答案，与真值完全匹配才给正奖励 | Vision-R1-RL 约 1 万题，每题仅采样一次，按策略熵调节优势幅度以稳定训练 |

---

## 6 PRM 式过程验证推理

**定义。** 过程验证将评价单位从完整回答细化到中间步骤。两条链都答错时，一条可能从读图起便偏离题意，另一条仅在最后算错。结果奖励无法区分此前哪些步骤值得保留，过程验证则可为选择、修正或训练提供依据。

对同一图文问题 采样 $N$ 条候选链 $r^{(n)}=(s^{(n)}_1,\dots,s^{(n)}_{T_n})$，其中 $s^{(n)}_t$ 为第 $t$ 步，由步级评分器给出
$$p^{(n)}_t=\mathrm{PRM}(x,I,r^{(n)}_{\le t}),\qquad S^{(n)}=\operatorname{agg}_t\,p^{(n)}_t,$$
其中 $p_t^{(n)}$ 评价到第 $t$ 步为止的推理，聚合分数 $S^{(n)}$ 用于比较整条链。若需要定位首个错误，就须保留逐步评价，单个聚合值无法还原出错位置。

**步骤依据从哪里来。** 学习型验证器把标注成本集中在训练期，之后可对不同表述的候选步骤打分（VisualPRM）。若已有结构化证据，还可以直接核对。例如，视频中的时间段和位置标注可用于生成参考步骤（VideoVera），带标签的解题过程可按数值、符号和词汇与生成步骤对齐（StructReward）。前者受标注覆盖范围限制，后者可能漏掉与参考解法等价但顺序不同的推导。缺少参考时也可比较多次采样的一致性，但共同误读图像会使错误步骤获得高分。

**反馈在何时介入。** 完整生成后，Best-of-N 依据总分选出候选，适合已有正确解但难以选中的情形。生成过程中，阶段得分过低可触发回溯，保留尚可信的前缀（SWIRES）。若验证器进一步说明当前步骤想做什么、是否符合图像、推导是否成立，就能针对首个错误生成替代步骤（GM-PRM）。从选链到改链，验证器承担的任务逐渐增加，评价时也要分别检查错误定位和修正后的解题效果。

**训练与推断的取舍。** 并行采样把计算量用在增加候选数 $N$ 上，§4 的长链则把计算量用在单条路径内部。若多条候选都在同一处读错图，增大 $N$ 的收益有限。将步级反馈与最终答案奖励结合用于 RL，可以改变后续采样分布，但也会把步骤匹配中的系统偏差带入训练。此时需要检查模型能否接受不同于参考路径的正确解法。

下表列出本类的代表工作。

| 工作 | 时间 | 步级来源 | 用法 |
| --- | --- | --- | --- |
| [VisualPRM](https://arxiv.org/abs/2503.10291) | 2025-03 | 学习得到的 PRM（自动管线造步级标签） | 重排序（InternVL3 起） |
| [GM-PRM](https://arxiv.org/abs/2508.04088) | 2025-08 | 生成式验证器逐步分析推理意图、视觉依据与逻辑正确性 | 定位首个错误步骤并生成修正版，供解题模型继续推理 |
| [iReasoner](https://arxiv.org/abs/2601.05877) | 2026-01 | 自一致性（多次采样的轨迹） | 轨迹级监督 |
| [StructReward](https://arxiv.org/abs/2608.08326) | 2026-08 | 按数值、符号和词汇匹配，将生成步骤与带标注的参考步骤对齐 | 聚合匹配步骤的标签，与答案一致性和输出有效性奖励共同用于门控 GRPO |
| [VideoVera](https://arxiv.org/abs/2611.39100) | 2026-11 | 确定性规则（由结构化标注生成参考步骤） | 训练奖励 |
| [LLaVA-CoT 的 SWIRES](https://arxiv.org/abs/2411.10440) | 2024-11 | 阶段边界的候选奖励 | 生成中回溯（见类 1） |

---

## 7 o3 式主动感知推理

**定义。** 主动感知把下一次观察的位置、范围和时机交给策略决定。§3 关注中间图像表达的内容，这里关注模型如何依据已有信息选择动作，以及新观测能否改变后续决策。将原始图像或视频记为 $I_0$，一次交互轨迹可写为
$$\tau=\big(x,I_0;\ u_1,a_1,o_1;\ \dots;\ u_T,a_T,o_T;\ y\big),\qquad o_t=f(I_0,a_t),$$
其中 $u_t$ 为当前推理片段，$a_t$ 为策略选择的动作，工具从原始输入中提取观测 $o_t$ 并追加到上下文。策略据此决定继续取样还是输出答案 $y$。

**空间与时间上的重采样。** 图像中，局部放大把有限的视觉 token 集中到难以辨认的区域。视频中，初次稀疏采帧可能漏掉整个事件，因而需要先定位时间段，再提高该段的采帧频率。时间定位为问答缩小搜索范围，问答又提供判断片段是否有用的依据。两者联合训练时，VITAL 根据任务和样本难度调整奖励尺度，缓解不同任务训练难度不均的问题。若模型只将框坐标写入文本（GRIT），仍可明确推理指向的对象，但无法恢复原先看不清的细节。

**何时值得调用工具。** 工具调用增加生成步骤，也增加定位失败的机会。仅按答案给奖时，模型可能偏向已有的文本解法。若每次调用都有奖励，又可能鼓励无效操作。以 DeepEyes 为例，
$$R(\tau)=R_{\text{acc}}(\tau)+R_{\text{format}}(\tau)+\mathbb{I}_{R_{\text{acc}}(\tau)>0}\,R_{\text{tool}}(\tau),$$
工具奖励只在答案正确时生效。这一条件能排除答错时的调用奖励，却不能证明每次调用都帮助了作答。训练早期若缺少尝试，可用好奇心奖励鼓励探索像素操作（Pixel Reasoner）。若模型已经会调用工具，却总按固定次数执行，则可依据问题复杂度设定不同的目标次数（Qwen3-VL）。前者调节尝试哪类动作，后者调节在一次求解中投入多少计算。

**动作格式冷启动。** 若初始策略几乎无法产生可执行的动作，结果奖励也难以区分不同尝试。已有定位能力时，可优先选取需要局部细节的问题训练。若主要困难在于工具接口，可先用少量交互示范学习动作格式。多轮示范的生成成本较高时，还可先让小模型学习定位与工具调用，再将交互轨迹蒸馏给大模型。下图展示 Qwen3-VL 的两阶段训练与推断循环，详见 [[02-Qwen-VL]]。

<p align="center">
  <img src="assets/Reasoning-Agent/ra_twi.svg" alt="ra twi" width="916">
</p>

冷启动需求取决于初始策略采到有效动作的概率。检查这一点时，应把工具能否解析动作、动作是否命中目标、取回证据后能否答对分开统计。若坐标合法却始终偏离目标，增加格式示范很难弥补定位误差。

**多轮交互成本。** 在上式的交互方式下，新增视觉 token 数为 $\sum_{t=1}^{T}\lvert o_t\rvert$。同样调用一次，裁剪小块图像与密集读取长视频片段的成本可能相差很大。因此，比较策略时需同时报告交互轮数与每轮观测量。若原始编码已经保留所需细节，可在内部选择区域表示（§9），也可借助训练期教师引导学生关注关键区域（§10）。若事件根本没有被采入初始输入，重新分配已有特征的权重无法替代取帧。

<p align="center">
  <img src="assets/Reasoning-Agent/ra_visual_route.svg" alt="ra visual route" width="1300">
</p>

下表列出本类的代表工作。

| 工作 | 时间 | 动作空间 | 塑形方式 | 冷启动 |
| --- | --- | --- | --- | --- |
| [GUI-R1](https://arxiv.org/abs/2504.10458) | 2025-04 | 有限离散 GUI 动作 | — | 无，3K 数据直接 GRPO |
| [DeepEyes](https://arxiv.org/abs/2505.14362) | 2025-05 | crop 回注像素 | 条件工具奖励 | 无，数据筛选取代 |
| [Chain-of-Focus](https://arxiv.org/abs/2505.15436) | 2025-05 | 裁剪与缩放回注像素 | 演示固化（非奖励） | 少量演示 SFT |
| [Pixel Reasoner](https://arxiv.org/abs/2505.15966) | 2025-05 | crop 与视频选帧回注像素 | 好奇心奖励 | 少量演示 SFT |
| [GRIT](https://arxiv.org/abs/2505.15879) | 2025-05 | bbox 文本符号，不回注像素 | — | 无，极少样本即可启动 |
| [VITAL](https://arxiv.org/abs/2508.04416) | 2025-08 | 选择视频片段并提高采帧频率 | 联合训练时间定位与视频问答，DGRPO 按任务和样本难度调整奖励尺度 | 用 MTVR-CoT-72k 做 SFT，再用 MTVR-RL-110k 做 RL |
| [Qwen3-VL](https://arxiv.org/abs/2511.21631) | 2025-11 | crop 与 zoom 回注像素 | 目标调用次数 | 两阶段自蒸馏 |

---

## 8 自进化推理

**定义。** 自进化推理利用当前模型产生的任务、解答或核验结果构造下一轮训练数据。模型可以同时承担多个角色，也可以把部分判断交给程序。分析这类方法时，关键在于找出哪些事实由模型提出，哪些事实能够独立核对。

在模型担任裁判的情形下，给定图像 $I$，出题者产生任务 $d$，求解策略 $\pi_\theta$ 给出回答 $y$。若裁判参数 $\phi$ 来自求解策略，可写为
$$R=J_\phi(I,d,y),\qquad \phi=g(\theta),$$
其中 $g$ 可以取当前参数或其滑动平均。若答案由程序计算，则还需说明程序读取的事实来自哪里，单凭裁判参数与策略参数的关系无法判断奖励是否可靠。

**从自问自答到独立核验。** 模型从图像出题、再对同一问题多次作答，可以用多数票产生伪标签（VisPlay）。但若所有回答都把同一根柱子读错，多采样只会让错误共识更稳定。滞后更新裁判并检查问题能否从图像中得到支持，可以减弱出题与作答同步变化的影响（Trinity），仍可能保留同源模型共有的偏差。

**缩小模型需要判断的范围。** 一种办法是在构造任务时预先确定可核验的事实，例如游戏中分配的角色或人为施加的扰动。另一种办法是将一次完整解答拆成若干视觉事实和可执行的推导。以图表求差为例，模型先把图表解析成数值表，程序选择两项并计算差值，视觉核验只需逐项确认对应的类别与读数（VQS）。即使计算完全正确，读数也可能有误，因此仍要保留对原图的核对。

统一模型还可以在理解和生成之间做循环核验（MATE，架构见 [[07-Unified-Und-Gen]]）。重建结果提供了另一种比较依据，但两个分支若同时忽略某个细节，循环仍可能成立。 开放式问题容易生成，却难以排除共享误读。已知角色、扰动或可执行规则提供了更明确的核验依据，适用范围也受这些规则限制。下表分别给出各方法可以核对的内容和仍可能出现的错误。

| 工作 | 时间 | 机制 | $\phi$ 与 $\theta$ 的关系 | 可信度来源 | 失效条件 |
| --- | --- | --- | --- | --- | --- |
| [Vision-Zero](https://arxiv.org/abs/2509.25541) | 2025-09 | 从图像对构造“谁是卧底”游戏，多角色轮流描述并投票 | 策略扮演不同角色，游戏规则负责判分 | 系统已知卧底身份，可核对投票并据得票分布分配奖励 | 单靠自博弈时性能趋于饱和，需与 RLVR 交替 |
| [VisPlay](https://arxiv.org/abs/2511.15661) | 2025-11 | 看图出题与多次采样作答交替训练 | 解题策略自身兼任裁判，出题器在解题阶段冻结 | 同题多次作答，以多数票生成伪标签 | 多数回答共享同一误读时，伪标签也会出错 |
| [iReasoner](https://arxiv.org/abs/2601.05877) | 2026-01 | 轨迹自一致性 | $\phi=\theta$ | 多次采样的中间步骤一致 | 集体一致但错误 |
| [VQS](https://arxiv.org/abs/2609.33855) | 2026-09 | 将图像解析成图或表，程序据此出题并计算答案 | 解析器与解题器从同一模型初始化，模型逐条核验程序引用的视觉事实 | 程序负责推导，视觉核验结果用于筛选解析器的训练目标 | 若核验也遗漏解析错误，程序可能基于错误事实算出答案 |
| [Trinity](https://arxiv.org/abs/2610.04469) | 2026-10 | 滞后快照加 grounding 筛选 | $\phi=\mathrm{EMA}(\theta)$ | 裁判慢于策略，先筛问题是否基于图像、参考答案是否正确 | 与策略同源，错误可共享 |
| [PROVE](https://arxiv.org/abs/2611.05158) | 2026-11 | 已知扰动核对 | $\phi=\theta$ | 对正确描述施加四类扰动，判对判错可直接核对 | 仅覆盖可枚举的扰动类型 |
| [MATE](https://arxiv.org/abs/2609.36224) | 2026-09 | 跨模态循环一致 | 另一模态分支 | 理解与生成互逆，重建结果可比较 | 仅适用于统一模型 |

**多轮更新。** 生成更多任务不保证产生新的监督。若自博弈双方逐渐适应同一策略，性能可能趋于饱和。Vision-Zero 在自博弈和可验证奖励训练之间交替切换，让前一阶段学到的策略成为下一阶段的起点。判断自进化能否持续时，还应在独立任务上检验收益，避免把模型与自身裁判更加一致当作能力提升。

---

## 9 隐式 latent 推理

**定义。** 隐式 latent 推理指中间推理态停留在连续向量中、不解码为文本或像素的推理方式，即 §1 推理空间中的连续隐状态。为与视觉中间态区分，连续中间态的记号取 $z_t$：
$$z_t=h_\theta\big(x,I,z_{<t}\big),\qquad y\sim p_\theta\big(y\mid x,I,z_{1:T}\big),$$
其中 $z_t$ 是第 $t$ 步的连续向量。上式表示一段连续推理，实际生成中还可与文本交替。§3 中的辅助图可以独立展示和检查，这里的中间向量直接供后续计算读取。这样可以省去把空间关系逐项写成文字或还原成像素的过程，但自回归产生多个隐状态仍需要多步计算。

<p align="center">
  <img src="assets/Reasoning-Agent/ra_latent.svg" alt="ra latent" width="1300">
</p>

**从重建视觉特征到优化推理决策。** 连续状态没有天然的文本标签，直接做法是从图像编码器取得监督。若知道关键区域，可以让模型重建框内的视觉嵌入（LVR）。若要在推理过程中插入视觉状态，也可先用目标图像嵌入蒸馏，再逐步转向文本任务监督（Mirage）。两者都为隐状态提供了学习起点，但特征重建得好，仍不能说明这些状态影响了答案。

**连续状态如何参与更新。** 当一条轨迹同时含有文本和视觉隐状态时，若只对离散文本计算策略梯度，奖励的改善可能主要来自语言部分。Monet 将连续视觉嵌入也纳入策略更新，使生成中间表示的决策直接受到任务奖励约束。另一条路线将选中的区域特征写入 KV cache，改变后续步骤可以读取的内容。比较这两类方法时，需要分别计算生成新状态的步数与保存、读取这些状态的成本。

| 工作 | 时间 | 载体 | 监督来源 | 相对显式推理的开销 |
| --- | --- | --- | --- | --- |
| [Mirage](https://arxiv.org/abs/2506.17218) | 2025-06 | 将隐藏状态作为下一步输入，与文本 token 交替生成 | 先蒸馏目标图像嵌入，再转为纯文本监督，最后用 RL 优化 | 无需生成像素图，但每个视觉隐状态仍占一步解码 |
| [LVR](https://arxiv.org/abs/2509.24251) | 2025-09 | 与文本交错的连续视觉嵌入 | 训练时用标注框选出与问题相关的视觉 token，让模型自回归重建其嵌入 | 不必裁图后重新编码，仍需逐步预测区域嵌入 |
| [Monet](https://arxiv.org/abs/2511.21395) | 2025-11 | 自回归生成的连续视觉嵌入 | 用图文交错推理链分三阶段蒸馏，再用 VLPO 将视觉嵌入纳入策略梯度更新 | 省去外部工具调用，仍需生成中间嵌入 |
| [Uni-LaDiR](https://arxiv.org/abs/2609.19878) | 2026-09 | 共享潜空间 token | 教师推理步经统一编码器映射到共享潜空间 | 需扩散推理器 |
| [LARC](https://arxiv.org/abs/2610.42149) | 2026-10 | 连续隐状态 | 课程 SFT 加信息增益 RL | 无解码 |
| [LoRe](https://arxiv.org/abs/2610.27341) | 2026-10 | KV cache 条目 | 区域对齐 image patch 特征，RL 学习区域选择 | 无新增视觉输入 |

**量化。** 连续状态无需逐步还原为文本或像素，但全精度连续思维仍占存储与算力，直接降到 4-bit 可能损害准确率。算子与扰动分析显示，连续思维的误差对后续预测的影响具有方向依赖性。量化目标因此应是保住信息检索与后续推理，而非重建精度，即以非均匀码本保持 rotary-key 结构，再与全精度教师做动力学对齐蒸馏（QL-VLM）。

**Latent 旁路诊断与修正。** 中间态不可读，模型可能生成形似视觉推理的 latent，却把与答案相关的计算全部走文本路径。检验方法是扰动诊断，对生成的 visual latent 与语言推理迹施加等价扰动（丢弃、替换、打乱），比较最终答案概率的变化。在若干代表性模型上，前者影响微小而后者显著，该现象被命名为 Mental Simulation Collapse（AnchorSim）。成因有两条，视觉对齐目标只要求 latent 看起来像图像 embedding，不要求 decoder 依赖它；随后的纯文本监督又使 latent 通路的语义角色不可辨识。对应的修法沿 latent 生命周期的形成、演化、读出三个阶段展开，另有一类直接改训练目标。

| 环节 | 关键发现 | 修法 | 工作 |
| --- | --- | --- | --- |
| 形成 | 较早 decoder 层的视觉对齐更强，作为状态来源常优于最后一层 | 按视觉对齐强度选层 | LIFE-VLR |
| 演化 | 跨步状态变化并非必需，保持视觉焦点更能提升准确率 | 以视觉子空间约束替代跨步更新 | LIFE-VLR |
| 读出 | 任务信息保留在 latent 中，但解码器对其利用不足，是主要瓶颈 | 分阶段课程训练视觉与任务读出 | LIFE-VLR |
| 训练目标 | 视觉对齐不要求 decoder 依赖 latent | 对比蒸馏迫使 visual latent 对输出产生后果 | AnchorSim |

**从保留信息到使用信息。** 若探针能从隐状态恢复关键读数，但替换该状态几乎不影响答案，应优先检查解码器的读出和训练目标。若连读数都无法恢复，则需回到状态形成阶段检查监督和选层。这里检验的是推断时哪条路径影响答案，§10 进一步追问训练时应当把奖励分给哪些决策。

---

## 10 视觉归因推理

**定义。** 视觉归因研究如何依据视觉证据对预测的贡献，分配强化学习或蒸馏中的训练信号。以读图求差为例，模型可能读对两个数却减错，也可能读错数后碰巧答对。§5 的结果奖励会把整条回答一起惩罚或奖励，§6 的步骤验证能指出哪一步出错。视觉归因还要判断这一步中的哪些预测依赖图像，以及这种依赖应如何影响更新。

**已有奖励如何分配。** 对组内已有相对优劣的回答，可将轨迹优势细化为 token 级优势，
$$\hat A_{i,t}=w_{i,t}\,\hat A_i,$$
其中 $w_{i,t}$ 控制第 $t$ 个 token 在更新中的权重。若整组奖励相同，原优势为零，乘以任何有限权重都无法提供新的学习信号。此时可在训练期向教师提供额外视觉证据 $c$，用教师分布补充监督。一种示意形式为
$$\mathcal{L}=\mathcal{L}_{\mathrm{RL}}+\lambda\,\mathrm{KL}\big(\pi_{\mathrm{teacher}}(\cdot\mid x,I,c)\,\|\,\pi_\theta(\cdot\mid x,I)\big),$$
其中 $\lambda$ 控制蒸馏项的强度。下图对照了组内缺少奖励差异和序列内部缺少差异化反馈两种情形。

<p align="center">
  <img src="assets/Reasoning-Agent/ra_credit.svg" alt="ra credit" width="1300">
</p>

**视觉依赖如何估计。** 固定问题和已生成的前缀，改变图像中的关键证据，再比较教师的预测分布，可以估计当前预测对该干预的敏感程度（VC-OPD，Feng）。若干预同时破坏无关区域，分布变化就难以归因于目标本身。另一类方法复用视觉注意力或隐藏状态。注意力集中程度反映模型读了哪些位置，预测状态与图像和文本上下文的相对相似度反映其表征更接近哪一方。两者都不能单独证明模型读对了图。

**依赖强度与更新方向。** 当整条回答的优势为负时，直接放大视觉相关 token 的权重，可能加重对正确读数的惩罚。OVC 先比较预测状态与图像、提示上下文的相似度，再结合优势符号校准权重，保留原优势的正负。这样可以调节惩罚幅度，但无法把某一步的负优势直接改成正奖励。若需要独立判断读数是否正确，仍需额外的步骤证据。

**信用分配的粒度。** 误差发生的位置决定了调整对象。若同一回答中只有少量词指向实体线索，可以调整相应 token 的权重。若多条回答对图像的依赖程度不同，还可在轨迹间重新分配权重（HiCCR）。若感知与推理模块需要不同目标，则可将感知奖励单独传给视觉编码器（MSPO）。若教师已经提取出有效线索，随后却反复自检，保留有效前缀即可改变学生模仿的区间（PRFT）。这与 §5 限制生成长度的区别在于，前缀筛选依据中间内容决定哪些步骤值得学习。

**何时补充教师信号。** 教师可额外看到关键区域的裁剪图，也可获得针对问题筛选的视觉线索。前者提高局部细节的可见性，后者指出需要核对的事实。以 ViCARD 为例，只有学生组内全部失败且裁剪图教师答对时才启用蒸馏。该条件检查了教师的最终答案，仍不能保证每个中间步骤正确。与 §7 的主动取证相比，额外信息只在训练期提供，推断时学生仍受自身输入分辨率和采样范围限制。

下表按机制与作用粒度列出本类的代表工作。

| 工作 | 时间 | 机制 | 作用粒度 | 依赖度或信号来源 |
| --- | --- | --- | --- | --- |
| [VC-OPD（Feng）](https://arxiv.org/abs/2610.14939) | 2026-10 | 反事实教师分歧 | token | 原图与反事实图下的教师分歧（因果干预） |
| [OVC](https://arxiv.org/abs/2610.32324) | 2026-10 | 按回答优势的正负调节视觉证据权重 | token | 比较预测状态与图像、提示上下文的相似度，校准后用于缩放梯度，保留优势符号 |
| [AuxCA](https://arxiv.org/abs/2611.30617) | 2026-11 | 辅助线索加权 | token | 辅助视觉线索的影响（代理指标） |
| [ClueRL](https://arxiv.org/abs/2611.34681) | 2026-11 | 实体线索加权 | token | 视觉线索位置（代理指标） |
| [HiCCR](https://arxiv.org/abs/2611.37368) | 2026-11 | 注意力集中度加权 | token 与轨迹 | 视觉位置上的注意力集中度（代理指标） |
| [MSPO](https://arxiv.org/abs/2611.32687) | 2026-11 | 模块路由 | 模块 | 感知 checklist 置信度 |
| [PRFT](https://arxiv.org/abs/2611.37223) | 2026-11 | 前缀拒绝 | 时间（SFT 区间） | 教师轨迹前缀 |
| [ViCARD](https://arxiv.org/abs/2611.33437) | 2026-11 | 特权蒸馏（门控） | 蒸馏项 | 关键区域裁剪图 |
| [VC-OPD（Wang）](https://arxiv.org/abs/2611.32292) | 2026-11 | 特权蒸馏 | 蒸馏项 | 问题条件化视觉线索 |

---

## 11 横向对比

**训练形式。** 训练形式不随推理空间固定，同一空间内可出现 SFT、RLVR、自博弈等不同做法，类内差异与类间差异相当。下表按类给出训练形式、冷启动起点与稳定性处理。

| 类 | 训练形式 | 冷启动或起点 | 稳定性与日程处理 |
| --- | --- | --- | --- |
| 1 模仿式 CoT | SFT | 无需 | 模板固定链长与阶段 |
| 2 视觉中间态外化 | 提示、模块调用或弱 SFT | 无需 | 回注由固定 sampler 或外部模块执行 |
| 3 o1 式长链 | SFT | 需先获得长链数据 | 链长随样本难度变化 |
| 4 R1 式结果验证 | RLVR（GRPO） | 可省，或 long CoT 冷启动 | 难度过滤、长度日程、KL 设置 |
| 5 PRM 式过程验证 | PRM 训练或 Best-of-N | — | 标签噪声、评分器可被策略利用 |
| 6 o3 式主动感知 | 工具调用 RL | 连续坐标动作需冷启动 | 轮数上限、目标调用次数 |
| 7 自进化 | 自博弈或自训练 | 无需标注 | 与 RLVR 交替 |
| 8 隐式 latent | 课程 SFT、蒸馏 | 无 | 按形成、演化、读出修正 |
| 9 视觉归因 | 加权 RL 或特权蒸馏 | 无 | 权重归一化、蒸馏门控 |

> 注：冷启动一列指 RL 开始前是否需要专门构造初始能力；类 5 与类 9 本身不改变初始策略，故记 —。类 6 的冷启动需求取决于动作格式，文本内坐标与 GUI 离散动作可省，连续坐标的 crop 不可省。

**推理时计算。** 计算分配的形态决定推理期的成本结构与控制手段。下表按形态对比，并列的代表工作按类对应。

| 计算形态 | 算力投入 | 控制手段 | 代表工作 |
| --- | --- | --- | --- |
| 单次前向 | 无额外 | 链长由模板固定 | 类 1 的固定链 SFT |
| 串行长链 | 链长与生成阶段 | 渐进长度日程（PTST） | Vision-R1、Qwen3-VL |
| 阶段级搜索 | 阶段边界回溯 | 阈值 $\tau$ 与回溯上限 | LLaVA-CoT 的 SWIRES |
| 并行采样 | 候选数 $N$ | 固定 $N$ 或按难度分配 | VisualPRM 的 Best-of-N |
| 多轮工具 | 交互轮数 $T$ | 轮数上限、轮数匹配难度 | DeepEyes、Qwen3-VL |
| 连续隐状态 | 连续态开销，无解码 | 载体与监督的选择 | LARC、LoRe |
| 训练期分配 | 推理期不变 | 重加权与特权蒸馏 | HiCCR、ViCARD |

> 注：多轮工具的上下文随 $T$ 线性增长，其余形态的上下文固定在单次输出长度内；连续隐状态省去解码开销，但连续态本身仍占存储，量化见类 8。训练期分配一行的成本前移到训练，推理接口与单次前向相同。

---

## 参考文献

**类 1 模仿式 CoT 推理**

- Zhang et al. *Multimodal Chain-of-Thought Reasoning in Language Models.* TMLR. [arXiv:2302.00923](https://arxiv.org/abs/2302.00923)
- Xu et al. *LLaVA-CoT: Let Vision Language Models Reason Step-by-Step.* ICCV 2025. [arXiv:2411.10440](https://arxiv.org/abs/2411.10440)
- Sinha et al. *Attention-guided Fine-tuning of Multimodal Large Language Models Improves Chain-of-Thought Reasoning.* 2026. [arXiv:2606.01558](https://arxiv.org/abs/2606.01558)
- Guo et al. *MAmmoTH-VL: Eliciting Multimodal Reasoning with Instruction Tuning at Scale.* 2024. [arXiv:2412.05237](https://arxiv.org/abs/2412.05237)
- Thawakar et al. *LlamaV-o1: Rethinking Step-by-step Visual Reasoning in LLMs.* 2025. [arXiv:2501.06186](https://arxiv.org/abs/2501.06186)
- Yue et al. *OmniThoughtVis: A Scalable Distillation Pipeline for Deployable Multimodal Reasoning Models.* 2026. [arXiv:2605.11629](https://arxiv.org/abs/2605.11629)

**类 2 视觉中间态外化推理**

- Wu & Xie. *V\*: Guided Visual Search as a Core Mechanism in Multimodal LLMs.* 2023. [arXiv:2312.14135](https://arxiv.org/abs/2312.14135)
- Shao et al. *Visual CoT: Advancing Multi-Modal Language Models with a Comprehensive Dataset and Benchmark for Chain-of-Thought Reasoning.* 2024. [arXiv:2403.16999](https://arxiv.org/abs/2403.16999)
- Hu et al. *Visual Sketchpad: Sketching as a Visual Chain of Thought for Multimodal Language Models.* NeurIPS 2024. [arXiv:2406.09403](https://arxiv.org/abs/2406.09403)
- Li et al. *Imagine while Reasoning in Space: Multimodal Visualization-of-Thought.* 2025. [arXiv:2501.07542](https://arxiv.org/abs/2501.07542)
- Huang et al. *SketchVL: Policy Optimization via Fine-Grained Credit Assignment for Chart Understanding and More.* CVPR 2026. [arXiv:2601.05688](https://arxiv.org/abs/2601.05688)
- Ning et al. *InterSketch: An Interleaved Reasoning Model with Self-correcting Visual Sketch and Stepwise Reward.* 2026. [arXiv:2605.26520](https://arxiv.org/abs/2605.26520)

**类 3 o1 式长链推理**

- Qwen Team. *QVQ: To See the World with Wisdom.* Blog, 2024-12-25. [qwen.ai](https://qwen.ai/blog?id=qvq-72b-preview)
- Yao et al. *Mulberry: Empowering MLLM with o1-like Reasoning and Reflection via Collective Monte Carlo Tree Search.* 2024. [arXiv:2412.18319](https://arxiv.org/abs/2412.18319)
- Du et al. *Virgo: A Preliminary Exploration on Reproducing o1-like MLLM.* 2025. [arXiv:2501.01904](https://arxiv.org/abs/2501.01904)
- Deng et al. *OpenVLThinker: Complex Vision-Language Reasoning via Iterative SFT-RL Cycles.* 2025. [arXiv:2503.17352](https://arxiv.org/abs/2503.17352)
- Dong et al. *Insight-V: Exploring Long-Chain Visual Reasoning with Multimodal Large Language Models.* 2024. [arXiv:2411.14432](https://arxiv.org/abs/2411.14432)
- Chen et al. *SFT or RL? An Early Investigation into Training R1-Like Reasoning Large Vision-Language Models.* 2025. [arXiv:2504.11468](https://arxiv.org/abs/2504.11468)

**类 4 R1 式结果验证推理**

- Shao et al. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models.* 2024. [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)
- DeepSeek-AI. *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning.* Nature 645, 633–638, 2025. [arXiv:2501.12948](https://arxiv.org/abs/2501.12948)
- Liu et al. *Visual-RFT: Visual Reinforcement Fine-Tuning.* 2025. [arXiv:2503.01785](https://arxiv.org/abs/2503.01785)
- Meng et al. *MM-Eureka: Exploring the Frontiers of Multimodal Reasoning with Rule-based Reinforcement Learning.* 2025. [arXiv:2503.07365](https://arxiv.org/abs/2503.07365)
- Huang et al. *Vision-R1: Incentivizing Reasoning Capability in Multimodal Large Language Models.* ICLR 2026. [arXiv:2503.06749](https://arxiv.org/abs/2503.06749)
- Yang et al. *R1-Onevision: Advancing Generalized Multimodal Reasoning through Cross-Modal Formalization.* 2025. [arXiv:2503.10615](https://arxiv.org/abs/2503.10615)
- Peng et al. *LMM-R1: Empowering 3B LMMs with Strong Reasoning Abilities Through Two-Stage Rule-Based RL.* 2025. [arXiv:2503.07536](https://arxiv.org/abs/2503.07536)
- Feng et al. *Video-R1: Reinforcing Video Reasoning in MLLMs.* NeurIPS 2025. [arXiv:2503.21776](https://arxiv.org/abs/2503.21776)
- Shen et al. *VLM-R1: A Stable and Generalizable R1-style Large Vision-Language Model.* 2025. [arXiv:2504.07615](https://arxiv.org/abs/2504.07615)
- Wang et al. *InternVL3.5: Advancing Open-Source Multimodal Models in Versatility, Reasoning, and Efficiency.* 2025. [arXiv:2508.18265](https://arxiv.org/abs/2508.18265)
- An et al. *LLaVA-OneVision-1.5: Fully Open Framework for Democratized Multimodal Training.* 2025. [arXiv:2509.23661](https://arxiv.org/abs/2509.23661)
- Liu et al. *Stable and Efficient Single-Rollout RL for Multimodal Reasoning.* CVPR 2026. [arXiv:2512.18215](https://arxiv.org/abs/2512.18215)

**类 5 PRM 式过程验证推理**

- Wang et al. *VisualPRM: An Effective Process Reward Model for Multimodal Reasoning.* 2025. [arXiv:2503.10291](https://arxiv.org/abs/2503.10291)
- Zhu et al. *InternVL3: Exploring Advanced Training and Test-Time Recipes for Open-Source Multimodal Models.* 2025. [arXiv:2504.10479](https://arxiv.org/abs/2504.10479)
- Ma et al. *VideoVera: Verifiable Process Reward for Video Reasoning.* 2026. [arXiv:2611.39100](https://arxiv.org/abs/2611.39100)
- Li et al. *StructReward: Efficient Structured Process Rewards for Self-Correcting Multimodal Reasoning.* 2026. [arXiv:2608.08326](https://arxiv.org/abs/2608.08326)
- Zhang et al. *GM-PRM: A Generative Multimodal Process Reward Model for Multimodal Mathematical Reasoning.* 2025. [arXiv:2508.04088](https://arxiv.org/abs/2508.04088)

**类 6 o3 式主动感知推理**

- Luo et al. *GUI-R1: A Generalist R1-Style Vision-Language Action Model for GUI Agents.* 2025. [arXiv:2504.10458](https://arxiv.org/abs/2504.10458)
- Zheng et al. *DeepEyes: Incentivizing "Thinking with Images" via Reinforcement Learning.* ICLR 2026. [arXiv:2505.14362](https://arxiv.org/abs/2505.14362)
- Zhang et al. *Adaptive Chain-of-Focus Reasoning via Dynamic Visual Search and Zooming for Efficient VLMs.* 2025. [arXiv:2505.15436](https://arxiv.org/abs/2505.15436)
- Wang et al. *Pixel Reasoner: Incentivizing Pixel-Space Reasoning with Curiosity-Driven Reinforcement Learning.* 2025. [arXiv:2505.15966](https://arxiv.org/abs/2505.15966)
- Fan et al. *GRIT: Teaching MLLMs to Think with Images.* NeurIPS 2025. [arXiv:2505.15879](https://arxiv.org/abs/2505.15879)
- Bai et al. *Qwen3-VL Technical Report.* 2025. [arXiv:2511.21631](https://arxiv.org/abs/2511.21631)
- Zhang et al. *Thinking With Videos: Multimodal Tool-Augmented Reinforcement Learning for Long Video Reasoning.* CVPR 2026. [arXiv:2508.04416](https://arxiv.org/abs/2508.04416)

**类 7 自进化推理**

- Wang et al. *Vision-Zero: Scalable VLM Self-Improvement via Strategic Gamified Self-Play.* ICLR 2026. [arXiv:2509.25541](https://arxiv.org/abs/2509.25541)
- Han et al. *UniCorn: Towards Self-Improving Unified Multimodal Models through Self-Generated Supervision.* 2026. [arXiv:2601.03193](https://arxiv.org/abs/2601.03193)
- Sunil et al. *iReasoner: Trajectory-Aware Intrinsic Reasoning Supervision for Self-Evolving Large Multimodal Models.* ACL 2026 Findings. [arXiv:2601.05877](https://arxiv.org/abs/2601.05877)
- Zhou et al. *Mutually Adversarial Self-Training with Evolving Data for Unified Multimodal Models.* 2026. [arXiv:2609.36224](https://arxiv.org/abs/2609.36224)
- Lee et al. *Trinity: Self-Evolving Vision-Language Models with a Self-Verifier.* 2026. [arXiv:2610.04469](https://arxiv.org/abs/2610.04469)
- Huang et al. *Perturb, Repair, Verify: Self-Play Vision-Language Verifiers for Compositional Understanding.* 2026. [arXiv:2611.05158](https://arxiv.org/abs/2611.05158)
- He et al. *VisPlay: Self-Evolving Vision-Language Models from Images.* CVPR 2026. [arXiv:2511.15661](https://arxiv.org/abs/2511.15661)
- Heakl et al. *Program-Verified Self-Evolution for Vision-Language Models.* 2026. [arXiv:2609.33855](https://arxiv.org/abs/2609.33855)

**类 8 隐式 latent 推理**

- Kang et al. *Uni-LaDiR: Latent Diffusion Unifies Multimodal Reasoning.* 2026. [arXiv:2609.19878](https://arxiv.org/abs/2609.19878)
- Jeon et al. *Latent Reasoning in Continuous Space for Unified Multimodal Models.* NeurIPS 2026. [arXiv:2610.42149](https://arxiv.org/abs/2610.42149)
- Chen et al. *Look Before You Reason: Implicit Visual Thinking for Efficient Multimodal Reasoning.* NeurIPS 2026. [arXiv:2610.27341](https://arxiv.org/abs/2610.27341)
- Luo et al. *Mental Imagery That Matters: Curing Latent Collapse in Multimodal Reasoning.* NeurIPS 2026. [arXiv:2611.10423](https://arxiv.org/abs/2611.10423)
- Li et al. *Efficient Latent Reasoning for Vision-Language Model via Dynamics-Aware Quantization and Distillation.* 2026. [arXiv:2611.25670](https://arxiv.org/abs/2611.25670)
- Lin et al. *LIFE-VLR: Revisiting Formation, Evolution, and Readout in Visual Latent Reasoning.* 2026. [arXiv:2611.39353](https://arxiv.org/abs/2611.39353)
- Wang et al. *Monet: Reasoning in Latent Visual Space Beyond Images and Language.* CVPR 2026. [arXiv:2511.21395](https://arxiv.org/abs/2511.21395)
- Yang et al. *Machine Mental Imagery: Empower Multimodal Reasoning with Latent Visual Tokens.* 2025. [arXiv:2506.17218](https://arxiv.org/abs/2506.17218)
- Li et al. *Latent Visual Reasoning.* 2025. [arXiv:2509.24251](https://arxiv.org/abs/2509.24251)

**类 9 视觉归因推理**

- Vapnik & Vashist. *A New Learning Paradigm: Learning Using Privileged Information.* Neural Networks 22(5–6), 544–557, 2009. [doi:10.1016/j.neunet.2009.06.042](https://doi.org/10.1016/j.neunet.2009.06.042)
- Feng. *VC-OPD: Visual Counterfactual On-Policy Distillation for Grounded Vision-Language Reasoning.* 2026. [arXiv:2610.14939](https://arxiv.org/abs/2610.14939)
- Lei et al. *Auxiliary Clues Aware's Geometry Problem Solving*（AuxCA）. NeurIPS 2026. [arXiv:2611.30617](https://arxiv.org/abs/2611.30617)
- Wang et al. *VC-OPD: Learning to See What Matters via Visual Cue On-Policy Self-Distillation.* 2026. [arXiv:2611.32292](https://arxiv.org/abs/2611.32292)
- Cho et al. *Are We Rewarding the Wrong Module? Module-Specific Policy Optimization for Multimodal Reinforcement Learning*（MSPO）. 2026. [arXiv:2611.32687](https://arxiv.org/abs/2611.32687)
- Huang & Chen. *ViCARD: Visual Credit Assignment with Reward-Gated Distillation for Multimodal Reasoning.* 2026. [arXiv:2611.33437](https://arxiv.org/abs/2611.33437)
- Min et al. *Find the Clue, Not the Scene: Rethinking Reasoning for Entity Recognition in Vision-Language Models*（ClueRL）. 2026. [arXiv:2611.34681](https://arxiv.org/abs/2611.34681)
- Zhang et al. *PRFT: Prefix Rejection Fine-Tuning for Multimodal Reasoning Distillation.* 2026. [arXiv:2611.37223](https://arxiv.org/abs/2611.37223)
- Gao et al. *Not All Tokens Should Be Treated Equally: Context Credits Reassignment*（HiCCR）. NeurIPS 2026. [arXiv:2611.37368](https://arxiv.org/abs/2611.37368)
- Han et al. *From Visual Affinity to Learning Credit in Multimodal Reinforcement Learning.* 2026. [arXiv:2610.32324](https://arxiv.org/abs/2610.32324)
