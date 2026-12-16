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
  - 视觉思维链
family: Reasoning
classes:
  - 模仿式 CoT
  - 视觉 CoT
  - o1 式长链
  - R1 式结果验证
  - PRM 式过程验证
  - o3 式主动感知
  - 自进化
  - 隐式 latent
  - 视觉归因
org: 多机构（DeepSeek、北大、上海 AI Lab、阿里 Qwen、字节 Seed、智谱、Moonshot 等）
years: 2023–2026
latest: HiCCR、ViCARD、VC-OPD、PRFT、AnchorSim、LIFE-VLR、QL-VLM
encoder:
  - 因 MLLM 而异
connector:
  - 因 MLLM 而异
backbone:
  - Qwen2.5-VL
  - Qwen3-VL
  - InternVL3
  - InternVL3.5
fusion: 因 MLLM 而异
posenc:
  - 因 MLLM 而异
resolution:
  - 因 MLLM 而异
tokens_1024: —
posttrain:
  - CoT SFT
  - Distillation
  - RLVR（GRPO）
  - Process Reward Modeling
  - Self-Play
  - Self-Training
status: draft
updated: 2026-12-16
note: 高亮表示该版本重点引入或改进的内容，— 表示未重点涉及或缺少明确依据。
---
# MLLM 推理技术演进

[[#1 定义|定义]] · [[#2 模仿式 CoT 推理|模仿式 CoT]] · [[#3 视觉 CoT 推理|视觉 CoT]] · [[#4 o1 式长链推理|o1 长链]] · [[#5 R1 式结果验证推理|R1 结果验证]] · [[#6 PRM 式过程验证推理|PRM 过程验证]] · [[#7 o3 式主动感知推理|o3 主动感知]] · [[#8 自进化推理|自进化]] · [[#9 隐式 latent 推理|隐式推理]] · [[#10 视觉归因推理|视觉归因]] · [[#参考文献|文献]]

> [!summary] TL;DR
> 在模仿式 CoT 推理中，多模态大模型通过**模仿教师给出的推理链**，学习在作答前描述图像并分步推导。各条技术路线的主要区别在于**模型如何在推理过程中获取和使用视觉证据，以及如何评价中间步骤与最终答案**。比如，LLaVA-CoT 将回答分为复述问题、描述图像、推理和结论四个阶段。DeepEyes 根据推理需要裁剪并重新编码局部图像，LARC 则在连续隐状态中推理，省去中间文本的生成。Vision-R1 以最终答案是否正确作为强化学习的奖励依据，VisualPRM 逐步评价多条候选推理链，选出得分最高的回答。视觉归因方法进一步根据各步预测对图像的依赖程度调整训练权重。

```mermaid
flowchart TD
    A["直接生成答案"] -->|引入推理示范| B["模仿式 CoT 推理"]
    B -->|引入视觉中间步骤| D["视觉 CoT 推理"]
    B -->|延长推理链| C["o1 式长链推理"]
    B -->|改用连续隐状态| E["隐式 latent 推理"]
    C -->|核验最终答案| F["R1 式结果验证推理"]
    C -->|评价中间步骤| G["PRM 式过程验证推理"]
    D -->|自主选择视觉操作| H["o3 式主动感知推理"]
    F -->|优化视觉动作策略| H
    F -->|自生成与自验证| I["自进化推理"]
    F -->|按视觉依赖分配奖励| J["视觉归因推理"]
    G -.->|细化信用分配| J

    classDef base fill:#f1f5f9,stroke:#94a3b8,color:#334155
    classDef space fill:#dbeafe,stroke:#60a5fa,color:#1e40af
    classDef compute fill:#fef3c7,stroke:#fbbf24,color:#92400e
    classDef signal fill:#dcfce7,stroke:#4ade80,color:#166534
    classDef credit fill:#f3e8ff,stroke:#c084fc,color:#6b21a8
    class A base
    class B,F,I signal
    class D,E space
    class C,H compute
    class G,J credit
```

> 蓝色表示推理空间，绿色表示监督信号，黄色表示计算分配，紫色表示信用分配。


## 1 定义

记问题为 $x$，输入图像为 $I$，最终答案为 $y$，作答前的中间计算轨迹为 $r=(r_1,\dots,r_K)$。轨迹可以包含文本、视觉动作及其返回的观测，也可以由连续隐状态构成。将 $r$ 视为中间变量，对可能的轨迹求和可得
$$p_\theta(y\mid x,I)=\sum_{r}p_\theta(r\mid x,I)\,p_\theta(y\mid x,I,r),$$
当 $r$ 取连续值时，求和改为积分。上式描述轨迹与答案的概率关系。实际生成时，模型可以沿一条轨迹作答，也可以生成多条候选轨迹再择优。即使训练数据只给出最终答案，模型仍可通过结果奖励学习推理策略。固定模型参数时，也可通过提示、搜索或工具调用改变推理过程。

- **推理空间：模型在哪种表征空间中进行推理？** 根据中间推理步骤 $r_k$ 的表征形式，可分为文本空间、视觉空间与潜在空间。文本空间中的推理通过生成离散文本 token 逐步展开。视觉空间中的推理通过区域定位、图像裁剪、绘图等操作构造和更新视觉表征。潜在空间中的推理直接在连续隐状态上迭代，无需将每一步解码为文本或图像。不同空间可以交替使用，共同构成一条推理轨迹。
- **监督信号：模型依据什么学习推理？** 教师可以示范完整轨迹，程序可以核验最终答案，评分模型可以评价中间步骤，求解模型也可以参与核验。连续隐状态可通过重建区域嵌入或对齐教师状态来训练。同一训练流程可以先后或同时使用多种信号。
- **信用分配：如何将监督信号分配给各个推理步骤？** 若只核验差值，读数错误与运算错误可能得到相同的奖励。步级评分可分别评价读数和运算。视觉归因进一步估计各个预测对图像的依赖程度，据此调整相应的训练权重。
- **计算分配：如何分配推理所需的计算资源？** 单轨迹生成时，推理过程与答案在同一次生成中输出，自回归解码的开销仍随生成长度增加。并行采样需要生成和评价 $N$ 条候选轨迹。多轮工具调用还需计入每轮的工具执行、视觉编码与新增上下文开销。训练时重加权或蒸馏则可保持原有推理接口。

<p align="center">
  <img src="assets/Reasoning/reasoning_spaces.svg" alt="同一道面积题的三种推理方式：列式、拼图与连续隐状态更新" width="800">
</p>

| 技术路线 | 推理空间 | 监督信号 | 信用分配 | 计算分配 | 针对的问题 |
| ------------ | --------- | --------- | --- | ------------------------- | ---------------- |
| 模仿式 CoT 推理 | 文本空间 | 教师推理链 | 示范链与答案中的 token | 单轨迹生成，可加 Stage-Wise Search | 推理过程不可检查、不受监督 |
| 视觉 CoT 推理 | 文本空间与视觉空间 | 可仅用提示，或用示范监督 | 有标注的视觉步骤与文本 | 单轨迹，可按需重编码 | 图像只编码一次，细节无法回看 |
| o1 式长链推理 | 文本空间 | 教师长链或结果奖励 | 示范 token 或整条轨迹 | 串行长链 | 复杂问题需要检验与回溯 |
| R1 式结果验证推理 | 文本空间 | 最终答案判定 | 整条响应共享结果评价 | 短链或长链 | 示范难以覆盖多种解法 |
| PRM 式过程验证推理 | 文本空间 | 步级评分 | 逐步评分或汇总后择优 | 并行采样择优 | 结果奖励无法定位出错步骤 |
| o3 式主动感知推理 | 文本空间与视觉空间 | 答案判定、调用塑形 | 整条轨迹或特定动作 | 多轮工具调用 | 策略倾向跳过视觉操作直接作答 |
| 自进化推理 | 文本空间 | 模型或程序核验 | 取决于核验粒度 | 串行 | 标注与外部裁判无法随能力扩展 |
| 隐式 latent 推理 | 潜在空间 | 重建、蒸馏或 RL | 连续状态或整条轨迹 | 串行更新连续状态 | 文本 token 空间是推理瓶颈 |
| 视觉归因推理 | 文本空间 | 结果奖励或教师分布 | 按视觉依赖调整权重 | 训练期加权或蒸馏 | 同一奖励无法区分看错与想错 |

---

## 2 模仿式 CoT 推理

模仿式 CoT 将教师示范或人工标注的推理过程 $r$ 与答案 $y$ 一并作为监督目标。给定问题 $x$ 和图像 $I$，联合生成时的损失为
$$\mathcal{L}_{\text{SFT}}=-\log p_\theta(r,y\mid x,I),$$
由 $p_\theta(r,y\mid x,I)=p_\theta(r\mid x,I)p_\theta(y\mid x,I,r)$ 可见，监督同时作用于 $r$ 与 $y$：答案相同的两个样本，只要推理链不同，监督便不同。例如，读图题可以先指出对应的图例，再读取数值并计算差值。只有最终差值时，模型很难从标签中区分读错图例和算错差值。即使学生能复现示范，也需要另行检验它是否使用了图中的证据。

| 工作                                                 | 时间      | 训练数据的构造                                                   | 推理链的分段方式                     | 推理时计算             |
| -------------------------------------------------- | ------- | --------------------------------------------------------- | ---------------------------- | ----------------- |
| [Multimodal-CoT](https://arxiv.org/abs/2302.00923) | 2023-02 | ScienceQA、A-OKVQA 的人工标注推理链；大模型生成的伪推理链经验证可替代               | 生成过程之间：两段推断，中间产物与答案解耦        | 两遍前向：先生成推理链，再据此作答 |
| [LLaVA-CoT](https://arxiv.org/abs/2411.10440)      | 2024-11 | 从多个 VQA 数据源采样，补结构化推理标注（LLaVA-CoT-100k）                    | 单次序列之内：四阶段标签（复述、描述、推理、结论）    | Stage-Wise Search |
| [MAmmoTH-VL](https://arxiv.org/abs/2412.05237)     | 2024-12 | 开放模型把短答案改写为含推理过程的回答，并做筛选                                  | 无切分：完整回答单序列                  | 单次前向              |
| [LlamaV-o1](https://arxiv.org/abs/2501.06186)      | 2025-01 | 第一阶段用 PixMo Cap-QA 与 Geo170K，第二阶段用 LLaVA-CoT 数据           | 训练日程之上：两阶段课程，输出不加阶段标签        | 束搜索               |
| [OmniThoughtVis](https://arxiv.org/abs/2605.11629) | 2026-05 | 教师分段生成推理链与答案；按答案质量、难度、任务标签筛选 180 万条，蒸馏 2B 至 8B 的 Qwen3-VL | 单次序列之内：推理链与答案两段              | 单次前向              |
| [Att-CoT](https://arxiv.org/abs/2606.01558)        | 2026-06 | 不改变数据管线，可接入任意 CoT-SFT 训练                                  | 单次序列之内：推理链与答案两段；训练时对视觉注意力加约束 | 单次前向              |

**监督数据的构造与筛选。** 分步监督扩大到多源 VQA 时，首先遇到原始数据只有短答案。将其改写成带依据的回答，可以复用已有图文对（MAmmoTH-VL）。同一题能生成多条解释后，筛选还会改变学生接触到的题目分布。只保留教师答对的样本容易偏向简单题；联合考虑答案质量、难度和任务标签，才能控制不同能力所占的训练比例（OmniThoughtVis）。

**推理链的结构形态。** 推理链的组织问题可归结为切分问题：将步骤下标集划为若干段，切分施加在何处决定各段能否被单独评价。现有做法在三个位置切分：生成过程之间，解释与作答拆成两次推断，中间产物可脱离最终答案单独检查（Multimodal-CoT）；单次序列之内，问题复述、视觉描述、推理和结论以阶段标签划界，各段可解析、可截断（LLaVA-CoT）；训练日程之上，先学习概括解题思路和描述图像，再加入详细推理与作答的监督（LlamaV-o1）。

**Stage-Wise Search。** Stage-Wise Search 以阶段标签所在的位置为切分点：每一阶段生成多个候选，有候选越过奖励阈值时取前若干进入下一阶段，否则回溯至上一阶段重新生成，回溯次数设有上限（LLaVA-CoT 的 SWIRES，即 Stage-Wise Reward-guided Inference-time Search）。算力由此投入生成过程中的搜索，与 Best-of-N 重排序构成两种不同的推理时计算形态。

> [!Failure] 局限性
> (1) **事后合理化（Post-hoc Rationalization）** 若教师先得到答案再补写解释，学生可能学会为既定结论组织理由。可通过改变图中关键数值来检验答案是否随之正确变化。Att-CoT 的注意力约束不能替代这一检验。
> (2) **感知瓶颈（Perception Bottleneck）** 若图像只编码一次，且初始表征已丢失区分相邻刻度所需的细节，延长文本推理链也无法从该表征中恢复这些细节。

---

## 3 视觉 CoT 推理

视觉 CoT 推理指推理链中出现显式视觉载体的推理方式：区域坐标、按坐标裁出并重新编码的图像，或模型新绘制的图示，供后续步骤读取。记第 $k$ 个视觉载体为 $v_k$，文本与视觉交替的过程可写为
$$r=(r_1,v_1,\dots,r_K,v_K),\qquad y\sim p_\theta(y\mid x,I,r),$$
其中 $r_k$ 为第 $k$ 段文本推理。不同视觉载体 $v_k$ 的信息来源不同。以读取柱状图为例，标出坐标可以指明目标柱的位置，检索已有视觉特征可以调取该位置的编码结果。若刻度在初次缩放时已模糊，按坐标从原图裁剪并重新编码才有机会辨认细节。模型也可根据已知条件绘制辅助图，例如将两个全等三角形拼成平行四边形。绘图改变了已知信息的呈现方式，并未从原图获取新的观测。

| 工作                                                   | 时间      | 视觉载体     | 视觉操作来源          | 进入上下文的方式         | 监督信号                             |
| ---------------------------------------------------- | ------- | -------- | --------------- | ---------------- | -------------------------------- |
| [V\*/SEAL](https://arxiv.org/abs/2312.14135)         | 2023-12 | 检索区域像素   | 独立搜索模块          | 命中区域写入视觉工作记忆     | 无                                |
| [Visual CoT](https://arxiv.org/abs/2403.16999)       | 2024-03 | 裁剪区域像素   | 策略输出边界框         | 固定裁剪模块裁出，下一轮重新编码 | 无                                |
| [Visual Sketchpad](https://arxiv.org/abs/2406.09403) | 2024-06 | 绘制图像     | 模型编写绘图程序，外部代码执行 | 绘制图并入上下文         | 无                                |
| [MVoT](https://arxiv.org/abs/2501.07542)             | 2025-01 | 图像 token | 策略本身            | 直接写入生成序列         | token discrepancy loss           |
| [SketchVL](https://arxiv.org/abs/2601.05688)         | 2026-01 | 图表标注     | 策略预测标注位置        | 标注图送回模型继续推理      | 绘图步级奖励（FinePRM 逐次评分，FinePO 更新策略） |
| [InterSketch](https://arxiv.org/abs/2605.26520)      | 2026-05 | 可迭代草图    | 策略指定绘图操作与参数     | 工具执行后插入文本推理链     | 分工具类型的步级奖励（cold-start 后）         |

**视觉载体的生成方式。** 原图在推理前只经一次编码，所得视觉 token 的分辨率与结构在此后固定：图表上的小字号刻度在整图缩放下已经丢失，两点之间的空间关系也没有显式保留，需要辅助线才能成立的几何关系更无从表达。视觉载体据此分两种生成方式。针对分辨率用重新取样：把目标区域单独裁出、重新编码，使该区域以更高的有效分辨率进入后续推理。针对结构用绘图：新画一张图，把待比较或待构造的关系直接画出，后续步骤读取图示，不必先转写成文字。

**视觉操作的来源与可训练性。** 视觉载体的生成主体决定其能否纳入训练目标。重新取样时，区域可由独立搜索模块检索并写入视觉工作记忆（V\*），也可由策略预测边界框，再由固定程序裁剪并重编码（Visual CoT）。绘图时，可由外部程序按模型生成的代码绘制辅助图（Visual Sketchpad），也可由策略直接生成图像 token（MVoT）。前三者的载体由外部模块或固定程序产出，进入上下文的过程不随训练调整；MVoT 的载体出自策略自身的输出，可由监督信号直接塑造。

**绘图动作的评价与修正。** 若训练只以最终答案为准，绘图动作是否正确无法单独判断：标注位置偏离目标与后续推导出错会产生相同的最终结果，绘图本身也得不到修正依据。解决途径是把评价单位下移到单次绘图动作。其一，将标注后的中间图重新输入模型，使后续步骤能够检查前一步的绘图位置。其二，对每次绘图动作单独评分，位置选择与后续计算两类错误由此可分别归因（SketchVL 逐次评分，并据评分更新策略）。多种工具交替调用时，评分规则须按工具类型分别定义，模型在后续轮次据其修正草图（InterSketch）。本类方法关注图示承载的信息能否被检查与纠正。

> [!Failure] 局限性
> (1) **定位误差（Localization Error）** 选框偏离目标时，裁剪可能漏掉刻度或图例。即使局部图像更清晰，模型也可能把相邻柱的数值当成目标读数。
> (2) **图示忠实性（Faithfulness）** 辅助图可能改变题设中的几何关系。若只核验最终答案，模型偶然答对时，错误的绘图步骤也可能通过筛选。

---

## 4 o1 式长链推理

若模型已读出题目所需的数值，却在多步运算中遗漏条件，重新裁图的帮助有限。此时可以延长推理链，让模型逐项核对条件并复算。o1 式长链推理允许模型在给出答案前展开候选解、检验中间结论，并回退到较早的步骤。模仿式 CoT 关注模型如何从示范中学习推理，o1 式长链关注模型如何利用额外的生成步骤探索和检验解法。用教师长链进行冷启动时，SFT 目标与模仿式 CoT 相同，
$$\mathcal{L}_{\text{SFT}}=-\log p_\theta(r,y\mid x,I),$$
长链示范可以记录模型在何处发现矛盾、放弃哪条解法，以及从哪一步重新推导。沿用上述 SFT 目标时，模型学习复现这些决策。要判断回溯是否有效，可比较回溯前后的答案，分别统计纠正错误和把正确答案改错的比例。长链行为也可以通过强化学习获得。

| 工作 | 时间 | 长链构造方式 | 图像接入方式 | 训练形式 |
| --- | --- | --- | --- | --- |
| [Insight-V](https://arxiv.org/abs/2411.14432) | 2024-11 | 多粒度渐进生成与筛选 | 直接输入 | 迭代 DPO |
| [Mulberry](https://arxiv.org/abs/2412.18319) | 2024-12 | CoMCTS 搜索，保留错误与修正片段 | 直接输入 | SFT |
| [Virgo](https://arxiv.org/abs/2501.01904) | 2025-01 | 纯文本教师链蒸馏 | 不经图像 | SFT |
| [OpenVLThinker](https://arxiv.org/abs/2503.17352) | 2025-03 | 图像转述后由 DeepSeek-R1 生成 | 文字转述 | 少样本 SFT → 课程式 GRPO 与 SFT 交替 |
| [Long Grounded Thoughts](https://arxiv.org/abs/2511.05705) | 2025-11 | 百万级合成问题，VLM 与推理 LLM 两阶段合成 | 直接输入（VLM 读图合成） | 非线性链 SFT + 离线/在线 RL |
| [Balanced Thinking（SCALe）](https://arxiv.org/abs/2603.18656) | 2026-03 | 复用既有 think-answer 语料 | 直接输入 | 分段加权 SFT（余弦日程） |
| [Hide to See](https://arxiv.org/abs/2605.11651) | 2026-05 | 教师 think-answer 链蒸馏 | 直接输入 | 掩码蒸馏（显著前缀遮蔽 + 自定步调掩码预算） |

**长链的构造。** 长链监督数据的生成有两条路线：构造期搜索与多模型分工。搜索以树状结构展开候选路径，按步级评价与最终答案共同筛选。若只保留成功路径，示范中不会出现放弃当前尝试的片段，学生便无从学到放弃与回溯的决策；搜索树保留分支之间的对应关系，可把定位到的错误及其修正片段一并写入训练轨迹（Mulberry）。分工则将展开与取舍分派给两个模型：推理模型按难度渐进、以多粒度生成长链，摘要模型判断中间结论并归纳推理结果，探索与取舍分别训练（Insight-V）。

**图像接入与视觉依赖。** 图像进入长链有三种方式：直接输入、文字转述与不经图像。直接输入保留原始像素，大规模构造时由 VLM 与推理 LLM 两阶段协作合成（Long Grounded Thoughts）；文字转述以图像描述替代像素，转述之外的视觉证据无法进入示范，写反的对应关系也不受后续检验约束（OpenVLThinker）。直接输入并不保证视觉证据被持续引用：随链增长，视觉信息对后续步骤的影响逐渐衰减；蒸馏时掩蔽推理前缀中的显著片段、迫使各步重新引用图像，可缓解这一衰减（Hide to See 的 visual forgetting）。训练数据不含图像的纯文本链仍能迁移部分检验与回溯行为，说明这类决策模式不依赖具体视觉证据（Virgo）。

**监督的施加方式。** 默认的 token 级监督对链中片段一视同仁，改变施加位置即可改变哪些片段主导更新：对 think 段与 answer 段分段加权、按余弦日程把重点移向答案段，可在约七分之一训练时间内追平两阶段 SFT+GRPO，说明 SFT 阶段的相当一部分收益来自监督分配而非探索。cold-start 由此确立的是格式与初始策略，其质量应在相同生成预算下同时报告初始正确率与后续探索收益。

> [!Failure] 局限性
> (1) **反思失真（Unfaithful Reflection）** 模型可能在复查时沿用最初的错误读数。随着推理链延长，若模型逐渐依赖已生成的描述，原图对后续判断的影响可能减弱，即视觉遗忘（Visual Forgetting）。
> (2) **过度推理（Overthinking）** 在简单任务上，重复验算会增加解码开销，还可能引入新的假设，使模型将原本正确的答案改成错误答案。

---

## 5 R1 式结果验证推理

R1 式结果验证以最终结果的自动判定作为奖励来源。无论推理链长短，只要采用相同的二元答案判定规则，得到正确答案的不同解法就能获得相同的结果奖励。训练时可直接使用结果奖励，也可先蒸馏教师的长链示范，再用结果奖励优化策略。

以 GRPO 为例，旧策略 $\pi_{\theta_{\mathrm{old}}}$ 对同一问题与图像 $(x,I)$ 采样 $G$ 条完整响应。本节用 $y_i$ 表示包含推理过程与最终答案的第 $i$ 条响应。验证器从中提取答案并给出奖励 $R_i$。以组内平均奖励为基线，在标准差上加数值稳定项 $\epsilon_{\mathrm{num}}>0$，得到
$$\hat A_i=\frac{R_i-\operatorname{mean}_{j=1}^{G}R_j}{\operatorname{std}_{j=1}^{G}R_j+\epsilon_{\mathrm{num}}}.$$
当组内奖励全部相同时，各响应的优势均为零，策略目标中的奖励项不提供区分这些响应的信号。保留 KL 正则项时，策略仍可能更新。优化目标为
$$\mathcal{J}(\theta)=\mathbb{E}\Big[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|y_i|}\sum_{t=1}^{|y_i|}\Big(\min\big(\rho_{i,t}\hat A_i,\ \operatorname{clip}(\rho_{i,t},1-\varepsilon,1+\varepsilon)\hat A_i\big)-\beta\,D_{\mathrm{KL}}\big(\pi_\theta\,\|\,\pi_{\mathrm{ref}}\big)\Big)\Big],$$
其中 $\rho_{i,t}=\pi_\theta(y_{i,t}\mid x,I,y_{i,<t})/\pi_{\theta_{\mathrm{old}}}(y_{i,t}\mid x,I,y_{i,<t})$，$\hat A_i$ 为轨迹级标量、同一响应内的全部 token 共用该取值，$\varepsilon$ 与 $\beta$ 分别为裁剪范围与 KL 系数。

| 工作                                               | 时间      | 初始策略                          | 奖励                             | 数据与稳定性处理                                    |
| ------------------------------------------------ | ------- | ----------------------------- | ------------------------------ | ------------------------------------------- |
| [Visual-RFT](https://arxiv.org/abs/2503.01785)   | 2025-03 | 指令模型直接 RL                     | 答案匹配、几何 IoU                    | —                                           |
| [MM-Eureka](https://arxiv.org/abs/2503.07365)    | 2025-03 | 指令模型直接 RL                     | 答案匹配、格式                        | 在线过滤全对全错组；KL 分阶段启用                          |
| [Vision-R1](https://arxiv.org/abs/2503.06749)    | 2025-03 | long CoT cold-start（教师蒸馏）     | 答案匹配                           | PTST 长度日程                                   |
| [R1-Onevision](https://arxiv.org/abs/2503.10615) | 2025-03 | 指令模型直接 RL                     | 答案匹配                           | 图像先转写为形式化文本                                 |
| [LMM-R1](https://arxiv.org/abs/2503.07536)       | 2025-03 | 纯文本 RL 取代 SFT 初始化             | 答案匹配                           | 模态课程                                        |
| [Video-R1](https://arxiv.org/abs/2503.21776)     | 2025-03 | 指令模型直接 RL                     | 答案匹配、证据对照（T-GRPO）              | —                                           |
| [MSSR](https://arxiv.org/abs/2512.18215)         | 2025-12 | 指令模型直接 RL（Qwen2.5-VL-3B/7B）   | 答案精确匹配（格式规则解析）                 | Vision-R1-RL；单轨迹采样，Beta 基线，熵调节优势幅度         |
| [SSL-R1](https://arxiv.org/abs/2604.20705)       | 2026-04 | 指令模型直接 RL（Qwen2.5-VL-3B/7B-Instruct） | 自监督任务校验（二值或按比例计分）、格式奖励         | 591K 自监督问答对（免标注）；移除 KL 与熵项                  |
| [PIRL](https://arxiv.org/abs/2608.08802)         | 2026-08 | 直接 RL（Qwen2.5-VL-7B、Qwen3-VL-8B） | 三值格式奖励、NLI 语义分（分量分别归一）         | 指令嵌入对抗、一致性正则；模板扰动压力测试                       |
| [AdaC-GRPO](https://arxiv.org/abs/2610.13184)    | 2026-10 | SFT cold-start（Qwen2.5-VL-7B）  | 整格匹配、格式项                       | ZPD 课程（在线准确率限定批次），缓解奖励稀疏                  |
| [Discover](https://arxiv.org/abs/2611.11145)     | 2026-11 | 指令模型直接 RL（Qwen3-VL-2B-Instruct） | 答案匹配、格式（0.9/0.1）               | 方差引导的在线提示筛选；10% 唯一提示预算，用尽后效用回放            |

**判定对象与奖励构造。** 奖励由验证器可判定的结果形式决定：答案匹配用于可规范化的任务；检测以 $R_{\text{geo}}=\mathrm{IoU}(\hat b,b)$ 度量预测框与标注框的重合度，部分命中亦有反馈；视频问答以有序帧与乱序帧的正确率对照，向有序组的正确响应追加奖励（Video-R1 的 T-GRPO），组间差异则不能确定单条回答使用了哪一帧。判定对象亦可由数据构造：对图像施加旋转、分块与几何变换，答案由变换已知，验证免标注（SSL-R1）。二元验证将格式合规与答案正确合为一项，格式失败与答错同记零奖励，格式合规率低时与正确性相关的奖励方差占比被压缩；将奖励拆为格式项与独立语义分可恢复该方差（PIRL 的三值格式奖励与 NLI 语义分分别归一）。

**策略初始化。** 结果奖励不提供示范，初始策略须已能以可判定格式作答。指令模型满足该条件时直接 RL。正确轨迹概率过低时，以少量长链示范 cold-start 抬高可判轨迹比例，或先在纯文本推理任务上 RL 再转向图文任务。另一做法改写入模形式：图像先转写为形式化文本，视觉解析在推理之外完成，转写误差不受后续检验约束，直接进入答案判定。

**长度控制。** 仅按答案正误给奖时，简洁解法和带有冗余自检的解法可能同分。长度日程在优化目标之外限定每条响应消耗的探索预算，训练中收紧或放宽生成上限（Vision-R1 的 PTST）；长度日程作用于采样分布，裁剪与 KL 作用于更新量，二者对象不同。

> [!Failure] 局限性
> (1) **奖励投机（Reward Hacking）** 若训练模板或答案分布泄露了线索，模型可能利用这些规律获得高分。只核验最终答案的验证器难以辨别模型是否读取了图像。
> (2) **信用分配（Credit Assignment）** 模型读数正确却算错差值时，两段文字中的 token 共享同一个轨迹级优势。各 token 对参数梯度的贡献仍取决于概率比、裁剪是否生效以及对数概率的梯度。仅凭结果奖励难以定位出错的步骤。

---

## 6 PRM 式过程验证推理

过程验证将评价单位从完整回答细化到中间步骤。两条推理链均答错时，出错位置可能不同：一条自读图起即偏离题意，另一条仅在末步计算出错。只区分答案对错的二元奖励对两者给出同一标量，无法区分出错点之前的步骤是否有效；过程验证则以步级评价支持候选选择、步骤修正与策略训练。对问题与图像 $(x,I)$ 采样 $N$ 条候选推理链 $r^{(n)}=(s^{(n)}_1,\dots,s^{(n)}_{T_n})$，其中 $s^{(n)}_t$ 为第 $t$ 步，记前缀 $r^{(n)}_{\le t}=(s^{(n)}_1,\dots,s^{(n)}_t)$，由步级评分器给出
$$p^{(n)}_t=\mathrm{PRM}(x,I,r^{(n)}_{\le t}),\qquad S^{(n)}=\operatorname{agg}_{t=1}^{T_n}\,p^{(n)}_t,$$
其中 $p^{(n)}_t$ 为评分器对前缀正确性的估计。若按候选链的总分择优，可取各步得分的均值或最小值作为 $S^{(n)}$。两条链即使总分相同，低分步骤也可能出现在不同位置。要定位疑似出错的步骤，还需保留逐步评分。

<p align="center">
  <img src="assets/Reasoning/reasoning_credit.svg" alt="模型将乙的 50 误读为 60，按错误读数正确执行减法，最终答错" width="880">
</p>

| 工作 | 时间 | 步级评分来源 | 使用阶段 | 反馈方式 |
| --- | --- | --- | --- | --- |
| [VisualPRM](https://arxiv.org/abs/2503.10291) | 2025-03 | 学习得到的 PRM（自动管线造步级标签） | 完整生成后 | 重排序选出候选（Best-of-N） |
| [GM-PRM](https://arxiv.org/abs/2508.04088) | 2025-08 | 生成式验证器逐步分析推理意图、视觉依据与逻辑正确性 | 生成中 | 定位首个错误步骤并生成修正版，供解题模型继续推理 |
| [iReasoner](https://arxiv.org/abs/2601.05877) | 2026-01 | 多次采样的中间步骤一致性 | 训练期 | 轨迹级监督 |
| [StructReward](https://arxiv.org/abs/2608.08326) | 2026-08 | 按数值、符号和词汇匹配，将生成步骤与带标注的参考步骤对齐 | 训练期 | 聚合匹配步骤的标签，与答案一致性和输出有效性奖励共同用于门控 GRPO |
| [VideoVera](https://arxiv.org/abs/2611.39100) | 2026-11 | 确定性规则（由结构化标注生成参考步骤） | 训练期 | 过程奖励 |

**步级依据的来源。** 步级评分的依据分三类。学习型验证器将标注成本集中于训练期，训练结束后可对不同表述的候选步骤评分（VisualPRM）。已有结构化证据时直接核对：视频的时间段与位置标注生成参考步骤（VideoVera），带标注的解题过程按数值、符号与词汇同生成步骤对齐（StructReward）；参考步骤受标注覆盖范围限制，对齐匹配可能漏掉与参考解法等价而顺序不同的推导。缺少参考时，依据取自多次采样之间的一致性，但共同误读图像会使错误步骤获得高分。

**反馈的介入时机。** 完整生成后，聚合评分用于从候选中选出得分最高者（Best-of-N 重排序），适用条件是候选中存在正确解而最终结果不足以区分。选择收益以候选之间的错误彼此独立为前提：多数候选在同一处读错图像时，正确解出现的概率不随候选数 $N$ 增大，采样投入的回报递减。生成过程中，逐步评分定位首个错误步骤；验证器进一步给出该步的推理意图、视觉依据与推导正确性时，据此生成替代步骤，供解题模型接续推理（GM-PRM）。选择只需对整条候选链排序，修正须定位错误并给出可执行的替代步骤；评价时分别检查错误定位与修正后的解题效果。

**过程奖励与结果奖励的结合。** 过程奖励与最终答案奖励结合，共同构成 RL 奖励：步级评分按步骤分配奖励，训练因而作用于中途的读图与推导决策，而非仅作用于整条轨迹的结果。评分依据取自参考步骤时，对齐中的系统偏差随训练进入策略，模型逐渐只接受参考路径；训练后须检验模型能否接受与参考解法不同但同样正确的推导。

> [!Failure] 局限性
> (1) **评分器投机（Verifier Gaming）** 若评分器偏好特定措辞或步骤数量，重排序可能选中形式完整但读图有误的候选。用这类评分训练策略时，评分上升也可能伴随答案准确率停滞。
> (2) **标签噪声（Label Noise）** 自动标注可能漏掉错误步骤。按参考解法逐步对齐时，顺序不同但等价的推导也可能被误判，进而影响评分器对其他解法的评价。

---

## 7 o3 式主动感知推理

若初次缩放后相邻刻度已难以分辨，反复检查算式仍无法确定读数。主动感知把下一次观察的位置、范围和时机交给策略决定。例如，按预设顺序展示局部图像可以构成视觉 CoT。若模型能根据当前读数是否清晰，自行决定是否裁图、裁哪一块，就同时具备了主动感知能力。将原始图像或视频记为 $I_0$，一次交互轨迹可写为
$$\tau=\big(x,I_0;\ u_1,a_1,o_1;\ \dots;\ u_T,a_T,o_T;\ y\big),\qquad o_t=f(I_0,a_t),$$
其中 $u_t$ 为当前推理片段，$a_t$ 为策略选择的动作，工具从原始输入中提取观测 $o_t$ 并追加到上下文，交互新增的视觉 token 数为 $\sum_{t=1}^{T}\lvert o_t\rvert$。策略据此决定继续取样还是输出答案 $y$。即使裁剪位置正确，模型也可能忽略返回的图像。评估时可对照保留和遮蔽局部读数两种条件下的答案变化，并记录工具调用次数与新增视觉 token 数。

**主动感知推理中的多轮交互**

<p align="center">
  <img src="assets/Reasoning/active_perception.svg" alt="模型选择丙柱顶部区域，工具裁剪并重新编码后返回新观测，模型据此回答 50" width="880">
</p>

| 工作 | 时间 | 动作空间 | 塑形方式 | cold-start |
| --- | --- | --- | --- | --- |
| [DeepEyes](https://arxiv.org/abs/2505.14362) | 2025-05 | crop 后重编码像素 | 条件工具奖励 | 无，数据筛选取代 |
| [Chain-of-Focus](https://arxiv.org/abs/2505.15436) | 2025-05 | 裁剪与缩放后重编码像素 | 结果与格式奖励 | MM-CoF 3K 示范 SFT |
| [Pixel Reasoner](https://arxiv.org/abs/2505.15966) | 2025-05 | crop 与视频选帧后重编码像素 | 好奇心奖励 | 少量示范 SFT |
| [GRIT](https://arxiv.org/abs/2505.15879) | 2025-05 | bbox 仅作文本符号，不重编码像素 | — | 无，极少样本即可训练 |
| [ACTIVE-o3](https://arxiv.org/abs/2505.21457) | 2025-05 | 并行区域选择，单次前向提出多个区域 | 双形式奖励：启发式项（格式、区域不重叠、覆盖）与下游任务反馈 | 无，提示词初始化后直接 GRPO |
| [VITAL](https://arxiv.org/abs/2508.04416) | 2025-08 | 选择视频片段并提高采帧频率 | 联合训练时间定位与视频问答，DGRPO 按任务和样本难度调整奖励尺度 | 用 MTVR-CoT-72k 做 SFT，再用 MTVR-RL-110k 做 RL |
| [DRIM](https://arxiv.org/abs/2512.17306) | 2025-12 | 多轮缩放后重编码像素 | 冗余惩罚：答错且多尺度探索不足的轨迹受罚 | 工具轨迹 SFT |
| [GeoEyes](https://arxiv.org/abs/2602.14201) | 2026-02 | zoom-in 区域后重编码像素 | AdaZoom-GRPO：奖励证据增益与答案改善 | UHR-CoZ 冷启动 SFT |

**空间与时间上的重采样。** 动作空间按观察维度分两类：空间上重采样图像区域，时间上重采样视频片段。图像中，局部放大将有限的视觉 token 集中于难以辨认的区域，提高该区域的有效分辨率。视频中，初次稀疏采帧可能遗漏整个事件，须先定位时间段，再提高该段的采帧频率；时间定位缩小问答的搜索范围，问答结果提供判断片段是否有效的依据，两者联合训练时按任务与样本难度调整奖励尺度，缓解任务间训练难度不均（VITAL 的 DGRPO）。若动作以文本符号表达，框坐标可指明推理指向的对象，但不引入新像素，编码时缺失的细节无法恢复（GRIT）。

**工具调用奖励塑形。** 调用与否缺乏外部标签，奖励塑形须同时约束跳过与滥用两类行为。仅以答案给奖时，模型倾向沿用既有的文本解法；对每次调用等额给奖，则鼓励与作答无关的调用。以 DeepEyes 为例，
$$R(\tau)=R_{\text{acc}}(\tau)+R_{\text{format}}(\tau)+\mathbb{I}_{R_{\text{acc}}(\tau)>0}\,R_{\text{tool}}(\tau),$$
工具奖励以答案正确为条件，答错轨迹中的调用不计入奖励。任务奖励过于稀疏时，可与任务无关的启发式项按权重合并，包括格式合规、区域互不重叠、面积范围与对标注的覆盖（ACTIVE-o3 的双形式奖励）；该方法的区域选择在一次前向中并行提出多个候选，省去逐轮重编码。训练早期采不到有效动作时，以好奇心奖励鼓励探索像素操作（Pixel Reasoner）。策略已会调用但按固定次数执行时，按问题复杂度设定目标调用次数（Qwen3-VL）。多轮之后仍不做多尺度探索即作答的轨迹，以冗余惩罚扣分（DRIM）。三类奖励项分别约束动作类别、调用次数与探索充分性。

**动作格式 cold-start。** 初始策略无法产生可执行动作时，结果奖励无法区分不同尝试。已有定位能力时，优先以需要局部细节的问题构造示范。困难集中在工具接口时，以少量交互示范学习动作格式；多轮示范成本较高时，先由小模型学习定位与工具调用，再将交互轨迹蒸馏至大模型。cold-start 的必要性取决于初始策略采到有效动作的概率，评估时须将动作能否解析、是否命中目标、取回证据后能否答对分别统计；坐标合法而持续偏离目标时，格式示范无法弥补定位误差。

> [!Failure] 局限性
> (1) **冗余工具调用（Unnecessary Tool Calls）** 按调用次数或探索行为给奖，可能使模型对不同难度的问题采用相似的调用模式（GeoEyes 的 Tool Usage Homogenization）。若返回区域与问题无关，新增观测只会增加处理开销。
> (2) **感知捷径（Perception Shortcut）** 若凭文本线索猜中与核对图像后答对获得相同奖励，策略可能学会跳过视觉操作，在需要辨认细节的样本上漏掉关键证据。

---

## 8 自进化推理

自进化推理利用当前模型产生的任务、解答或核验结果构造下一轮训练数据，模型可以同时承担出题、作答与核验中的多个角色，也可以把部分判断交给程序。分析这类方法时，关键在于找出哪些事实由模型提出，哪些事实能够独立核对。在模型担任裁判的情形下，给定图像 $I$，出题者产生任务 $d$，求解策略 $\pi_\theta$ 给出回答 $y$，若裁判参数 $\phi$ 来自求解策略，其判定可写为
$$R=J_\phi(I,d,y),\qquad \phi=g(\theta),$$
其中 $g$ 可取恒等映射或参数的滑动平均。判定结果 $R$ 可用作强化学习奖励，也可用于筛选训练数据。核验是否可靠，还取决于裁判依据的事实来自哪里。例如，程序能核对两个数的差值，但若两个读数都由求解模型提供，程序就可能接受基于错误读数的计算。采用多数票或采样一致度时，$R=\operatorname{agg}(y_1,\dots,y_K)$。多条回答若共享同一处误读，高一致度也可能对应错误答案。

| 工作 | 时间 | 机制 | 判定由谁给出 | 可核对的事实 |
| --- | --- | --- | --- | --- |
| [Vision-Zero](https://arxiv.org/abs/2509.25541) | 2025-09 | 从图像对构造“谁是卧底”游戏，多角色轮流描述并投票 | 游戏规则，身份由系统给定 | 卧底身份已知，投票可核对 |
| [VisPlay](https://arxiv.org/abs/2511.15661) | 2025-11 | 看图出题与多次采样作答交替训练，出题模型在解题阶段冻结 | 策略自身（$\phi=\theta$） | 同题多次作答的多数票 |
| [iReasoner](https://arxiv.org/abs/2601.05877) | 2026-01 | 轨迹自一致性 | 策略自身（$\phi=\theta$） | 多次采样的中间步骤一致 |
| [VQS](https://arxiv.org/abs/2609.33855) | 2026-09 | 将图像解析成图或表，程序据此出题并计算答案 | 程序计算，策略核验所引事实 | 解析出的数值表与原图逐项核对 |
| [MATE](https://arxiv.org/abs/2609.36224) | 2026-09 | 跨模态循环一致 | 另一模态分支 | 理解与生成互逆，重建结果可比较 |
| [Trinity](https://arxiv.org/abs/2610.04469) | 2026-10 | 滞后快照加图像依据筛选 | 策略的滞后快照（$\phi=\mathrm{EMA}(\theta)$） | 问题是否基于图像、参考答案是否正确 |
| [PROVE](https://arxiv.org/abs/2611.05158) | 2026-11 | 对描述施加四类已知扰动 | 策略自身（$\phi=\theta$） | 扰动正误已知，判定可直接核对 |

**同源判定的聚合。** 策略自身或其滞后快照充当裁判时，判定所依赖的事实全部出自模型，可靠性取决于采样的组织方式与各次误差的独立性。同题多次采样、以多数票产生伪标签（VisPlay），各次回答共享同一处误读时，误读即被固化为标签；以滞后快照充当裁判、先筛选问题能否由图像支持，可减弱出题与作答的同步漂移（Trinity）。轨迹自一致性将采样间的一致程度用作监督信号（iReasoner），同样以误差相互独立为前提。

**核验依据的构造。** 判定依托规则、已知扰动、程序推导或跨模态对照这类可核对的构造时，可靠性取决于构造与待判内容的对应强度。其一，预先确定可核验的事实：游戏角色与卧底身份由规则给定（Vision-Zero），四类扰动正误已知（PROVE）。其二，将解答拆为视觉事实与可执行推导：图表解析为数值表，程序求差，核验缩减为逐项确认类别与读数，推导正确不蕴含读数正确（VQS）。统一模型的循环核验以重建结果作对照，两分支共同忽略同一细节时仍可成立（MATE）。构造的适用范围受规则覆盖限制，开放式问题难以排除共享误读。

**多轮更新与饱和。** 前两类判定均建立在策略的自产数据上，单轮的可靠性不保证多轮有效。自博弈双方适应同一策略后性能趋于饱和，新增任务不再带来新监督；Vision-Zero 因此在自博弈与可验证奖励训练之间交替，使前一阶段所得策略成为下一阶段的起点。自进化能否持续，须在独立任务上检验收益；与自身裁判的一致性提高不构成能力提升的证据。

> [!Failure] 局限性
> (1) **共享盲区（Shared Blind Spot）** 当出题、作答和核验依赖同一模型时，错误读数可能同时写入题目和参考答案。即使多数回答一致，这类错误仍可能进入下一轮训练数据。
> (2) **自博弈饱和（Self-Play Saturation）** 随着双方逐渐适应彼此的策略，新增任务可能很少覆盖新的错误类型。可在独立测试集上检查裁判认可率的提高是否伴随解题能力的提升。

---

## 9 隐式 latent 推理

隐式 latent 推理指中间产物取连续向量、不经解码还原为文本或像素的推理方式，即推理空间中的连续隐状态。为与视觉载体区分，连续隐状态的记号取 $z_t$：
$$z_t=h_\theta\big(x,I,z_{<t}\big),\qquad y\sim p_\theta\big(y\mid x,I,z_{1:T}\big),$$
其中 $z_t\in\mathbb{R}^{d}$ 是第 $t$ 步的连续向量，共 $T$ 步。上式对应中间产物全部为隐状态的情形，实际方法中隐状态常与文本交替产生；复用 KV cache 的条目也不经这一递推产生，而由已有特征写入，其监督来自区域特征与选择策略。视觉 CoT 中的坐标、裁剪图和辅助图可直接检查，隐式推理则将中间向量直接传给后续步骤。要判断模型是否使用了这些向量，可固定图文输入，替换或遮蔽指定步骤的隐状态，比较干预前后的答案分布。

| 工作 | 时间 | 载体 | 监督来源 | 相对显式推理的开销 |
| --- | --- | --- | --- | --- |
| [Mirage](https://arxiv.org/abs/2506.17218) | 2025-06 | 模型隐藏状态，与文本交替 | 目标图像嵌入蒸馏 → 纯文本监督 → RL | 无图像生成，每状态占一步解码 |
| [LVR](https://arxiv.org/abs/2509.24251) | 2025-09 | 与文本交错的连续视觉嵌入 | 标注框选出相关视觉 token，自回归重建其嵌入 | 无重新编码，逐步预测嵌入 |
| [Monet](https://arxiv.org/abs/2511.21395) | 2025-11 | 自回归生成的连续视觉嵌入 | 三阶段交错推理链蒸馏，VLPO 将视觉嵌入纳入策略梯度 | 无工具调用，需生成嵌入 |
| [Uni-LaDiR](https://arxiv.org/abs/2609.19878) | 2026-09 | 共享潜空间 token | 教师推理步经统一编码器映射到共享潜空间 | 需扩散推理器 |
| [LARC](https://arxiv.org/abs/2610.42149) | 2026-10 | 连续隐状态 | 课程 SFT 加信息增益 RL | 无中间文本解码 |
| [LoRe](https://arxiv.org/abs/2610.27341) | 2026-10 | KV cache 条目 | 区域对齐图像块特征，RL 学习区域选择 | 无新增视觉输入 |

**隐状态的监督构造。** 连续状态没有天然文本标签，监督须由图像或任务结果另行提供。前者以嵌入重建为起点（LVR），或先蒸馏目标图像嵌入、再转向文本任务监督（Mirage）；重建得好只说明隐状态保留了视觉信息，不能说明后续计算读取了它。后者须把连续视觉嵌入纳入策略更新，生成中间表示的决策才直接受任务奖励约束（Monet 的 VLPO）。载体亦随监督不同：教师推理步经统一编码器映射到共享潜空间（Uni-LaDiR），区域特征写入 KV cache 并由 RL 学习区域选择（LoRe），改变的是后续可读取的内容，而非生成序列的形态。

**隐状态的利用检验与修正。** 中间产物不可读，模型可能生成形似视觉推理的 latent，而把与答案相关的计算全走文本路径。检验用扰动诊断：对 visual latent 与语言推理轨迹施加等价扰动（丢弃、替换、打乱），比较答案概率变化；扰动隐状态影响微小，扰动语言推理显著，即 Mental Simulation Collapse（AnchorSim）。成因有二：视觉对齐只要求 latent 形似图像嵌入，不要求解码器依赖；纯文本监督又使 latent 的语义角色不可辨识。修法沿形成、演化、读出展开：形成按视觉对齐强度选层，演化以视觉子空间约束替代跨步更新，读出以分阶段课程训练，或改以对比蒸馏迫使 visual latent 对输出产生后果（LIFE-VLR、AnchorSim）。探针能恢复读数而替换状态不改变答案时应查读出，读数不可恢复则回到形成阶段查监督与选层。

**连续状态的开销与量化。** 连续状态无需逐步还原为文本或像素，但自回归产生多个隐状态仍需要多步计算，全精度连续思维也仍占存储与算力，直接降到 4-bit 可能损害准确率；比较不同载体时，须分别计算生成新状态的步数与保存、读取这些状态的成本。算子与扰动分析显示，连续思维的误差对后续预测的影响具有方向依赖性。量化目标因此应是保住信息检索与后续推理，而非重建精度，即以非均匀码本保持 rotary-key 结构，再与全精度教师做动力学对齐蒸馏（QL-VLM）。

> [!Failure] 局限性
> (1) **心智模拟坍缩（Mental Simulation Collapse）** 即使隐状态与视觉特征相似，解码器仍可能主要依赖文本。若替换视觉隐状态后答案分布几乎不变，仅凭准确率提高还难以确认视觉隐状态的贡献。
> (2) **精度依赖（Precision Dependence）** 连续隐状态仍需存储和计算。部分设置下，直接量化至 4-bit 可能降低准确率。除重建误差外，还需检查量化后模型能否从隐状态中读出解题所需的信息。

---

## 10 视觉归因推理

以读图求差为例，结果验证判断差值是否正确，过程验证分别评估读数和减法步骤，视觉归因则估计各步预测在多大程度上依赖图像，并据此调整强化学习或蒸馏中的训练权重。视觉依赖程度与步骤正确性需要分别检验。模型即使找对了目标柱，也可能读错柱顶的数值。

| 工作 | 时间 | 机制 | 作用粒度 | 依赖度或信号来源 |
| --- | --- | --- | --- | --- |
| [VC-OPD（Feng）](https://arxiv.org/abs/2610.14939) | 2026-10 | 反事实教师分歧 | token | 原图与反事实图下的教师分歧（因果干预） |
| [OVC](https://arxiv.org/abs/2610.32324) | 2026-10 | 按回答优势的正负调节视觉证据权重 | token | 比较预测状态与图像、提示上下文的相似度，校准后用于缩放梯度，保留优势符号 |
| [AuxCA](https://arxiv.org/abs/2611.30617) | 2026-11 | 辅助线索加权 | token | 辅助视觉线索的影响（代理指标） |
| [ClueRL](https://arxiv.org/abs/2611.34681) | 2026-11 | 实体线索加权 | token | 视觉线索位置（代理指标） |
| [HiCCR](https://arxiv.org/abs/2611.37368) | 2026-11 | 注意力集中度加权 | token 与轨迹 | 视觉位置上的注意力集中度（代理指标） |
| [MSPO](https://arxiv.org/abs/2611.32687) | 2026-11 | 模块级策略优化 | 模块 | 感知清单的置信度 |
| [PRFT](https://arxiv.org/abs/2611.37223) | 2026-11 | 前缀拒绝 | 时间（SFT 区间） | 教师轨迹前缀 |
| [ViCARD](https://arxiv.org/abs/2611.33437) | 2026-11 | 特权蒸馏（门控） | 蒸馏项 | 关键区域裁剪图 |
| [VC-OPD（Wang）](https://arxiv.org/abs/2611.32292) | 2026-11 | 特权蒸馏 | 蒸馏项 | 问题条件化视觉线索 |

**优势的再分配。** 组内回答已有相对优劣时，可将轨迹级优势细化为 token 级优势，
$$\hat A_{i,t}=w_{i,t}\,\hat A_i,$$
其中 $w_{i,t}$ 控制第 $t$ 个 token 在更新中的权重，取值来自视觉依赖的估计。按 §5 的组内标准化公式，若整组奖励相同，原优势为零，任何有限权重都无法通过重加权产生非零优势。此时可在训练期向教师提供额外视觉证据 $c$，用教师分布补充监督，
$$\mathcal{L}=\mathcal{L}_{\mathrm{RL}}+\lambda\,\mathrm{KL}\big(\pi_{\mathrm{teacher}}(\cdot\mid x,I,c)\,\|\,\pi_\theta(\cdot\mid x,I)\big),$$
其中 $\lambda$ 控制蒸馏项的强度。

**视觉依赖的估计与权重校准。** 固定问题和已生成的前缀，改变图像中的关键证据，再比较教师的预测分布，可以估计当前预测对该干预的敏感程度（VC-OPD，Feng）；干预同时破坏无关区域时，分布变化难以归因于目标本身。另一类方法复用视觉注意力或隐藏状态：注意力集中程度反映模型读了哪些位置，预测状态与图像、文本上下文的相对相似度反映其表征更接近哪一方，两者都不能单独证明模型读对了图。由此得到的权重须与优势符号配合：整条回答优势为负时，直接放大视觉相关 token 的权重会加重对正确读数的惩罚；OVC 先比较预测状态与图像、提示上下文的相似度，再结合优势符号校准权重，保留原优势的正负。校准只能调节惩罚幅度，不能把某一步的负优势直接改成正奖励；判断读数是否正确仍需独立的步骤证据。

**信用分配的粒度。** 调整对象取决于误差出现的位置。回答中只有少量词指向实体线索时，调整相应 token 的权重（ClueRL、AuxCA）。多条回答对图像的依赖程度不同时，在轨迹之间重新分配权重（HiCCR）。感知与推理模块需要不同目标时，将感知奖励单独传给视觉编码器（MSPO）。教师已提取出有效线索、随后却反复自检时，保留有效前缀即可改变学生模仿的区间（PRFT）；与结果验证中限制生成长度不同，前缀筛选依据中间内容决定哪些步骤值得学习。

**教师信号的补充条件。** 教师可额外看到关键区域的裁剪图，也可获得针对问题筛选的视觉线索：前者提高局部细节的可见性，后者指出需要核对的事实。以 ViCARD 为例，只有学生组内全部失败且裁剪图教师答对时才启用蒸馏；该条件只检查教师的最终答案，不能保证每个中间步骤正确。与主动感知中额外取证的设定相比，额外信息只在训练期提供，推断时学生仍受自身输入分辨率和采样范围限制。

> [!Failure] 局限性
> (1) **代理指标归因（Proxy Attribution）** 注意力集中度和预测状态相似度都不能单独证明读数正确。若轨迹优势为负，提高视觉相关 token 的权重可能放大正确读数对应的负优势。
> (2) **师生差距（Teacher Gap）** 教师借助局部高清图读出的细节，学生在原始输入分辨率下可能无法辨认。ViCARD 按教师的最终答案筛选样本，仍可能保留中间读数有误但答案正确的轨迹。


---

## 参考文献

**类 1 模仿式 CoT 推理**

- Zhang et al. Multimodal Chain-of-Thought Reasoning in Language Models. TMLR. [arXiv:2302.00923](https://arxiv.org/abs/2302.00923)
- Xu et al. LLaVA-CoT: Let Vision Language Models Reason Step-by-Step. ICCV 2025. [arXiv:2411.10440](https://arxiv.org/abs/2411.10440)
- Sinha et al. Attention-guided Fine-tuning of Multimodal Large Language Models Improves Chain-of-Thought Reasoning. 2026. [arXiv:2606.01558](https://arxiv.org/abs/2606.01558)
- Guo et al. MAmmoTH-VL: Eliciting Multimodal Reasoning with Instruction Tuning at Scale. 2024. [arXiv:2412.05237](https://arxiv.org/abs/2412.05237)
- Thawakar et al. LlamaV-o1: Rethinking Step-by-step Visual Reasoning in LLMs. 2025. [arXiv:2501.06186](https://arxiv.org/abs/2501.06186)
- Yue et al. OmniThoughtVis: A Scalable Distillation Pipeline for Deployable Multimodal Reasoning Models. 2026. [arXiv:2605.11629](https://arxiv.org/abs/2605.11629)

**类 2 视觉 CoT 推理**

- Wu & Xie. V\*: Guided Visual Search as a Core Mechanism in Multimodal LLMs. 2023. [arXiv:2312.14135](https://arxiv.org/abs/2312.14135)
- Shao et al. Visual CoT: Advancing Multi-Modal Language Models with a Comprehensive Dataset and Benchmark for Chain-of-Thought Reasoning. 2024. [arXiv:2403.16999](https://arxiv.org/abs/2403.16999)
- Hu et al. Visual Sketchpad: Sketching as a Visual Chain of Thought for Multimodal Language Models. NeurIPS 2024. [arXiv:2406.09403](https://arxiv.org/abs/2406.09403)
- Li et al. Imagine while Reasoning in Space: Multimodal Visualization-of-Thought. 2025. [arXiv:2501.07542](https://arxiv.org/abs/2501.07542)
- Huang et al. SketchVL: Policy Optimization via Fine-Grained Credit Assignment for Chart Understanding and More. CVPR 2026. [arXiv:2601.05688](https://arxiv.org/abs/2601.05688)
- Ning et al. InterSketch: An Interleaved Reasoning Model with Self-correcting Visual Sketch and Stepwise Reward. 2026. [arXiv:2605.26520](https://arxiv.org/abs/2605.26520)

**类 3 o1 式长链推理**

- Yao et al. Mulberry: Empowering MLLM with o1-like Reasoning and Reflection via Collective Monte Carlo Tree Search. 2024. [arXiv:2412.18319](https://arxiv.org/abs/2412.18319)
- Du et al. Virgo: A Preliminary Exploration on Reproducing o1-like MLLM. 2025. [arXiv:2501.01904](https://arxiv.org/abs/2501.01904)
- Deng et al. OpenVLThinker: Complex Vision-Language Reasoning via Iterative SFT-RL Cycles. 2025. [arXiv:2503.17352](https://arxiv.org/abs/2503.17352)
- Dong et al. Insight-V: Exploring Long-Chain Visual Reasoning with Multimodal Large Language Models. 2024. [arXiv:2411.14432](https://arxiv.org/abs/2411.14432)
- Acuna et al. Long Grounded Thoughts: Distilling Compositional Visual Reasoning Chains at Scale. 2025. [arXiv:2511.05705](https://arxiv.org/abs/2511.05705)
- Perek et al. Balanced Thinking: Improving Chain of Thought Training in Vision Language Models. 2026. [arXiv:2603.18656](https://arxiv.org/abs/2603.18656)
- Yu et al. Hide to See: Reasoning-prefix Masking for Visual-anchored Thinking in VLM Distillation. NeurIPS 2026. [arXiv:2605.11651](https://arxiv.org/abs/2605.11651)

**类 4 R1 式结果验证推理**

- DeepSeek-AI. DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning. Nature 645, 633–638, 2025. [arXiv:2501.12948](https://arxiv.org/abs/2501.12948)
- Liu et al. Visual-RFT: Visual Reinforcement Fine-Tuning. 2025. [arXiv:2503.01785](https://arxiv.org/abs/2503.01785)
- Meng et al. MM-Eureka: Exploring the Frontiers of Multimodal Reasoning with Rule-based Reinforcement Learning. 2025. [arXiv:2503.07365](https://arxiv.org/abs/2503.07365)
- Huang et al. Vision-R1: Incentivizing Reasoning Capability in Multimodal Large Language Models. ICLR 2026. [arXiv:2503.06749](https://arxiv.org/abs/2503.06749)
- Yang et al. R1-Onevision: Advancing Generalized Multimodal Reasoning through Cross-Modal Formalization. 2025. [arXiv:2503.10615](https://arxiv.org/abs/2503.10615)
- Peng et al. LMM-R1: Empowering 3B LMMs with Strong Reasoning Abilities Through Two-Stage Rule-Based RL. 2025. [arXiv:2503.07536](https://arxiv.org/abs/2503.07536)
- Feng et al. Video-R1: Reinforcing Video Reasoning in MLLMs. NeurIPS 2025. [arXiv:2503.21776](https://arxiv.org/abs/2503.21776)
- Liu et al. Stable and Efficient Single-Rollout RL for Multimodal Reasoning. CVPR 2026. [arXiv:2512.18215](https://arxiv.org/abs/2512.18215)
- Xie et al. SSL-R1: Self-Supervised Visual Reinforcement Post-Training for Multimodal Large Language Models. 2026. [arXiv:2604.20705](https://arxiv.org/abs/2604.20705)
- Zhou et al. Improving Generalization Robustness of Multimodal RLVR. 2026. [arXiv:2608.08802](https://arxiv.org/abs/2608.08802)
- Li et al. AdaC-GRPO: Towards Mastering Long-Horizon Visual Sudoku Puzzles via Adaptive Curriculum Learning. 2026. [arXiv:2610.13184](https://arxiv.org/abs/2610.13184)
- Gholami et al. Discover: Online Variance-Guided Data Discovery for Budgeted Multimodal GRPO. NeurIPS 2026. [arXiv:2611.11145](https://arxiv.org/abs/2611.11145)

**类 5 PRM 式过程验证推理**

- Wang et al. VisualPRM: An Effective Process Reward Model for Multimodal Reasoning. 2025. [arXiv:2503.10291](https://arxiv.org/abs/2503.10291)
- Ma et al. VideoVera: Verifiable Process Reward for Video Reasoning. 2026. [arXiv:2611.39100](https://arxiv.org/abs/2611.39100)
- Li et al. StructReward: Efficient Structured Process Rewards for Self-Correcting Multimodal Reasoning. 2026. [arXiv:2608.08326](https://arxiv.org/abs/2608.08326)
- Zhang et al. GM-PRM: A Generative Multimodal Process Reward Model for Multimodal Mathematical Reasoning. 2025. [arXiv:2508.04088](https://arxiv.org/abs/2508.04088)

**类 6 o3 式主动感知推理**

- Zheng et al. DeepEyes: Incentivizing "Thinking with Images" via Reinforcement Learning. ICLR 2026. [arXiv:2505.14362](https://arxiv.org/abs/2505.14362)
- Zhang et al. Adaptive Chain-of-Focus Reasoning via Dynamic Visual Search and Zooming for Efficient VLMs. 2025. [arXiv:2505.15436](https://arxiv.org/abs/2505.15436)
- Wang et al. Pixel Reasoner: Incentivizing Pixel-Space Reasoning with Curiosity-Driven Reinforcement Learning. 2025. [arXiv:2505.15966](https://arxiv.org/abs/2505.15966)
- Fan et al. GRIT: Teaching MLLMs to Think with Images. NeurIPS 2025. [arXiv:2505.15879](https://arxiv.org/abs/2505.15879)
- Zhu et al. ACTIVE-o3: Empowering MLLMs with Active Perception via Pure Reinforcement Learning. ICML 2026. [arXiv:2505.21457](https://arxiv.org/abs/2505.21457)
- Zhang et al. Thinking With Videos: Multimodal Tool-Augmented Reinforcement Learning for Long Video Reasoning. CVPR 2026. [arXiv:2508.04416](https://arxiv.org/abs/2508.04416)
- Bai et al. Qwen3-VL Technical Report. 2025. [arXiv:2511.21631](https://arxiv.org/abs/2511.21631)
- Yang et al. Deep But Reliable: Advancing Multi-turn Reasoning for Thinking with Images. 2026. [arXiv:2512.17306](https://arxiv.org/abs/2512.17306)
- Wang et al. GeoEyes: On-Demand Visual Focusing for Evidence-Grounded Understanding of Ultra-High-Resolution Remote Sensing Imagery. 2026. [arXiv:2602.14201](https://arxiv.org/abs/2602.14201)

**类 7 自进化推理**

- Wang et al. Vision-Zero: Scalable VLM Self-Improvement via Strategic Gamified Self-Play. ICLR 2026. [arXiv:2509.25541](https://arxiv.org/abs/2509.25541)
- Sunil et al. iReasoner: Trajectory-Aware Intrinsic Reasoning Supervision for Self-Evolving Large Multimodal Models. ACL 2026 Findings. [arXiv:2601.05877](https://arxiv.org/abs/2601.05877)
- Zhou et al. Mutually Adversarial Self-Training with Evolving Data for Unified Multimodal Models. 2026. [arXiv:2609.36224](https://arxiv.org/abs/2609.36224)
- Lee et al. Trinity: Self-Evolving Vision-Language Models with a Self-Verifier. 2026. [arXiv:2610.04469](https://arxiv.org/abs/2610.04469)
- Huang et al. Perturb, Repair, Verify: Self-Play Vision-Language Verifiers for Compositional Understanding. 2026. [arXiv:2611.05158](https://arxiv.org/abs/2611.05158)
- He et al. VisPlay: Self-Evolving Vision-Language Models from Images. CVPR 2026. [arXiv:2511.15661](https://arxiv.org/abs/2511.15661)
- Heakl et al. Program-Verified Self-Evolution for Vision-Language Models. 2026. [arXiv:2609.33855](https://arxiv.org/abs/2609.33855)

**类 8 隐式 latent 推理**

- Kang et al. Uni-LaDiR: Latent Diffusion Unifies Multimodal Reasoning. 2026. [arXiv:2609.19878](https://arxiv.org/abs/2609.19878)
- Jeon et al. Latent Reasoning in Continuous Space for Unified Multimodal Models. NeurIPS 2026. [arXiv:2610.42149](https://arxiv.org/abs/2610.42149)
- Chen et al. Look Before You Reason: Implicit Visual Thinking for Efficient Multimodal Reasoning. NeurIPS 2026. [arXiv:2610.27341](https://arxiv.org/abs/2610.27341)
- Luo et al. Mental Imagery That Matters: Curing Latent Collapse in Multimodal Reasoning. NeurIPS 2026. [arXiv:2611.10423](https://arxiv.org/abs/2611.10423)
- Li et al. Efficient Latent Reasoning for Vision-Language Model via Dynamics-Aware Quantization and Distillation. 2026. [arXiv:2611.25670](https://arxiv.org/abs/2611.25670)
- Lin et al. LIFE-VLR: Revisiting Formation, Evolution, and Readout in Visual Latent Reasoning. 2026. [arXiv:2611.39353](https://arxiv.org/abs/2611.39353)
- Wang et al. Monet: Reasoning in Latent Visual Space Beyond Images and Language. CVPR 2026. [arXiv:2511.21395](https://arxiv.org/abs/2511.21395)
- Yang et al. Machine Mental Imagery: Empower Multimodal Reasoning with Latent Visual Tokens. 2025. [arXiv:2506.17218](https://arxiv.org/abs/2506.17218)
- Li et al. Latent Visual Reasoning. 2025. [arXiv:2509.24251](https://arxiv.org/abs/2509.24251)

**类 9 视觉归因推理**

- Feng. VC-OPD: Visual Counterfactual On-Policy Distillation for Grounded Vision-Language Reasoning. 2026. [arXiv:2610.14939](https://arxiv.org/abs/2610.14939)
- Lei et al. Auxiliary Clues Aware's Geometry Problem Solving（AuxCA）. NeurIPS 2026. [arXiv:2611.30617](https://arxiv.org/abs/2611.30617)
- Wang et al. VC-OPD: Learning to See What Matters via Visual Cue On-Policy Self-Distillation. 2026. [arXiv:2611.32292](https://arxiv.org/abs/2611.32292)
- Cho et al. Are We Rewarding the Wrong Module? Module-Specific Policy Optimization for Multimodal Reinforcement Learning（MSPO）. 2026. [arXiv:2611.32687](https://arxiv.org/abs/2611.32687)
- Huang & Chen. ViCARD: Visual Credit Assignment with Reward-Gated Distillation for Multimodal Reasoning. 2026. [arXiv:2611.33437](https://arxiv.org/abs/2611.33437)
- Min et al. Find the Clue, Not the Scene: Rethinking Reasoning for Entity Recognition in Vision-Language Models（ClueRL）. 2026. [arXiv:2611.34681](https://arxiv.org/abs/2611.34681)
- Zhang et al. PRFT: Prefix Rejection Fine-Tuning for Multimodal Reasoning Distillation. 2026. [arXiv:2611.37223](https://arxiv.org/abs/2611.37223)
- Gao et al. Not All Tokens Should Be Treated Equally: Context Credits Reassignment（HiCCR）. NeurIPS 2026. [arXiv:2611.37368](https://arxiv.org/abs/2611.37368)
- Han et al. From Visual Affinity to Learning Credit in Multimodal Reinforcement Learning. 2026. [arXiv:2610.32324](https://arxiv.org/abs/2610.32324)
