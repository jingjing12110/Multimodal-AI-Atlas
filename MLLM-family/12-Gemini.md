---
tags:
  - mllm/family
  - mllm/gemini
aliases:
  - Gemini 1.0
  - Gemini 1.5
  - Gemini 2.5
  - Gemini 3
  - Gemini 4 Carbon
  - Nano Banana
family: Gemini
org: Google DeepMind
years: 2023–2026
latest: Gemini 4 Carbon / Neon / Hydrogen / Live
encoder:
  - 未公开
connector:
  - 未公开
backbone:
  - Sparse MoE Transformer（Gemini 1.5 Pro、Gemini 2.5）
fusion: 原生多模态联合训练，具体融合机制未公开
posenc:
  - 未公开
resolution:
  - Tile-based（768 × 768 px）
  - media_resolution（280 / 560 / 1120 / 2240 tokens）
tokens_1024: 1032
posttrain:
  - 监督微调（SFT）、奖励建模（RM）与强化学习（RL）（Gemini 2.5）
status: draft
updated: 2026-12-16
note: 高亮表示该版本重点引入或改进的内容，— 表示不支持或缺少明确依据。
---
# Gemini 系列技术演进

[[#1 Gemini 多模态理解模型|多模态理解]] · [[#2 Gemini 视觉生成模型|视觉生成]] · [[#参考文献|文献]]

## 1 Gemini 多模态理解模型

> [!summary] TL;DR
> Gemini 自 1.0 起联合训练文本、图像、音频与视频。1.5 Pro 采用稀疏混合专家（Sparse MoE）架构，将多模态上下文扩展至百万 token 规模。图像输入由按分块数量计量逐步演进为通过 `media_resolution` 指定视觉 token 预算。视频理解还需考虑采样帧率。在相同的上下文预算下，提高单帧分辨率或增加采样频率都会缩短可处理的视频时长。

```mermaid
timeline
    title Gemini 版本线（多模态理解）
    2023-12 : Gemini 1.0（Ultra / Pro / Nano）: 原生多模态联合训练
    2024-02 : Gemini 1.5 Pro : Sparse MoE，百万级上下文与长视频理解
    2024-05 : Gemini 1.5 Flash : 从 Pro 在线蒸馏
    2024-12 : Gemini 2.0 Flash / Flash Thinking : 原生工具调用与推理时计算
    2025-02 : Gemini 2.0 Flash-Lite / Pro
    2025-06 : Gemini 2.5 Pro / Flash : 可配置思考预算，低分辨率视频每帧 66 token
    2025-11 : Gemini 3 Pro : 通过 thinking_level 控制推理强度，media_resolution 控制媒体预算
    2025-12 : Gemini 3 Flash
    2026-02 : Gemini 3.1 Pro : 支持逐内容项设置 media_resolution
    2026-03 : Gemini 3.1 Flash-Lite
    2026-07 : Gemini 3.6 Flash / 3.5 Flash-Lite
    2026-08 : Gemini 3.7 Flash
    2026-09 : Gemini 3.8 Flash : 视频理解支持按需取帧
    2026-10 : Gemini 4 Argon : 输入、思考与输出共用上下文窗口
    2026-11 : Gemini 4 Carbon / Hydrogen / Neon
    2026-12 : Gemini 4 Live : 实时多模态交互
```

**Tile-based 与 Media Resolution 机制对照表**

| 对比维度 | Tile-based | Media Resolution |
| --- | --- | --- |
| 代表模型 | Gemini 2.5 | Gemini 3 / 4 |
| 预算依据 | 图像尺寸与分块数量 | 指定分辨率档位 |
| 计量单元 | $768\times768$ px tile | 单张图像 |
| Token 计算 | $258N$ | 按档位分配预算 |
| 分辨率控制 | 根据输入尺寸自动分块 | `low` / `medium` / `high` / `ultra_high` |
| 计量特征 | 随分块数量阶梯式变化 | 同一档位采用统一的 token 预算 |
| $384^2$ 输入 | 258 | 1,120（high） |
| $1024^2$ 输入 | 1,032 | 1,120（high） |
| $2048^2$ 输入 | 2,322 | 1,120（high） |

**视频采样与 Token 预算对照表**

| 对比维度 | Low / Medium | High |
| --- | ---: | ---: |
| 单帧视觉 Token | 70 | 280 |
| 单秒音频 Token | 25 | 25 |
| 默认采样帧率 | 1 fps | 1 fps |
| 每秒 Token（含音频） | 95 | 305 |
| 1 min 视频 | 5,700 | 18,300 |
| 10 min 视频 | 57,000 | 183,000 |
| 1 h 视频 | 342,000 | 1,098,000 |
| 1M Token 理论可容纳时长 | 约 175 min | 约 55 min |


## 2 Gemini 视觉生成模型

> [!summary] TL;DR
> Nano Banana 支持图像生成与编辑。Veo 与 Gemini Omni 将生成扩展至时间维度，支持音视频生成、首尾帧条件控制与视频延长。Genie 面向实时交互环境，根据用户持续输入的动作与指令生成后续场景。

```mermaid
timeline
    title Gemini 版本线（视觉生成）
    2025-04 : Veo 2.0 : 文本与图像条件下的视频生成
    2025-05 : Gemini 2.0 Flash 图像生成预览
    2025-06 : Imagen 4
    2025-07 : Veo 3.0 : 原生音视频联合生成
    2025-08 : Gemini 2.5 Flash Image（Nano Banana）: 图像生成与编辑
    2025-10 : Veo 3.1 : 参考图像、首尾帧控制与视频延长
    2025-11 : Nano Banana Pro
    2026-02 : Nano Banana 2
    2026-06 : Gemini Omni Flash
    2026-08 : Gemini Omni 1.1 Flash : 视频延长、首尾帧与分辨率控制
    2026-10 : Nano Banana 2.1
    2026-11 : Gemini Omni 1.2 Flash : 多图参考与视频延长
    2026-11 : Genie 4 : 实时交互式世界生成
```

**视觉生成任务与条件控制方式对照表**

| 对比维度 | 图像生成 | 视频生成 | 交互式世界生成 |
| --- | --- | --- | --- |
| 代表模型 | Nano Banana | Veo / Gemini Omni | Genie |
| 生成对象 | 静态图像 | 连续视频片段 | 动态交互环境 |
| 输入条件 | 文本、参考图像等 | 文本、参考图像、首尾帧等 | 初始场景与持续交互指令 |
| 时间建模需求 | 单幅图像 | 跨帧时序一致性 | 持续状态演化 |
| 控制方式 | 局部编辑、多图参考 | 首尾帧控制、视频延长 | 实时动作与交互反馈 |
| 核心技术问题 | 语义与空间一致性 | 运动与时序一致性 | 状态持续性与交互响应 |

---

## 参考文献

- Gemini Team, Google. [Gemini: A Family of Highly Capable Multimodal Models](https://arxiv.org/abs/2312.11805). 2023.
- Gemini Team, Google. [Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context](https://arxiv.org/abs/2403.05530). 2024.
- Comanici et al., Google. [Gemini 2.5: Pushing the Frontier with Advanced Reasoning, Multimodality, Long Context, and Next Generation Agentic Capabilities](https://storage.googleapis.com/deepmind-media/gemini/gemini_v2_5_report.pdf). 2025.
- Google. [Understand and count tokens](https://ai.google.dev/gemini-api/docs/tokens). Gemini API Docs.
- Google. [Media resolution](https://ai.google.dev/gemini-api/docs/media-resolution). Gemini API Docs.
- Google. [Video understanding](https://ai.google.dev/gemini-api/docs/video-understanding). Gemini API Docs.
- Google. [Gemini thinking](https://ai.google.dev/gemini-api/docs/thinking). Gemini API Docs.
- Google. [Models](https://ai.google.dev/gemini-api/docs/models). Gemini API Docs.
- Google. [Gemini deprecations](https://ai.google.dev/gemini-api/docs/deprecations). Gemini API Docs.
- Google. [Release notes](https://ai.google.dev/gemini-api/docs/changelog). Gemini API Docs.
