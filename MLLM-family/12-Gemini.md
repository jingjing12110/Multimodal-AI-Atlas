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
status: draft
updated: 2026-12-06
latest: Gemini 4 Carbon / Neon / Hydrogen
encoder: 未公开；视觉 token 由 tile 计数与 media_resolution 档位两代契约决定
connector: 未公开
posenc: 未公开
backbone: 未公开；1.5 Pro 与 2.5 为 sparse MoE；Carbon / Argon / Neon / Hydrogen / Live 五条模型线
tokens_1024: 1032
fusion: 未公开；1.0 起联合训练文本、图像、音频与视频
posttrain: 未公开；2.5 起 thinking 预算可配置，3 代起改为 thinking_level 档位
note: 闭源模型。可核实的是视觉 token 的换算契约与上下文窗口的记账方式，encoder 与 backbone 未公开。tokens_1024 取 tile 制的 1,032，档位制下同一图像为 1,120。生成任务由图像、视频与世界三条独立产品线承担。
---
# Gemini 系列技术演进

Gemini 系列模型分理解与生成两类。理解模型接受文本、图像、音频与视频输入、输出文本，可核实内容是视觉 token 的换算契约与上下文窗口的记账方式。生成模型按输出模态分为图像、视频与世界三条线，与理解模型分开命名与下线，不作为其输出通路，可核实内容是各线的模态边界与型号命名。

## 1 Gemini 多模态理解模型

> [!summary] TL;DR
> Gemini 系列的架构与训练范式均未披露，可核实的是视觉 token 的换算契约与上下文窗口的记账方式。tile 制以每块固定的 token 数换算，宽高均不超过 384 px 的整图计 258 token，更大的图像按 768×768 切块、每块同计 258，token 数仅在 tile 边界阶跃而不随面积连续增长，1,024² 为 1,032。该常数在 2.5 代文档中给出，1.5 报告的视频 token 数反解得逐帧 258，与之吻合。2.5 代另设逐帧 66 token 的低分辨率档，使 1M 窗口可容纳的视频由约 1 小时升至约 3 小时。3 代起图像改用 `media_resolution` 档位制，token 数由档位给定而与尺寸脱钩，取值为 280 / 560 / 1,120 / 2,240，同一请求内可逐内容项混用。视频 token 数为采样帧率乘逐帧 token 再加音频速率，逐帧取 70 或 280、音频取 25 token/s 时，1 fps 下每秒成本分别为 95 与 305，与文档给出的约 100 与约 300 token/s 相符。上下文窗口自 2.5 起输入与输出分别记账，4 代将输入、思考与输出并入同一个 1,048,576 token 的窗口。

```mermaid
timeline
    title Gemini 理解线版本线（多模态相关节点）
    2023-12 : Gemini 1.0（Ultra / Pro / Nano）: 联合训练文本、图像、音频与视频，32K 上下文
    2024-02 : Gemini 1.5 Pro : 上下文由 32K 升至 2M，检索测试延伸至 10M
    2024-05 : Gemini 1.5 Pro（新版）与 1.5 Flash : Flash 在线蒸馏自 Pro
    2024-12 : Gemini 2.0 Flash 与 2.0 Flash Thinking : 推理时计算进入主线
    2025-02 : Gemini 2.0 Flash 与 2.0 Flash-Lite 转正式版 : 原生工具调用；2.0 Pro 仅以实验版存在
    2025-06 : Gemini 2.5 Pro / Flash 转正式版 : thinking 预算可配；输入与输出分别记账；引入逐帧 66 token 的低分辨率档
    2025-11 : Gemini 3 Pro : thinking 预算改为 thinking_level 档位
    2026-02 : Gemini 3.1 Pro 与 3.1 Flash-Lite : 逐内容项设置 media_resolution
    2026-07 : Gemini 3.6 Flash、3.5 Flash-Lite
    2026-08 : Gemini 3.7 Flash
    2026-09 : Gemini 3.8 Flash : agentic 视频理解开放
    2026-10 : Gemini 4 Argon : 输入、思考与输出共用 1,048,576
    2026-11 : Gemini 4 Carbon / Hydrogen / Neon
    2026-12 : Gemini 4 Live
```

| Model                                                                                  | 输入模态                            | thinking 配置                                                                                                                   | 图像与文档 token 契约                                                                  | 视频 token 契约                                                        |
| -------------------------------------------------------------------------------------- | ------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| Gemini 1.0 Ultra / Pro / Nano                                                          | 文本、图像、音频、视频                     | 无                                                                                                                             |                                                                                 | 1 fps 帧序列                                                          |
| Gemini 1.5 Pro / Flash                                                                 | 同上                              | 无                                                                                                                             | 384 px 阈值加 768² tile，每块 258 token                                               | 1 fps，逐帧同上（9.9M token / 37,994 帧反解）                                |
| Gemini 2.0 Flash / Flash-Lite、2.0 Pro（实验版）                                             | 同上                              | 2.0 Flash Thinking 为独立变体                                                                                                      | 同上                                                                              | 同上                                                                 |
| Gemini 2.5 Pro / Flash / Flash-Lite                                                    | 同上                              | ==thinking 预算按 token 数设定==                                                                                                    | 同上                                                                              | ==引入低分辨率档，逐帧 66；1M 窗口容纳约 3 小时==                                    |
| Gemini 3 Pro / Flash、3.1 Pro / Flash-Lite、3.5 Flash / Flash-Lite、3.6 / 3.7 / 3.8 Flash | 同上，另收 PDF 与 Office、OpenDocument | ==thinking 预算改为 thinking_level 档位==；3 Pro、3 Flash 与 3.1 Pro 默认 high，3.6 与 3.8 Flash 默认 medium，3.1 与 3.5 Flash-Lite 默认 minimal | ==改为档位制，与尺寸脱钩==：图像 280 / 560 / 1,120 / 2,240，省略时同 1,120；PDF 默认 560，`high` 1,120 | ==逐帧 70（省略、`low` 与 `medium`）或 280（`high`）；agentic 模式按需取帧，至多省 88%== |
| Gemini 4 Argon / Carbon / Neon / Hydrogen                                              | 同上                              | ==Carbon 与 Argon 默认 medium，Neon 与 Hydrogen 默认 high，均支持 xhigh==                                                                | 同 3 代；==`ultra_high` 仅可逐内容项设置==                                                 | 同 3 代                                                              |
| Gemini 4 Live                                                                          | 文本、图像、音频、视频                     | ==单端点合并 3.8 Live 与 3.8 Live Extended Thinking==；省略或设 minimal 为快速对话，设 low 至 high 为后台推理；输入输出均为音频流                               |                                                                                 | 视频输入可触发 Proactive Video                                            |

## 2 Gemini 视觉生成模型

> [!summary] TL;DR
> 视觉生成是与理解模型并列的三条产品线，命名与下线节奏均与理解模型无关。图像线为 Nano Banana 系列，2025-05 以预览形态出现，2025-10 进入 Gemini 命名体系，2026-10 的 `gemini-nano-banana-2.1` 起型号改用专名。在役四个型号分两档，分辨率覆盖 1K 至 4K，宽高比至 1:8 与 8:1。视频线原为 Veo，2026-10 全部变体下线后统一至 Gemini Omni，后者沿时长与条件化演进，单次生成上限由 3 至 10 秒升至 3 至 15 秒，并加入首尾帧插值与逐轮延长。世界生成为 Genie，输出连续推流的视频与同步音频，是三条线中唯一可在会话中途改变内容的。三条线均不接受任意的理解请求，输入限于文本与图像。

```mermaid
timeline
    title Gemini 视觉生成线版本线
    2025-04 : Veo 2.0 : 视频线前身
    2025-05 : 图像生成预览 : gemini-2.0-flash-preview-image-generation 与 gemini-2.5-flash-image-preview
    2025-06 : Imagen 4 : 图像线的独立品牌
    2025-07 : Veo 3.0 预览 : 引入原生音频
    2025-10 : Nano Banana（gemini-2.5-flash-image）: 图像生成与编辑进入 Gemini 命名体系
    2025-10 : Veo 3.1 预览
    2025-11 : Nano Banana Pro（gemini-3-pro-image-preview）
    2026-02 : Nano Banana 2（gemini-3.1-flash-image-preview）: 2026-05 转正式版并支持视频转图像
    2026-06 : Gemini Omni Flash 预览 : 视频线并入 Omni
    2026-08 : Imagen 4 全系下线，替换为 Nano Banana 2.1
    2026-08 : Gemini Omni 1.1 Flash 正式版 : 延长、首尾帧、分辨率控制
    2026-10 : Nano Banana 2.1 正式版 : 型号改用专名
    2026-10 : Veo 全系下线，统一至 Gemini Omni 1.2
    2026-11 : Gemini Omni 1.2 Flash 正式版
    2026-11 : Genie 4 正式版 : 实时交互世界生成
```

| 线   | 输入 → 输出            | 在役型号                                                                                                                                                                                                                |
| --- | ------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 图像  | 文本、图像 → 图像         | Nano Banana 2.1（`gemini-nano-banana-2.1`，1K 至 4K，宽高比至 1:8 与 8:1，唯一支持视频转图像）、Nano Banana 2（`gemini-3.1-flash-image`）、Nano Banana 2 Lite（`gemini-3.1-flash-lite-image`）、Nano Banana Pro（`gemini-3-pro-image`，4K） |
| 视频  | 文本、图像 → 视频         | Gemini Omni 1.2 Flash（3 至 15 秒，逐轮延长至 30 秒，至多 6 张参考图）                                                                                                                                                              |
| 世界  | 文本、16:9 图像 → 视频与音频 | Genie 4（24 fps，48 kHz 立体声，WebRTC 与 WebSocket 推流）                                                                                                                                                                  |


## 参考文献

- Gemini Team, Google. *Gemini: A Family of Highly Capable Multimodal Models*. 2023. https://arxiv.org/abs/2312.11805
- Gemini Team, Google. *Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context*. 2024. https://arxiv.org/abs/2403.05530
- Comanici et al., Google. *Gemini 2.5: Pushing the Frontier with Advanced Reasoning, Multimodality, Long Context, and Next Generation Agentic Capabilities*. 2025. https://arxiv.org/abs/2507.06261
- Google. *Understand and count tokens*（tile 阈值、视频两档与音频速率、窗口记账）. Gemini API Docs. https://ai.google.dev/gemini-api/docs/tokens
- Google. *Media resolution*（四档取值、逐内容项设置、PDF 与视频的档位映射）. https://ai.google.dev/gemini-api/docs/media-resolution
- Google. *Video understanding*（static 与 agentic 两种处理模式、裁剪区间与自定义帧率）. https://ai.google.dev/gemini-api/docs/video-understanding
- Google. *Gemini thinking*（各模型的默认档与可选档）. https://ai.google.dev/gemini-api/docs/thinking
- Google. *Models*（理解模型与图像、视频、世界生成各线的分组与模态覆盖）. Gemini API Docs. https://ai.google.dev/gemini-api/docs/models
- Google. *Gemini deprecations*（各线模型的 Release date 与关停日期）. https://ai.google.dev/gemini-api/docs/deprecations
- Google. *Release notes*（生成线各版本的发布与能力变更）. https://ai.google.dev/gemini-api/docs/changelog
