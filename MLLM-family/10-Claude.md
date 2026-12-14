---
tags:
  - mllm/family
  - mllm/claude
aliases:
  - Claude 3
  - Claude Opus 4.5
  - Claude Opus 5.5
  - Claude Fable 5.2
family: Claude
org: Anthropic
years: 2024–2026
status: draft
updated: 2026-12-06
latest: Claude Opus 5.5 / Claude Fable 5.2
encoder: 未公开；图像按 28×28 patch 划分为 visual token
connector: 未公开
posenc: 未公开
backbone: 未公开；Opus / Sonnet / Haiku / Fable / Mythos 五条模型线
tokens_1024: 1369
fusion: 未公开
posttrain: 未公开；effort 控制推理预算，thinking 能否关闭随模型线而异
note: 闭源模型。可核实的是视觉输入契约，encoder 与 backbone 结构未公开。
---
# Claude 系列技术演进

> [!summary] TL;DR
> Claude 系列的模型架构、训练范式与数据工程均未披露，可核实者仅视觉输入契约。图像按 28×28 px patch 覆盖计数，占 $\lceil W/28\rceil\lceil H/28\rceil$ 个 visual token，1,024² 为 1,369 个，patch 边长跨代恒定，故该值不随版本变化。每图同时受长边与 token 两项上限约束，常规图像由 token 上限决定，长边上限仅约束细长输入。分辨率档仅在 4.7 变更一次，由 1,568 px 与 1,568 token 升至 2,576 px 与 4,784 token。缩放由服务端静默执行，返回坐标位于缩放后图像的坐标系，须按比例反算。PDF 页图不随档位变化，至多 1,568 个 visual token。

```mermaid
timeline
    title Claude 版本线（多模态相关节点）
    2024-03 : Claude 3（Opus / Sonnet / Haiku）: 图像输入进入全线
    2024-06 : Claude 3.5 Sonnet
    2024-10 : Claude 3.5 Sonnet（新版）: computer use，截图输入与坐标输出
    2025-02 : Claude 3.7 Sonnet : extended thinking
    2025-05 至 2025-10 : Claude 4、Opus 4.1、Sonnet 4.5、Haiku 4.5 : 契约不变，仍为 Standard 档
    2025-11 : Claude Opus 4.5 : effort 参数
    2026-02 : Claude Opus 4.6 / Sonnet 4.6 : 1M 上下文；adaptive thinking
    2026-04 : Claude Opus 4.7 : 引入 High-resolution 档，2,576 px 与 4,784 token
    2026-05 至 2026-07 : Claude Opus 4.8、Sonnet 5、Opus 5 : 契约不变，沿用 High-resolution 档
    2026-06 : Claude Fable 5 / Mythos 5 : 新增两条模型线
    2026-09 : Claude Sonnet 5.5 : between_tools 关闭前置思考，disabled 被拒
    2026-09 至 2026-11 : Claude Fable 5.1 / Mythos 5.1、Opus 5.5、Haiku 5.5、Fable 5.2 / Mythos 5.2 : thinking 常开或 high 及以下可关闭，契约不变
```

| Model | thinking 配置 | 分辨率档 | 长边 / token 上限 | PDF 页图上限 |
| --- | --- | --- | --- | --- |
| Claude 3（Opus / Sonnet / Haiku） | 无 | Standard | 1,568 px / 1,568 | 1,568 |
| Claude 3.5 Sonnet | 无 | Standard | 1,568 px / 1,568 | 1,568 |
| Claude 3.7 Sonnet | extended thinking | Standard | 1,568 px / 1,568 | 1,568 |
| Claude 4、Opus 4.1、Sonnet 4.5 | 仅 extended thinking | Standard | 1,568 px / 1,568 | 1,568 |
| Claude Haiku 4.5 | 仅 extended thinking，不支持 effort | Standard | 1,568 px / 1,568 | 1,568 |
| Claude Opus 4.5 | 仅 extended thinking，可叠加 effort | Standard | 1,568 px / 1,568 | 1,568 |
| Claude Opus 4.6 / Sonnet 4.6 | adaptive，默认关闭，`budget_tokens` 已弃用 | Standard | 1,568 px / 1,568 | 1,568 |
| Claude Opus 4.7 / 4.8 | adaptive，默认关闭 | ==High-resolution== | ==2,576 px / 4,784== | 1,568 |
| Claude Fable 5 / Mythos 5 | ==adaptive，常开== | High-resolution | 2,576 px / 4,784 | 1,568 |
| Claude Sonnet 5 | adaptive，可关闭 | High-resolution | 2,576 px / 4,784 | 1,568 |
| Claude Opus 5 | adaptive，high 及以下可关闭 | High-resolution | 2,576 px / 4,784 | 1,568 |
| Claude Fable 5.1 / Mythos 5.1、Opus 5.5、Fable 5.2 / Mythos 5.2 | adaptive，常开 | High-resolution | 2,576 px / 4,784 | 1,568 |
| Claude Sonnet 5.5 | ==adaptive，`between_tools` 关闭前置思考，`disabled` 被拒== | High-resolution | 2,576 px / 4,784 | 1,568 |
| Claude Haiku 5.5 | adaptive，high 及以下可关闭 | High-resolution | 2,576 px / 4,784 | 1,568 |


## 参考文献

- Anthropic. *Vision*. Claude Platform Docs. https://platform.claude.com/docs/en/build-with-claude/vision
- Anthropic. *Coordinates and bounding boxes*. Claude Platform Docs. https://platform.claude.com/docs/en/build-with-claude/vision-coordinates
- Anthropic. *PDF support*. Claude Platform Docs. https://platform.claude.com/docs/en/build-with-claude/pdf-support
- Anthropic. *Model deprecations*. https://platform.claude.com/docs/en/about-claude/model-deprecations
