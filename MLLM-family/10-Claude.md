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
latest: Claude Opus 5.5 / Claude Fable 5.2
encoder:
  - 未公开
connector:
  - 未公开
backbone:
  - 未公开
fusion: 未公开
posenc:
  - 未公开
resolution:
  - Standard（1,568 px / 1,568 tokens）
  - High-resolution（2,576 px / 4,784 tokens）
tokens_1024: 1369
posttrain:
  - 未公开
status: draft
updated: 2026-12-16
note: 高亮表示该版本重点引入或改进的内容，— 表示未重点涉及或缺少明确依据。
---
# Claude 系列技术演进

> [!summary] TL;DR
> Claude 系列尚未完整披露视觉编码器、跨模态融合架构及多模态训练方法。根据官方公布的视觉 token 计数规则，每个 visual token 对应 $28\times28$ 像素区域，缩放后尺寸为 $W\times H$ 的图像占 $\lceil W/28\rceil\lceil H/28\rceil$ 个 visual token，$1024^2$ 图像对应 1,369 个。Claude Opus 4.7 引入 High-resolution 档，将单图长边上限由 1,568 px 提升至 2,576 px，视觉 token 上限由 1,568 提升至 4,784（3.05×）。

```mermaid
timeline
    title Claude 版本线（多模态相关节点）
    2024-03 : Claude 3（Opus / Sonnet / Haiku）: 图像输入进入全线
    2024-06 : Claude 3.5 Sonnet
    2024-10 : Claude 3.5 Sonnet（新版）: computer use，截图输入与坐标输出
    2025-02 : Claude 3.7 Sonnet : extended thinking
    2025-05 : Claude 4 : Standard 档
    2025-08 : Claude Opus 4.1
    2025-09 : Claude Sonnet 4.5
    2025-10 : Claude Haiku 4.5
    2025-11 : Claude Opus 4.5 : effort 参数
    2026-02 : Claude Opus 4.6 / Sonnet 4.6 : 1M 上下文；adaptive thinking
    2026-04 : Claude Opus 4.7 : 引入 High-resolution 档，2,576 px 与 4,784 token
    2026-05 : Claude Opus 4.8 : 沿用 High-resolution 档
    2026-06 : Claude Sonnet 5
    2026-06 : Claude Fable 5 / Mythos 5 : 新增两条模型线
    2026-07 : Claude Opus 5
    2026-09 : Claude Sonnet 5.5 : between_tools 关闭前置思考，disabled 被拒
    2026-09 : Claude Fable 5.1 / Mythos 5.1 : thinking 常开或 high 及以下可关闭
    2026-10 : Claude Opus 5.5
    2026-11 : Claude Haiku 5.5
    2026-11 : Claude Fable 5.2 / Mythos 5.2
```

| 对比维度 | Standard | High-resolution |
| --- | --- | --- |
| 代表模型 | Claude 3 至 4.6 | Claude Opus 4.7 及后续模型 |
| Patch Size | $28\times28$ px | $28\times28$ px |
| 视觉 Token 计算 | $\lceil W/28\rceil\lceil H/28\rceil$ | $\lceil W/28\rceil\lceil H/28\rceil$ |
| 最大长边 | 1,568 px | ==2,576 px（1.64×）== |
| 最大视觉 Token 数 | 1,568 | ==4,784（3.05×）== |
| $1024\times1024$ 输入 | $1024\times1024$（1,369） | $1024\times1024$（1,369） |
| $1920\times1080$ 输入 | $1456\times819$（1,560） | $1920\times1080$（2,691） |
| $3840\times2160$ 输入 | $1456\times819$（1,560） | $2576\times1449$（4,784） |


---

## 参考文献

- Anthropic. Vision. Claude Platform Docs. [platform.claude.com/docs/en/build-with-claude/vision](https://platform.claude.com/docs/en/build-with-claude/vision)
- Anthropic. PDF support. Claude Platform Docs. [platform.claude.com/docs/en/build-with-claude/pdf-support](https://platform.claude.com/docs/en/build-with-claude/pdf-support)
- Anthropic. Extended thinking. Claude Platform Docs. [platform.claude.com/docs/en/build-with-claude/extended-thinking](https://platform.claude.com/docs/en/build-with-claude/extended-thinking)
- Anthropic. Adaptive thinking. Claude Platform Docs. [platform.claude.com/docs/en/build-with-claude/adaptive-thinking](https://platform.claude.com/docs/en/build-with-claude/adaptive-thinking)
- Anthropic. Computer use tool. Claude Platform Docs. [platform.claude.com/docs/en/agents-and-tools/tool-use/computer-use-tool](https://platform.claude.com/docs/en/agents-and-tools/tool-use/computer-use-tool)
- Anthropic. Model deprecations. Claude Platform Docs. [platform.claude.com/docs/en/about-claude/model-deprecations](https://platform.claude.com/docs/en/about-claude/model-deprecations)
