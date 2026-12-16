---
tags:
  - mllm/family
  - mllm/gpt
aliases:
  - GPT-4V
  - GPT-4o
  - GPT-5
  - GPT-6
  - GPT-Image
family: GPT
org: OpenAI
years: 2023–2026
latest: GPT-6.3 Astra、GPT-6.2 Sol、GPT-6.1 Terra、GPT-6 Luna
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
  - tile（512 × 512 px，high / auto）
  - patch（32 × 32 px，尺寸上限随型号与 detail 档位变化）
tokens_1024: 1229
posttrain:
  - 未公开
status: draft
updated: 2026-12-16
note: 高亮表示该版本重点引入或改进的内容，— 表示不支持或缺少明确依据。
---
# GPT 系列技术演进

[[#1 GPT 多模态理解模型|多模态理解]] · [[#2 GPT 图像生成与编辑模型|图像生成与编辑]] · [[#参考文献|文献]]

## 1 GPT 多模态理解模型

> [!summary] TL;DR
> GPT-4o 采用单一模型对文本、视觉与音频进行端到端训练，视觉编码器和跨模态融合方式尚未公开。图像输入计量从 tile 制逐步转向 patch 制，分块粒度更细，部分型号还通过 patch 预算限制处理后的图像尺寸。

```mermaid
timeline
    title GPT 版本线（多模态理解）
    2023-09 : GPT-4V : 支持图像输入
    2024-04 : GPT-4 Turbo with vision
    2024-05 : GPT-4o : 文本、视觉与音频端到端联合训练
    2024-12 : o1 : API 支持视觉输入
    2025-04 : GPT-4.1 / 4.1 mini : 4.1 沿用 tile 制；mini 采用 patch 制
    2025-08 : GPT-5 : 沿用 tile 制
    2025-11 : GPT-5.1 : 沿用 tile 制
    2025-12 : GPT-5.2 : 转为 patch 制
    2026-03 : GPT-5.4 : 引入 original，auto 同 high
    2026-04 : GPT-5.5 : low 限制为 512 × 512 px，auto 改同 original
    2026-07 : GPT-5.6 : original 长边上限提至 65,535 px，patch 超 30,000 即拒绝
    2026-09 : GPT-6 Astra / Sol / Luna : high 放宽长边上限，patch 预算不变
    2026-09 : GPT-6.1 Sol / Terra
    2026-11 : GPT-6.2 Astra / Sol
    2026-12 : GPT-6.3 Astra
```

**Tile-based 与 Patch-based 机制对照表**

| 对比维度 | Tile-based | Patch-based |
| --- | --- | --- |
| 代表模型 | GPT-4o、GPT-4.1、GPT-5 | GPT-4.1 mini、GPT-5.2、GPT-6 Astra |
| 计量粒度 | $512\times512$ px | $32\times32$ px |
| 图像分块数 $N$ | $\lceil W/512\rceil\lceil H/512\rceil$ | $\lceil W/32\rceil\lceil H/32\rceil$ |
| Token 计算 | $B+C\cdot N$ | $\lceil\alpha N\rceil$ |
| 分辨率约束 | 长边与短边上限（`high`） | 最大边长与 patch 预算随型号及档位变化 |
| 分辨率调节 | 先限制长边，再按需缩短短边，保持宽高比 | 根据尺寸上限与 patch 预算等比缩放 |
| 计量特征 | 较粗粒度的阶梯变化 | 较细粒度的阶梯变化 |
| $1024^2$ 输入 | 765（GPT-4o，`high`） | 1,229（GPT-6 Astra，`high`） |
| $2048^2$ 输入 | 765（GPT-4o，`high`） | 3,000（GPT-6 Astra，`high`） |


## 2 GPT 图像生成与编辑模型

> [!summary] TL;DR
> GPT-Image 系列接受文本与图像输入，支持图像生成与编辑。2.5 引入 Sunburst 和 Flare 两种变体，`quality` 新增 `xhigh` 与 `max`。2.6 将渲染前的规划与输出质量分开控制，前者由 `complexity` 调节，后者由 `quality` 调节。

```mermaid
timeline
    title GPT 版本线（图像生成与编辑）
    2025-04 : gpt-image-1
    2025-10 : gpt-image-1-mini : 低成本变体
    2025-12 : gpt-image-1.5
    2026-04 : gpt-image-2 : 灵活尺寸与高保真图像输入，8 月支持透明背景
    2026-09 : gpt-image-2.5 Sunburst / Flare : 扩展输出质量档位
    2026-11 : gpt-image-2.6 Sunburst / Flare : 新增 complexity，支持 SVG 与 GIF 动图输出
```

---

## 参考文献

- OpenAI. [GPT-4V System Card](https://openai.com/index/gpt-4v-system-card/). 2023-09-25.
- OpenAI. [Hello GPT-4o](https://openai.com/index/hello-gpt-4o/). 2024-05-13.
- OpenAI. [OpenAI o1 and new tools for developers](https://openai.com/index/o1-and-new-tools-for-developers/). 2024-12-17.
- OpenAI. [Images and vision](https://developers.openai.com/api/docs/guides/images-vision). API Docs.
- OpenAI. [Image generation](https://developers.openai.com/api/docs/guides/image-generation). API Docs.
- OpenAI. [GPT-Image-2.5 Sunburst](https://developers.openai.com/api/docs/models/gpt-image-2.5-sunburst) 与 [GPT-Image-2.6 Sunburst](https://developers.openai.com/api/docs/models/gpt-image-2.6-sunburst). API Docs.
- OpenAI. [Models](https://developers.openai.com/api/docs/models). API Docs.
