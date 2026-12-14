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
status: draft
updated: 2026-12-06
latest: GPT-6.2 Astra / Sol、GPT-6.1 Terra、GPT-6 Luna
encoder: 未公开
connector: 未公开
posenc: 未公开
backbone: 未公开；Astra / Sol / Terra / Luna / Cyber 五条模型线与 GPT-Image 生成线分离
tokens_1024: 1229
fusion: "GPT-4 Turbo with vision 为接在既有文本模型之后的视觉输入；GPT-4o 为单一模型端到端训练文本、视觉与音频；4.1 代及以后未公开"
posttrain: 未公开；reasoning effort 可配置
note: 闭源模型。可核实的是图像到 token 的两代换算契约，encoder 与 backbone 未公开。图像生成由独立的 GPT-Image 线承担，该线不接受理解请求。
---
# GPT 系列技术演进

GPT 系列模型分理解与生成两类。理解模型接受文本与图像输入、输出文本，生成模型接受文本与图像输入、输出图像。两者的权重与解码通路不共享，接口上以工具调用衔接。可核实的内容即两组接口契约，一为图像到 token 的换算，一为生成参数的分层与变体划分。

## 1 GPT 多模态理解模型

> [!summary] TL;DR
> GPT 系列的视觉契约可核实者仅图像到 token 的两代换算。tile 制先将图像缩至 2,048 px 以内、短边缩至 768 px，再按 512² 方块计数，token 数为 base token 与 tile 数乘 tile token 之和。patch 制按 32×32 覆盖计数，所得 patch 数乘模型乘数后向上取整，先受像素长边上限约束，再受 patch 预算约束。patch 制由 4.1 代 mini 变体先行引入，自 5.2 起成为主线。`detail` 四档中以 `auto` 为省略时的默认值，其语义随模型线而异，`low` 亦不必然比 `high` 省 token。处理后超过 30,000 patch 的请求被拒绝，不作缩放。1,024² 为 1,229 个 token。融合时机仅 4o 的发布文档有载，为单一模型端到端训练文本、视觉与音频，此后各代未再披露。

```mermaid
timeline
    title GPT 理解线版本线（多模态相关节点）
    2024-04 : GPT-4 Turbo with vision : 首次图像输入
    2024-05 : GPT-4o : 单一模型端到端训练文本、视觉与音频；tile 制，base 85 与 tile 170
    2024-09 : o1 系列 : 推理模型进入 tile 制，base 75 与 tile 150
    2025-04 : GPT-4.1 / 4.1-mini : mini 变体首次引入 patch 制
    2025-08 : GPT-5 : tile 制，base 70 与 tile 140
    2025-12 : GPT-5.2 : patch 制成为主线
    2026-03 : GPT-5.4 : 引入 original 档，auto 同 high
    2026-04 : GPT-5.5 : low 改为 512²，original 改为 10,000 patch 与 6,000 px，auto 改同 original
    2026-07 : GPT-5.6 : original 放宽至 65,535 px，引入 30,000 patch 拒绝
    2026-09 至 2026-11 : GPT-6 Astra 与 Sol / Luna、GPT-6.1 Sol / Terra、GPT-6.2 Astra / Sol : Astra 的 high 放宽至 65,535 px 长边，其余型号的契约未再披露
```

| Model                         | 制式          | 每图 token                                             | `detail` 档                       | 尺寸与 patch 预算                                                                                                         |
| ----------------------------- | ----------- | ---------------------------------------------------- | -------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| GPT-4 Turbo with vision       | tile 制      | 现行文档未列常数                                             | low / high / auto                | 2,048²；短边缩至 768 px；`auto` 同 `high`                                                                                    |
| GPT-4o / GPT-4o mini          | tile 制      | base 85 + 170 × tile 数；mini 为 2,833 + 5,667 × tile 数 | low / high / auto                | 同上；`low` 只计 base，与尺寸无关                                                                                               |
| o1 / o1-pro / o3              | tile 制      | base 75 + 150 × tile 数                               | low / high / auto                | 同上                                                                                                                   |
| GPT-4.1                       | tile 制      | base 85 + 170 × tile 数                               | low / high / auto                | 同上                                                                                                                   |
| GPT-4.1 mini                  | ==patch 制== | patch 数 × 1.62，向上取整                                  | low / high / auto                | ==2,048 px 与 6,144 patch，三档同限；`auto` 同 `high`；无 original==                                                           |
| GPT-5                         | tile 制      | base 70 + 140 × tile 数                               | low / high / auto                | 2,048²；短边缩至 768 px；`auto` 同 `high`                                                                                    |
| GPT-5.2                       | ==patch 制== | patch 数 × 1.2                                        | low / high / auto                | 2,048 px 与 6,144 patch，三档同限；`auto` 同 `high`；无 original                                                               |
| GPT-5.4 / 5.4-mini / 5.4-nano | patch 制     | 同上                                                   | ==low / high / original / auto== | ==low：2,048 px 与 6,144 patch，可多于 high；high：2,500 patch 与 2,048 px；original：10,000 patch 与 6,000 px；`auto` 同 `high`== |
| GPT-5.5                       | patch 制     | 同上                                                   | low / high / original / auto     | ==low：512²；high：2,500 patch 与 2,048 px；original：10,000 patch 与 6,000 px；`auto` 同 `original`==                        |
| GPT-5.6 Sol / Terra / Luna    | patch 制     | 同上                                                   | low / high / original / auto     | low：512²；high：2,500 patch 与 2,048²；==original：保留至 65,535 px，超 30,000 patch 拒绝==；`auto` 同 `original`                  |
| GPT-6 Astra 与 Sol / Luna、6.1 Sol / Terra、6.2 Astra / Sol | patch 制     | 同上                                                   | low / high / original / auto     | low：512²；high：2,500 patch，==Astra 放宽至 65,535 px 长边==；original 同上；`auto` 同 `original`                               |

## 2 GPT 图像生成与编辑模型

> [!summary] TL;DR
> GPT-Image 是独立于多模态理解模型的图像生成与编辑线，不接受理解请求，输入为文本与图像，输出仅为图像。接口有两条路径：Image API 直接指定型号并提供生成与编辑两个端点，Responses API 将图像生成作为内置工具，主模型位于顶层，图像模型由工具的 `model` 字段指定，两者因此可分别配置。该线自 2025-04 的 `gpt-image-1` 起。2.5 发生一次结构变化，单模型分裂为 Sunburst 与 Flare 两变体，`quality` 扩至六档。2.6 另设 `complexity` 控制渲染前的规划量，与 `quality` 分离，并增加 SVG 与动图输出。

```mermaid
timeline
    title GPT 生成线版本线
    2025-04 : gpt-image-1 : 替换 DALL·E 线
    2025-10 : gpt-image-1-mini : 低成本变体
    2025-12 : gpt-image-1.5 与 chatgpt-image-latest : 接入 Responses API 内置工具
    2026-02 : /v1/images/edits 支持 JSON 请求体，接入 Batch API
    2026-04 : gpt-image-2 : 灵活尺寸、高保真图像输入、按 token 计量
    2026-08 : gpt-image-2 支持透明背景
    2026-09 : gpt-image-2.5 Sunburst / Flare : 首次分变体，quality 扩至 xhigh 与 max
    2026-11 : gpt-image-2.6 Sunburst / Flare : complexity 控制、SVG 与动图输出
```

## 参考文献

- OpenAI. *Images and vision*. API Docs. https://developers.openai.com/api/docs/guides/images-vision
- OpenAI. *Hello GPT-4o*. 2024-05-13. https://openai.com/index/hello-gpt-4o/
- OpenAI. *Image generation*. API Docs. https://developers.openai.com/api/docs/guides/image-generation
- OpenAI. *GPT-Image-2.5 Sunburst* 与 *GPT-Image-2.6 Sunburst* 模型卡. https://developers.openai.com/api/docs/models/gpt-image-2.5-sunburst ； https://developers.openai.com/api/docs/models/gpt-image-2.6-sunburst
- OpenAI. *Models*. API Docs. https://developers.openai.com/api/docs/models
