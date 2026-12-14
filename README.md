# Multimodal AI Atlas

> A growing collection of research notes on multimodal AI, spanning multimodal LLMs (MLLMs), post-training, multimodal agents, multimodal reasoning, and etc.

## MLLM Family

> 多模态大模型（MLLM）的系列 总结。

| 编号 | 笔记 | 覆盖范围 | 主要问题 |
| --- | --- | --- | --- |
| 01 | [LLaVA](MLLM-family/01-LLaVA.md) | LLaVA-1.5 · NeXT · OneVision · OneVision-1.5 · OneVision-2 | MLP connector 的取舍与四阶段训练课程 |
| 02 | [Qwen-VL](MLLM-family/02-Qwen-VL.md) | Qwen-VL · Qwen2-VL · Qwen2.5-VL · Qwen4 | 动态分辨率、多模态位置编码与 DeepStack |
| 03 | [InternVL](MLLM-family/03-InternVL.md) | InternVL 2.0–3.5 | 动态高分辨率切块、pixel unshuffle 与 ViR |
| 04 | [MiniCPM-V](MLLM-family/04-MiniCPM-V.md) | MiniCPM-V 系列（含 4.7） | 高分辨率切片、二维 token 压缩与端侧解码成本 |
| 05 | [Molmo](MLLM-family/05-Molmo.md) | Molmo · Molmo 2 · Molmo 3 · MolmoPoint · MolmoAct · MolmoWeb · MolmoMotion | PixMo 数据体系、pointing 接口与派生分支 |
| 06 | [Gemma](MLLM-family/06-Gemma.md) | PaliGemma 2 · Gemma 3 · Gemma 4 | encoder 冻结与 encoder-free、端侧部署 |
| 07 | [Unified Und Gen](MLLM-family/07-Unified-Und-Gen.md) | Chameleon · Emu3 · Show-o · Transfusion · Janus · Bagel 等 | 生成形式的分类与六类生成机制 |
| 08 | [NativeMM](MLLM-family/08-NativeMM.md) | NEO · JUICE · Intern Lumina U2 · SenseNova-U1.5 · LongCat-Next 等 | 原生多模态的判定与代表架构 |
| 09 | [MLLM Reasoning](MLLM-family/09-MLLM-Reasoning.md) | RLVR · Thinking with Images · Latent Reasoning | 三个维度与九类推理方法 |
| 10 | [Claude](MLLM-family/10-Claude.md) | Claude 系列 | 视觉输入、token 计数与分辨率策略 |
| 11 | [GPT](MLLM-family/11-GPT.md) | GPT 理解线 · GPT-Image 生成线 | 多模态理解与图像生成的两条产品线 |
| 12 | [Gemini](MLLM-family/12-Gemini.md) | Gemini 系列 | 多模态输入、`media_resolution` 档位与生成线 |

### Open-Source MLLMs

<p align="center">
  <img src="MLLM-family/assets/common/timeline_open.svg" alt="开源 MLLM 时间线：本仓库覆盖的模型家族与发布时间线" width="1000">
</p>


### Closed-Source MLLMs

<p align="center">
  <img src="MLLM-family/assets/common/timeline_closed.svg" alt="开源 MLLM 时间线：本仓库覆盖的模型家族与发布时间线" width="1000">
</p>


