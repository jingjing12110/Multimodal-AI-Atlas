<div align="center">

<img src="assets/atlas-banner.png" width="100%" alt="Multimodal AI Atlas — Study Notes &amp; Technical Maps">

🌐 **[Read Online · 在线阅读 ↗](https://jingjing12110.github.io/Multimodal-AI-Atlas/)**

[🧠 MLLM Family](#mllm-family)　｜　🎯 Post-Training　｜　🤖 Multimodal Agents

</div>

<a name="about-the-notes"></a>

**📖 About the Notes**

> A growing collection of study notes and technical maps on multimodal AI, covering multimodal LLMs (MLLMs), post-training, and multimodal agents.


---

<a name="mllm-family"></a>
## 🧠 MLLM Family

本系列围绕以下四个维度，梳理多模态大语言模型（Multimodal Large Language Models, MLLMs）的技术演进与代表性工作。

| Dimension              | Focus                  |
| :--------------------- | :--------------------- |
| **Model Architecture** | 模型架构、视觉编码、模态对齐与多模态融合机制 |
| **Training Paradigms** | 预训练、指令微调、强化学习与多阶段训练策略  |
| **Data Engineering**   | 数据构建、质量控制、数据配比与训练课程    |
| **Core Capabilities**  | 视觉理解、多模态推理、内容生成与环境交互   |

### 📝 Study Notes

| Topic                                            | Coverage                                                           | Key Concepts             |
| :----------------------------------------------- | :----------------------------------------------------------------- | :----------------------- |
| **[LLaVA](MLLM-family/01-LLaVA.md)**             | LLaVA-1.5 · NeXT · OneVision · OneVision-1.5 · OneVision-2         | 视觉连接器、视觉指令微调、多阶段训练       |
| **[Qwen-VL](MLLM-family/02-Qwen-VL.md)**         | Qwen-VL · Qwen2-VL · Qwen2.5-VL · Qwen4                            | 动态分辨率、M-RoPE、DeepStack   |
| **[InternVL](MLLM-family/03-InternVL.md)**       | InternVL 2.0–3.5                                                   | 动态切块、Pixel Unshuffle、ViR |
| **[MiniCPM-V](MLLM-family/04-MiniCPM-V.md)**     | MiniCPM-V 系列（含 4.7）                                                | 高分辨率切片、视觉 Token 压缩、端侧推理  |
| **[Molmo](MLLM-family/05-Molmo.md)**             | Molmo · Molmo 2/3 · MolmoPoint · MolmoAct · MolmoWeb · MolmoMotion | PixMo、视觉定位、多模态交互         |
| **[Gemma](MLLM-family/06-Gemma.md)**             | PaliGemma · PaliGemma 2 · Gemma 3/3n/4                             | 视觉编码器、Encoder-free、端侧部署  |
| **[统一理解与生成](MLLM-family/07-Unified-Und-Gen.md)** | Chameleon · Emu3 · Show-o · Transfusion · Janus · BAGEL            | 离散与连续表示、自回归、扩散建模         |
| **[原生多模态](MLLM-family/08-NativeMM.md)**          | NEO · JUICE · Intern Lumina U2 · SenseNova-U1.5 · LongCat-Next     | 原生多模态判定、统一架构、跨模态建模       |
| **[多模态推理](MLLM-family/09-MLLM-Reasoning.md)**    | Visual CoT · RLVR · Thinking with Images · Latent Reasoning        | 推理监督、过程验证、主动感知、隐式推理      |
| **[Claude](MLLM-family/10-Claude.md)**           | Claude 3 · Claude 4 系列                                             | 视觉 Token 计算、图像缩放、高分辨率输入  |
| **[GPT](MLLM-family/11-GPT.md)**                 | GPT-4o · GPT-4.1 · GPT-5/6 · GPT-Image                             | 视觉 Token 计量、图像生成与编辑      |
| **[Gemini](MLLM-family/12-Gemini.md)**           | Gemini · Nano Banana · Veo · Gemini Omni · Genie                   | 媒体分辨率、图像与视频生成、交互式环境生成    |

### 📅 Model Timelines

**Open-Source MLLMs**

![Open-Source MLLMs Timeline](MLLM-family/assets/common/timeline_open.svg)

**Closed-Source MLLMs**

![Closed-Source MLLMs Timeline](MLLM-family/assets/common/timeline_closed.svg)

### 📊 Technical Comparisons

**Model Architectures**

![六个模型家族、十二个版本的视觉输入、视觉编码器、跨模态连接器与语言模型对比](MLLM-family/assets/common/model_architectures.svg)

**Training Pipelines**

![六个模型家族、十二个版本的训练阶段、训练目标与参数更新策略对比](MLLM-family/assets/common/training_pipelines.svg)

<a name="feedback"></a>

<!-- ## 💬 Feedback

欢迎通过 [Issues](https://github.com/jingjing12110/Multimodal-AI-Atlas/issues) 提出勘误、补充参考资料或讨论相关研究问题。 -->

## 📄 License

This project is licensed under the [Apache License 2.0](LICENSE).
