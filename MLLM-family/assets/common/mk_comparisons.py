"""Render the two README figures from the architecture and training sections of notes 01–06."""
from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parent
MODELS = [
    # Model, accent, input, vision, connector, language model
    ('LLaVA-1.5', '#2459ac', '固定 336 × 336', 'CLIP ViT-L/14', '两层 MLP', 'Vicuna'),
    ('LLaVA-OneVision-2', '#2459ac', '原生分辨率 / 视频', 'OneVision-Encoder', '2×2 合并 + MLP', 'Qwen3-8B'),
    ('Qwen2.5-VL', '#087565', '动态分辨率', '自研 ViT', '2×2 合并 + MLP', 'Qwen2.5'),
    ('Qwen3-VL', '#087565', '动态分辨率', 'Qwen3-ViT', '2×2 合并 + MLP / DeepStack', 'Qwen3 / Qwen3 MoE'),
    ('InternVL 2.5', '#7142a0', '动态切块', 'InternViT', 'Pixel Unshuffle + MLP', 'InternLM2.5 / Qwen2.5'),
    ('InternVL 3.5', '#7142a0', '动态切块', 'InternViT', 'Pixel Unshuffle + MLP', 'Qwen3 / GPT-OSS'),
    ('MiniCPM-V 2.6', '#b34439', '高分辨率切片', 'SigLIP-400M/14', 'Resampler · 64 查询', 'Qwen2-7B'),
    ('MiniCPM-V 4.5', '#b34439', '高分辨率切片', 'SigLIP2-400M', '3D-Resampler', 'Qwen3-8B'),
    ('Molmo', '#975110', '多视图重叠裁剪', 'CLIP ViT-L/14', '2×2 注意力池化 + MLP', 'OLMoE / OLMo / Qwen2'),
    ('Molmo 3', '#975110', '图像 / 视频 / 可选深度', 'SigLIP2-SO400M', '注意力池化 + SwiGLU', 'Qwen3-4B / 8B'),
    ('PaliGemma 2', '#086988', '224 / 448 / 896 px', 'SigLIP-So400m/14', '线性投影', 'Gemma 2'),
    ('Gemma 4 31B', '#086988', '等比缩放', 'ViT/16 · 550M', '3×3 池化 + 线性投影', 'Gemma 4 31B'),
]
KINDS = {
    'align': ('模态对齐', '#2459ac', '#e9f1ff'),
    'pre': ('预训练', '#096956', '#e1f4ee'),
    'extend': ('续训与适配', '#935510', '#fff1d6'),
    'tune': ('监督微调', '#674098', '#f1eafb'),
    'prefer': ('偏好优化与强化学习', '#ac392b', '#ffeae5'),
}
# Stage captions describe only the module updates or objectives recorded in the notes.
FLOWS = {
    'LLaVA-OneVision-2': [
        ('pre', '图文与短视频', '最多 30 帧'),
        ('extend', '引入指令监督', '最多 90 帧'),
        ('extend', '长视频问答', '最多 384 帧'),
        ('extend', '部分视频重编码', '384 / 768 帧')],
    'Qwen3-VL': [
        ('align', '连接器对齐', '冻结 ViT 与 LLM'),
        ('pre', '联合预训练', '图文与视频 · 8K'),
        ('extend', '长上下文续训', '32K → 256K'),
        ('tune', '微调与蒸馏', '两阶段 SFT'),
        ('prefer', '强化学习', '按任务设计奖励')],
    'InternVL 3.5': [
        ('pre', '联合预训练', '全参数'),
        ('tune', '指令微调', 'SFT'),
        ('prefer', '级联强化学习', 'MPO → GSPO')],
    'MiniCPM-V 2.6': [],
    'Molmo 3': [
        ('pre', '图像与几何预训练', '图像描述、点定位与几何监督'),
        ('tune', '二维与三维任务联合微调', '单图、多图与视频')],
    'Gemma 4 31B': [
        ('pre', '多模态预训练', '冻结视觉编码器'),
        ('tune', '指令微调', '补充依据说明、不确定性表达与拒答样本')],
    'LLaVA-1.5': [
        ('align', '图文对齐', '仅训练连接器'),
        ('tune', '视觉指令微调', '冻结视觉编码器')],
    'Qwen2.5-VL': [
        ('pre', '视觉预训练', '仅训练 ViT'),
        ('pre', '多模态联合训练', '全参数 · 8K'),
        ('extend', '长上下文续训', '全参数 · 32K'),
        ('tune', '指令微调', '冻结 ViT'),
        ('prefer', '偏好优化', 'DPO · 冻结 ViT')],
    'InternVL 2.5': [
        ('align', 'MLP 预热', '仅训练连接器'),
        ('extend', '视觉增量训练', '可选 · ViT + MLP'),
        ('tune', '多任务指令微调', '全参数')],
    'MiniCPM-V 4.5': [
        ('align', '图文对齐', '2D-Resampler'),
        ('pre', '视觉训练', 'OCR · 冻结 LLM'),
        ('pre', '多模态联合训练', '全参数 · 含视频'),
        ('tune', '两阶段微调', 'SFT'),
        ('prefer', '强化与偏好学习', 'GRPO + RLAIF-V')],
    'Molmo': [
        ('pre', '图像描述预训练', 'PixMo-Cap · 联合更新'),
        ('tune', '多任务微调', '问答、点定位与计数')],
    'PaliGemma 2': [
        ('pre', '联合预训练', '全参数 · 224 px'),
        ('extend', '高分辨率续训', '448 / 896 px'),
        ('tune', '任务迁移', '按目标任务全参数微调')],
}


def render(training):
    step = 76 if training else 58
    bottom = 58 + len(MODELS)*step
    h = bottom + 14
    title = 'Training Pipelines' if training else 'Model Architectures'
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1206" height="{h}" '
             f'viewBox="0 0 1206 {h}" font-family="Arial, PingFang SC, sans-serif">',
             f'<title>{title}</title>', '<rect width="100%" height="100%" fill="white"/>']
    add = parts.append

    def box(x, y, w, height, fill, r=0, stroke='none'):
        add(f'<rect x="{x}" y="{y}" width="{w}" height="{height}" rx="{r}" '
            f'fill="{fill}" stroke="{stroke}"/>')

    def text(x, y, label, size=17, color='#192f49', weight=400, anchor='middle'):
        add(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
            f'font-weight="{weight}" fill="{color}">{escape(label)}</text>')

    box(16, 14, 1174, 44, '#192f49', 7)
    text(32, 42, '模型', 17, 'white', 600, 'start')
    centers = [283, 509, 768, 1048]
    widths = [182, 216, 248, 248]
    if training:
        text(682, 42, '训练流程', 17, 'white', 600)
    else:
        for x, label in zip(centers, ['视觉输入', '视觉编码器', '跨模态连接器', '语言模型']):
            text(x, 42, label, 17, 'white', 600)
    for i, (model, accent, *components) in enumerate(MODELS):
        y = 58 + step*i
        mid = y + step//2
        if i % 2 == 0:
            if i % 4 == 0:
                box(16, y, 1174, 2*step, '#f2f6fa')
            box(29, y+10, 4, 2*step-20, accent, 2)
            if i:
                box(16, y, 1174, 1, '#cedae5')
        text(43, mid+6, model, 15 if len(model)>15 else 17, accent, 700, 'start')
        cells = FLOWS[model] if training else components
        if not cells:
            box(192, mid-25, 980, 50, '#e8edf2', 7)
            text(682, mid+6, '本系列笔记未列出该版本的分阶段训练流程', 16, '#50647b')
            continue
        w = (980 - (len(cells)-1)*26) / len(cells)
        for j, cell in enumerate(cells):
            if training:
                kind, main, detail = cell
                _, ink, bg = KINDS[kind]
                x = 192 + (w+26)*j
                box(x, mid-30, w, 60, bg, 8)
                text(x+w/2, mid-4, main, 17, ink, 600)
                text(x+w/2, mid+19, detail, 15, '#35485d')
            else:
                x = centers[j]-widths[j]//2
                box(x, mid-21, widths[j], 42, ['#fff','#e9f1ff','#e1f4ee','#f1eafb'][j], 7, '#d8e2ed')
                text(centers[j], mid+6, cell, 15 if len(cell)>24 else 17)
            if j:
                add(f'<path d="M{x-20} {mid} h13 m-5 -5 l5 5 -5 5" fill="none" stroke="#60768c" stroke-width="1.8"/>')
    name = 'training_pipelines' if training else 'model_architectures'
    (OUT / (name+'.svg')).write_text('\n'.join(parts+['</svg>'])+'\n', encoding='utf-8')


if __name__ == '__main__':
    render(False)
    render(True)
