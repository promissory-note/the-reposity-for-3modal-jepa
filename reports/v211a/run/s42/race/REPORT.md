# HADES V21.1
视觉前端 A · torchvision.convnext_tiny.IMAGENET1K_V1

仅作对照，不自动部署。
主体拒绝项 ['search', 'guard/text_drop', 'guard/text_rank', 'guard/text', 'guard/video_persistence', 'guard/audio_persistence', 'guard/score', 'validation/video_drop', 'validation/text_drop', 'validation/text_rank', 'validation/text', 'validation/video_persistence', 'validation/audio_persistence', 'validation/score']

| 分组 | 模型 | 输入 | JEPA | 无文字 | 纠偏 | 输出 | 总分 | 前缀检查 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| guard | anchor | 0.6266 | 0.5628 | 0.4963 | 0.5000 | 0.3627 | 0.5642 | True |
| validation | anchor | 0.6249 | 0.5660 | 0.4963 | 0.5000 | 0.3573 | 0.5652 | True |
| guard | candidate | 0.6248 | 0.5618 | 0.4965 | 0.5000 | 0.3442 | 0.5605 | False |
| validation | candidate | 0.6231 | 0.5659 | 0.4966 | 0.5000 | 0.3772 | 0.5679 | False |

无文字和纠偏栏以 0.5 表示与基线持平。前缀检查需要正确隐状态的交叉熵低于清空与错配两组。前缀检查失败时，总分仅供排错。
