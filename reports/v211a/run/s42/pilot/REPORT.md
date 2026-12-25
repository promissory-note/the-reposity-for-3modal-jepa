# HADES V21.1
视觉前端 A · torchvision.convnext_tiny.IMAGENET1K_V1

仅作对照，不自动部署。
主体拒绝项 ['baseline_only', 'guard/video_drop', 'guard/audio_drop', 'guard/text_drop', 'guard/predictor_no_gain', 'guard/text', 'guard/video_persistence', 'guard/audio_persistence', 'validation/video_drop', 'validation/audio_drop', 'validation/predictor_no_gain', 'validation/video_persistence', 'validation/audio_persistence']

| 分组 | 模型 | 输入 | JEPA | 无文字 | 纠偏 | 输出 | 总分 | 前缀检查 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| guard | anchor | 0.5822 | 0.5682 | 0.4989 | 0.5000 | 0.3164 | 0.5541 | True |
| validation | anchor | 0.5825 | 0.5719 | 0.4985 | 0.5000 | 0.3091 | 0.5555 | True |

无文字和纠偏栏以 0.5 表示与基线持平。前缀检查需要正确隐状态的交叉熵低于清空与错配两组。前缀检查失败时，总分仅供排错。
