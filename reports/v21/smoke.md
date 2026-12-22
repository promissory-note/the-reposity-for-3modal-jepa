> 合成联调，使用真实编码器与人造短片。不得用于验收模型效果。

# HADES V21

仅作对照，不自动部署。
主体拒绝项 ['search', 'guard/predictor_no_gain', 'guard/text', 'guard/need_more_people', 'guard/video_persistence', 'guard/audio_persistence', 'guard/score', 'validation/text', 'validation/need_more_people', 'validation/video_persistence', 'validation/audio_persistence', 'validation/score']

| 分组 | 模型 | 输入 | JEPA | 无文字 | 纠偏 | 输出 | 总分 | 前缀检查 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| guard | anchor | 0.6847 | 0.5988 | 0.5190 | 0.5000 | 0.3130 | 0.5889 | True |
| validation | anchor | 0.6815 | 0.5990 | 0.5191 | 0.5000 | 0.3138 | 0.5887 | True |
| guard | candidate | 0.6848 | 0.5991 | 0.5191 | 0.5000 | — | — | 未测 |
| validation | candidate | 0.6814 | 0.5992 | 0.5194 | 0.5000 | — | — | 未测 |

无文字和纠偏栏以 0.5 表示与基线持平。前缀检查需要正确隐状态的交叉熵低于清空与错配两组。前缀检查失败时，总分仅供排错。
