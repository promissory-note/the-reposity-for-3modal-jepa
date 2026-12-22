# HADES V20.5

合成联调，仅验证流程。

配置 demo。每组 16 步。是否值得换种子复验 False。不自动部署。
拒绝项 ['search', 'synthetic', 'guard/audio_drop', 'guard/predictor_no_gain', 'guard/video_persistence', 'guard/audio_persistence', 'guard/score', 'validation/audio_drop', 'validation/predictor_no_gain', 'validation/video_persistence', 'validation/audio_persistence', 'validation/score']。

视频、音频、文字按此顺序列出。配对采用同视频内间隔至少五秒的窗口。

| 分组 | 模型 | 综合 | 变化配对 | 文字配对 | 有效秩 | 移除贡献 |
|---|---|---:|---:|---:|---|---|
| guard | anchor | 0.6841 | 50.60% | 71.27% | 4.8567 / 4.4771 / 5.1245 | 0.0019 / -0.0017 / 0.0020 |
| guard | candidate | 0.6871 | 50.89% | 72.86% | 4.8572 / 4.4769 / 5.1246 | 0.0019 / -0.0017 / 0.0020 |
| validation | anchor | 0.6785 | 50.60% | 67.94% | 4.8825 / 4.4602 / 5.0682 | 0.0037 / -0.0032 / 0.0013 |
| validation | candidate | 0.6797 | 50.60% | 68.73% | 4.8826 / 4.4602 / 5.0680 | 0.0036 / -0.0027 / 0.0011 |
