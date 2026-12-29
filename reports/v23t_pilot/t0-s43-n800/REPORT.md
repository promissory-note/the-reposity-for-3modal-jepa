# V23-T t0

Seed 43, 800 steps, 557,377,527 trainable.
Peak reserved 5.422 GiB, clip rate 0.925.

Final V23 search 0.5319460. Best step 800 is diagnostic only.
Matched windows 341. Positive MSE gains favor the model. Choices compare two non-overlapping futures in one video.

| metric | n | 1s | 2s | 3s | 4s |
|---|---:|---:|---:|---:|---:|
| mse | 341 | 0.323620 | 0.432367 | 0.470562 | 0.489937 |
| copy_gain | 341 | -0.003931 | -0.001851 | -0.000875 | -0.000472 |
| mean_gain | 341 | -0.006046 | -0.076099 | -0.095807 | -0.101261 |
| linear_gain | 341 | 0.077861 | 0.146803 | 0.149121 | 0.147144 |
| model_choice | 205 | 0.804878 | 0.712195 | 0.707317 | 0.682927 |
| copy_choice | 205 | 0.797561 | 0.719512 | 0.717073 | 0.680488 |
| mean_choice | 205 | 0.724390 | 0.680488 | 0.675610 | 0.658537 |
| linear_choice | 205 | 0.809756 | 0.719512 | 0.680488 | 0.690244 |
| memory_gain | 226 | 0.000806 | 0.000853 | 0.000867 | 0.000840 |
| order_gain | 226 | 0.000029 | 0.000012 | 0.000027 | 0.000075 |
| video_drop (other) | 341 | 0.002521 | 0.002659 | 0.002611 | 0.002514 |
| audio_drop (other) | 341 | 0.001147 | 0.000824 | 0.000708 | 0.000415 |
| text_drop (other) | 292 | 0.000093 | 0.000194 | 0.000091 | -0.000068 |
| fresh_gain | 195 | 0.000139 | 0.000274 | 0.000132 | 0.000025 |
| carry_gain | 97 | 0.000142 | 0.000179 | 0.000148 | -0.000110 |
| wrong_text_gain | 292 | 0.000005 | -0.000007 | 0.000017 | 0.000011 |

See result.json for per-modality errors, subject breakdown, replay and path diagnostics.
Search is for development. No guard or validation result.
