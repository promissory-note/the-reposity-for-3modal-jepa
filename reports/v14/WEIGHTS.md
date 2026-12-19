# HADES V14 权重与验证状态

本目录只包含**小型权重**；2.4GB 的 560M 主干 `model.pt`、原始媒体、Qwen 教师、大型特征缓存、`labels.pt`、`held.pt`、`new_clips/` 均未上传，保留在本地。

## 已上传小型权重（`weights/hades_v14/`）

| 文件 | 字节 | 角色 | 验证/门控状态 |
|---|---:|---|---|
| `speech.pt` | 982K | V12/V14 Recovery 语音适配器（`no_teacher`，发布用） | V14 speech race 选中但 `eligible_for_trial=false`；作为语音下游头/校准的依赖上传；独立复核与线性/语音头共同验证 |
| `temporal.pt` | 578K | CREMA 六句时间读出 shortcut | 绑定 `speech.pt` SHA；V14 temporal 重建，用于时间基线/对照 |
| `linear.pt` | 77K | 语音频谱线性头（`raw_jitter`） | **`accepted=true`**，wins=4/4；独立 confirm **90/192** |
| `phonetic.pt` | 120K | 短前缀语音头（`fusion42`） | **`accepted=true`**，wins=4/4；独立 confirm **113/192（58.85%）**，反转 57/192 |
| `future.pt` | 404K | V13 架构未来头（V14 世界，`r8/45`） | `latent=true`、`delta.video=true`、`delta.audio=false`（部分通过）；独立中心化 **51/192（57.29%）**，低于 balanced/error 校准基线 90/83 |
| `balanced.pt` | 108K | V12/V14 语音未来均衡校准 | **`accepted=true`**；独立中心化 **90/192（75.42%）** |
| `error.pt` | 59K | V12/V14 语音未来误差校准 | **`accepted=true`**；独立中心化 **83/192（72.50%）** |

- `SHA256SUMS` 记录上述 7 个文件的 SHA-256。
- 这些权重绑定 V14 560.3M 世界（`model.pt` SHA-256 `9506bacbb0747e7a6fa7d187c546c3e1363bb06cb36f594b8f5d986992b569b5`），没有该主干模型时不能单独复现特征；主干未上传。
- 这些权重不代表 V13 官方发布权重，也未替换 `weights/hades_v12`、`weights/hades_v13` 或任何默认模型。

## 明确未上传的失败/不完整权重

- `v13/media/events/events.pt`：`semantic=false`（guard 未过：完整事件/双路门槛失败）。
- `v13/text/events/events.pt`：`semantic=false`（wins=0，多数/完整事件/双路门槛失败）。
- `v13/media/future/future.pt`：`latent=false`，`delta.audio=false, delta.video=false`，wins=0。
- V12/V14 race 的 media/text 适配器与校准（未形成通过验证的发布路径；仅报告上传）。
- 2.4GB 的 `runs/v14_world_20261218_233733/model.pt`（超出 GitHub 文件/LFS 限制且仅为 640 步 pilot）。
- 失败 OOM 尝试没有生成权重；其日志/显存记录作为工程证据放在 `reports/v14/memory_attempts/`。
