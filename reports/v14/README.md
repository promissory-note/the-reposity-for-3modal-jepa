# HADES V14 上传内容索引

本目录是本地 HADES V14（路线 B：560.3M online 主干）训练产物的审阅归档；所有文件均来自本地 `runs/v14_world_20261218_233733/` 与 `runs/v14_20261218_234255/` 的只读副本，复制时对私有绝对路径做了脱敏；本地原始训练目录、缓存、日志、失败记录和 2.4GB 主干权重均原样保留。

## 内容

- `SUMMARY.md`：完整实验与问题分析总结（含失败/退化/跳过项）。
- `model_structure.json` / `model_structure.md`：560.3M JepaCore 世界、Recovery 适配器、V13 读取头及发布小权重的分模块参数统计与部署预算核算。
- `WEIGHTS.md`：已上传小权重、验证/门控状态，以及明确未上传的失败/不完整权重清单。
- `REPRODUCE.md`：训练、缓存重建、V13 头、独立复核和测试的复现命令。
- `world/`：560.3M 主干的 `config.json`、`metrics.json`、逐 step 日志 `train_steps.jsonl`、GPU 显存记录 `gpu_memory.json/.md`、`train.log`、validation 指标 CSV。
- `memory_attempts/`：`gradient_accumulation_steps=16` OOM 日志及 accum1/无 teacher 显存探测记录（工程证据，未生成/上传失败权重）。
- `run/`：V14 缓存配置日志、V12 Recovery race/校准/temporal 报告与 selection、V13 媒体/文字/语音头与未来预测的 report/selection/inputs/revision/train.log、独立复核 JSON/日志、`SUMMARY.md` 副本；保留原 `media/events`、`v13/speech/phonetic` 等目录层级。
- 仓库根 `weights/hades_v14/`：通过验证/部分通过的小型权重（`linear.pt`、`phonetic.pt`、`future.pt`、`balanced.pt`、`error.pt`）+ 依赖适配器/时间头（`speech.pt`、`temporal.pt`）及 `SHA256SUMS`。

## 明确未上传（仅在本地保留）

- `runs/v14_world_20261218_233733/model.pt`（2.4GB 560M 主干）。
- 原始 EPIC 媒体、Qwen 教师模型、CREMA 原始媒体。
- `text/media/speech/cache.gz`（23/78/57MB 大型特征缓存）。
- `labels.pt`、`held.pt`、`new_clips/`（192 个下载片段）、`packages.txt`。
- 失败/未过门槛权重：media/text `events.pt`、media `future.pt`、media/text Recovery 适配器与校准。
- 本地失败试跑目录：`runs/v14_world_20261218_233446`、`runs/v14_world_20261218_233513`（仅日志/记录上传）与探测目录（见 `reports/v14/memory_attempts/`）。
- 全部本地 `runs/` 与 V12/V13 目录/权重；上传不会删除或修改本地训练成果。
