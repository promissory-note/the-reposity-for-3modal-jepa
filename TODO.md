# TODO (下一阶段任务)

更新时间：2026-12-16 08:50 CST

## 已完成（Phase 1–5）
- [x] 环境/GPU/磁盘/分支检查；V1/V2 对比；旧权重兼容性核实（不兼容）
- [x] 核心测试 162 passed, 8 skipped；CUDA smoke；修复 AMP bf16 dtype bug
- [x] 真实数据清单构建与审计：`data/real/stage26_{train,validation,trainval,test}.jsonl`
- [x] 视频缓存适配、解码审计、模态 mask 审计
- [x] 训练基础设施：best/last、resume、early stop、grad clip、NaN 恢复、GPU 记录、auto-batch、自动输出目录、训练日志
- [x] 真实数据 400-step A–E 筛选 seed42；A/B/C 三种子 400 steps
- [x] 真实数据 1000-step A/C 三种子规模验证；validation 选型 + 锁定 test 最终评测
- [x] rich 评测：U/C、cosine、centered cosine、std、effective rank、collapse、per-modality MSE、cross-modal drop、horizon、temporal shift
- [x] 记录文件维护

## 下一步（按优先级建议）
1. **更多 seeds / 参与者以判定液态记忆效应**：当前 liquid vs off 均值差约 1–2%，U sd≈0.003；建议追加 seed 45–47 或引入更多 validation participants（stage32 / 新参与者），并预先登记主指标与配对检验；当前结论仅“弱正向/不显著”。
2. **更长训练预算**：1000 步仍在收敛中段（validation loss ~0.28）；可尝试 2000–3000 步（注意本机最多 2 并发，1000 步双 lane 约 20 分钟）观察 liquid 效应是否放大，同时保留 early stop 与 best/last。
3. **文本监督数据修复**：strict completed 策略下 future text 仅 ~21% 窗口；需要复查 EPIC 原始事件标注或补充更完整的事件边界/可用时间（不得伪造时间戳）。现有 `available_at` 缺失问题需数据方提供采集时间日志才能做 verified 评估。
4. **跨模态目标**：cross 0.1 在 400 步对 U/C 负面但 obs MSE 略正；可在更长预算下重测 single-variable cross 权重（0.05/0.1/0.2）或仅对特定模态/时段施加，并验证 audio 条件利用（当前 drop audio≈+0.002–0.007，text≈0）。
5. **音频缓存/内存优化**：若扩大规模/seed 数，建议为 V2 增加 mel 特征缓存（约 70–100MB，可减少音频解码 CPU 开销），或把视频缓存改为共享内存/只保留窗口子集以允许更多并发；目前 RAM 限制 2 并发。
6. **状态与部署路径**：确认最终采用配置（暂保留 off 作为简单基线 / liquid 作为研究候选；gate 与 liquid 等价）。若需旧版 `TAV-JEPA-C_BEST_2026-12-14` 权重，需单独做结构映射与验证。
7. **代码提交**：若用户确认，再 git commit/push（当前按约束未 commit/push）；原始项目保持只读未修改。
