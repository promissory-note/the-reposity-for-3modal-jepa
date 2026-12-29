# 持续学习研究预留

本轮训练不启用。主入口没有导入 `v23t.continual`，也没有自动运行、后台服务、下载或覆盖模型的入口。实现和独立测试在 [continual.py](../v23t/continual.py) 与 [test_v23t_reserve.py](../tests/test_v23t_reserve.py)。默认关闭时适配器是恒等映射，发起增量学习会报错。

## 设计出发点

| 参照 | 实现了什么 | 边界 |
|---|---|---|
| 本仓库 V16 Replay | 直接继承并复用 `record` 的有限值检查和 0.75/0.25 损失滑动平均。每 4 条新记录最多选 1 条回放 | 旧版按 ID 重读特定训练集，本版存已验证的冻结隐向量，仅 CPU，默认 128 条 |
| [Experience Replay](https://arxiv.org/abs/1902.10486) 与 [Dark Experience Replay](https://arxiv.org/abs/2004.07211) | 以来源均衡的短缓存保留历史表示。混合困难样本与普通样本，限制重复来源 | 监督目标为冻结 EMA 对已发生未来的编码，未把模型猜测当真值，也没有照搬分类 logits 损失 |
| [GEM](https://arxiv.org/abs/1706.08840) | 对过去来源的固定样本做保护。候选更新后逐来源验收，失败时恢复适配器和 AdamW 状态 | 用实测复核替代梯度投影。单条哨兵不能证明整个来源没有遗忘 |
| [LoRA](https://arxiv.org/abs/2106.09685) 与快慢记忆分工 | 快记忆沿用 V23 短窗与 GRU。慢变化仅在预测输出加一个 CPU 低秩残差，初始输出严格为零 | 适配器不合并进主干，不修改预训练编码器。宽度 1024、秩 8 时额外 16,384 个参数，不计入主实验 |

## 下一阶段的最小闭环

只在专门划出的 fit 来源上预演，先固定一个已验哈希的 H10 末步模型。由调用者核验磁盘 SHA、保持冻结模型不变、提供真实的事件到达时间。传入的 `checkpoint` 是快照契约的一部分，不能代替调用者核验权重。以下示例用于将来开发，不交给本轮训练流程执行。

```python
from v23t.continual import Reserve
from v23t.run import restore
from v20.common import sha

net = restore(folder, device).requires_grad_(False).eval()
slow = Reserve(net.position.size(-1), enabled=True,
               checkpoint=sha(folder / "model.pt"),
               watch_sources=sentinel_fit_participants)
slow.train()  # 只有独立的小适配器允许学习
prediction = slow.issue(net, data, row_id)
# 将来真实视听及涉及的字幕都已到达时，按该视频的真实时钟调用
event = slow.settle(net, data, row_id, now=available_video_time)
slow.snapshot(private_local_path)
```

- `data` 是与权重匹配的 Matched 对象。先用指定 fit 参与者的已完成样本建哨兵，每位保留首条，不放入回放，也不做梯度更新。所有哨兵就绪后才准更新。其余 fit 来源遵守先预测、后观测、再学习。search、guard、validation 拒绝进入。
- `issue` 只读历史，返回 19 个联合表征。这里采用每次重算的有界上下文。一个实例只处理一路时钟。当前视频按时间顺序交错 issue 与 settle，在下一条预测前只结算已结束样本，不得跳到未来取标签后再回到过去。即使 10 秒已过，包含的字幕事件尚未完成也要等待。重复结算和倒序发起会报错。
- 切换视频调用 `reset_episode()`。未结算样本会丢弃并返回数量，已验证的回放与慢适配器保留。临时中断用 `snapshot` 和相同构造参数下的 `resume`，只读取自己的可信本地快照。快照含表示、优化器、时钟、随机状态及尚未结算的样本，不可上传。
- 每次用新样本，回放步另混合 25% 旧样本。只在当前样本误差下降且各旧哨兵的损失增加不超过预定容差时接受。回滚包括优化器动量。记录更新前 MSE、接受率、逐来源回访、最差来源退化和回放次数。哨兵本身用于决策，不能当最终测试。
- 下一轮固定数据顺序、初始化、预算和评估方式，对比完全冻结、仅快记忆、慢适配、慢适配加回放与保护。单独划出从未用于哨兵或更新的来源。当前接口只验证隐空间在线更新机制，尚未证明对固定 AV 输出有提升，不能宣称模型能永久学习或解决灾难性遗忘。
