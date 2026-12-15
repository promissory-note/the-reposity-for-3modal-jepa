# TAV-JEPA-C v2 运行与判断指南

[独立审查和实验优先级](TAV_JEPA_ASTRA_AUDIT.md) · [源码基线 d4f6856](https://github.com/promissory-note/the-reposity-for-3modal-jepa/tree/d4f6856d53a79e9a923560c0de7fa42f95e3a427) · [改动清单](v2/changes.txt) · [清单审计](causal_audit.json)

**首要决策是重建带交付时间的历史文本，再比较同一批窗口上音频和文本的独立增益。** Stage26 的 372 个评测窗口，按事件实际结束筛选后，111 个窗口在历史和未来都至少有一条完整文本。可证实历史文字在预测前已经交付的窗口数为 0。原始媒体还没有解码核验。旧动作增益可以保留为离线线索，在严格对照完成前不作为部署预期。

## 1. 运行

可直接使用完整源码压缩包。若从基线应用补丁，在干净的 d4f6856 工作区先执行 `git apply --check ../TAV-JEPA-C-v2.patch`，再执行 `git apply ../TAV-JEPA-C-v2.patch`。压缩包已包含改动，无需重复应用。以下命令均从项目根目录运行。仓库附的分词器可以直接使用，模型从零初始化。依赖安装见 [README](../README.md)。

```bash
# 本次云端工作区已有环境
cd /workspace/TAV-JEPA-C
source ../tav-env/bin/activate
export PYTHONPATH=src
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# 只读检查原测试清单
python -m tav_jepa.evaluation.timing data/manifest

# 生成并实际解码 AVI、WAV 和带时间戳的颜色词，训练小模型
python -m tav_jepa.experiment --demo --small --steps 12 --memory liquid --cross 0.1 --shadow --out runs/first
python -m tav_jepa.evaluation.variation runs/first
bash scripts/test_core.sh
```

各次运行使用新输出目录以保护旧文件。全套短实验如下，第二至第五条读取第一条的输出。完整宽度的最后一条独立运行。

```bash
python scripts/compare_v2.py runs/compare
python -m tav_jepa.evaluation.probe runs/compare/inputs/demo.jsonl runs/compare/probe.json --small
python -m tav_jepa.evaluation.variation runs/compare/liquid_42
python -m tav_jepa.training.solver runs/compare/liquid_42/model.pt runs/compare/solver.json --data runs/compare/inputs/demo.jsonl
python -m tav_jepa.training.evolution runs/compare/history.json
python -m tav_jepa.experiment --demo --steps 1 --out runs/full
```

`--small` 将 d_model 改为 32，图像改为 32×32，主要用于 CPU 对照。默认的 `--memory liquid` 便于检验新模块。要建立真实基线应显式指定 `--memory off --cross 0`，再只改一项。配置依次覆盖 base、data、stage26、causal_v2、可选的 cpu_smoke 以及命令行参数。动作条件默认关闭。

## 2. 输入、目标和时间边界

- 上下文为 [t−4,t)，未来为 [t,t+1)，未来四格各 250ms。时间单位为秒。音频按 PTS 裁剪后再重采样和算频谱，视频按时间格取样，文本按完整片段与可用时间过滤。缺失位置通过 mask 跳过。
- 三个在线编码器的共享表征进入融合，私有表征保留各自预测路径。预测器产生四格统一表征 [B,4,D] 及私有预测。训练对齐无梯度 EMA 目标，在线参数成功更新后再更新 EMA。自回归只反馈模型自己的预测。历史编码器可在过去 4 秒内双向注意。
- `models/dynamics.py` 将三路共享 token 按实际位置归入 16 个历史格，拼入各格可用标记。液态单元采用输入与前态依赖的速率，令 `w = Δt · (softplus(rate + 1) + 0.05)`，用 `w/(1+w)` 向 tanh 候选状态插值。全缺失格冻结状态并累积 Δt。时间精度为 250ms，尚未实现任意连续时刻的异步积分。最后有效状态经初值为零的可学习增益加回融合输出。普通门控使用同尺寸权重和 sigmoid。此实现借鉴液态时间常数思想，未完整复刻 LTC 或 CfC。
- 除 JEPA 损失，还用 0.5 倍权重将预测映射至固定描述量。音频为 8 频带与 8 个变化量，视频为 2×2 RGB，文本为 token ID 模 32 的归一化直方图。词桶有碰撞，颜色和频谱也会遗漏语义。所有组使用相同目标。开启 `--cross 0.1` 时，另加 0.1 倍辅助项，每次先在融合前去掉目标模态，再用其余历史预测该模态的未来。每个更新会多做预测计算。
- `forecast.load_world` 加载本版模型，`forecast.forecast(world, context)` 只收准备好的历史输入。可接独立训练的原生 LM 和历史前缀。这里只验证了接口与因果边界，语言质量以及 LM 对预测 latent 的依赖需要另测。

## 3. 输出如何解读

|文件|核对项|
|---|---|
|`metrics.json`|配置、seed、设备、清单和分词器哈希、训练耗时、优化步数、参数量、按参与者和视频聚合的验证指标。CUDA 版还记录训练阶段峰值 allocated/reserved。|
|`validation.jsonl`|逐窗有效输入数量、未来有效格数、各路误差、去掉某路的影响、错位配对 ID。三模态标记要求解码过滤后三路在过去和未来均有观测，不能据此断言每格同步。|
|`latents.npz`|逐窗预测、目标、有效 mask、ID 和训练集目标均值。可离线计算分视频、分时间格变化，无需重训。|
|`model.pt`|本版模型状态、配置和元数据，适合预测。此简化入口未保存优化器和数据迭代状态，不能精确续训。|

主指标先对每路未来描述向量计算均方误差，再对有效格、有效模态、每人的窗口、参与者分别平均。比较时锁定相同清单、分词器、预处理和有效集合。缺失路不以零分填充。若一组数据缺少文字，不能把总体误差直接与全模态误差比较。分组区间用 2,000 次重采样，极小人群只作描述。

- `drop_audio_to_video` 为去掉过去音频后的未来视频误差减完整输入误差，正值表示去掉音频后变差。去路干预包含分布变化，还要看重训对照和输入替换。
- U 为 L2 归一化后的余弦距离加 SmoothL1。C_train 使用固定模型在训练集得到的统一目标均值先去中心。与旧版使用评测集均值的 C 分列。不同模型的 EMA 空间不同，避免只用 U 或 C 排名。
- `shift_minus_U` 及 `shift_minus_C_train` 为同人同视频相隔至少 5 秒的错误配对损失减真配对损失，限共同有效格。正值支持真配对，缺配对输出 null。
- `variation` 在每个视频内分别减去每个预测时间格的样本均值，计算剩余平方和占总离差平方和的比例，并用残差奇异值平方的归一化熵指数报告有效秩。样本不到两个的格排除。这里用验证均值仅作事后描述，不进入训练或 C_train。

## 4. 已完成的实验与决定

**以下新训练全部使用程序生成的数据。** 每个视频对应一个合成参与者，4 个训练视频共 12 窗，2 个验证视频共 6 窗。取 t=4、10、16 秒，颜色词、背景色与正弦音按同一规律循环。每组 42、43、44 三个种子，各 12 个优化步。下表为验证参与者宏平均 MSE 的三种子均值 ± 样本标准差，越低越好。[18 次运行摘要](v2/summary.json)

|时间记忆|在线参数量|不加跨模态辅助项|辅助权重 0.1|
|---|---:|---:|---:|
|关闭|271,068|0.826645 ± 0.068809|0.813526 ± 0.072231|
|普通门控|278,588|0.826308 ± 0.068776|0.813187 ± 0.072192|
|液态|278,588|0.826310 ± 0.068771|0.813194 ± 0.072184|

关闭记忆时增加跨模态项，误差相对下降约 1.59%。该比较固定步数，额外计算成本尚未匹配。普通门控与液态在当前精度下几乎相同。**先保留关闭记忆的对照。** 由于每个合成视频的三个采样点相隔两个颜色周期，错位也能匹配色词和音调。[分视频检查](v2/variation.json) 显示，liquid seed42 预测扣除固定时间格后，两个视频的剩余变化占比分别只有 0.00170% 和 0.00461%，目标自身也只有 0.988% 和 0.627%。这组样本很难证明动力学学习。

[岭回归探针](v2/probe.json) 使用历史各模态的末次观测、前后两段均值、有效掩码以及未来格编号，在训练集拟合七种输入组合。三路合用 MSE 为 0.001201，远好于短训 JEPA。颜色词单独就能预测大部分周期规律，音频在已知文字和视频时几乎没有独立增益。真实实验应保留简单探针并检验模态互补性。

[Stage26 宽度测试](v2/stage26_smoke.json) 在 CPU 完成 1 次更新，8 个微批次各 2 窗。共呈现 16 次，含重复训练窗口。在线部分 13,906,716 参数，EMA 部分 4,570,752 参数，不含原生 LM。只确认前向、反向、梯度累积、EMA、保存与验证可连通。未测 RTX 5070 Laptop 的显存和速度。

### 自主学习、求解加速、结构进化分开验证

1. **延迟适应。** `--shadow` 在许可训练且时间可核实的验证数据上，为每段视频创建临时副本。当前时刻只能用未来区间已结束、目标已可用的旧样本更新，随后预测当前窗口。每视频最多 8 次，结束丢弃，主模型保持冻结。liquid 的三个种子各做 4 次更新，副本减冻结的误差为 −0.001939、−0.001391、−0.000780。样本少且没有等步回放对照，暂不启用持久写回。
2. **学习式数值更新。** 参考 NeDO 的迭代优化思路，在冻结的液态层上独立构造隐式方程，以 85 参数网络根据残差历史调整迭代步长。训练 200 个小步，测量时拒绝残差恶化的更新。[求解器基准](v2/solver.json) 的 Δt=0.25 秒、96 个状态、3 次更新和 4 次映射下，Picard 中位 0.330 ms、残差 RMS 4.78×10⁻⁵，学习式 1.211 ms、4.87×10⁻⁵。学习式更慢。主网络仍使用单步显式更新，未采用该求解器。这项微基准无法证明训练提速或复现原论文效果。
3. **有限的候选推荐。** 在 3 种时间模块、1–6 层预测器、4 种辅助权重共 72 种配置内，用过去轮次的验证误差拟合小网络，优先提出精英单字段变异并留出随机候选。每条历史须含配对的 3 个种子。至少 12 条历史后，才对每轮至少 6 个新配置回测。最近 4 轮均需 Spearman 大于 0.3，至少 3 轮在推荐前 1/3 中命中最佳，平均优于随机。[现有历史](v2/history.json) 只有 6 条，输出为 `enabled=false`、候选队列为空。没有自动替换模型或开启 HADES，也没有证据说明搜索已加速。

## 5. 接入真实数据

在本机准备单独的授权训练和验证清单，参考 `runs/first/generated/demo.jsonl` 的行结构，勿将随仓库的 test 清单重新命名为训练集。

- 每行包括唯一 sample_id、source_id、split（train 或 validation）、extra.participant_id、extra.video_id、context_start/end、future_start/end。按参与者、源、视频分开集合，媒体文件不能跨集合复用。没有 participant_id 时会退回 source_id 统计，不能解读为逐人结果。
- 填写 video_path、original_audio_path 和对应有效位。媒体路径为绝对路径或相对项目根目录。注明 original_media_license、annotation_license，涉及旁白另填 audio_description_license。训练须按实际授权填写 training_license_status，只有 approved 可训练。程序只能检查声明，不能代为审定许可。
- 采用 context_text_segments 和 future_text_segments。每段有 start、end、text，若曾裁剪则保留 extra.original_stop。严格历史输入 `verified` 还需要真实交付时间 extra.available_at，动作另用 extra.action_available_at。时间均在同一原始媒体时钟上，原始结束 ≤ 交付 ≤ 预测点。不要把结束时间当成交付时间。动作条件另限最后 1.5 秒。未来文本训练目标按一秒内已结束的事件筛选，延迟适应还检查交付时间。
- `completed` 允许缺交付证据时按事件结束估计离线上限。已有实际时间时仍检查。缺少三模态观测时可保留有效单路或双路窗口并明确报告，无法据此证明三模态有效。先查 `train_triple_presentations` 和逐窗 `triple_modal_observed`，再读平均分。

下例需要自有数据和已安装 CUDA 版 PyTorch，本次未执行。没有 CUDA 时可改为 `--device cpu --small` 做小规模检查。

```bash
python -m tav_jepa.evaluation.probe data/my_train_val.jsonl runs/my_probe.json --policy verified
python -m tav_jepa.experiment --manifest data/my_train_val.jsonl --device cuda --policy verified --memory off --cross 0 --seed 42 --steps 20 --out runs/base42
python -m tav_jepa.experiment --manifest data/my_train_val.jsonl --device cuda --policy verified --memory off --cross 0.1 --seed 42 --steps 20 --out runs/cross42
python -m tav_jepa.evaluation.variation runs/base42
```

上述 20 步只用于检查。决定是否扩大实验时，重点看未参与选型的人群、固定预算下的音频和文字增量、同视频错位差、预测与目标变化量。对应的停止条件和训练预算见[审查报告](TAV_JEPA_ASTRA_AUDIT.md)。

## 6. 测试边界

Python 3.12、PyTorch 2.8.0+cpu，核心测试覆盖 19 个文件，**153 通过、11 跳过**。跳过原因包括无 CUDA、未上传的早期清单和授权验证媒体。[测试摘要](v2/core_tests.txt) 记录了跳过项。保留了历史测试，完整 pytest 收集仍有 5 个模块失败，涉及旧数据源、EPIC 清单生成、对话、系统和感知样例，缺少 data.sources、data.epic_manifest、conversation、inference 等源码。此结果仅适用于核心范围。

本版重建了 GitHub 缺失的 EMA、预测器、配置与数据管道。未获得原始训练清单、媒体和 best.pt，无法复核旧权重兼容性及原 EPIC 分数。没有下载大型数据、运行长训练、修改旧报告或上传变更。
