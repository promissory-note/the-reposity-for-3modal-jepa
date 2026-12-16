# HADES v3 算法说明和云端实验

本次从 `research/causal-liquid-v2` 的 `c767752` 开发。入口见 [OpenCode 任务书](../OPENCODE_TRAINING.md)。保留原有路径，旧配置不创建新参数，旧权重继续按原结构严格加载。v3 使用四秒历史，四个并行查询预测下一秒的四个 250 ms 格。

## 模型改动

- `training/teacher.py` 用冻结的 v2 EMA 文字编码器和共享投影建立独立目标。仅在语义教师上可把未来说明类型 6、7 映射为历史类型 2、3。按合格事件池化，保留同窗上下文。只用训练历史估计均值和协方差，默认变换为 ZCA，特征值加 0.1 倍平均方差再做逆平方根。对每个事件归一化，按中点放入历史 16 格或监督 4 格。空格无损失。验证只从训练历史建立词库。
- `models/hades.py` 的 SemanticHead 用在线文字共享状态拟合教师的历史格，同时用 unified、文字 private 或拼接预测未来的教师格。两项余弦损失默认各乘 0.05。未来标签在第一次模型预测完成后才参与损失，原始 EMA 目标不改。预测接口 `forecast` 只接收历史，在启用时返回 semantic。控制原生文字模块的表征与训练完整生成式语言模型是两个不同任务。
- WindowQueue 为每路单独保留最近 128 个有效历史窗口均值，至少 8 个样本后计算方差和协方差惩罚。老样本停止梯度，按有效比例放大当前项，上限 16。队列随检查点保存，评估时不写。该近似会包含旧编码器的特征，需对照关闭。验证的 window_rank 用当前模型、按模态和窗口重新计算。
- 保留原融合主干。新增分时距残差读取，每路先压成 16 格，查询按时间和内容读各路，再按等权、固定 prior 或带可用率及最近观测时间的动态路由融合。无效路屏蔽，动态默认留 10% 给有效路均分。prior 顺序是文字、音频、视觉。门值仅作用于附加分支，实际贡献用移除输入后的可观测误差变化判断。训练另记三个 shared_head 梯度范数。私有损失的等权设置与 EMA 目标权重独立。
- `models/dynamics.py` 的 dual 由原液态快速状态和独立慢状态组成。快状态输入各路缺口，慢状态用有界速率、指数时间更新，缺失时保持。使用 0.25 秒网格时间，FP32 更新，窗口间重置。打开 read_history 后四个查询读取全部有效状态，增益从零起步，文字私有路径不直接注入液态状态。验证同权重下置零或反转读取顺序。反转只改状态的时间位置，不重算逆向动力学。该结构借鉴连续时间门控思想，未声称复现 CfC 或 NeDO。
- `evaluation/paired.py` 按参与者宏平均固定可观测 MSE，同时保存训练常量、逐路移除、记忆干预、时间错位等指标。文字观测为固定词桶，另报已见字符串单事件格的宏召回，不把不同教师空间的内部损失相互比较。

## 进化算法

`training/meta_search.py` 编码七个有限维变量。教师有关闭、原始、统一类型、白化、联合五种状态。另有私有损失权重、路由、窗口正则、记忆类型、预测器深度和跨路损失。总共 4320 种离散组合。每轮只训练一个新候选。初始对照编号如下。

|编号|改动|
|---|---|
|00|无记忆基线|
|01 至 04|原始、统一类型、白化、联合，得到完整二乘二对照|
|05|三路私有损失等权|
|06、07|等权或动态残差路由|
|08|分路窗口队列|
|09 至 11|普通门控、液态或快慢双状态，均使用序列读取|
|12|联合语义教师、平衡、路由、队列、dual 和 0.05 跨路损失|
|13 起|根据已验证历史提出新候选|

每个候选的三个分路 MSE 除以同种子基线。搜索分数为三路比值的均值，加上最差比值超过 1.05 的部分，以及各路有效秩比值低于 0.8 的缺口之和。越低越好。两项惩罚均为零才允许入围。阈值为初始实验设置。入围也可能不如基线，复验只报告，绝不自动上线。显存和时间为预算约束。正式比较还需分别看原始误差、跨路消融、参与者差异和训练常量。

控制器是 14→32→16→1 的小网络。生成单变量、双变量、历史差分组合、随机重启四类动作。从当前试验历史计算候选距离、已有单变量收益、观测矩形的混合有限差分、停滞和分类岭回归预测及不确定性，学习动作相对收益。训练用五类随机离散化函数，含二次型、旋转二次型、Rosenbrock、Rastrigin 和 Ackley。前 13 项后，每四次留一次随机探索。有八条带动作特征的真实记录后才在提议时进行短程再拟合，默认 16 次筛选不足以触发。历史严格限定同一验证协议。该版本学习动作排序，训练时长和步数由外部预算固定，未自动创造新算法或保证全局最优。

可从根目录复训。仓库已附云端训练的 `configs/hades_controller.json`，运行训练任务无需再训控制器。

```bash
export PYTHONPATH=src
python -m tav_jepa.training.meta_search --tasks 150 --out runs/new_controller.pt
python scripts/hades.py --demo --controller runs/new_controller.pt --out runs/demo_search --steps 2 --trials 14
python scripts/hades_report.py runs/demo_search
```

50 个独立合成任务，每个相同的 4 个初始点加 8 次评估。平均最终最小值除以初始最小值，越小越好。学习排序 0.6623，固定轮换 0.6377，随机候选 0.7011。默认控制器未同时胜过两者，实际使用轮换加定期探索，把神经网络建议记在 shadow 字段。该基准没有证明 JEPA 加速。如果另训控制器并通过合成比较，只能用于提出试验，仍须实际训练。未用测试集自动选择模型。

## 云端验证的边界

CPU 使用 PyTorch 2.8。真实 EPIC 清单含 421 个训练窗和 80 个验证窗，云环境缺少原始音视频。已校验 Git LFS 的无记忆权重 SHA-256，提取 688 条历史事件和 198 种原文。冻结旧模型，只给历史文字，缓存 unified 和 private 预测，用训练集 80 个有效格拟合线性头 100 步。验证共 68 个有文字历史的窗口，15 个单标签未来格，只有 13 格、7 类可以按已见词评价。具体见 [文字实验数据](hades_text_probe.json)。

|语义教师|预测宏召回|训练均值宏召回|
|---|---:|---:|
|原始|0%|0%|
|仅统一类型|0%|0%|
|仅白化|14.29%|14.29%|
|统一并白化|7.14%|14.29%|

这项任务只允许用历史预测未来，先前直接编码真实未来文字做检索的成绩不能沿用。当前四组均未胜过对应训练均值，需要验证联合训练和视听信息能否带来独立收益。原检查点曾在这份验证集选步，不能把这次复测当作独立泛化结论。

## 低成本扩展实验

下面的消融与正式搜索使用独立目录，先完成主实验再按需运行。使用带 `--frozen-base` 的命令可以冻结旧主干和 EMA，只更新新读出、记忆、观测等小模块，额外导出 adapter.pt。已在原权重加合成三模态输入上跑通，455421 个可训练参数，约 1.8 MiB 增量。恢复增量使用 `tav_jepa.training.adapters.load_adapter(base_path, adapter_path)`，会核对主干 SHA。仍保存完整模型和检查点供独立验证。全量架构筛选从头训练，以免不同深度共享权重造成偏差。

```bash
export PYTHONPATH=src
T=results/real_stage26_2026-12-16/models/A_off_cross0_1000_s42/best.pt
M=data/real/stage26_trainval.jsonl
python -m tav_jepa.training.teacher --manifest "$M" --teacher "$T" --policy completed --out runs/native_cache.pt
python -m tav_jepa.experiment --manifest "$M" --policy completed --device cuda --config configs/real_stage26.yaml --config configs/hades_v3.yaml --config configs/low_vram.yaml --max-vram-gib 7.2 --memory dual --teacher-cache runs/native_cache.pt --frozen-base "$T" --steps 100 --val-every 50 --out runs/adapter_pilot
```

已有本地可许可使用的 Hugging Face 文本模型及 transformers、safetensors 时，可以另建冻结大模型教师缓存。把上面的教师命令改为 `python -m tav_jepa.training.teacher --manifest "$M" --llm "$LOCAL_MODEL_DIR" --policy completed --out runs/llm_cache.pt`。运行时使用新缓存、新输出目录，去掉 `--frozen-base` 让原生文字编码器接收蒸馏梯度。模型仅从本地加载，关闭远程自定义代码，用最后层均值和固定随机投影到 192 维。大模型权重不更新。该扩展尚未实际接入大模型。可选优化器 training.optimizer 为 AdamW8bit，需另有兼容 bitsandbytes，默认 AdamW。

自主学习沿用 `--shadow` 的 verified 延迟回放，先预测，再用已到达的标签在独立副本上限步更新，按视频和参与者重置，保留冻结模型作对照。已用合成数据跑通。真实 completed 清单不能直接用于这个分支。
