# TAV-JEPA V25 小样本拟合诊断

基准仓库为 promissory-note/the-reposity-for-3modal-jepa，分支 research/hades-v24-results，提交 18daadb335180d7ccaf3e16c0adaf43f6cde2582。这个包只新增诊断、测试和本文档。解压到该版本的独立工作树根目录。不要将本包当成已训练模型。

## 为什么停在 H43

从 reports/v24_pilot/h43-metrics.zip 中的 result.json 复核。D1 未通过全项筛查，因此 H43 使用 D0。H43 的 69 对 search 样本来自 5 人，下表按人等权。MSE 越低越好，变化 skill 越高越好。ppm 等于 skill 乘一百万。

|第 4 秒视觉预测|MSE|变化 skill (ppm)|
|---|---:|---:|
|历史均值|0.696070|0|
|原读取器|0.832952|−0.9142|
|查询读取器|0.832868|−0.4848|
|传错时距|0.832864|−0.4369|

查询读取器改选了 138 个可换读窗口中的 92 个。其变化预测的配对 RMS 仅为目标的约 0.021%（按全部配对合并）。合并样本的 skill 为正，但预先指定的按人等权 skill 为负。相对原读取器的逐人改善为 3/5，描述性区间跨零。第 1 秒视觉 MSE 从 0.519304 升至 0.519335。三项未通过的是 positive、wrong_h、preserve_mse。保留 HOLD_READER，不据此启动 R43 或 G。当前结果不确定问题来自优化难度、特征或数据。

## 原机复核

使用 V24 原机和已有环境变量，含 V21_PYTHON、CACHE21、ANCHOR、AUDITT、AUDIT23、D0，含义见 OPENCODE_V24.md。D0 指向种子 43、2000 步的原始目录。需要原 H4 缓存、审计文件和 CUDA，脚本核查权重、数据、版本和原始训练配置。仅在空闲且已授权的训练机执行一次。可选原片抽查参数为 --inventory "$V20_AUDIT"。不传则记录未复核原片。输出必须是不存在的外部目录。

```bash
set -eu
: "${V21_PYTHON:?}" "${CACHE21:?}" "${ANCHOR:?}" "${AUDITT:?}" "${AUDIT23:?}" "${D0:?}"
"$V21_PYTHON" -m scripts.v25_fit_probe \
  --cache "$CACHE21" --anchor "$ANCHOR" --audit "$AUDITT" \
  --audit23 "$AUDIT23" --d0 "$D0" --out "$HOME/jepa-v25-fit43"
```

只用 fit 的 8 对样本，沿用 V24 的同视频、至少 74 秒间隔与事件筛选。每组恢复相同 D0 权重，关闭 dropout，按固定顺序循环 32 次，共 256 步。head 只更新视觉输出层，decoder 额外更新预测器的末层共享解码器与 future_query。损失为第 4 秒视觉 MSE 加配对变化残差均方除以目标变化能量（分母下限 0.02）。使用 V24 原评分代码，同时记录音频和第 1 秒的副作用。不会选择最佳步或写入模型权重。

检查 result.json 的 arms 下各组 before、after、curve 和 checks。只用最后一步比较。先确认梯度有效、参与者都有目标变化，再看按人平均的第 4 秒视觉 MSE 是否低于初始值和历史均值，skill 是否超过初始值、自身倒序和零。另设 0.10 的拟合诊断参考线，表示相对零变化减少至少 10% 的配对变化误差，用于区分微小正值和明显拟合，非 V24 的通过条件。

- 若两组都只降低 MSE、变化 skill 仍极小，下一步检查逐时间格的预测差、查询梯度和解码器中的时间信息，暂不扩大训练。
- 若只有 decoder 明显学到变化，对比门控后的时序残差和解码器训练，再单独评估 search。若两组均能拟合，先验证仅更新输出层的低成本方案。
- 拟合结果不能说明泛化。不要用 guard 或 validation 调参。真实结果尚待原机运行，只需保留脱敏指标，无需上传权重或视频。

## 云端测试

```bash
OMP_NUM_THREADS=2 python -m pytest -q tests/test_v25_fit_probe.py tests/test_v24.py tests/test_v23d.py
```

CPU、PyTorch 2.11.0+cpu 的小模型测试通过。另以 8 对随机合成样本按完整步数跑两组，验证优化器和复位路径。随机输入与目标独立，不能将此结果解释为真实视频预测改善。
