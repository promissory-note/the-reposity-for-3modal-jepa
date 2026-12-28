# V23 数据审计完成后的本机任务

执行者为本机 DeepSeek / OpenCode。保持离线模型和原始数据不变。只执行用户指定的阶段。若用户指定「下一轮」，默认执行第 1、2、3 节，完成 ramp 单轮后停止并汇报。不要自动串跑后面所有候选。每次只用一张卡跑一个任务。不要写 REMOTE_RUN.json，不要改 runner，不要推送权重。

## 1. 找回原审计并准备新工作树

在本机原有 JEPA Git 仓库中用 Bash 执行。请从上次成功的日志中找出旧 JOB 的绝对路径，把它赋给 PREVIOUS_JOB。如果 AUDIT23 已指向旧审计目录，直接沿用。检查 LONG_MEMORY_AUDIT.md，有泄漏、缺档未解释、配对计划不一致或测试失败时先汇报。若找不到旧目录，先查找 $HOME/jepa-v23-*/audit/audit.json 及对应 fit_plan.json，不要猜测或覆盖。只有确实缺失时才按 OPENCODE_V23.md 重建索引。

```bash
set -euo pipefail
umask 077
export AUDIT23="${AUDIT23:-${PREVIOUS_JOB:?set PREVIOUS_JOB to the old JOB}/audit}"
test -s "$AUDIT23/audit.json" && test -s "$AUDIT23/fit_plan.json"
export OLD="${OLD:-$HOME/JEPA_Assets/V21.2-H4}"
export CACHE21="${CACHE21:-$OLD/cache}"
export ANCHOR="${ANCHOR:-$OLD/runs/s42/race/anchor/model.pt}"
export V21_PYTHON="${V21_PYTHON:-$HOME/.venvs/tav-v21/bin/python}"
test -x "$V21_PYTHON"
test -f "$CACHE21/index.json"
test -f "$ANCHOR"
git fetch --no-tags origin refs/heads/research/hades-v23
REV=$(git rev-parse FETCH_HEAD)
git merge-base --is-ancestor c267b144b67b2281589fa1471a92064768cd0746 "$REV"
export JOB=$(mktemp -d "$HOME/jepa-v23-train-XXXXXXXX")
GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "$JOB/src" "$REV"
cd "$JOB/src"
test -f scripts/v23_next.sh
test ! -e REMOTE_RUN.json
printf '%s\n' "$REV" > "$JOB/revision.txt"
printf 'export %s=%q\n' JOB "$JOB" AUDIT23 "$AUDIT23" OLD "$OLD" CACHE21 "$CACHE21" ANCHOR "$ANCHOR" V21_PYTHON "$V21_PYTHON" > "$JOB/paths.sh"
echo "$JOB"
df -h "$JOB"
nvidia-smi
```

只联网获取代码，使用原 H4 缓存和锚点。不要中止其他进程。检查 BF16 CUDA、bitsandbytes、GPU 型号、内存和磁盘。每个正式任务启动前至少留 16 GiB 空间，恢复前至少 8 GiB。留足其他任务和日志余量，不自动删除任何成果。换终端后从自己生成的 JOB 目录加载 paths.sh 并回到 "$JOB/src"。不要上传 paths.sh。

## 2. 测试和显存预检

```bash
bash scripts/v23_next.sh preflight
```

运行 CPU 测试、参数统计、A6 及 ramp_text 各 24 步 GPU 预检。检查两个 REPORT.md、result.json 和 steps.jsonl。每行所有 c_ 开头的项应加和到 loss，允许浮点误差。关注梯度、显存和长记忆长度。文字对照只有条件合格才启用，24 步内零次启用需标记，不能由此判定无效。遇到 OOM、数值异常、保护阈值触发、测试失败、数据或版本校验失败，停止并反馈命令与末 40 行，不降低保护阈值。两次预检均成功才能进入下一节。

## 3. 第一轮正式训练，优先验证加权残差

```bash
bash scripts/v23_next.sh first
```

以种子 43 启动 ramp，从一开始就按完整 1 epoch 的 40,067 步安排学习率。在 800 步有意暂停，脚本检查曲线与权重，自动启动独立进程载入 recover.pt 接续同一次实验。确认日志从 801 步连续写入。若恢复失败，停止并保留现场。800 步仅用于检查，不能据此淘汰实验。此阶段只跑 ramp。完成后按第 6 节汇报。

## 4. 意外中断时恢复

在相同代码、路径、设备及环境下，恢复到原来的 OUT。例子如下。

```bash
cd "$JOB/src"
bash scripts/v23_next.sh resume "$JOB/ramp-s43-e1"
```

每 2000 步及所有评估点原子更新 recover.pt。评估点为 800、2000、4000、此后每 4000、各轮末和最终步。恢复使用保存的组别、种子和预算。恢复时会截去检查点之后尚未提交的日志尾部，并重新计算该段。如果连第一个检查点都没有，不得伪造恢复文件，保留失败目录后换新目录重新开始。不要对已完成、已有 metrics.zip 的目录执行 resume。只加载本机自己生成的可信检查点。

## 5. 后续独立实验菜单

每次按指定目的选一条，前一组结果返回后再做下一决策。命令最后两个数字为种子和总轮数。所有新实验从同一 H4 锚点起步，不继承其他组。新任务不要重复使用现有输出目录。

| 目的 | 单独执行的命令 |
|---|---|
| 同版本复现 G0 | `bash scripts/v23_next.sh one a0 43 1` |
| 旧训练分引导 | `bash scripts/v23_next.sh one score 43 1` |
| 对照 ramp，隔离时间权重影响 | `bash scripts/v23_next.sh one flat 43 1` |
| 第四秒直接误差或课程学习 | `bash scripts/v23_next.sh one last 43 1` 或 `bash scripts/v23_next.sh one curriculum 43 1` |
| 文字专项，与 ramp 比 | `bash scripts/v23_next.sh one ramp_text 43 1` |
| 竞争槽 | `bash scripts/v23_next.sh one a1 43 1` |
| 单独检验摄入和主动检索增量 | 依次独立执行 `bash scripts/v23_next.sh one a2 43 1` 和 `bash scripts/v23_next.sh one a3 43 1` |
| 价值淘汰 | `bash scripts/v23_next.sh one a4 43 1` |
| 同顺序清空前缀 | `bash scripts/v23_next.sh one reset 43 1` |
| 连续记忆 | `bash scripts/v23_next.sh one a5 43 1` |
| 连续记忆加文字专项 | `bash scripts/v23_next.sh one a5_text 43 1` |
| 压缩长期槽 | `bash scripts/v23_next.sh one a6 43 1` |
| 近期遮挡或困难对 | `bash scripts/v23_next.sh one a6_mask 43 1` 或 `bash scripts/v23_next.sh one a6_hard 43 1` |
| 经复核后的多轮示例 | `bash scripts/v23_next.sh one a5 43 3` 或 `bash scripts/v23_next.sh one a5 43 5` |

优先级为 ramp、flat、ramp_text、a1、a4、reset 与 a5、a6。需要明确哪一步贡献时补 a2、a3。3 轮为 120,201 步，5 轮为 200,335 步。优胜候选及相应基线还应分别用种子 42 和 44 复核。多轮采用完整预算上的一次预热和一次余弦退火。禁止把旧的单轮检查点直接接入新预算。如果只需短预算排错，可另用下方独立入口，不能以此替代完整轮次对比。

```bash
env -u EPOCHS -u PAUSE_AT ARM=a5 SEED=43 STEPS=2000 OUT="$JOB/a5-debug-2000" bash scripts/v23_local.sh study
```

## 6. 结果比较和交付

只比较已实际完成的组。下面是两个例子。比较工具校验组间数据顺序、签名、种子和预算。不能混用随机和按视频排序的样本流。

```bash
"$V21_PYTHON" scripts/v23_compare.py "$JOB/flat-s43-e1" "$JOB/ramp-s43-e1" | tee "$JOB/time.md"
"$V21_PYTHON" scripts/v23_compare.py "$JOB/reset-s43-e1" "$JOB/a5-s43-e1" | tee "$JOB/memory.md"
```

- 主比较取相同步数末端的 search 分数、未来四秒各段误差、复制增益、文字配对、文字移除贡献、错配差值、有效秩、剪裁率和峰值显存。最佳步只作额外报告。旧 G0 种子 43 的最终分 0.547359，最佳 0.548897，历史参考不能取代同版本对照。
- 查看 curve.json 中训练全程的分段平均损失和固定 fit/search 评分。若两个文字指标改善但真实视听误差恶化，不能宣称文字促进了预测。比较 reset 和 a5 时检查超过 60 秒的配对回放增益及其样本量。若 a6 未带来稳定收益就优先使用较简单的系统。
- 保存 best.pt（search 最佳）、model.pt（最终）、recover.pt（中断恢复）在本机。不要提交这些文件。向用户返回 REV、JOB、成功和失败的任务、REPORT.md、result.json、curve.json 和同级 *-metrics.zip 的位置。不要把搜索集作为最终泛化结论。未获明确上传指令时只做本机交付。
