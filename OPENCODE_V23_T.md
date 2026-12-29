# 给本机 DeepSeek / OpenCode 的 V23-T 完整任务

默认任务为第 1 至 4 节，最后停在两组各 800 步的成对试跑并交付结果。第 5 至 7 节用于故障恢复和下一阶段，只有明确指定时才跑扩大实验。绝不自动串跑全部配置。研究目标是检验增加未来第 6、8、10 秒监督能否抑制复制并改善原 4 秒预测。读 [实验设计](docs/V23_T.md)。不要改代码、开持续学习、动 HADES、发远程请求、上传权重或擅自释放磁盘。每次只跑一个 GPU 任务。

## 1. 取得并锁定版本

在原 Git 仓库的 Bash 中开始。检查 origin 指向 `promissory-note/the-reposity-for-3modal-jepa`。不动正在工作的分支，不终止其他训练。已有完整的本轮 JOB 时先查第 5 节，不要重跑同一实验。只联网拉 Git 代码，禁用 LFS 自动下载。以下代码块在同一 Bash 会话运行。

```bash
set -euo pipefail
umask 077
git remote get-url origin | grep -Eq 'github\.com[:/]promissory-note/the-reposity-for-3modal-jepa(\.git)?$'
git fetch --no-tags origin refs/heads/research/hades-v23-t
REV=$(git rev-parse FETCH_HEAD)
git merge-base --is-ancestor b02b152e2ca5b87156d197fad3a304c70235b367 "$REV"
export JOB=$(mktemp -d "$HOME/jepa-v23t-XXXXXXXX")
GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "$JOB/src" "$REV"
cd "$JOB/src"
test ! -e REMOTE_RUN.json
test -x scripts/v23t_local.sh
printf '%s\n' "$REV" > "$JOB/revision.txt"
export V21_PYTHON="${V21_PYTHON:-$HOME/.venvs/tav-v21/bin/python}"
export OLD="${OLD:-$HOME/JEPA_Assets/V21.2-H4}"
export CACHE21="${CACHE21:-$OLD/cache}"
export ANCHOR="${ANCHOR:-$OLD/runs/s42/race/anchor/model.pt}"
export AUDITT="$JOB/audit10"
unset ARM STEPS EPOCHS SEED PAUSE_AT OUT
test -x "$V21_PYTHON"
test -s "$CACHE21/index.json"
test -s "$ANCHOR" && test -s "$(dirname "$ANCHOR")/result.json"
echo "$JOB"
df -h "$JOB"
nvidia-smi
"$V21_PYTHON" - <<'PY'
import torch, bitsandbytes, av, cv2, pytest
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
print(torch.__version__, torch.cuda.get_device_name(0), torch.cuda.mem_get_info(0))
PY
```

使用上一次 V23 审计的绝对目录作为 AUDIT23。先查上次日志、既有 AUDIT23 和 `$HOME/jepa-v23-*/audit/audit.json`，同级须有 fit_plan.json。先读对应 LONG_MEMORY_AUDIT.md，如发现泄漏、损坏或未解释断档先停。确实缺失旧审计时，才从原 H4 缓存重建索引，禁止重抓视频。锚点、模型版本、环境或权限不对时报告阻塞，不用其他模型、CPU 正式训练或合成数据替代。

```bash
if [[ -z ${AUDIT23:-} ]]; then
    export AUDIT23="$JOB/audit23"
    OUT="$AUDIT23" bash scripts/v23_local.sh audit
fi
test -s "$AUDIT23/audit.json" && test -s "$AUDIT23/fit_plan.json"
printf 'export %s=%q\n' JOB "$JOB" V21_PYTHON "$V21_PYTHON" OLD "$OLD" CACHE21 "$CACHE21" ANCHOR "$ANCHOR" AUDIT23 "$AUDIT23" AUDITT "$AUDITT" > "$JOB/paths.sh"
```

## 2. 测试、数据与资源审计

```bash
bash scripts/v23t_local.sh test 2>&1 | tee "$JOB/tests.log"
bash scripts/v23t_local.sh count | tee "$JOB/counts.json"
OUT="$AUDITT" bash scripts/v23t_local.sh audit 2>&1 | tee "$JOB/audit.log"
cat "$AUDITT/coverage.json"
```

确认参数均 ≤560,344,252，检查缓存和锚点哈希、受试者分隔、连续块、字幕截止、时间间隔。记录旧 search 数、匹配 search 数、参与人数、同视频辨别对数、fit 唯一窗口、epoch_steps、长前缀覆盖。若匹配后丢失受试者、窗口大量减少或视频分布突变，先停并报告哪些时段缺失，禁止填零、循环补帧或跨断档拼接。每步一对窗口，实际 epoch 数是 steps/epoch_steps。磁盘不够先停，每个正式新任务前至少 18 GiB 可用，恢复前至少 12 GiB。不要删任何旧模型、缓存、数据或恢复文件。

## 3. 串行显存预检

```bash
for arm in t0 t3_only; do
    ARM="$arm" SEED=43 OUT="$JOB/smoke-$arm" bash scripts/v23t_local.sh smoke 2>&1 | tee "$JOB/smoke-$arm.log"
done
```

预检每组 24 步。每次脚本结束自动核对日志分项和、步数、梯度、峰值显存与 zip 内容。检查 `steps.jsonl`，远端应有 `w_shared_10=0.08` 及远端样本计数。零字幕秒不应有伪标签。任一步失败、NaN、缺梯度、显存峰值超过 7.2 GiB、空闲显存小于 512 MiB、锁忙或校验错误时停止。不要降保护阈值，不在已用目录重跑。记录失败命令、错误及脱敏日志末 40 行。

## 4. 默认本轮试跑和交付

```bash
for arm in t0 t3_only; do
    run="$JOB/$arm-s43-n800"
    test ! -e "$run"
    ARM="$arm" STEPS=800 SEED=43 OUT="$run" bash scripts/v23t_local.sh study 2>&1 | tee "$run.log"
done
bash scripts/v23t_local.sh compare "$JOB/t0-s43-n800" "$JOB/t3_only-s43-n800" | tee "$JOB/pilot.json"
```

完成后停止，不自动进入长训。不要用 800 步的高低选赢家，短程只检查可训练性、预算和明显退化。保留整个 JOB，包括暂停文件、曲线、末步模型和最佳快照。交付 `revision.txt`、`counts.json`、`audit10/coverage.json`、`pilot.json`、两份 `REPORT.md` 与同级 `*-metrics.zip`，写一份中文小结。不要上传 paths.sh、环境变量、令牌、原始数据、字幕、权重、recover.pt 或未脱敏日志。默认只整理到本机。用户另行授权回传时，只把上述小型结果放到相应研究分支新的 reports 目录，先检查远端最新提交，不覆盖其他成果，不改写历史。

小结必须同时写末步旧 search、匹配窗口第 1/4 秒 AV MSE 变化、三种参照的逐秒差、音频和视觉各自的辨别题、文字置空和错配、各受试者、有效秩、梯度裁剪比例、GPU 峰值和耗时。T0 无第 6/8/10 秒输出，用空缺标明；T3_only 的远端先跟参照比。显存或时间估算只能基于实测。不能把 fit/search 或小样本当最终测试。

## 5. 中断、恢复与校验

换终端后定位自己刚才的 JOB 绝对路径，检查本机 paths.sh 仅含本次生成的路径。恢复前先确认上次没有任务还在占用 GPU。只恢复发生中断的那一组。以下以默认第二组为例。

```bash
set -euo pipefail
source "${JOB:?本次目录}/paths.sh"
cd "$JOB/src"
test "$(git rev-parse HEAD)" = "$(cat "$JOB/revision.txt")"
unset ARM STEPS EPOCHS SEED PAUSE_AT OUT
run="$JOB/t3_only-s43-n800"
if [[ -s "$run-metrics.zip" ]]; then
    bash scripts/v23t_local.sh verify "$run"
elif [[ -s "$run/recover.pt" ]]; then
    log=$(mktemp "$JOB/resume-XXXXXXXX")
    OUT="$run" bash scripts/v23t_local.sh resume 2>&1 | tee "$log"
else
    echo '无可恢复检查点，保留现场并报告' >&2
    exit 1
fi
```

恢复继承原数据、源码、arm、随机种子、学习率日程、优化器、样本顺序、日志位置和记忆前缀。不能把已结束的 800 步任务续成 8,000 步。完成后只补缺失的任务与比较。若用户预先指定中间暂停，可在新建 8,000 步任务时加 PAUSE_AT=800，恢复命令同上。

## 6. 后续正式训练命令库，默认不执行

提前确定预算，所有对照从同一 H4 锚点重启。默认的下一阶段建议先用 4,000 步，两组均正常后再判断是否值得 8,000 步和完整 epoch。下方函数只运行显式点名的一组。对新增配置先跑一次 24 步预检，若已有同版本成功预检可先 verify。每个新目录只使用一次。

```bash
unset ARM STEPS EPOCHS SEED PAUSE_AT OUT
v23t_one() {
    local arm=$1 seed=$2 budget=$3
    local run="$JOB/$arm-s$seed-$budget"
    if [[ -s "$JOB/smoke-$arm-metrics.zip" ]]; then
        bash scripts/v23t_local.sh verify "$JOB/smoke-$arm"
    else
        ARM="$arm" SEED=43 OUT="$JOB/smoke-$arm" bash scripts/v23t_local.sh smoke
    fi
    test ! -e "$run"
    case "$budget" in
        n*) ARM="$arm" SEED="$seed" STEPS="${budget#n}" OUT="$run" bash scripts/v23t_local.sh study ;;
        e*) ARM="$arm" SEED="$seed" EPOCHS="${budget#e}" OUT="$run" bash scripts/v23t_local.sh study ;;
        *) return 2 ;;
    esac
}
# 以下仅在用户指定相应阶段后使用
# v23t_one t0 43 n4000
# v23t_one t3_only 43 n4000
# bash scripts/v23t_local.sh compare "$JOB/t0-s43-n4000" "$JOB/t3_only-s43-n4000" | tee "$JOB/compare-4000.json"
# v23t_one t3 43 e1
```

n 可选 800、2000、4000、8000、40000；e 可选 1 至 5。记录 800、2000、4000、8000、之后每 4000 步、每轮边界与末步，保留预算以内的点。每 800 步另写恢复文件。首次用 43，确定候选后用 42、44 同预算成对复验。每个种子单独 compare，再汇总均值、范围、参与者一致性。不要混用 seed 或调整旧分数权重。

## 7. 分阶段决策，禁止自动晋级

| 实验 | 运行顺序与判据 |
|---|---|
| 时间跨度 | t0、t3_only。第 4 秒 MSE 和同视频辨别都要看。若只降低 MSE 而辨别与复制持平，先排查平均化。若远端输给简单参照，保留失败结果，先查数据与目标 |
| 时间和动态分离 | t0 → t1 → t2 → t2_mask，t2 → t3，t3_only → t3。按实际提升区分时距、运动、遮蔽的作用 |
| 响应速度、跨模态阅读 | t3 → t4_fixed → t4 → t5_self 与 t5。看 swap_n 和各模态可换位数量，比较随机、运动、最近、低分、全读、全粗读。等预算换位看 other，不能用视觉自己的复制锚点评价视觉贡献 |
| 原型与文字 | t3 → t6 → t6_lag，另比 t3 与 t7。分别检查错误时间、文字置空、错配、新近和继承事件。没有足够合格样本就报告证据不足 |
| 记忆 | 打乱组 t3 → t8_a3 → t8_a4。有序组单独比较 t8_reset → t8_a5 → t8_a6，检查清空、打乱、连续回放和断档重置 |
| 分布和集成 | t9_one 与 t9 比概率核损失，检查加权均值、最可能路径和路径塌缩。只看 oracle 不算。combined 仅与有序 t8_a6 作组合对照，需要单项实验支持 |

同一对照的末步旧分数、匹配 MSE、辨别、参与者差值和资源开销都列出。重点看第 4 秒，报告第 1 秒的代价。若多个种子方向冲突，或优势只来自一位参与者，结论标成不确定。不得根据单个最佳快照或 0.6 阈值宣布成功。后续持续学习是独立研究，当前指令没有启用权限。
