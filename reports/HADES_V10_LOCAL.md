# HADES V10 本地离线复核、真实三模态验证与自进化复现

- 日期：2026-12-18
- 独立 worktree：`/home/promissory/Documents/tav-hades-v10`
- 分支/提交：`research/hades-v10-evolution` @ `d9a50e11069a412f4c1c7f97277126438e17a7d7`
- 本地输出：`runs/v10_20261218_0941/`；归档副本：`results/hades_v10_local_2026-12-18/`
- 约束：未修改/覆盖原有 V9/V10 权重、数据与历史 runs；未用测试集；未自动合并分支或替换默认模型

## 0. 环境与数据检查

- GPU：NVIDIA GeForce RTX 5070 Laptop GPU，8151 MiB；驱动 595.112.07，CUDA 13.2；PyTorch `2.13.0+cu132`（CUDA 可用，bf16 True）
- Conda：`/home/promissory/miniconda3/envs/tav-jepa-c`（Python 3.11.18），复用现有环境；`transformers 4.57.6`、`safetensors 0.8.0`、numpy 2.4.6、scipy 1.17.1 已就绪
- 外部占用：首次运行核心测试时 Ollama 的 `qwen3.5:9b` 占用 6.37 GiB 显存导致 CUDA OOM（17 个测试失败）；执行 `ollama stop qwen3.5:9b` 释放显存（未删除其模型/数据），之后 GPU 空闲约 491–617 MiB。复跑 `bash scripts/test_core.sh`：**247 passed, 8 skipped, exit 0**（11.98 s）
- Git LFS：`results/hades_v9_pilot/A_cosine_s42/model.pt`、`B_prototype_s42/model.pt` 已真实拉取（各 71 MiB；SHA-256 `f624f186…`、`941fb189…` 与 `v9_verify.PINNED` 一致）；`weights/hades_v10/A.pt`、`B.pt` 通过 `reports/v10/SHA256SUMS` 校验
- 原始数据：`data/raw -> /home/promissory/Documents/tav-hades-v8/data/raw`（只读符号链接，指向原 EPIC-KITCHENS 数据）；`data/real/stage26_trainval.jsonl`（train 421 / validation 80；policy `completed`；未读取 test）
- V8 离线题库：`scripts/prepare_v8.py --root runs/v8 --reuse <v8 qwen_data> --download --data-only` 校验获得 `Train.jsonl`、`Dev.jsonl`、`book.zip`、`sci.zip`；`scripts/science_easy.py` 生成 `Easy.jsonl`（569 条）与 `Blind.jsonl`（2,239 条，ARC-Easy 公开 train 去重分区；无 test）

## 1. V10 离线复核

### 1.1 权重摘要与核心测试
- `weights/hades_v10/A.pt` / `B.pt` SHA-256 校验通过
- 核心测试 247 passed / 8 skipped（skip 为未提供的可选真实媒体/旧合成素材）

### 1.2 算术张量几何加速搜索（`v10_atg.py`，CPU 单线程）
- 合成 421 窗口 / 19 人；84 个候选结构、588 列 -> 254 个唯一单项式
- 最大损失差：`3.55e-15`（与标量实现对偶全部一致；parity/additive/noise/continuous 选择相同结构）
- 单折评分：标量 16.69 ms → 共享实现 2.42 ms，**6.90× 加速**
- 完整交叉验证：标量 228.32 ms → 共享实现 100.36 ms，**2.28× 加速**（云端发布参考 2.73×；绝对毫秒更快与 CPU/软件版本有关）
- 结果与发布 `reports/v10/speed.json` 一致：没有结构差异，只有平台耗时差异

### 1.3 参数重新分配校验（`v10_exchange.py`，文字 68 窗口）
- 预算：before **13,786,716** → 压缩后 JEPA **11,975,516** + 词表学生 **1,811,200** = after **13,786,716**（参数总量守恒）
- A：audio drift max_abs 0.006896 / rel_l2 0.002163；video 0.006086 / 0.001262；text、unified、semantic、observed_* 全部 0.0
- B：audio drift 0.007666 / 0.002130；video 0.006574 / 0.001391；其余保留输出全部 0.0
- 与云端 `reports/v10/exchange.json` 完全一致

### 1.4 问答试用（`v10_ask.py`）
- A：`What do plants use to make food?` + 4 选项 → **sunlight**（scores `[1.3522, -0.0957, -0.8772, -0.3793]`）
- B：同题 → **sunlight**（scores `[1.0364, -0.1389, -0.6695, -0.2281]`）
- 两组均正确加载 LFS 主干、内存重排、旧 MiniLM 蒸馏词表与发布的 V10 读出器

## 2. 真实三模态验证（EPIC stage26 validation 80 窗口）

### 2.1 参数重新分配前后输出漂移（`v10_exchange.py --media`）
- n=80 覆盖完整；音频/视频私有向量发生小幅变化，保留输出完全不变：

| 主干 | audio max_abs / rel_l2 | video max_abs / rel_l2 | text / unified / semantic / observed_* |
|---|---|---|---|
| A_cosine_s42 | 0.006674 / 0.002045 | 0.004438 / 0.001229 | 全部 0.0 |
| B_prototype_s42 | 0.006655 / 0.001978 | 0.004403 / 0.001151 | 全部 0.0 |

### 2.2 参数重新分配前后预测能力与表征塌缩（`scripts/v10_open_diag.py`）

| 项目 | A before | A after | B before | B after |
|---|---:|---:|---:|---:|
| online 参数 | 13,786,716 | 13,786,716 | 13,786,716 | 13,786,716 |
| unified U（80 窗） | 0.097925 | 0.097925 | 0.098119 | 0.098119 |
| 参与者宏平均 U | 0.099456 | 0.099456 | 0.099646 | 0.099646 |
| obs MSE text / audio / video | 1.0076 / 0.05546 / 0.06003 | 相同 | 1.00895 / 0.05595 / 0.05987 | 相同 |
| context shared rank（text/audio/video） | 12.56 / 13.85 / 13.60 | 相同 | 12.83 / 13.85 / 13.62 | 相同 |
| context private rank | 11.86 / 12.21 / 12.91 | 相同 | 12.25 / 12.17 / 12.90 | 相同 |
| shared/private CKA（text/audio/video） | 0.900 / 0.914 / 0.848 | 相同 | 0.903 / 0.913 / 0.848 | 相同 |
| predicted private rank（text/audio/video） | 6.674 / 1.997 / 3.785 | 6.674 / 1.997 / 3.784 | 6.912 / 1.997 / 3.789 | 6.912 / 1.997 / 3.788 |
| unified prediction rank | 4.876 | 4.876 | 4.903 | 4.903 |

- 参数重新分配（音频/视频私有解码器局部分解 + 学生在参数预算内加入）**不改变统一预测、三路观测误差和 context 表征塌缩指标**；predicted private rank 仅出现 -0.0002 ~ -0.0013 量级变化
- 诊断显存峰值：A allocated 499.46 MiB / reserved 744.0 MiB；B 499.46 / 782.0 MiB；耗时约 27.5 s（CUDA）
- 塌缩诊断：text/audio/video 的 context shared rank 中等（12.56–13.85），但 **predicted private 仍低秩**（audio ~2.0、video ~3.8、text ~6.7–6.9）；特征方差 text 0.386/0.392、audio 0.833/0.831、video 0.892/0.889；平均余弦 text 0.63、audio 0.18–0.19、video 0.11；CKA shared-private 0.85–0.91（variance/cos 明细见 `reallocation_diag.json`）

### 2.3 真实数据 ATG 搜索：串行 vs 共享计算（`atg_lab.py`，CUDA，budgets 2/3/4.5）
- 80 验证窗口，text 有效槽位 18，audio/video 各 320
- **串行与共享实现选择结果、CV 误差、验证误差完全相同**（逐项比对精确一致）
- 时间与显存：

| 实现 | train_encoding_s | search_s | wall time | GPU 峰值（nvidia-smi 监测） |
|---|---:|---:|---:|---:|
| serial | 38.47 | 1.36 | 52.7 s | 988 MiB |
| shared（`--compiled`） | 40.39 | 0.82 | 53.3 s | 1,082 MiB |

- 共享搜索阶段加速约 1.66×（1.36→0.82 s）；端到端因编码/验证占主而 wall 时间接近（52.7 vs 53.3 s）
- 模态贡献（三路固定观测目标）：
  - text：三预算均选 `AR(2)*VR(4)`（224 params）；CV 0.63919 vs prior_cv 0.64464，9 wins；但 validation selected 0.80551 差于训练先验 0.74756（+0.058），时间错位 0.83804 vs prior_shifted 0.77424 → **训练折内略好、验证无增益**
  - audio：budget 2 选 prior（validation 0.01604）；budget 3/4.5 选 `TR(2)*VR(2)*ATR(2)`（112 params），validation 0.01597 vs prior 0.01604（−0.00007，极微弱），错位 0.02487 vs 0.02457（略差）
  - video：三预算全部选 prior（validation 0.00854），wins 0 → 无有效结构搜索贡献

## 3. 三种子问答与自进化复现

### 3.1 部署读出回放（`v10_ask.py --regression`，与 `reports/v10/deploy*.json` 完全一致）

| 主干 | 题集 | seed 42 / 43 / 44 正确数 | 3-seed 集成正确数 | nll |
|---|---|---|---:|---:|
| A | dev (1,799) | 813 / 841 / 839 | **839** (46.64%) | 1.2054 |
| A | ARC-Easy (2,239) | 1,039 / 1,023 / 1,038 | **1,057** (47.21%) | 1.1921 |
| B | dev (1,799) | 804 / 832 / 813 | **814** (45.25%) | 1.2189 |
| B | ARC-Easy (2,239) | 1,058 / 1,050 / 1,063 | **1,072** (47.88%) | 1.1820 |

- 相对 V9 原版（A：dev 685 / easy 707；B：dev 672 / easy 694）V10 联合读出提升到 839/1057 与 814/1072（1.2–1.5×），但均未翻倍（“效果翻倍”门槛 1,370/1,414/1,344/1,388）；仅蒸馏词表控制组为 894 / 1,068，说明主要收益来自外部知识容量而非 JEPA 通用推理提升

### 3.2 固定结构搜索与门控（`v10_evolve.py`，原 V10 划分；3 seeds）
- 所有 seed 的循环/乘法候选 gate 均为 `accepted=False`（负 nll_gain 或 0；部分 correct_delta 为 −3、−25、−23 等），最终保留 r0x1 单次加法读出
- A：sentence seed 搜索 3.54 / 1.84 / 1.96 s；terms 2.01 / 1.77 / 1.81 s；exhaustive（seed42）5.97 / 5.92 s；dev sentence_fixed 658 / terms_fixed 635（均低于 published 685）；easy sentence_fixed 701 / terms_fixed 693（低于 published 707）
- B：sentence 2.87 / 2.12 / 2.05 s；terms 1.84 / 2.11 / 1.83 s；exhaustive 6.41 / 6.08 s；dev sentence_fixed 662 / terms_fixed 645（低于 published 672）；easy sentence_fixed 700 / terms_fixed 710（相对 published 694 有增有减）
- 记录了与 published 的错误替换：A dev sentence_fixed wins 60 / losses 87，terms_fixed wins 252 / losses 302；B dev sentence_fixed wins 85 / losses 95，terms_fixed wins 265 / losses 292（详情在 `A/report.json`、`B/report.json`）

### 3.3 两视图重投资与决策（`--reinvest` / `v10_decide.py` / `v10_release.py`）
- A：
  - dev：lex 894，joint reinvest **839**（wins 373 / losses 219）；easy：lex 1,068，joint **1,057**（wins 580 / losses 230）
  - training guard（952 题）：before 358 → after **452**（correct_delta +94，nll_gain 0.15066，se 0.01535，accepted=True）；domains：arc 17→18（nll_gain −0.1598，accepted=False），book 93→101（accepted=True），sciq 248→333（accepted=True）
  - **eligible_for_media_trial = True**（仅表示值得做进一步媒体试验）
  - 重投资搜索时间：reinvest 3.67 / 3.77 / 3.71 s；lex 2.46 / 1.75 / 1.90 s；发布 `newA.pt`（443 KB，SHA-256 `7ddd798f6e0251f3622759fd1e4474e2798da09de49f035162b6080b9e025ce9`）
- B：
  - dev：lex 894，joint reinvest **814**（wins 373 / losses 231）；easy：lex 1,068，joint **1,071**（wins 589 / losses 212）
  - training guard：before 365 → after **450**（delta +85，nll_gain 0.13964，se 0.01524，accepted=True）；但 domains：arc 20→16（delta −4，nll_gain −0.1045，accepted=False），book 98→110，sciq 247→324 → **eligible_for_media_trial = False**
  - 发布 `newB.pt`（443 KB，SHA-256 `f761fadd9a4e61b9c427d6bb301c07c709f66ba393de4f6b51622809b6e849f6`）
- 结论：A 通过训练内 guard 可进入进一步媒体试验，B 因 ARC 子项退化未通过；两者均不自动替换默认模型

### 3.4 EPIC 文字检索搜索本地计时（`v10_recheck.py` 内 `epic`）
- A：421 训练窗口、91 个有效未来文字格；serial ~306–312 ms → compiled ~165–167 ms，**1.86×** 加速
- B：serial ~304–310 ms → compiled ~169–170 ms，**1.79×** 加速
- 结构一致性逐项验证通过（与云端 2.49×/2.34× 同方向，绝对值随 CPU 平台不同）

## 4. 能力变化、代价与限制

- **问答能力**：V10 联合读出在 dev/easy 上高于 V9（A：685→839、707→1057；B：672→814、694→1072），但未达到翻倍标准；仅词表学生（894/1068）三项中多数超过联合读出；V8 检索系统在同一 ARC-Easy 分区可达 1,267，说明当前 V10 不是通用能力突破
- **模态贡献**：参数重分配仅影响音频/视频私有向量（max_abs ~0.004–0.008，rel_l2 ~0.1–0.2%），统一预测、文字私有、语义、观测头与 context 表征完全不变；真实 ATG 搜索中 text 验证无增益、audio 仅极微弱改善、video 全程保持 prior → 当前提升主要来自文本词汇知识重分配，不是三模态更均衡
- **表征塌缩**：context shared rank 12.6–13.9，CKA 0.85–0.91；但预测私有表示显著低秩（audio ~2.0、video ~3.8、text ~6.7–6.9），与 V9 报告一致；参数重分配未改变塌缩结构
- **显存与耗时**：诊断峰值 499.5 MiB allocated / 744–782 MiB reserved；ATG lab 988–1,082 MiB；全流程无 OOM（在释放 Ollama 后）；搜索加速：合成 fold 6.90× / full-CV 2.28×，真实 EPIC 文字 1.79–1.86×，真实三模态 `atg_lab` 搜索阶段 1.66×（端到端 52.7 vs 53.3 s）
- **限制**：真实三模态验证仍只有 3 参与者 / 80 窗口（探索性）；验证集文本仅 18 有效槽位；多次使用过的公开题集仅作回归；V10 A/B 权重仅为 20 步试跑；未做官方 test、未做新参与者或新题独立复核

## 5. 本轮新增代码与归档

- 新增独立脚本：`scripts/v10_open_diag.py`（参数重分配前后预测/塌缩诊断）；补丁 `results/hades_v10_local_2026-12-18/v10_local_code.patch`
- 约定：未改动任何 V9/V10 原有源码、权重、数据；`newA.pt`/`newB.pt` 为 V10 实验候选权重（非默认模型），`weights/hades_v10/` 与 V9 权重保持不变
- 本报告副本与全部 JSON/日志在 `results/hades_v10_local_2026-12-18/`；上传新分支时仅包含轻量结果、报告、补丁与必要候选权重，不含原始媒体、教师缓存或第三方模型
