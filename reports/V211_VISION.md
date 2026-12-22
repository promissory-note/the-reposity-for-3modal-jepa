# V21.1 固定双路径视觉前端

[运行说明](../OPENCODE_V21.md) · [原 V21 对照](https://github.com/promissory-note/the-reposity-for-3modal-jepa/tree/research/hades-v21)

本次是固定的人工配置变更。HADES 不含视觉骨干、特征层选择、压缩矩阵、通道比例或前处理的搜索变量，全部候选读取同一份离线特征。不要将跨版本效果差归功于 HADES。训练中的历史遮蔽和评估时的模态移除只作用于缓存后的 JEPA 输入。沿用原来的 240 个主体候选，默认全尺寸可训练参数仍为 560,344,252。

使用 [Meta 授权快照](https://huggingface.co/facebook/dinov3-convnext-tiny-pretrain-lvd1689m/tree/10d30274b4d445111e2d5bf75ac93bbd94db274b)。需要账户持有人取得访问许可。也支持设置 DINO_DIR 为含 model.safetensors、config.json、preprocessor_config.json 和 LICENSE.md 的同一版本目录。严格校验官方元数据中的权重 SHA-256 和其余文件的 Git 对象摘要。不可用时停止，无旧模型或随机权重回退。旧 reports/v21 目录为 V21.0 历史结果。

每帧按官方颜色参数归一化，保留 256×144 比例。一次前向提取两层。

- 深层保留 768 维全局向量，另取 4×8 特征图，每格 768 维压缩至 48 维。
- 中层将 9×16 特征图池化对齐至 4×8，每格 384 维压缩至 24 维。
- 固定种子生成正负一投影矩阵，分别做尺度归一化。全局加逐格按行排列的局部特征，共 768 + 32 × (48 + 24) = 3072 维。网格顺序提供隐含位置，不产生检测框。沿用每秒 30 帧汇聚为四格的时间处理。投影压缩有损，不增加可训练参数。
- 不可复用 V21 的缓存或直接比较两个版本的特征 MSE。先关闭架构搜索，用相同分组、种子、步数的 pilot 对照同视频变化配对与事件表现。音频和文字权重版本未变。

云端 36 项测试通过，有一条 pytest 插件弃用警告。用 Transformers 4.57.6 的完整 Tiny 随机初始化结构验证前向、两个特征层、位置顺序、冻结、形状、错误权重拒绝与预算。Meta 受限文件请求返回 401，尚未验证真实权重、真实 EPIC 增益和 GPU 峰值。assets 实机探测应检查 probe21.json 中 global_deep_local 三项都大于零。
