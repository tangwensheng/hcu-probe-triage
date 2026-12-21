# 回归案例 · GLM-5.3-Flash

## v1.0.0-rc23 · Case13

8 卡首步模块统计 2745 行通过，逐位置交叉熵与输入掩码一致，但 masked_next_token_loss 每卡计数从 128 变为 96。局部和对交叉熵的梯度在 0、4、…、124 为零，其余为一。揭晓前预测命中，移除单行后第二步 loss 从 10.92979 恢复到 11.04588，回切复发。见 experiments/blind_5c3dee496f47/sealed.md、metrics.csv、report.md。

## v1.0.0-rc22 · Case12

首步 rank 3 的第 1 层 FC2 输出一致，父 MLP 返回时 523650/524288 个元素变化，最大差 1/128。按 1/64 舍入能匹配数值，直接舍入有 184828 处位型不同。直通估计表达式逐位匹配，旁路后恢复、撤销旁路后复现。证据见 experiments/blind_7slpc008bz/pre_reveal.md、verified.txt 和 REPORT.md。

## v1.0.0-rc21 · Case11

experiments/blind_gos65eu8c8，11 次有效训练，708 步。盲测未发现版本独有异常。揭晓后核实本轮在模型返回后仅更改外部 loss_mask；B3 模型返回两个张量，第二项为全一掩码。losses.py 的 tuple 分支覆盖外部掩码，提取实际归约函数做 CPU 对照，tuple 分支两次均 8128/128，单张量分支 8128/128→6144/96。记为未影响损失的阴性对照，不计为定位阳性。

## v1.0.0-rc20 · Case10

experiments/blindkouaillibb，短跑两步无稳定差异。第 1 次更新实际 LR 为零，第 2 次更新时三组实际 LR 被临时放大 4 倍，日志恢复原值。16584 个采样参数更新前一致，更新后 16250 个不同。第 3 步起 loss 分离，同状态 FusedAdam 重放证实；100 步恢复后 MAE 从 1.025057 降至 0.000775，回加复发。

## v1.0.0-rc19 · Case9

experiments/blind_488d43b271，9 轮。首步 loss 一致而 grad norm 31.037→30.368。第 6 层 MLA 投影返回后，同一张量早期梯度相同，后期及反向节点入口缩小。rank 0 的 524288 个元素精确满足乘 0.75，其他卡范数支持。移除及回加确认。

## v1.0.0-rc18 · Case8

experiments/blind_8aw6j88yyjc，10 节点 9 次有效短跑。FC2 输出统计首异，真实首差在分组 FC2 输入。路由与 FC1 输出一致，八卡 16777216 个元素符合末维右移 1。首步 loss 11.41009→11.19429→11.41009。

## v1.0.0-rc17 · Case7

experiments/blind_225a41a794f5，11 次有效训练。postprocess 两路输入相同，合流系数由 (1,1) 变为 (1,0.5)。check_merge.py 在两组各 4194304 个元素上精确复现。首步 loss 11.22361→11.19429→11.22361。

## v1.0.0-rc16 · Case6

experiments/blind_t4kyycidyn8，10 组。gating 返回一致，routing 入参 294912 个位置符合专家维右移 1；1024 行专家集合均改变，交集 243/8192。固定偏置重放 Top-8 并撤销后再注入，首步 loss 11.04013→11.19438→11.04013。

## v1.0.0-rc15 · Case5

experiments/bt5qh59j6i2，10 次训练。第 6 层 MLA 的布局恢复输出相同，投影输入首异；交错拟合 0.87503058 后按 7/8 回放，8 卡 16777216 元素零字节差。首步 loss 11.21714→11.19438→11.21714，回加后第二步梯度范数差 0.001，保留同端波动。

## v1.0.0-rc14 · Case4

experiments/blind_esn8pwsal4t，10 次有效训练。FC1 相同，8 rank 的第 1 层 FC2 输入 12582912 项精确反号，rank 0 用 --scale 重放系数 −1。残差合流后不再是反号。B9→B10→B11 单行撤销再加回，首步 loss 12.51259→11.19429→12.51259，40 对定向张量恢复。

## v1.0.0-rc13 · Case3

8 HCU，11 次有效短跑。正常首步 loss 11.19379～11.19438，异常 11.20987。门控与布局一致，首层 KDA 投影入口首异。官方 tensor compare 通过但相对 L2 约 0.06261。投影输入按 15/16 缩放后 BF16 全部 1048576 项相同。单行恢复 11.19438，反证 11.20987。复核 experiments/blind_dnjt4paix5t 的 pre_reveal.md、TA/TB/proj.pt。不要用单层证据推断全部层。

## v1.0.0-rc12 · Case1

2026-12-17，8 HCU，两步。A0/A2、B1/B2 裸跑，首步 loss 11.19438 与 11.74453。Ap/Bp 的 4344 条统计均 pass，但根模块首个 pre-hook 漏采且 step 为负，不能用更新后权重判定初态。Ad/Bd 在入口前注册，核对每 rank 526 项初始参数。原始取批、首步 logits 一致，首个模型输入差异是 labels。两步分别改变 1018 和 1023 个位置，每步共 1024 个。全部符合每行右移一位。用相同 logits 重算首个 token 交叉熵，两个误差均小于 1e-6。预测后确认在 gpt_step.py 传模型前修改了监督目标。

单行撤销 C0 恢复两步主指标，B3 重现异常。Cd 对 Ad 非梯度事件恢复，仍有 10+19 条反向指纹不同，误差未定。首步 Bd grad norm 较裸跑低 0.001。未核对完整状态，日志回归仍为 descriptive_only。项目归档 experiments/blind1217_K8x92 下的 before.md、report.md、residual.txt 为依据。用 tests/test_triage_sequence.py 回放首步原始标签、下一步指纹和同 logits 重算。只分发方法，原始数据留在项目内。

## v1.0.0-rc11 · Case2

2026-12-17，8 HCU，8 层 BF16，两步。A1/A2 与 B1/B2 分组复跑，首步 loss 11.19438 与 13.39047。A3/B3 的 L0 首个明显统计差异在第 0 层 HyperConnection 输出。A4/B4 发现融合投影输入已经不同，A5/B5 穿过四路展开回到嵌入，A6/B6 将区间缩至词表查找返回后、Dropout 调用前。rank 0 的 524288 个元素中 523824 个不同，隐藏维右移一位可逐字节复现。先写预测，后揭晓。对输出通道 0 求和反传，命中权重梯度列从 0 变为 4095，单行撤销后回到 0。C1 主指标恢复，C6 对 A6 的 8×32 个已采事件匹配。部分采集轮首步 grad norm 浮动 0.010。范围限于这两个 batch。

原始复盘依赖额外实验 Hook 和人工追溯。新版增加离线事件比对和按轴验证。项目内 `experiments/blind1217/` 保存 report.md、prereveal.md、all.csv 和回归制品，不随 Skill 分发。运行 `python -B tests/test_triage_boundaries.py` 验证错配、重复、任意置换和留出区损坏。真实数据回放按[边界追溯](boundaries.md)使用 B6 对 A6、C6 对 A6 和两组 drop_in.pt。历史重放不能计入新盲测。

## v1.0.0-rc10 跨模型回归

在项目内执行 `python -B tests/test_triage_general.py` 和 `python -B tests/triage_blind.py --out 新目录`。前者覆盖等范数、错配、安全静态分析、通用开关和算子重放。后者用 MLP、卷积和注意力三个小模型执行 CPU 前反向与 AdamW，分别注入偏差，包含无扰动和不稳定对照。独立诊断进程只接收匿名目录中的四组事件及张量，输出预测后才写入注入标签。用 score.json 的 --seed 值可复查。关注 first_difference 与首个超限是否一致，低于阈值的注入可能在后续训练放大。对比同端非有限值时先保留溢出事件。

该测试在明确边界上打分，检验给定有序观测时的定位能力。通信仅模拟布局，checkpoint 仅模拟状态回读。未验证真实集群、未观测内核或任意未知模型的自动修复。单独检查证据缺失、噪声、回退恢复和负例，保留不通过的试次。本仓库 tests 包含项目侧测试，真实训练数据需另备。

## v1.0.0-rc3 路由回归

在项目根目录运行 `python -B tests/test_triage_router.py -v`，依赖 PyTorch 和 PyYAML。覆盖主开关经局部变量传递、覆盖赋值、辅助路径误判、参数联动、固定辅助值、恢复组漂移和奇数长度配对。存在 2026-12-17 的本地 GLM 证据时额外检查两端实际 routing_map。跨平台有 69 行变化，其中偶数行 5、奇数行 64。与同一 HCU 上固定 logits 得到的 64 行变化分开记录。

该案例的 TE 2.17.1+dtk2610.torch2110.2611181035.gbe8b9e 在 128×288、K=8、FP32 sigmoid 和专家偏置下出现相邻重复。循环移位 1 行后再逆移位，128 行的专家集合都变化，移位 2 行则恢复。此模式仅是历史复现实例。其他形状或平台按 [路由核查](tensor.md) 检查，禁止预设异常一定发生在奇数行。

从本项目根目录执行。原始表保存在 result，未随 Skill 分发。没有这些文件时标记为未复跑，不用模拟结果替代。完整背景见项目 docs/glm53_flash_accuracy_report.md。

```bash
S=scripts/screen_compare.py
D=result/单节点glm/te17_精度问题复现
python "$S" "$D/compare_result_glm53_te17.csv" --match MoELayer.forward.0.output.0
python "$S" "$D/compare_result_mix_module.csv"
python "$S" "$D/compare_result_mix_module.csv" --match Torch.topk.0.forward.input.0
python "$S" "$D/compare_result_tensor.csv" --match TopKRouter.forward.0.output.1 --router-top-k 8
```

| 场景 | 预期行为 | 需要防止的误判 |
|---|---|---|
| L0，512 token | MoE 输出 NormRelativeErr 约 23.94% | 范数差等于逐元素误差 |
| mix，128 token | 976 行，570 行标杆缺失 | 把没有标杆的 pass 计为正常 |
| 同名 topk | 输入 [128,288] 与 [128,1] 归入 shape_or_dtype | 根据 98% 判定 topk 算错 |
| Router 布尔输出 | 即使 pass 也报 946 个不同位置。固定 K=8 条件下交集 551，重合率 53.81% | 把指派变化率解释为变化 token 百分比 |
| 输入 Cosine 0.999952，权重数值相同，关闭融合后反馈恢复 | 要求相同 logits、bias、mask 和配置的复现，检查辅助 loss | 把开关相关性提升为 kernel 缺陷 |

新增案例记录问题触发条件、制品路径及哈希、对照组、最小执行命令、期望输出和禁止推断。保留已有反例。

## v0.2 采集计划回归

按 [采集计划说明](planner.md) 从项目根目录运行。用 RE13 作为对照，TE17 的首次前向首选 MoELayer，增量约 23.94 个百分点。层内短序列实验单独筛查，展开 MoELayer 后应排除父节点，优先核实 TopKRouter，增量约 2.79 个百分点。拒绝把 512 长度的正常表直接作为 128 长度的 Router 对照。

同一表与自身比对、没有可比输入输出、仅有 API 级记录、输出目录已存在时不得生成或覆盖下一轮配置。已有 tensor 表转入张量分析。盘点被排除的专家输入 shape、无标杆数据和非有限指标。

## v0.3–0.4 张量与源码

在项目根目录用安装了 PyTorch 的 Python 执行 `python tests/test_triage_tensor.py`。合成两行 K=2 的路由表，只替换一行的一个专家，应报 2 个布尔差异、1 行发生变化、75% 指派重合率。空行不得输出固定 K 重合率。覆盖 BF16、零分母、正负零、Inf、签名不匹配、真实 .pt 读写以及源码缺链。

按 [路由核查](tensor.md) 在本地 DAS 快照复核主路由和辅助路径。真实 GLM CSV 只支持上文的条件推算，需补原始两端文件才能复核变化行数。

## v1.0 候选版

在 Linux 项目根目录执行 `python3 -B tests/test_triage_pair.py -v`。以临时命令模拟 SSH 和已安装 compare，实际创建 Linux 子进程，覆盖计划、容器命令拼接、重复启动、两端独立输出、超时、日志回收和限定坐标下载。确认缺步、重复、Inf、输入指纹不同和缺证据不会输出路径信号。测试不访问任何服务器。若 CSV 样例缺失，compare 测试会跳过。

用 result/单节点glm/te17_fused_false_vs_nv 的 hcu_nv.log 作为标杆，对 hcu_te17_fused_false.log 执行 regression.py。100 步平均绝对差约 0.00184474，峰值第 31 步。两份日志无法构成独立 A/B/A。真实环境验收需再验证实际入口生效、GPU 映射、断线后重连、插件关闭与开启、已知扰动及撤销、官方 compare 和同输入最小复现。
