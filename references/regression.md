# 回归检查

独立盲测揭晓前跳过本页及[案例库](cases/README.md)。复盘请从索引按现象进入；本页只保留工具检查、历史样本的预期行为及防误判断言。测试命令在含 tests 的仓库根目录执行。仅安装 Skill 时可能不含 tests；未提供原始数据的测试应标为未复跑。

## 监督和边界

- `python -B tests/test_triage_sequence.py`：标签、掩码和序列错位。检查 [Case1](cases/injected/case-01.md) 的撤销结果时分开报告主指标、非梯度事件和同端梯度波动。
- `python -B tests/test_triage_boundaries.py`：错配、重复、任意置换和留出区损坏。参考 [Case2](cases/injected/case-02.md)，沿[真实边界](boundaries.md)核查投影输入之前的生产者。
- 对照 [Case11](cases/injected/case-11.md) 与 [Case13](cases/injected/case-13.md)：能区分外层掩码被覆盖与局部和实际漏项。历史重放不计作新盲测。

## v1.0.0-rc30 Newton-Schulz 精度与 K3 案例

在项目根目录执行 `python -B tests/test_triage_ns_precision.py -v`。脚本 `scripts/check_ns_precision.py` 用同一份固定输入跑 quintic Newton-Schulz 三种路径：fp64 参考、fp32（high）、bf16（medium，镜像 emerging_optimizers 的 `X.to(torch.bfloat16)` 分支），输出对 fp64 参考的 max/mean 误差、输出 md5 与逐 step md5；装有 emerging_optimizers 时额外跑其 `newton_schulz` 的 high/medium 对照。测试覆盖系数循环、bf16 路径误差不小于 fp32、逐 step md5 互不相同、非方阵转置与 CLI 非法参数返回 2。真实数据见 [REAL-004](cases/real/k3-muon-medium-bf16-ns.md)：Kimi-K3 8 卡 64k（2026-12-28）1024×1024 的 NS 输出相对 fp64 参考 max_rel HCU high 0.0024 / medium 0.0114、NV high 0.0014 / medium 0.0082，medium md5 两端不同（`625ed50862c2` vs `480391a087af`）；8 个真实权重形状 med_rel 0.0098–0.0146（HCU）/ 0.0098–0.0135（NV），high_rel 0.0015–0.0060。该差异在 step0/step1 的 L0 compare 中被前向/反向跨端 bf16 舍入差掩盖（med8_s1 与 high8_s1 视图几乎一致），只能靠微测试、step1 参数 Mean 差异（medium 多 32 个参数，`experts.linear_fc1`/`shared_experts.linear_fc2`）和源码定位；5 步 loss 影响同端 ≤0.024%、跨端 ≤0.014%。bf16 矩阵乘两端都是 fp32 累加（`[1,1e-3×1023]` 点积 2.015625 相同），差异是累加顺序的逐位舍入。

## v1.0.0-rc29 权重指纹与 K3 案例

在项目根目录执行 `python -B tests/test_triage_init_weights.py -v`。脚本 `scripts/check_init_weights.py` 对两份 L0 statistics dump 的所有 `parameters` 记录比较 dtype/shape/Max/Min 并输出指纹 MD5；只看 `parameters`、忽略 `parameters_grad`，非 statistics 或空 data 返回 2。合成的相同参数应返回 0 且两端 digest 相同；Max 不同或缺参数应返回 1 并列出差异字段；缺失计数须与实际一致。

真实数据复核方式与限制见 [REAL-003](cases/real/k3-weight-init-rng.md)：在 2026-12-28 的 Kimi-K3 代理配置（4 卡、seq 16384）dump 上，两端 `weights_identical=true`、2448 条参数 digest 相同；在更早的 8 卡 64k 默认 CUDA 初始化 dump 上，1552 对参数中 1184 对不同（A_log/dt_bias/大权重 Max 不同）。Max/Min 相同是强指纹但不是逐元素位比对；判断权重是否逐位一致时结合同端复现和 CPU 初始化/共享 checkpoint 的实验。

[REAL-002](cases/real/k3-fused-ce-compile.md) 的大形状 fused CE 复现依赖真实分片形状和本端 torch/triton，不随仓库分发，只能按卡片步骤在本端容器复现；`K3_DISABLE_CE_COMPILE=1` 类开关的语义以本端源码为准，不要照抄名称。bf16 Norm 舍入导致的 NormRelativeErr 失真是 dump 统计行为，见 `references/general.md`；比较统计时以 Max/Min/Mean diff 为准。

## v1.0.0-rc10 跨模型回归

在项目内执行 `python -B tests/test_triage_general.py` 和 `python -B tests/triage_blind.py --out 新目录`。前者覆盖等范数、错配、安全静态分析、通用开关和算子重放。后者用 MLP、卷积和注意力三个小模型执行 CPU 前反向与 AdamW，分别注入偏差，包含无扰动和不稳定对照。独立诊断进程只接收匿名目录中的四组事件及张量，输出预测后才写入注入标签。用 score.json 的 --seed 值可复查。关注 first_difference 与首个超限是否一致，低于阈值的注入可能在后续训练放大。对比同端非有限值时先保留溢出事件。

该测试在明确边界上打分，检验给定有序观测时的定位能力。通信仅模拟布局，checkpoint 仅模拟状态回读。未验证真实集群、未观测内核或任意未知模型的自动修复。单独检查证据缺失、噪声、回退恢复和负例，保留不通过的试次。

## v1.0.0-rc3 路由回归

在项目根目录运行 `python -B tests/test_triage_router.py -v`，依赖 PyTorch 和 PyYAML。覆盖主开关经局部变量传递、覆盖赋值、辅助路径误判、参数联动、固定辅助值、恢复组漂移和奇数长度配对。存在 2026-12-17 的本地 GLM 证据时额外检查两端实际 routing_map。跨平台有 69 行变化，其中偶数行 5、奇数行 64。与同一 HCU 上固定 logits 得到的 64 行变化分开记录。

实际复现条件、各轮证据和限制见 [REAL-001](cases/real/glm53-flash-router.md)。不要预设异常一定发生在奇数行。以下命令在 Skill 根目录执行，D 指向另备的历史 CSV 目录。

```bash
S=scripts/screen_compare.py
D=/path/to/compare-csv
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

新增样本按[案例库规则](cases/README.md)分区，保留已有反例。

## v0.2 采集计划回归

按 [采集计划说明](planner.md) 从项目根目录运行。用 RE13 作为对照，TE17 的首次前向首选 MoELayer，增量约 23.94 个百分点。层内短序列实验单独筛查，展开 MoELayer 后应排除父节点，优先核实 TopKRouter，增量约 2.79 个百分点。拒绝把 512 长度的正常表直接作为 128 长度的 Router 对照。

同一表与自身比对、没有可比输入输出、仅有 API 级记录、输出目录已存在时不得生成或覆盖下一轮配置。已有 tensor 表转入张量分析。盘点被排除的专家输入 shape、无标杆数据和非有限指标。

## v0.3–0.4 张量与源码

在项目根目录用安装了 PyTorch 的 Python 执行 `python tests/test_triage_tensor.py`。合成两行 K=2 的路由表，只替换一行的一个专家，应报 2 个布尔差异、1 行发生变化、75% 指派重合率。空行不得输出固定 K 重合率。覆盖 BF16、零分母、正负零、Inf、签名不匹配、真实 .pt 读写以及源码缺链。

按 [路由核查](tensor.md) 在本地 DAS 快照复核主路由和辅助路径。真实 GLM CSV 只支持上文的条件推算，需补原始两端文件才能复核变化行数。

## v1.0 候选版

在 Linux 项目根目录执行 `python3 -B tests/test_triage_pair.py -v`。以临时命令模拟 SSH 和已安装 compare，实际创建 Linux 子进程，覆盖计划、容器命令拼接、重复启动、两端独立输出、超时、日志回收和限定坐标下载。确认缺步、重复、Inf、输入指纹不同和缺证据不会输出路径信号。测试不访问任何服务器。若 CSV 样例缺失，compare 测试会跳过。

用 result/单节点glm/te17_fused_false_vs_nv 的 hcu_nv.log 作为标杆，对 hcu_te17_fused_false.log 执行 regression.py。100 步平均绝对差约 0.00184474，峰值第 31 步。两份日志无法构成独立 A/B/A。真实环境验收需再验证实际入口生效、GPU 映射、断线后重连、插件关闭与开启、已知扰动及撤销、官方 compare 和同输入最小复现。
