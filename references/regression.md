# 回归案例 · GLM-5.3-Flash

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

在 Linux 项目根目录执行 `python3 -B tests/test_triage_pair.py -v`。以临时命令模拟 SSH 和已安装 compare，实际创建 Linux 子进程，覆盖计划、容器命令拼接、重复启动、两端独立输出、超时、日志回收和限定坐标下载。确认缺步、重复、Inf、输入指纹不同和缺证据不会输出路径信号。测试不访问任何服务器。独立版使用合成 CSV 样例。

用 result/单节点glm/te17_fused_false_vs_nv 的 hcu_nv.log 作为标杆，对 hcu_te17_fused_false.log 执行 regression.py。100 步平均绝对差约 0.00184474，峰值第 31 步。两份日志无法构成独立 A/B/A。真实环境验收需再验证实际入口生效、GPU 映射、断线后重连、插件关闭与开启、已知扰动及撤销、官方 compare 和同输入最小复现。
