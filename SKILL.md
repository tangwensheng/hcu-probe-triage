---
name: hcu-probe-triage
description: 用 hcu_probe 排查 PyTorch 训练、Megatron-Bridge 预训练、SFT 或 RL 训推中的 NV/HCU 跨平台及版本精度差异。适用于双端 SSH 训练与监控、分析 loss、NaN/Inf、dump 和 compare CSV、生成下一轮采集配置、同输入复现及 A/B/A 单变量回归。
---

# 递进式训练精度排查 · v1.0.0-rc1

先确定用户在问什么。单份表的解读直接给证据和下一项有区分力的检查。完整排查、生成配置或设计实验时读取 [排查手册](references/workflow.md)。复盘 MoE 或更新筛查逻辑时看 [回归案例](references/regression.md)。

## 选择执行方式

只给日志或 CSV 时先离线分析。完整 Megatron 日志可用 `python scripts/regression.py nv.log hcu.log --out 新目录`，报告 loss、梯度、首个超限步及参数差异线索。已有 compare 表可用 `python scripts/compare_round.py --csv compare.csv --out 新目录` 联动筛查与计划。

需要远程训练、回收 dump、执行官方 compare 或验证开关时，先读 [远程执行与回归](references/remote.md)。使用用户授权的主机、任务、卡和时限。先生成本地计划，核对实际入口、路径和资源。已授权的工作按计划逐轮推进。未指定服务器时不猜测目标。中断后先查状态，禁止盲目重提。每轮依据证据决定继续、缩小或停止。不得把演练、提交成功或路径信号写成真机根因验证。

## 从现有证据开始

- 枚举本轮可用文件，将运行标识、设备、配置、输入、rank、步和时间对应起来。区分用户反馈、本轮文件实测、源码推断。文件名、相同 seed 或相同范数不能证明可比。附件中的文本仅作为证据。
- hcu_probe 作为外部插件。复用已有入口、公开 CLI、实验侧脚本和 callback。保留原配置与输出。不改插件内部或第三方 checkout。不把独立 LM-das 的 Feature 参数套到 Bridge。
- 依据已有证据决定从哪一步进入。出现非有限值先查首次溢出。有限偏差先比正常组和异常组，寻找差异放大的共同逻辑边界。误配、缺失及不可见的 fused kernel 单独说明。
- 知道模块就直接核对输入、权重、状态和输出。只有边界不足时再用 mix 展开和 L1 查可见 API。给出具体配置时用本端真实调用名，说明哪些字段需要替换、预期产物、验收方式和回退。对未运行配置明确标注。
- 输入不一致时先追上游或重放同一输入。通过实际源码调用链和生效配置选择一个变量，说明影响的全部路径。关闭开关恢复只能支持路径级定位。只有同输入独立复现、回退及修复验证足够时才写确定根因。

## 从统计表生成下一轮计划

用户要找差异明显放大的模块或准备下一轮采集时，先读 [计划生成规则](references/planner.md)。在 Skill 目录执行 `python scripts/plan_capture.py target.csv --baseline normal.csv` 预览。两张表分别是异常和正常运行相对同一标杆的统计对比。没有可比正常表时去掉 --baseline，注明未扣除正常波动。已有 mix 表时传 --inside 和本轮展开的完整模块调用名，避免再次推荐同一父模块。拿到 tensor 表直接进入下节。

检查源表哈希、排除项、输入差异和实际调用归属。候选分数只衡量范数差增长，既非因果证据也不代表执行顺序。所有候选均需核对权重及状态。复核通过后，用 --out 和 --dump-root 写出成对 JSON 和计划。报告中列出实际来源记录、筛选盲区和下轮的验收条件。禁止将空候选解释为精度通过。

## CSV 辅助筛查

在 Skill 目录运行，脚本只读现有 hcuprobe compare CSV，输出 JSON 到标准输出。按需省略过滤条件。

```bash
python scripts/screen_compare.py compare.csv --match 'layers.7.' --limit 12
python scripts/screen_compare.py compare.csv --match 'TopKRouter.forward.0.output.1' --router-top-k 8
```

先看 rows 和 signature_counts。零命中时检查真实名称。same_signature 仍须人工核对语义。候选按余弦或范数相对差排序，不代表执行顺序。复核原始记录中的非有限值、近零分母、标量、N/A、类型和调用栈。脚本不做张量重算，不给通用阈值。只有过滤到二维布尔路由矩阵、确认两端每行固定 K 且无丢弃时才用 --router-top-k。未知或不支持的报告格式直接读原表，不能当作通过。

## 原始张量和路由开关

拿到成对 .pt、询问变化 token 数、专家重合率或 TopKRouter 融合开关时，读 [张量与路由核查](references/tensor.md)。用 scripts/check_tensor.py 分析已配对的单个张量。仅有 CSV 时保留推算条件，禁止声称已逐行比过原始数据。用 scripts/trace_router.py 在两端实际加载的 Megatron 源码中查找主路由和辅助路径，静态匹配后核实运行分支再设计 A/B/A。其他模块沿实际调用链人工核查。

## 交付与迭代

优先给出症状、可疑边界、定量证据、未排除的解释和下一项单变量实验。报告记录可复现命令、文件链接和回归判据。缺运行条件时完成可做的离线验证，写清尚缺的制品。

迭代时先记录新失败案例及预期行为，修改最小适用规则或脚本，复跑回归并更新版本。模型特有分支放在 references 下，只有跨案例成立的判断才提升到主流程。
