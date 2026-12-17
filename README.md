# hcu-probe-triage

用于 NV 与 HCU 的训练精度递进排查，当前版本为 **v1.0.0-rc10**。可从训练日志、hcuprobe compare 表或原始张量开始，逐步缩小差异范围，设计同输入复现与单变量回归。远程流程已通过模拟测试，仍需在目标集群验收。

## 安装与使用

在可访问本私有仓库的环境中执行。已有同名 Skill 时先核对来源，避免覆盖本地修改。

```bash
gh repo clone tangwensheng/hcu-probe-triage ~/.codex/skills/hcu-probe-triage
```

在 Codex 新会话中调用 `$hcu-probe-triage`，提供待比较的日志或 CSV，说明参考端、待测端及异常现象。

从仓库根目录离线分析时可使用以下命令。

```bash
python scripts/regression.py nv.log hcu.log --out runs/summary
python scripts/compare_round.py --csv compare_result.csv --out runs/round01
```

## 操作手册

- [Skill 入口](SKILL.md) 和 [排查流程](references/workflow.md)
- [双端 SSH 运行和回归](references/remote.md) 与 [示例配置](assets/pair.example.json)
- [采集计划](references/planner.md) 和 [张量与路由分析](references/tensor.md)
- [跨模型诊断](references/general.md) 与 [自动编排](references/automation.md)
- [GLM53 回归案例](references/regression.md)

控制端建议 Python 3.10+。原始张量检查另需 PyTorch，直接对 dump 执行 compare 需在分析环境安装兼容的 hcuprobe。插件、训练框架、模型、集群配置及真实案例数据均不随仓库分发。文档中的 result 路径指原始实验目录。远程任务仅在授权范围内执行，先审查计划，凭据由 SSH 管理。

## 离线测试

需要 PyTorch 和 PyYAML。Linux 上可额外运行模拟 SSH 测试。缺少真实训练档案时，依赖它们的用例会跳过。

```bash
python -B -m unittest discover -s tests -p "test_triage_*.py" -v
python -B tests/triage_blind.py --seed 71198552191763 --out runs/blind01
```

盲测在 CPU 执行 MLP、卷积和注意力小模型的训练。每种模型有 15 个条件，含正常、轻微扰动、非有限值和不稳定对照。独立诊断进程读取有序事件和张量，生成预测后才与注入记录核对。score.json 保存评分，predictions.json 与 labels.json 可逐例复查。每次使用新的输出目录。

这些测试衡量已采集边界上的定位能力。通信仅模拟布局重排，checkpoint 仅模拟内存状态回读，未覆盖真实分布式通信、硬件内核及双端自动采集全流程。
