# hcu-probe-triage

用于 NV 与 HCU 的训练精度递进排查，当前版本为 **v1.0.0-rc1**。可从训练日志、hcuprobe compare 表或原始张量开始，逐步缩小差异范围，设计同输入复现与单变量回归。远程流程已通过模拟测试，仍需在目标集群验收。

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
- [GLM53 回归案例](references/regression.md)

控制端建议 Python 3.10+。原始张量检查另需 PyTorch，直接对 dump 执行 compare 需在分析环境安装兼容的 hcuprobe。插件、训练框架、模型、集群配置及真实案例数据均不随仓库分发。文档中的 result 路径指原始实验目录。远程任务仅在授权范围内执行，先审查计划，凭据由 SSH 管理。

## 测试

Linux 下运行双端模拟测试，张量测试需要安装 PyTorch。

```bash
python -B tests/test_triage_pair.py -v
python -B tests/test_triage_tensor.py -v
```
