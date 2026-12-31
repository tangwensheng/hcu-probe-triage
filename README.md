# hcu-probe-triage

用于 NV 与 HCU 的训练精度递进排查，当前版本为 **v1.0.0-rc31**。可从训练日志、hcuprobe compare 表或原始张量开始，逐步缩小差异范围，设计同输入复现与单变量回归。已在单节点 8 HCU 的 GLM-5.3-Flash 减层模型上验证若干定点故障。自动接入曾在指定 Bridge 版本真机验证，其他版本需重新核实。

## 精度排查案例库

[按阶段和症状查找](references/cases/README.md) · [真实案例：GLM-5.3-Flash](references/cases/real/glm53-flash-router.md) · [真实案例：Kimi-K3 fused CE 编译 NaN](references/cases/real/k3-fused-ce-compile.md) · [真实案例：Kimi-K3 权重初始化](references/cases/real/k3-weight-init-rng.md) · [真实案例：Kimi-K3 首次 Muon 更新后梯度 NaN](references/cases/real/k3-muon-medium-bf16-ns.md) · [人工注入目录](references/cases/injected/)

真实故障（REAL-001 至 REAL-004）与 13 轮人工注入分区记录，含 12 个生效扰动和 1 个阴性对照。每页给出观测、关键边界、最小验证、恢复结果和限制。新问题先依据本轮证据提出假设，再查相似案例。独立盲测揭晓前跳过案例库和历史回归。

示例：给 $hcu-probe-triage 提供两端的 Compare 表，说明「首步 loss 分离，但模块统计全过。请先分析本轮证据，再查案例库，列出相似点、不同点和能推翻假设的最小实验」。

## 精度定位

[模块视图与排查顺序](references/module-view.md)介绍了如何在一屏内查看整层输入输出、优先核查模块、下一步建议和配置。可复用已有的官方 Compare 表，本地打开生成的 `*_modules.html`。定向 Tensor 表缺少整层调用时，使用同一模型的全层统计表作参考。

```bash
python scripts/compare_view.py stats.csv --also tensor.csv --out runs/view
python scripts/compare_view.py tensor.csv --layers-from stats.csv --out runs/focus
```

已核实上游异常时，可用 `--deps` 提供绑定原表的依赖证据，暂缓下游排查。仅凭排名不能确认根因。

## 优先原生采集和官方对比

先复用现有接入。需要新增或修复接入时，按[官方 Skill 选择手册](references/official-integration.md)查找与当前框架和版本匹配的官方方案。可用 `python scripts/official_skills.py --repo <官方仓库根目录>` 只读列出候选。

见 [原生采集与证据检查](references/native-first.md)。scripts/native_round.py 调用官方 compare，记录命令、摘要哈希、CSV 和有效匹配行。未覆盖时先查采集范围和配对，再决定最小补点。支持已安装 CLI 和解压 wheel 的公开入口。

## 安装与使用

在可访问本仓库的环境中执行。已有同名 Skill 时先核对来源，避免覆盖本地修改。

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
- [案例库](references/cases/README.md) 和 [回归检查](references/regression.md)

控制端建议 Python 3.10+。原始张量检查另需 PyTorch，直接对 dump 执行 compare 需在分析环境安装兼容的 hcuprobe。插件、训练框架、模型、集群配置及真实案例数据均不随仓库分发。文档中的 result 路径指原始实验目录。远程任务仅在授权范围内执行，先审查计划，凭据由 SSH 管理。

## 离线测试

需要 PyTorch、NumPy 和 PyYAML。Linux 上可额外运行模拟 SSH 测试。缺少真实训练档案时，依赖它们的用例会跳过。

```bash
python -B -m unittest discover -s tests -p "test_triage_*.py" -v
python -B tests/triage_blind.py --seed 71198552191763 --out runs/blind01
```

盲测在 CPU 执行 MLP、卷积和注意力小模型的训练。每种模型有 15 个条件，含正常、轻微扰动、非有限值和不稳定对照。独立诊断进程读取有序事件和张量，生成预测后才与注入记录核对。score.json 保存评分，predictions.json 与 labels.json 可逐例复查。每次使用新的输出目录。

这些测试衡量已采集边界上的定位能力。通信仅模拟布局重排，checkpoint 仅模拟内存状态回读，未覆盖真实分布式通信、硬件内核及双端自动采集全流程。

## rc31

补充 REAL-004 目标镜像复测与 REAL-003 的 8 卡复核。先区分首步异常与更新后异常，再查上一次写入。日志异常时保留逐步缺项及非有限指标；模块表把参数与同一调用的输入输出并排，发现异常参数统计时暂停自动向下游规划。新增 `scripts/repro_baddbmm.py` 复核特定 BF16 批量运算的同址、复制、恢复、视图与偏移条件。旧镜像的二维精度实验不能排除目标环境的错误。

## rc30（历史精度对照）

新增 REAL-004（Kimi-K3 `--muon-fp32-matmul-prec medium` 让 Muon Newton-Schulz 走 bf16，NS 相对 fp64 参考的误差放大约 5 倍，两端 NS 输出 md5 不同）与 `scripts/check_ns_precision.py`：用固定输入跑 fp64 参考 / fp32(high) / bf16(medium) 三种 NS，输出误差、md5 与逐 step md5。通用手册补充优化器内部精度（medium→bf16 NS）的排查路径：前向/反向统计一致、loss 只在首次更新后分开时查 `--muon-fp32-matmul-prec` 与日志关键字；标准 L0 compare 可能被跨端 bf16 舍入差掩盖，step1 参数 Max/Min 指纹在 lr 小时不敏感，需看 Mean/Norm。

## rc29

新增 REAL-002（Kimi-K3 fused CE 的 torch.compile 大形状原地写回损坏 → NaN）与 REAL-003（同 seed 初始权重跨平台不同 → 0.35% loss 固定偏移），以及 `scripts/check_init_weights.py`：比较两份 L0 statistics dump 中全部 `parameters` 的 dtype/shape/Max/Min 与指纹 MD5。通用手册补充权重指纹阈值、NaN 且梯度有限时的融合/编译算子排查、以及 bf16 Norm 统计舍入导致的 NormRelativeErr 失真。

## rc15 至 rc23

补充 13 轮真机盲测的排查经验，覆盖分支合并、反向梯度、实际学习率、单 rank 舍入及损失归约。新增 scripts/check_merge.py 验证双分支合并系数。仓库只分发脱敏案例摘要。

## rc14 新增能力

- [接入检查](references/bridge-probe.md) 检测 Bridge 原生回调，在独立副本按需插入和还原。先执行 `python scripts/bridge_probe.py /path/to/bridge`。
- [有序事件与张量边界](references/boundaries.md) 逐 rank 追踪首差，支持单轴重排。高余弦或等范数时可用 `python scripts/check_tensor.py target.pt golden.pt --scale` 验证定比例变化。
- [监督信号](references/supervision.md) 核对真实标签、掩码、序列边界和逐 token 损失。
