# 选择 hcu_probe 官方接入 Skill

只在需要新增、修复或检查接入时使用。先从启动脚本追到实际训练循环，分别核对两端框架版本、插件版本、后端和所需能力。检查已有 CLI、环境变量、callback、Feature、启动器补丁、外部安装器及 hook。能通过已有入口启用所需采集时，直接复用。一个生命周期只安装一次。

## 找到官方手册

1. 用户给出的官方仓库或 Skill 路径优先。也检查当前环境列出的官方 Skill。若已注册，按环境的 Skill 机制读取对应 SKILL.md。
2. 官方仓库自带的 Skill 不一定单独安装在 Codex 中。可直接读取授权的 hcu_probe-das 仓库下 `.claude/skills/<名称>/SKILL.md`。在本项目中相对路径是 `hcu_probe-das/.claude/skills/`。若使用其他目录，可由 HCU_PROBE_REPO 指向官方仓库根。安装 wheel 不保证包含这些文档。
3. 需要列出本地候选时，在项目根目录执行以下只读命令。将 $S 换成当前 Skill 的目录。显式路径可在命令末尾追加 `--repo <官方仓库根>`。

   ```bash
   python "$S/scripts/official_skills.py"
   ```

4. 先核对输出的名称、说明、实际版本与目标入口。若出现新版专用 Skill，优先评估它，不限定为下表五项。选中后告知用户使用的 Skill 名，读取该文件，并相对其所在目录按需读取配置、脚本、补丁及说明。若只有源文件可读，说明按官方手册执行，不声称已安装或调用注册工具。不要把官方实现复制进本 Skill 维护。若无可读手册，说明缺失路径和影响，不猜测命令。

## 按实际训练入口选择

下表依据 hcu_probe-das 1cf9e49。使用时以现场官方版本为准。

| 实际入口与任务 | 首选官方 Skill | 核对事项 |
|---|---|---|
| 原生 PyTorch 训练或推理，只需 dump | hcu_probe-pytorch-dump | 模块范围、PrecisionDebugger 生命周期、首次调用 |
| 自定义 PyTorch 循环，需要完整接入或 monitor | hcu_probe-pytorch-integration | 训练循环支持的 hook、监控通道、开关 |
| Megatron-LM-das，具有对应 Feature 注册机制 | hcu_probe-megatron-integration | ADAPTOR_FEATURES、参数注册及真实生效的 wrapper |
| verl 0.8.x，训练后端 FSDP | hcu_probe-verl-fsdp-v08-integration | 版本、worker、训练与 rollout 的样本对应 |
| verl 0.8.x，训练后端 Megatron | hcu_probe-verl-megatron-v08-integration | 版本、worker、并行坐标及 token ID 对齐 |

- 先按外层训练框架选，再看后端。verl 使用 Megatron 后端时不要再装 LM Feature。自定义 PyTorch 的两种方案择一。不同版本 verl 先查对应版本的手册，不能直接应用 v08 补丁。
- Megatron-Bridge 即使内嵌 Megatron-LM，也不能据此使用 LM-das 的 Feature。先找官方 Bridge 专项方案，缺失时检查已发布插件和 runner 提供的入口。仍不适用才用 [Bridge 最小接入](bridge-probe.md)。
- 对未覆盖框架只评估已有公开接口及原生 callback。缺少版本、后端或可用入口时先查证，不能盲套 PyTorch 样例。已有证据足够时继续离线分析。

## 接入和交回

- 先检查官方方案涉及的文件和启动方式。仅在已授权范围内操作，使用独立副本并保留恢复办法。官方示例涉及插件内部 YAML、源码改写或重打包时跳过该步骤，记录限制，优先选择公开配置和 API。禁止改动插件本体。不要因为某个示例需要改融合设置，就静默改变正式对照实验。
- 按所选手册验证开关和生命周期。原始、接入关闭、接入开启三组核对输入、权重、loss、grad norm 与训练步数。确认指定 step、rank 或进程、模块及方向产物非空。monitor 检查实际指标，训推对比核对样本、token 与 worker 对应。只有初始化日志不能证明生效。
- 在本轮实验记录中保留实际入口、官方 Skill 名称和来源版本、采用或跳过的步骤、补丁及恢复方式、运行命令、产物路径和对照结论。未验证的能力明确标注。随后回到[原生采集与证据检查](native-first.md)。官方手册已产出可用 Compare 时直接复用，不重复运行。
