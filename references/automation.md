# 单坐标自动排查

适用于已有原生 Probe 接入、能保存有效 YAML、每步打印完整指标的 Megatron 训练。只跟进同名模块的首次 forward、单 step、单 rank。多阶段、反向、不同命名、原始张量优先用[通用诊断](general.md)及[分步执行](remote.md)。保留[对照和输入证据要求](workflow.md)。

## 不联网回放

有可信历史数据时，先用完整目录核验自动选点。S 表示 Skill 目录，运行环境需 PyTorch 和 PyYAML。清单使用相对清单文件的目录或绝对路径，示例对应项目 2026-12-17 的本地制品。不要把原始张量或服务器凭据打包进 Skill。

```bash
W="$S/scripts/workflow.py"
python "$W" replay runs/review01 --archive result/skill_rc4_validation/archive.json
```

清单含 settings（rank、step、min_pp、k，可另设 experiment 对象）、l0、mix、tensor 三个 hcu/nv 路径对，可选 aba 的 golden、original、variant、restored 四个目录。每个历史目录要有 pretrain.rc 和 pretrain.log。采集组还需 probe.json 及 probe/stepN/rankM，统计轮 HCU 目录需有针对对应 NV 的 compare.csv，tensor 轮需有 dump_tensor_data/*.pt。回归组 HCU 目录需 runtime_config.yaml。先确认历史 CSV 的标杆和坐标；无法仅凭表内容证明配对。replay 只分析已完成的实验，返回 0 表示分析完成，读 replay.json 的 verdict 看证据等级。重放选择和归档范围不符时停下。

## 实际执行

控制端使用 Linux、Python 3.9+、已安装 hcuprobe compare、PyTorch、PyYAML，且 SSH 别名可非交互登录。按[远程手册](remote.md)核对用户授权、资源、运行入口和剩余空间。每个训练命令必须前台运行，使用独立工作副本，能把配置写到 {run}/runtime_config.yaml，采集时读取 HCU_BRIDGE_DUMP_CONFIG，无此变量时关闭 Probe。启动前核实 TORCHDYNAMO_DISABLE、融合参数、自动 patch 和 checkpoint 路径。主机需支持 hy-smi 或 nvidia-smi，编号与计划一致。不得把凭据写入计划。

```bash
W="$S/scripts/workflow.py"
python "$W" plan runs/case01 --spec runs/site.json --step 0 --rank 0 --k 8 \
  --min-pp "$MIN_PP" --aba-atol "$LOSS_ATOL"
python "$W" run runs/case01 --until l0
python "$W" status runs/case01
python "$W" run runs/case01 --until tensor
python "$W" run runs/case01 --until aba
```

- plan 只创建 workflow.json 和 preview.json。site.json 格式沿用 assets/pair.example.json。MIN_PP 为统计偏差增量下限（百分点），LOSS_ATOL 为预先声明的 loss 绝对容差，均按同端重复试验确定。例中 K=8 必须核对实际模型。未授权回归时省略 --aba-atol。执行前检查 preview.json，控制器不会替用户取得资源配额。
- 选择授权范围内的终点，可直接 run --until aba。l0 和 mix 各跑两端并在控制端执行官方统计对比，生成 comparison/next/plan.json 和 decision.json。tensor 自动读取同名 input.0/output.0，TopKRouter 额外核对 parameters.weight、output.1。只对可信 .pt 使用 weights_only。最多三轮双端采集，共 6 次训练。每次取回的单坐标目录上限 64 MiB。
- aba 额外启动一对关闭 Probe 的原始训练及 HCU 变体和恢复，共 4 次。普通模块可按[单变量试验](general.md)在 plan 指定 --experiment，匹配配置中的模块和输出槽，并确认已观测输入相同。省略时只允许原 TopKRouter 专项，需核实主路由调用链、辅助开关、同初态、K、专家列顺序和无丢弃条件，要求路由权重相同且存在换专家行。输入不同只支持研究路径影响；另按[同输入复现](tensor.md)验证。未声明适用实验的其他模块停在张量证据。A/B/A 各自核对生效 YAML，输入和状态证据不齐时回归输出 descriptive_only。regression/report.md 和 aba-summary.json 保留量化结果。loss_path_signal 仍需独立复现，不能当作算子根因。
- status 只读取本地阶段标志。实时状态用 pair.py status runs/case01/l0 等具体阶段目录，variant 和 restored 加 --side hcu。--wait 为每轮本地等待秒数，超时不取消远端任务；site.json 中 seconds 是每个训练任务时限。SSH 中断后在同一目录重复 run，已收集的阶段核验摘要，已提交的先查远端状态。不同运行请使用不同目录名，避免碰撞。
- 设备非空闲、监控格式未知、无候选、文件冲突、缺步、无效 K、回归无结论等返回非零。若存在提交意图而远端目录消失，核查原主机和容器，不自行删除标志或重复提交。失败任务保留日志。部分 compare 目录先人工核查，用原 CSV 单独分析。已完成阶段不修改；修改参数或制品后使用新的目录。
