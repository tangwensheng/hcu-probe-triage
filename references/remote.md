# 双端执行与回归手册

适用范围为每端一个 Linux 节点，直接 SSH 或进入运行中的 Docker 容器，前台训练命令由后台监督进程托管。适合用户明确授权的独占资源。调度集群使用已有队列和作业管理机制，不能把 SSH 启动当作资源分配。所有命令从项目根目录执行，使用 Python 3.9+，服务器需 Python 3.8+。也可把 S 换成已安装 Skill 的绝对路径。按实际 shell 调整引号，以下为 Bash。

## 1. 准备计划

先读 [对照要求](workflow.md)。只在用户指定的机器、容器、资源和时间预算内执行。没有连接信息也能 plan 和分析现有制品。不要枚举本机 SSH 配置猜测服务器，不在 JSON 写密码、私钥、令牌。先使用已有 SSH 别名和已验证的主机密钥。脚本不使用交互登录。

```bash
S=.
P="$S/scripts/pair.py"
mkdir -p runs
cp -n "$S/assets/pair.example.json" runs/site.json
```

按已跑通的命令填写 site.json。模板是缩小的 GLM53 示例，假设两端原参数明确开启路由融合，用于试验设计。先替换示例主机、容器、绝对路径、设备、环境、命令及秒数。裸机删除 container。base 必须是已存在的可写目录。argv 按参数分开，不解析重定向或 shell 变量，仅展开 {run}。需要单独激活环境时使用经过审查的已有前台 launcher。自建训练和最小算子复现均可将 argv 换成已有可执行命令。脚本不会自动上传项目或安装依赖。

确认 hostfile.single、环境脚本、训练框架、插件接入、输入权重、数据和自动 patch 行为。检查 launcher 不会覆盖 GPU、checkpoint 和输出目录，也不会在退出前把训练丢到后台。控制器给每端设置 CUDA_VISIBLE_DEVICES，HCU 同时设置 HIP_VISIBLE_DEVICES，以及独立 RUN_DIR、OUTPUT_DIR、CHECKPOINT_PATH。按实际设备枚举、进程数和调度分配复核，环境变量不提供隔离保证。

```bash
python "$P" plan runs/base01 --spec runs/site.json
python "$P" check runs/base01
```

plan 仅生成本地 pair.json。将它作为可执行文件审查，不能运行来源不明的计划。check 经 SSH 检查输出基目录、可执行文件和空闲空间，记录可用的 git、GPU 工具和 hcuprobe compare 帮助摘要。缺失的诊断工具不会自动拦截启动。先复核运行路径、版本、补丁、设备占用、配额及授权。若训练参数疑似被覆盖，先用另一个计划做框架原生 dryrun 并核对 YAML。每次变更创建新计划，保留已提交的 pair.json。

## 2. 启动与恢复

```bash
python "$P" start runs/base01
python "$P" watch runs/base01 --wait 600
python "$P" status runs/base01
python "$P" collect runs/base01
python "$S/scripts/regression.py" runs/base01/nv/train.log runs/base01/hcu/train.log --out runs/base01/summary
```

start 会重新预检所选端，再逐端提交。预检和创建目录之间不保证原子性。SSH 中断或只启动了一端先 status。对 absent 且确认未启动的一侧使用 start 加 --side nv 或 --side hcu。已有目录拒绝重复启动。失败、超时、无状态或卡住时检查进程、日志和显存，保留失败现场。不要自动重复扣费或终止不属于本实验的进程。

watch 每 15 秒查一次，--wait 控制本地等待时间，到时仍运行可继续 watch。seconds 限制每次实际训练时间，超时向此次新建的进程组发送 TERM，3 秒后尝试 KILL。逃离进程组的 launcher、主机重启、容器停止及登录会话清理需额外核验。watch 不提供跨会话自动值守。collect 只回收终态的 train.log 和已生成的 runtime_config.yaml、probe.json、evidence.json，每个最多 32 MiB，校验 SHA-256。退出 2 要复核状态，退出 0 仅表明相应操作完成。训练成功另查步数、跳步和实际输出。

回归脚本针对从 1 开始每步一行且含 lm loss、grad norm、LR、GBS、consumed samples 和跳步、NaN 计数的完整 Megatron 日志。无效日志检查原文并定位首次异常。间隔日志、续训及 RL 需按真实格式另行对齐。不从命令相同推断输入相同。

## 3. 从采集到下一轮

按预算分别跑两端重复和插件关闭对照。基础计划清理四个常用 Probe 配置变量，核实 launcher 没有重新启用。指定 --probe 会把同一模板写到两端独立目录并导出 HCU_BRIDGE_DUMP_CONFIG。要求原生入口已经接入该变量。不同入口先按实际回调处理。示例只采 rank 0、step 0，按复现位置修改。两边 key 和坐标不一致时分别生成对应计划，用 --side 分开运行并在 compare 时指定对应文件。

```bash
python "$P" plan runs/l001 --spec runs/site.json --probe "$S/assets/l0.example.json"
python "$P" check runs/l001
python "$P" start runs/l001
python "$P" watch runs/l001 --wait 600
python "$P" collect runs/l001
python "$P" fetch runs/l001 --coordinate 0 0
```

fetch 的次序是 step、rank。仅允许已计划坐标、成功结束、获准回收的单个 rank 目录。复制 JSON、PT、NPY 并校验哈希，每端上限 64 MiB。遇到大文件、特殊文件名或数据不能出域时，在获准的共享分析环境直接使用完整目录。训练机上的原文件保留。回收后核对实际命中、调用次数、插件影响和输入指纹。没有命中先修采集。

在能同时读取两端文件且已安装兼容 hcuprobe 的分析环境执行。控制端没有插件时可在分析环境运行以下命令，或用已有 compare 表替换 --dumps 两个参数为 --csv 文件名。

```bash
python "$S/scripts/compare_round.py" --dumps runs/l001/hcu/probe/step0/rank0/dump.json runs/l001/nv/probe/step0/rank0/dump.json --out runs/l001/analysis
```

查看 compare.log、screen.json、next/plan.json。统计表可传 --baseline 正常组表，mix 表传 --inside 父模块完整调用名。核对 [筛选盲区](planner.md)。没有候选、非有限、错配或没有新增证据时停止扩大采集。确认两端模块名一致、输入可比、预算足够后，可执行下一轮计划。

```bash
python "$P" plan runs/mix01 --spec runs/site.json --probe runs/l001/analysis/next/target.json
```

plan 会改写模板 dump_path。逐轮重复检查、执行、采集和分析。tensor 表只做筛查，转入 [原始张量](tensor.md)。生成下一轮计划不触发训练。

## 4. 单变量回归

先查实际源码分支，保留用户已验证的原设置。主路由隔离需要 PyYAML 和已解析的基线 YAML。确认启动器会透传尾部的 Bridge 参数。计划会从基线读取辅助融合布尔值并在三组固定，遇到冲突或重复参数停止。其他开关按旧方式传入已有的唯一显式参数，无需 --runtime-a。对照期间关 Probe，固定同一 NV 标杆，三次 HCU 从同一初态独立启动。

```bash
python "$S/scripts/aba_plan.py" runs/site.json --runtime-a "$BASELINE_YAML" --change model.moe_router_fusion=false --out runs/router01
```

按 original、variant、restored 的顺序，将第 2 节目录依次换成 runs/router01/router01-original、runs/router01/router01-variant、runs/router01/router01-restored，check、start、watch、collect 均加 --side hcu。每次确认运行结束和生效参数再继续。恢复使用原始参数和新目录。对照组不共用可写 checkpoint。

主路由实验每组完成后用 [运行配置审计](tensor.md) 校验实际 YAML。若 B 同时切换了辅助融合或其他训练项，保留本组结果，修正覆盖并在新目录重跑。恢复组必须还原 A 的训练配置。禁止把计划文件当作实际运行证据。

从可信的采集记录为每组建立独立 evidence.json。字段如下，哈希为小写 SHA-256。缺少实际制品时省略整组 --evidence，禁止用假值补齐。

| 字段 | 实际来源 |
|---|---|
| run_id、log_sha256 | 唯一运行编号和完整日志文件 |
| inputs_sha256 | 按逻辑坐标排序的逐步真实输入指纹清单，包括 mask 和标签 |
| weights_sha256、state_sha256 | 已加载初始参数清单及初始优化器、RNG 等可比状态清单 |
| contract_sha256 | 除实验变量外约定一致的训练配置清单，列出无法相同的平台差异另存 |
| settings | 从生效配置提取的扁平对象，包含实验键及可能联动的其他开关 |

用四个日志和四份证据按 NV、A、B、恢复 A 排列，TOL 是实验前依据同端波动确定的 loss 绝对容差。

```bash
G=runs/base01/nv
A=runs/router01/router01-original/hcu
B=runs/router01/router01-variant/hcu
R=runs/router01/router01-restored/hcu
python "$S/scripts/regression.py" "$G/train.log" "$A/train.log" --aba "$B/train.log" "$R/train.log" --key model.moe_router_fusion --atol "$TOL" --evidence "$G/evidence.json" "$A/evidence.json" "$B/evidence.json" "$R/evidence.json" --out runs/router01/report
```

程序校验日志绑定、声明的哈希和 HCU 单变量设置，无法替代原制品真实性检查。A 与恢复 A 均超限、B 全程未超限、A 与恢复 A 逐步差在容差内且证据满足时才输出 loss_path_signal。单独评估 grad norm、辅助损失和首次异常边界。下一步在同输入上执行原实现和参考实现，保留最小失败样本、版本和误差位置，撤销扰动后复测。如果缺少独立复现，结论止于路径相关。

最终报告引用 report.md、steps.csv、report.json、采集记录和 A/B/A 生效配置。写明哪些分支已验证，哪些仍依赖推断。
