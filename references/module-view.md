# 模块视图与排查顺序

回归场景：统计表中模块参数将输入输出隔开，形状不同的专家输出可能误导排名。Tensor 表中主输出范数接近，也可能出现大幅元素偏差。预期保留所有可见端口、分开度量、显示缺口、允许跨轮复核。已确认生产者输出异常时，不再优先验证仅消费该输出的下游路径。

在 Skill 根目录运行。每张表只对应一对实验和一个已核对的 step、rank、微批坐标。不要拼接 CSV。

```bash
python scripts/compare_view.py stats.csv --target HCU --golden NV --threshold 1 --out review --also tensor.csv --also control.csv
```

主表决定文件名，附表按传入顺序独立评分。浏览器本地打开 `*_modules.html`。左侧列出整层输入输出，超过 10 层用紧凑格显示输入差和输出差。右侧显示优先核查的模块与下一步，其他提示用下拉菜单切换。切换到定向表时，若没有整层记录，左侧明确标注采用的整层参考轮。只有定向表时可加 `--layers-from stats.csv`，使用前先核对同一模型及层号语义。缺少证据不补零。不同轮次或指标不直接相减。

统计表给出定向 L0 Tensor 配置草案，采用主调用及最多三个可配对子模块。单独使用时默认 rank 0、step 0，可传 `--rank 2 --step 3` 修改。核对真实调用、坐标和独立输出目录后再使用。已有 Tensor 优先复用，按需展开验证命令。已核实的 Router 可查看独立小样本 L1 配置，不能将空范围配置用于整网。页面不执行命令或提交训练。

`*_modules.csv` 仅对应主表。同一前向调用按 input → parameters → output 相邻排列，保留两侧 Min/Max。方向列区分三类记录，端口列保留具体槽位或参数名。原表行号从 2 起（含表头，内嵌换行不另计）。参数不参与输入输出增长计算。`*_modules.json` 含各轮端口、参考表与源文件哈希。native_round.py 和 compare_round.py 会自动生成单轮视图。纯 API 表用 screen.json。

即使官方标签为 pass，匹配参数的原始统计出现 NaN/Inf 时，先核对参数原值和上次写入。仅比值 Inf 不触发这条提示。`screen.json` 的 `nonfinite_summary_rows` 与 `nonfinite_examples` 不依赖常规有限误差排名；规划遇到该调用序号的非有限参数统计会返回 `inspect_nonfinite_first`，核对 `source.parameter_alerts`。页面配置是补证草案，不代表应自动重跑。

统计表取 |‖A‖−‖B‖|/‖B‖，Tensor 表取 EucDist/Bench l2norm，均为 CSV 精度下的估计。主输入优先 0 或 hidden_states，主输出优先 0，否则仅用唯一浮点端口。增长用输出减输入的百分点。其他端口仍须逐项核实。零分母、重复键、异名、形状或类型不符、布尔输出、非有限及指标缺失不能据此排名。默认 1% 是提示阈值，验收要结合各端重复性。没有可比证据时不要宣布通过。

## 沿依赖收敛

1. 先核对调用、真实输入、参数、状态和采集副作用。统计放大只引导补 Tensor。输入已超限则优先追生产者，输出新超限则优先验证该边界。并行分支、反馈环、先前 step 与反向依赖需分别判断。
2. 用实际执行源码或运行记录核实数据流。确认某输出异常后优先深入该生产者。若同一步尚未进入派发就已出现路由异常，可暂缓派发和通信。分支有独立证据、修正后仍有残差或目标是验证通信时重新打开。最大增长只用于同优先级内筛查。
3. 可给单表 compare_view.py、compare_round.py 或 plan_capture.py 传 --deps evidence.json。按完整调用名描述已核实的有向边，绑定该 CSV 的 SHA256，不跨轮套用。confirmed 只放独立核实过的异常输出，evidence 写实际依据。传空数组不会暂缓任何节点。仅沿已确认节点向下游传递暂缓，不影响无关分支。无调用、环、表哈希不匹配时停止。保留被暂缓的证据，不能据此断言下游正确。

```json
{"sha256":"替换为本表哈希","evidence":"替换为调用链和输出核实记录","edges":[["Module.0.a.A.forward.0","Module.0.b.B.forward.0"]],"confirmed":["Module.0.a.A.forward.0"]}
```

4. 先复用 Tensor 进行固定输入重放。需要 L1 时，在小范围用未过滤 API 采集验证覆盖率。若融合路径没有 API，核实实际调用入口和本版公开 register_custom_api 接口，注册后重复采集并验证开关前后输出。避免直接对完整训练无限制采集。先查 [张量与路由核查](tensor.md) 的示例。若融合与展开后的名字、数量不同，比较相同语义的输入与最终输出。接口内核实现需另证。
## 断点复核

在 workflow.py 的 l0 或 mix 阶段完成后，可把该表的证据 JSON 放在对应阶段的 comparison/dependencies.json。恢复 run 时会重查原计划哈希对应的模块视图。若存在已确认异常，暂停旧计划，转向 focus 的独立回放或定向采集。此机制不会取消已提交的任务。不要删除历史证据来强行续跑，修正后用新的实验目录。单独调用 plan_capture.py 时，返回码 2 和 inspect_confirmed_upstream 表示改查已确认边界，不生成下游采集配置。
