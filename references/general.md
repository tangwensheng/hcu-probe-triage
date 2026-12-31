# 跨模型精度诊断

选择最便宜且能区分假设的实验。先核对数据和模型状态，再区分 forward、loss、backward、累积、通信、更新和恢复。仅有 loss 时不要推断阶段。记录第一处分叉、首次超出事先容差、放大最多的位置和确认根因所需的独立证据。代码读写路径以 Skill 目录为工作目录。使用可信 PyTorch 张量和新输出目录。

loss 从首步起有固定绝对偏移、grad norm 接近时，先核对两端加载后的权重是否相同：同 seed 不证明同权重。用 `scripts/check_init_weights.py TARGET_DUMP GOLDEN_DUMP` 比较两份 L0 statistics dump 的 parameters 摘要（dtype/shape/Max/Min 与指纹 MD5）。跨设备类型或 torch 版本时，CUDA RNG 的 `normal_`/`randn` 流可能不可复现：分布 kernel 的 grid 依赖 SM 数（超过约 204800–221184 元素的 bf16 `normal_` 即分叉），fp32 `normal_` 在不同 torch 版本间连 3072 元素都可能不同；CPU RNG 在两端一致。框架内自定义初始化（如 GDN/KDA 的 conv1d、dt_bias、A_log）可能硬编码 CUDA 设备与 CUDA RNG tracker，绕过 `use_cpu_initialization`。两端权重不同时应先固定权重（CPU 初始化并补齐绕过路径，或加载同一份 checkpoint）再比较 forward/loss，否则模块排名会被起始差异放大。

NaN loss 但各模块反向梯度有限且 grad norm 异常放大时，优先查 loss 或融合路径里对大张量做原地写回的 `torch.compile`/融合算子：logits 等前驱张量有限，非有限值只出现在 loss 计算内部，反向用被写坏的中间 buffer 得到有限但错误的梯度。用真实形状做单卡微单测（覆盖本端实际分片与 dtype），对比 eager 与 compiled；检查生成的 Triton kernel 是否用 32 位偏移（`xnumel: i32`、`pointer_range: 32`）——fp32 张量 ≥ 2^30 元素（4 GiB）时可能溢出导致部分元素未写回。再用关闭编译的单变量开关和另一端同形状对照确认平台相关性。

L0 statistics dump 中低精度（bf16）张量的 Norm 可能按该精度舍入存储，两个不同张量也会得到 0 的 NormRelativeErr；判断是否一致要看 Max/Min/Mean diff 或 dtype=float32 的统计，不要把 NormRelativeErr=0 当成张量相同。

## 跨步更新

1. **先看时间。** 首次异常在更新之前，不用尚未发生的更新解释它。第 t+1 步反向才报错，先看该步前向和保存值，再看第 t 步更新。训练步、Probe step、微批和优化器内部迭代分别计数。检查指标实际存在且有限；缺失不能补零。完整日志中若有异常指标，`regression.py` 写出 `metric_issues.json` 并返回非零；跳步、重复行或日志不全时先核对原日志和窗口。
2. **先读再追写。** 对齐前后两步同一模块、参数分片和调用，把输入、参数、输出并排看。即使 Result=pass，也检查两端原始极值和范数。范数为 Inf 可能是归约溢出，单个相对误差为 Inf 可能是分母为零。核实原张量是否有限及是否异常放大。输入先变就追生产者，权重读取时已错就查上一次写入，包括加载、主权重回写和同步。梯度范数相同不能排除局部梯度错误。
3. **选择有区分力的实验。** 核验初始参数、实际输入、更新前梯度与状态。跨端初值不全相同，用同端等起点、等调度对照检验假设。对照前写清哪份运行日志、源码分支和参数说明支持选项，换档后预期哪一步改变、若未恢复改查什么。先做原始、单变量、恢复原始，再缩小到一次实际调用。比较表在采集之后才产生，不用事后结果解释先前的选择。
4. **用真实输入验证。** 对优化器或融合函数，先查原生 Monitor / dump 覆盖。确有缺口且实际函数可见时，通过公开 `register_custom_api` 围绕目标更新做 L1 tensor；纯 API 表看 `screen.json`，核对相同实参与输出。每组记录 dtype、形状、步幅、对象、起始地址和底层存储关系，避免独立反序列化或 clone 无意间改变复现条件。单算子用可精确求解的输入，另用真实张量重放；最后关 Probe 检查实际命中、受影响分片及完整训练指标。采集失败前的完整步骤只作局部证据。

若实际使用 Muon，先核对安装版是否启用逐头或批量 NS，以及实际计算精度。`scripts/check_ns_precision.py` 的二维 FP64 对照量化数值偏差，不能外推到三维批量调用。历史误差倍数不是阈值。普通排查在形成假设后可查[案例索引](cases/README.md)，独立盲测揭晓前跳过。

## 两类输入

模块统计通过但损失分叉时，补采归约函数实际收到的逐位置损失、候选掩码、局部加权和与有效计数。用同一份输入在隔离副本重放，针对未归一化局部和求逐位置梯度。线性加权时用梯度与输入点积重建局部和，结合分母检查漏项、周期屏蔽或日志归一化差异。记录实验侧补采，避免将其计作插件原生覆盖。

若一个 rank 先漂移而后续多 rank 路由或通信均异常，先对齐子模块返回与父模块输出，记录调用序号及偏置分支。等距取值可反推舍入步长，分别验证数值、含正负零的位型和局部梯度。仅凭输出吻合不能确定反向规则。

损失掩码需要追到实际乘法和有效 token 计数。模型可能返回 (losses, new_mask) 覆盖外层传入的 mask。分别记录模型返回类型、有效掩码来源和归约前后的分子分母。若注入未传到消费者，归为未生效对照，不强行给浮点噪声指认故障。

两步不分叉时核对是否真正发生过非零更新并进入下一次前向。沿调度器、训练包装层、各优化器参数组调用前后追踪实际 LR 和 step，比较 FP32 主参数、梯度、裁剪、动量与更新增量。日志值可能仅是恢复后的调度值。固定同一状态和梯度重放，不能把增量拟合倍率直接认定为 LR 倍率；同步核对跳步、舍入和同端重复区间。

首步 loss 相同也要核对裁剪前 grad norm。反传以实际执行次序配对，记录张量及 grad_fn 身份、视图和钩子注册顺序。在子模块返回、父模块返回及反向节点入口捕获同一梯度的早晚副本，立即 clone，观察钩子不返回替换值。若前后不同，区分钩子、包装器和计算节点，别直接归因于投影反向。

分组专家线性层对齐 EP 坐标、全局专家 ID、本地权重列表、每专家 token 数和派发顺序后再按专家分段同输入重放。空专家单列，不能把分段偏移当成通道变换。定点采集前估算附带的专家参数量，优先指纹与小范围激活。

两支输出都匹配但合流首异时，取同次调用的两支输入和合入结果，用 python scripts/check_merge.py left.pt right.pt merged.pt 分别拟合两组。仅支持同形同精度有限浮点张量、无截距线性组合。交错取样拟合后原精度全量验证，病态或多解不能判断唯一系数。用相同上游梯度分别核验两路导数。

路由输出分叉时同时核验 gating 返回与 routing 入参，分开记录专家通道顺序、专家偏置、分组和映射。按有效 token 对比布尔集合及概率，先验证每行专家数和容量丢弃。保持偏置与实际配置一致重放。辅助损失接近或主损失下降均不能排除专家身份错配。

统计筛查报告多个候选时，在上游输出和下游入口同时取证，单独记录打包维恢复、布局变换和投影前钩子。近似拟合值需按原精度重放，并报告各 rank 验证元素数及未覆盖范围。撤销和反证若只有摘要一致，仍需核对逐步日志。

若相对 L2 接近 2、余弦接近 −1 且范数比接近 1，逐元素验证 x+y 和符号位。追到首次反号前的原始输入，按实际激活、分支拆分、偏置和截断顺序重放。残差合流、路由变形后停止沿用上游简单映射。

logits 相同而 loss 不同，优先走[监督目标与损失](supervision.md)。模型计算路径和监督信号可能在损失处才汇合。

实验侧已保存按 rank 排列的指纹 JSONL 时，先用[边界追溯](boundaries.md)查找首差和缺口。仅有模块统计表时，在首个统计异常处核对实际输入，再决定向上游补采或进入模块内部。

已有 hcuprobe tensor 时，保留原 stepN/rankM/dump.json 和 dump_tensor_data。不要改 CSV 拼出未采到的值。用 --order 指定已核实的执行顺序。下例是填写格式，替换逻辑名称和两端实际调用名。顺序须依据源码、调用栈、时间或调度记录，不能用 CSV 行号或字典顺序代替。调用序号和微批次需要分别核对。

```json
{
  "parallel": "tp0.pp0.dp0",
  "calls": [
    {
      "name": "block2.norm",
      "target": "Module.0.block2.Norm.forward.0",
      "golden": "Module.0.block2.RMSNorm.forward.0",
      "microbatch": 0,
      "slots": ["parameters.weight", "input.0", "output.0"]
    }
  ]
}
```

两端同名可把完整调用名填入 name，省略 target 和 golden。每个槽须在两边索引真实存在且各命中一次。已核实输入生产者时，可在该调用项添加 `"producer":{"target":"Module.0.A.forward.2","golden":"Module.0.B.forward.2","call":2}`。仅用于同方向、同一步和同一并行坐标。没有生产者信息就追上游，不重复抓同一层。原生适配读取前向或反向的模块和有限 API 命名。分布式跨布局、异名槽、多步或跨阶段请用下面的事件表，先单独处理丢弃、重排、重计算和微批次。

```bash
python scripts/diagnose.py "$TARGET_DUMP" "$GOLDEN_DUMP" --order order.json --policy limits.json --out runs/boundary
```

实验侧已有边界张量时，每端准备一份 JSON。允许每个 .pt 保存单张量，或使用 key 读取张量字典。file 必须位于清单所在目录内。仅比较逻辑顺序和坐标一致的事件。按每个 rank 的局部执行顺序分别排查，跨 rank 无全序时不要宣称全局首错。

```json
{"events":[
  {"step":0,"rank":0,"parallel":"tp0.pp0.dp0","microbatch":0,
   "stage":"backward","direction":"backward","name":"block2.norm","call":0,
   "role":"input","slot":"input.0","file":"grad_out.pt",
   "probe_call":"Module.0.block2.Norm.backward.0"},
  {"step":0,"rank":0,"parallel":"tp0.pp0.dp0","microbatch":0,
   "stage":"backward","direction":"backward","name":"block2.norm","call":0,
   "role":"output","slot":"output.0","file":"grad_in.pt",
   "probe_call":"Module.0.block2.Norm.backward.0"}
]}
```

role 可为 input、state 或 output。backward 的输入是前向输出的梯度。stage 由证据提供者按实际语义填写。可选 probe_call 必须取自本端实际记录。仅对确认的前向生产者或反向生产者填写 producer_call 和 producer_index。

| stage | 下一项有区分力的检查 |
|---|---|
| data / weight | 样本 ID、预处理、mask、加载后参数、分片映射 |
| forward / loss | 同输入重放、标签偏移、有效 token 数、归约分母 |
| backward / accumulation | 反向入口梯度、梯度缩放、逐微批梯度和累积值 |
| communication | 集合通信前后同一逻辑张量、rank 顺序、分桶和布局 |
| optimizer / checkpoint | 学习率、梯度与动量、更新前后参数、恢复后的状态 |
| rollout / reward | 同请求和 token、策略版本、采样状态、logprob、奖励输入与 mask |

## 判据、结果和下一轮

limits.json 例子为严格诊断，实际采用同端重复和正常对照制定的阈值。阶段值覆盖默认值。整数、布尔、data 和 weight 做逐位核验。跨 dtype 或形状先核对签名。其余浮点张量按 |差| > atol + rtol × |标杆| 计算超限比例，默认 max_fraction 为 0。可加 max_relative_l2 和 min_cosine，任一违反即需复核。零标杆不计算相对 L2，零向量不计算余弦。显式 bitwise 为 true 时用逐位比较。

```json
{"default":{"atol":0,"rtol":0},"stages":{"checkpoint":{"bitwise":true}}}
```

```bash
python scripts/diagnose.py h1/events.json n1/events.json --repeats h2/events.json n2/events.json --policy limits.json --out runs/check
python scripts/focus_plan.py runs/check/diagnosis.json --spec site.json --out runs/focus
```

- 可省略 --repeats，但须披露未测同端波动。两侧重复超限先稳定环境，非有限值优先保留首个异常。diagnosis.json 的索引从 0 开始。largest_amplification 只比较同一调用已记录的浮点输出相对 L2 减去最大输入相对 L2 的正增量。缺少必要槽时留空。只定位已观测边界。
- next 指定下一项实验。仅两端调用名可核对且范围明确时才有第二条命令。模块可建议 mix 或 L0，已观测 API 可建议 L1。focus_plan.py 仅写 pair.json，检查参数和实际插件版本后按 [远程手册](remote.md) 的 pair.py 执行单轮。没有可见 API 时比较融合前后边界。状态类证据按实际 monitor 能力或外部 hook 取得，脚本不安装采集器。
- 返回 2 表示重复不稳定或观测到非有限值。退出 0 也可能需要 review_boundary。within_observed_limits 仅针对已覆盖槽和声明判据。

## 源码、算子与单变量试验

```bash
python scripts/trace_boundary.py path/to/layer.py SomeLayer.forward
python scripts/replay_op.py linear x.pt w.pt --observed y.pt --variant float64
python scripts/replay_op.py linear x.pt w.pt --grad dy.pt --observed dx.pt
```

静态提取具名函数或方法的调用、if 条件和直接 config/cfg/args 读取，不能证明动态分派或实际命中。结合运行配置和安装版本设计实验。重放支持 linear（可追加 bias）、matmul、最后一维 rms_norm、softmax、silu、精确 gelu、无 mask 无 dropout 的非因果 sdpa。RMSNorm 要明确 --eps。默认 CPU；使用授权设备时可选 --device cuda。只变计算 dtype，A 和恢复 A 均用原输入精度，B 用指定的 float32 或 float64。--grad 计算第一个输入的向量雅可比积。须核对 A 与实际训练输出、恢复 A、上游梯度和算子语义。精度敏感性不能替代目标实现的最小复现。不支持的参数或融合路径另写外部实验，保持插件只读。

已有已验证的 Bridge 单变量假设时，创建 experiment.json。示例为虚构字段，只展示格式。

```json
{"module":"Module.0.Attention.forward.0","slot":"output.0","key":"model.fast_attention","runtime_key":"model.transformer.fast_attention","before":true,"after":false}
```

在 [控制器](automation.md) 的 plan 中加 --experiment experiment.json 和 --aba-atol。已审查的 argv 须显式含唯一的原值，支持同类型布尔或数值，先确认入口参数透传。要求实际筛选模块和指定模块相符、input.0 逐位相同且输出变化，额外输入、权重、状态仍需单独核实。审计 A/B 只改变 runtime_key，恢复后还原，忽略两个日志路径。未满足条件不得改用其他开关。无通用实验时仅保留原有 Router 专项适配。
