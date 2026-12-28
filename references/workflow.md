# 跨模型递进式精度排查流程

从已有证据最充分的一步开始。每轮围绕一个可证伪的假设，记录判断、下一次最小采集和停止条件。轮数由证据决定。只有一份日志时也可先查非有限值、跳步和异常时间窗。

## 一、先建立能比较的实验

| 对照 | 回答的问题 | 保留的证据 |
|---|---|---|
| A1/A2、B1/B2 各端独立复跑 | 每端本身波动多大 | 同一初始状态，同一窗口，逐步 loss 和 grad norm |
| 同端 probe 关 / 开且无扰动 | Hook、编译或融合切换有没有改变行为 | 生效配置差异、首步和异常步的输出、耗时与显存 |
| A/B 无扰动 | 跨设备、版本或实现是否分叉 | 对齐后的输入、权重、输出及调用坐标 |
| 已知扰动 / 撤销 | 采集和筛查能否发现已知错误 | 实验侧 hook 或副本，记录位置、幅度、rank、步、命中次数及撤销后的恢复 |

优先读取已有制品。若仅开展离线分析，列出缺组和影响，无需为补组启动训练。结果目录按实验组、运行 ID 隔离，避免误续训或覆盖基线。记录代码和补丁 SHA、插件 whl 哈希、实际加载的框架版本、设备/驱动、运行时配置及模型和数据文件 SHA-256。

**比较资格。** 匹配有效 step、microbatch、TP/PP/DP/EP/CP 坐标、逻辑模块、方向、调用序号和张量槽。核对 batch、累积、并行切分、dtype、优化器和 LR schedule。逐元素检查输入、标签、position IDs、loss/attention mask、加载后参数和必要状态。VLM 加图像及 grid，packed 数据加边界和 padding，RL 按请求配对并核对实际 token 和权重版本。相同 seed、请求 ID 或长度各自都不足以证明输入相同。**加载后权重同样要核对**：先用两端 dump 的 `parameters` 统计（dtype/shape/Max/Min 指纹，可用 `scripts/check_init_weights.py TARGET_DUMP GOLDEN_DUMP`）确认两端初始权重一致，再解释 forward/loss 差异。跨设备类型（SM 数不同）或 torch 版本不同时，CUDA RNG 的 `normal_`/`randn` 流可能不可复现：大张量的分布 kernel grid 随 SM 数变化，fp32 `normal_` 还会随版本变化，各框架自定义初始化也可能绕过 `use_cpu_initialization` 直接走 CUDA RNG。权重不一致时先固定权重（CPU 初始化或加载同一份 checkpoint），否则后续模块差异都会被不同起始权重放大。输入不齐时，允许描述差异，暂停模型归因，优先找数据顺序、预处理、恢复位置或重放固定 batch。

**判据。** 在看待测结果前，依据同端重复波动、已知正常组、dtype 与任务要求分别约定曲线、张量和离散输出容差。样本太少就给实测范围和待验证结论。整数 ID、mask 等按元素精确比较。同布局权重优先检查 bitwise。浮点量同时看最大绝对误差、余弦、相对 L2 和超阈值元素比例。相对 L2 用 ‖A−B‖₂ / max(‖B‖₂, ε)，声明 ε，近零和全零另看绝对量。单独的 NormRelativeErr 比较两个范数，无法替代此指标；低精度（如 bf16）张量在 L0 dump 中的 Norm 可能按低精度舍入存储，两个不同张量也可能得到 0 的 NormRelativeErr，此时改看 Max/Min/Mean diff 或 float32 统计。

## 二、按现象选择最小证据

| 现象 | 优先检查 | 何时改变方向 |
|---|---|---|
| loss 从第一步偏离 | 权重、输入、forward、logits、label shift、mask 和 loss 归约 | 前向及 loss 对齐后再看反向 |
| loss 从第一步起有固定绝对偏移、grad norm 接近 | 先比两端加载后的权重指纹（`scripts/check_init_weights.py TARGET_DUMP GOLDEN_DUMP`，看 parameters 的 dtype/shape/Max/Min）；再查输入与 forward | 权重一致后再查 forward/loss；权重不同时先固定权重（CPU 初始化或共享 checkpoint）再比较 |
| NaN / Inf，且各模块反向梯度有限、grad norm 异常放大 | 保存首个非有限步及前一步，运行 overflow_check，找输入有限、输出非有限的节点；重点查 loss/融合路径（如 fused cross-entropy）里对大张量（fp32 ≥ 2^30 元素 / 4 GiB）做原地写回的 torch.compile 算子，用真实形状微复现 | 只有 norm 为 Inf 时，同时查原张量有限性和归约溢出；单测能在同端复现且关闭编译后恢复，支持实现级定位 |
| 若干步才分叉 | 对齐消费样本和 LR，找最后正常步与首个异常步，用 Monitor 看梯度、优化器状态、参数 | 更新前相同而更新后不同，查 clip、精度、优化器和跳步 |
| 前向/反向统计一致，loss 只在首次更新后分开，或换优化器精度开关后变化 | 查优化器内部精度开关（如 Muon `--muon-fp32-matmul-prec`：medium→bf16 NS）；`scripts/check_ns_precision.py` 对 fp64 参考量化 NS 误差，比 step1 参数 Mean/Norm | 日志有 `Using BF16 I/O kernels for Newton-Schulz iteration.`、NS 微测试 medium 误差 ~1%（high ~0.2%）即定位到优化器精度路径 |
| 仅多卡异常 | 比较 collective 前后、切片顺序、分组、归约精度和通信重叠 | 转换到同一逻辑布局后再计算差异 |
| 续训或 SFT 异常 | checkpoint 恢复、优化器及 RNG、模板和监督 token | 先比恢复后首批或同一模板下的有效 token |
| RL 训推异常 | 同一 prompt 的 prefill 和 logprob，再查 rollout 采样、reward、KL、advantage、ratio | 对随机生成另做分布检验，不能用单条生成序列证明数值缺陷 |

## 三、逐轮缩小范围

1. **模块筛查。** 从 L0 statistics 开始，短窗口、小范围，先看 embedding、层输出、norm、logits 和 loss。比较正常组与异常组同一位置的变化。找最后可信一致边界和第一个明显分叉边界。可用二分缩短采集区间。反向按真实反向顺序看，CSV 排列不保证计算顺序。
2. **展开模块。** 框架已有 callback 时复用它。示例配置片段如下，将模块名替换成本端 dump 的真实 key。若需要同时观察分支，分别列入 list。

```json
{
  "task": "statistics",
  "level": "mix",
  "dump_path": "/replace/with/new/run",
  "rank": [0],
  "step": [0],
  "async_dump": false,
  "extra_info": true,
  "statistics": {
    "scope": [],
    "list": ["Module.example.Block.forward.0"],
    "data_mode": ["forward"]
  }
}
```

在 hcu_probe-das 1cf9e49 上，用 mix 的 list 展开模块。不要重复填同名 scope 端点，输入 hook 会提前关掉范围。检查 dump.json 的 data、construct.json 父链和 stack.json，确认采到了子调用。纯 L1 用本端 API 完整 key，去掉 CSV 的 input/output 后缀。离散调用用 list，连续范围用两个合法 API 端点。列表是子串匹配，核对命中次数。重计算可能增加调用。若 API hook 引发融合兼容错误，保持可复现路径改抓 L0 边界。更改融合、序列、GBS 或编译策略后重新确认异常。

3. **张量确认。** 知道目标模块时可跳过 mix。将 task 改为 tensor，子块也改名 tensor，level 设 L0，list 精确到模块调用。只查 API 时用 L1。保留整个 step 及 dump_tensor_data。检查有效 Data_name、shape 和实际指标。权重、输入或缓存未对齐则向上游追。输入对齐、输出偏离则用真实张量隔离执行该模块。融合实现只比共同边界，不能将缺失 API 判正常。
4. **特殊分支。** MoE 按同一 token 比选择集合和概率，核对 bias、分组、缩放及近并列。映射一致后在全 EP 组核验每个专家的 token 来源和顺序，再看专家与 combine。注意力先核对 Q/K/V 布局、缩放、掩码、位置和缓存，再查 softmax 与具体 backend。
5. **定位开关。** 从模块类名找到实际导入的 forward、被调函数、条件分支与生效配置。选择直接影响异常输出的单一开关，列出其所有调用点和可能同时改变的路径。在同一环境完成原设置、切换、恢复。多个参数一起改只能归因到组合。用相同输入独立复现后，结合修复前后回归决定能否确认根因。

## 四、工具与验收

以下 Bash 变量指向待测和标杆的同一步目录，以及本轮新输出目录。根据安装版 help 选用命令。

```bash
hcuprobe compare -tp "$TARGET_STEP" -gp "$GOLDEN_STEP" -o "$OUT/compare"
hcuprobe compare -tp "$TARGET_STEP" -gp "$GOLDEN_STEP" -o "$OUT/first_diff" -da
hcuprobe overflow_check -i "$TARGET_STEP" -o "$OUT/overflow"
```

普通 compare 先分离缺配、错配、标量与有效张量。-da 和 overflow_check 给出已覆盖范围内的候选。API 预检可能按签名生成测试数据，无法替代原始输入复现。对接 Bridge 已有项目补丁时使用 HCU_BRIDGE_DUMP_CONFIG、HCU_BRIDGE_MONITOR_CONFIG，其他框架按实际入口确认，避免重复挂钩。

**每轮交付格式**　实验组和坐标 → 直接证据（文件、记录、张量名、判据）→ 已排除及未排除的解释 → 下一次只改变的变量 → 预期及反例 → 恢复方法。最终分别写明现象、可疑边界、可用规避、根因证明和回归状态。缺少对照时标为待验证。
