# 精度排查案例库

[返回 Skill](../../SKILL.md) · [回归检查](../regression.md)

**独立盲测揭晓前不要阅读索引和卡片。** 新问题先记录当前证据、可疑边界与反证办法，再按现象查找。案例用于选择下一项能区分假设的实验，不能把历史结论、参数或误差阈值直接用在新环境。

## 真实故障 · real

记录无人工改动时出现的异常，条件、范围和验证等级见各卡。多次复测归到同一故障下，按运行组分列。

| 案例 | 可检索的现象 | 证据范围 |
|---|---|---|
| [REAL-001 · GLM-5.3-Flash 融合 Top-K 路由](real/glm53-flash-router.md) | NV/HCU 首步 loss 分离，MoE 输出放大，TopKRouter 相邻行重复 | 同输入独立重放、训练 A/B/A，定位到指定版本的融合前向接口 |
| [REAL-002 · Kimi-K3 fused CE 的 torch.compile 大形状原地写回损坏](real/k3-fused-ce-compile.md) | HCU 首步 loss NaN、grad norm 约为 NV 的 270 倍，logits 有限、反向梯度有限但错 | 真实形状单测、关闭 torch.compile 单变量开关、NV 同形状对照 |
| [REAL-003 · Kimi-K3 同 seed 初始权重跨平台不同](real/k3-weight-init-rng.md) | 首步起 loss 有 ~0.05 固定偏移（0.35%），grad norm 接近，参数统计不同 | 参数指纹、位级 RNG 单测、CPU 初始化后代理配置对齐验证 |
| [REAL-004 · Kimi-K3 `--muon-fp32-matmul-prec medium` 的 bf16 Newton-Schulz 精度损失](real/k3-muon-medium-bf16-ns.md) | 换优化器精度开关后 NS 误差放大 ~5 倍、两端 NS 输出 md5 不同；前向/反向 compare 与 loss 差异很小 | fp64 参考的 NS 微测试、逐 step md5、step1 参数 Mean 差异、源码路径 |

## 人工注入 · injected

2026-12-17 至 19 日，GLM-5.3-Flash 减层模型，单机 8 HCU、BF16，同端对照。保留原始 Case 编号。以下 13 轮真机盲测结合了 Probe、实验侧补采和人工推理；12 个生效扰动、1 个阴性对照，不能据此推算工具自动定位成功率。层号从 0 开始，训练步从 1 开始。

### 阳性 · 扰动实际生效

| 案例 | 阶段 | 优先检索的现象 |
|---|---|---|
| [Case1 · Labels 在进入模型前错位](injected/case-01.md) | 监督目标 | 首步 loss 分离，logits 相同，模块统计全过 |
| [Case2 · Embedding 隐藏通道错位](injected/case-02.md) | 前向 / Embedding | 第 0 层输出异常，投影输入已经不同，范数难区分 |
| [Case3 · KDA 输出投影前缩放 15/16](injected/case-03.md) | 前向 / KDA | Compare 通过，余弦高但激活幅度整体偏小 |
| [Case4 · MLP 激活反号](injected/case-04.md) | 前向 / MLP | FC1 一致，FC2 输入范数接近但方向相反 |
| [Case5 · MLA 输出投影前缩放 7/8](injected/case-05.md) | 前向 / MLA | 布局恢复一致，投影入口出现近似固定比例 |
| [Case6 · Router 的专家维度重排](injected/case-06.md) | 前向 / MoE 路由 | 专家选择大变，但 gating 返回一致、每行概率和正常 |
| [Case7 · 共享专家合入系数减半](injected/case-07.md) | 前向 / MoE 合流 | 两路分支结果分别一致，合并后的 MoE 输出不同 |
| [Case8 · 分组 FC2 的输入通道重排](injected/case-08.md) | 前向 / MoE 专家 | 路由与 FC1 输出一致，专家 FC2 输出统计首先异常 |
| [Case9 · 投影输出的反向梯度缩放](injected/case-09.md) | 反向 / MLA | 首步 loss 一致，grad norm 已经分离 |
| [Case10 · 优化器执行期间实际学习率放大](injected/case-10.md) | 更新 / Optimizer | 前两步近似正常，从第三步分离，日志 LR 一致 |
| [Case12 · 单 rank 上的直通舍入](injected/case-12.md) | 前向 / MLP / rank | 仅一个 rank 的父子边界分叉，后续路由大幅变化 |
| [Case13 · 损失归约每四项漏一项](injected/case-13.md) | 监督 / Loss 归约 | 逐 token CE 和输入 mask 一致，有效计数 128 降到 96 |

### 阴性对照 · 扰动未传到实际消费者

| 案例 | 阶段 | 优先检索的现象 |
|---|---|---|
| [Case11 · 外部 loss_mask 被模型返回值覆盖](injected/case-11.md) | 监督 / 掩码优先级 | 上游改了 mask，却没有可重复的损失差异 |

## 相似症状如何分流

- **路由集合改变**：只有单 rank 的上游激活先变，查 Case12；gating 返回与 routing 实参不一致，查 Case6；固定同一份 logits、偏置和 mask 后仍重复，查 REAL-001。不要因模型名相同预设融合开关。
- **loss 从第一步就偏固定绝对差、grad norm 接近**：先比初始权重指纹（REAL-003），同 seed 不代表权重相同；`scripts/check_init_weights.py` 可对两份 L0 statistics dump 的参数 Max/Min 做比对。权重对齐后再看前向和 loss。
- **NaN loss 但各模块反向梯度有限、grad norm 异常放大**：查 loss/融合路径里对大张量做原地写回的编译算子（REAL-002）；用真实形状微复现，并做关闭 torch.compile 的单变量对照。
- **统计 NormRelativeErr 为 0 但 Max/Min 不同**：bf16 张量的 Norm 在 dump 里按低精度存储，NormRelativeErr 会失真；改看 Max/Min/Mean diff 或 dtype=float32 的量。
- **统计通过、loss 不同**：先比模型入口 labels（Case1），再比实际采用的 mask（Case11），最后比归约局部和与计数（Case13）。
- **优化器内部精度（Muon Newton-Schulz）**：前向/反向统计与另一端一致、loss 只在第一次更新后才分开，或换 `--muon-fp32-matmul-prec` 后曲线变化时，查 REAL-004；`medium` 会让 emerging_optimizers 显式转 bf16 做 5 步 NS（日志 `Using BF16 I/O kernels for Newton-Schulz iteration.`），用 `scripts/check_ns_precision.py` 对 fp64 参考量化 NS 误差。
- **前向差异很小**：先判断梯度在更新前是否已变（Case9），否则比较首次非零更新中的实际 LR 和参数增量（Case10）。

引用时写明：**本轮观测 → 相似案例编号 → 关键不同点 → 最小反证实验 → 本轮结论或缺口**。脚本命令从 Skill 根目录执行，文件名是占位符。卡片中的命令用于复核方法，不能视为当时已自动执行的步骤。

## 新增或修订案例

1. 先判定来源。真实现象写入 `real/`，分配新 REAL 编号；刻意改变数据或计算的实验写入 `injected/`，注明阳性、阴性或待验证。真机运行不等于真实故障。保留历史编号，补测追加日期和实验组。
2. 一案一页，记录模型与版本、现象、末个一致点与首个异常点、可比坐标、数值证据、反证实验、恢复结果和未验证范围。区分统计线索、路径关联、同输入复现及修复回归。只观察到现象时保持待验证。
3. 只发布脱敏摘要。记录原档 SHA-256 供持有者核验；原始日志、张量、站点路径和凭据不随库分发。补索引与相近案例的分流条件，检查双向链接。只将跨案例成立的方法提升到通用手册。
