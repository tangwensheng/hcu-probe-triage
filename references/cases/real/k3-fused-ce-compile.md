# REAL-002 · Kimi-K3：fused CE 的 torch.compile 原地算子在大形状下写坏 buffer，HCU loss 变 NaN

[案例索引](../README.md) · 真实故障 · 预训练 / 前向 / 损失融合 · **同输入单测复现 + 单变量开关 + NV 同形状对照**

Kimi-K3 混合模型（KDA / LatentMoE / MLA / MoE，2 层 `KE+E`）在 HCU 上首步 `lm loss` 为 NaN、grad norm 是 NV 的 ~270 倍。
HCU torch 2.13 的 `torch.compile`（inductor）对 ≥ ~2^30 元素（fp32 ≥ 4 GiB）张量生成的 Triton 原地写回 kernel
会部分不写/写错位置；`megatron/core/fusions/fused_cross_entropy.py` 的带 `jit_fuser = torch.compile` 封装正好命中。
关闭 CE 路径的 torch.compile 后两端可对齐，随后残余 loss 差另归因为 [REAL-003](k3-weight-init-rng.md)。

## 主证据：2026-12-25，HCU 单机 8 卡 vs NV 单机 8 卡

两端同配置：Megatron-LM K3 分支 `pretrain_hybrid.py`，2 层 hybrid 栈 `KE+E`（层 0 KDA、层 1 LatentMoE、层 2 MLA、层 3 MoE），
TP4 CP2 PP1 EP8 ETP1，seq 65536，hidden 7168，kv-lora 512 / q-lora 1536 / qk 128+64 / v 128，
112 experts topk16，GBS 16 MBS 1，seed 20261010，mock-data（numpy 固定种子），bf16，Muon 优化器，
`--calculate-per-token-loss`，`--cross-entropy-loss-fusion --cross-entropy-fusion-impl native`，
`--kda-backend fla --experimental-attention-variant kda`。HCU torch 2.13.0（Triton 3.7.0），NV torch 2.14.0a0。

| 证据 | 实测（HCU 待测，NV 标杆） | 为什么继续查这里 |
|---|---|---|
| 训练日志 iter 1 | HCU `lm loss = NaN`、`grad norm = 2074.3`；NV `lm loss = 13.4472`、`grad norm = 7.559`。HCU iter 2 grad norm 2067.0 | loss 非有限且梯度范数极端放大，优先找首个非有限输出 |
| L0 全 8 rank dump | 每个 rank 3488 条目，唯一非有限 Module 输出是 `HybridModel.forward.N`（per-token loss `[1,32768]` fp32，Max/Min/Mean/Norm=NaN）；其前一层 `LinearCrossEntropyModule.forward.N` 输出 logits `[32768,1,40960]` bf16 有限（rank0：Max 10.25、Min −11.0625、Norm 61952） | 非有限值出现在 loss 计算内部，logits 本身正常；`output_layer.forward.0` 到 `HybridModel.forward.0` 之间无子模块/内核条目 |
| 反向 | 全部 Module backward / parameters_grad 有限但数值错误，如 embedding `parameters_grad` l2 2.24e7 vs NV 1.28e5（~174 倍） | loss NaN 但梯度有限 → 反向用了被写坏的中间 buffer |
| 官方 compare（rank0 L0 statistics） | 43424 行，pass 40339 / error 3069；`HybridModel.forward.0.output.0` error（非有限）；`LinearCrossEntropyModule.backward.0.input.0` NormRelativeErr 15245%；`...parameters_grad.0.weight` 21048%；`forward.0.input.0` 与 logits 输出 pass | 指向 loss 计算（fused CE）内部 |

对应源码路径：`LanguageModule.compute_language_model_loss` → `fused_vocab_parallel_cross_entropy`
（`megatron/core/fusions/fused_cross_entropy.py`），其中 `calculate_logits_max`、`_gather_predicted_logits`、
`_exp_logits_inplace`、`_scale_gradients_inplace`、`calculate_cross_entropy_loss` 由 `jit_fuser = torch.compile` 编译。

## 最小复核：真实形状微单测 + 单变量开关

1. 容器内单卡，直接调用 `fused_cross_entropy` 的 compiled 辅助函数，输入 bf16 logits `[S,1,V]`（V=40960 为 TP4 分片）：

| 形状 S×V | numel | compiled `_exp_logits_inplace` | eager |
|---|---:|---|---|
| 16384×40960 | 640M | 一致（maxdiff 6e-8） | 一致 |
| 24576×40960 | 960M | 一致 | 一致 |
| 32768×40960 | 1280M | **错**（maxdiff 19.25；约 20% 保持原始 logits、62% 正确 exp、其余错值；min −19.25 max 17.0；32768 行中 3323 行 NaN） | 一致 |
| 65536×20480 | 1280M | **错** | 一致 |

   阈值在 960M 与 1280M 元素之间，对应 fp32 4 GiB = 2^32 字节 / 2^30 元素。
   `_scale_gradients_inplace`（原地 mul_）在大形状下 60% 元素等于 eager、其余未写回（maxdiff 1.0）；
   `_gather_predicted_logits`（新缓冲区）与 `calculate_cross_entropy_loss` 的 loss 本身一致，但 softmax 中间结果同样 60% 正确。
   `log(sum_exp_logits)` 取到负值 → NaN；反向以被写坏的 buffer 当 softmax 做 `grad -= 1` → 有限但完全错误。
2. 生成的 inductor Triton kernel 元数据：`xnumel: i32`、`xoffset = tl.program_id(0) * XBLOCK`、
   `tt.pointer_range: 32`（xnumel=1342177280）。32 位偏移/指针算术在超过 2^32 字节时溢出，部分 block 未写回或写错位置。
3. NV 同形状（torch 2.14.0a0）：compiled 与 eager maxdiff 0.0，输出在 (0,1]；compiled CE 单分片 loss 全 finite。
   同形状在 NV 不出现 → 与 HCU torch/inductor 实现相关。
4. 单变量开关：只把 5 个 compiled 辅助函数重绑为 eager `VocabParallelCrossEntropy` 等价实现（`K3_DISABLE_CE_COMPILE=1`，默认关闭不变）：
   HCU iter1 `lm loss 13.39994 / grad norm 7.554`，NV `13.44723 / 7.559`（0.35% / 0.06%）；
   NV 开/关逐位一致（开关数学等价）；两端 5 步 loss 轨迹平行（0.35%→0.51%，见 REAL-003）。
5. 5 步回归（均为关闭 CE compile）：HCU 13.39994 → 9.97968，NV 13.44723 → 10.03070，grad norm 差 ≤0.012（~0.1%），
   全部有限、无跳步。

## 分开看其他实验与限制

- 同 L0 dump 中 `Triton._qk_l2norm_repeat_backward_kernel.*` 的 output[3] 为 NaN 属预分配 buffer 伪影（同 kernel 其它 output 有限、backward 输出有限），排除。
- compare 中另有 892 条 scalar 不一致与 508 条 shape 不一致行，集中在 MoE grouped-linear 输入与 `_make_chunk_sort_map_kernel`
  （如 130964 vs 131730 tokens）：两端路由在近平局处选择不同专家，与 NaN 无关。
- 未定位 inductor 内部具体指令；未验证厂商修复版本。规避建议：对 numel ≥ 2^30 的原地 kernel 使用 int64 索引/指针，
  或避免在该形状上用 torch.compile 包装原地算子。仓库内其它 `jit_fuser`/`torch.compile` 原地算子
  （`hyper_connection.py`、`attention_residual.py` 等）在 hidden 维度张量上未超阈值，但 shape 增大时需同样注意。

## 用自己的数据复核

在 Skill 根目录执行，替换为实际 dump 路径；开关名、入口和具体函数名须按本端源码与实际运行确认，不要照抄。

```bash
python scripts/native_round.py "$HCU/step0/rank0/dump.json" "$NV/step0/rank0/dump.json" --wheel-entry --out review01
python scripts/screen_compare.py "$HCU/review01/compare_result.csv" --match 'LinearCrossEntropy'
```

NaN loss 但梯度有限的相似现象见下节分流；复现前先确认本端是否真的在对大张量上的原地算子做编译。

原档 SHA-256（仅供持有者校验）：

- 排查文档：`d087d34b19c01ad5ea36ca27fc648bc780e9aa54505c8a3ff59cbd4d05891c3b`
- HCU 微复现日志：`cd2935cb8f6e5af390db393a25b8df69f0ddee6e6d16f0d3a9aefc51c54f33b6`
- HCU 5 步 eager CE 日志：`777e100971fc57bc2f6053238842ef5a850edb5a238ba57f076bd75e8a30616b`
- NV 5 步 eager CE 日志：`1a45d237d3918064392d246c7918051ef6e537bc60677b2b09ef44c28163c87d`
