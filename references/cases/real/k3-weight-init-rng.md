# REAL-003 · Kimi-K3：同 seed 初始权重跨平台不同，HCU/NV loss 有 0.35% 固定偏移

[案例索引](../README.md) · 真实故障 · 训练起点 / 权重初始化 · **dump 参数指纹 + 位级 RNG 单测 + CPU 初始化对照验证**

两端同配置同 seed，HCU 与 NV 训练 loss 从第 1 步就相差约 0.05（0.35%），第 5 步仍有 0.51%，但 grad norm 几乎一致。
根因不是算子数值 bug，而是两端初始权重不同：CUDA RNG 的 `normal_`/`randn` 流在 HCU（80 SM，torch 2.13.0）与
A800（108 SM，torch 2.14.0a0）上不可复现，且 GDN/KDA 初始化硬编码走了 CUDA RNG。
统一用 CPU RNG 初始化后，两端采到的参数统计指纹一致。4 卡代理配置首步 loss 相对差为 0.00037%；8 卡原配置 5 步相对差为 0.00134%–0.03618%。指纹只覆盖 dtype、shape、Max、Min，不能证明每个参数元素逐位一致。

## 主证据：2026-12-25 至 28 日

前置病例 [REAL-002](k3-fused-ce-compile.md) 已用 `K3_DISABLE_CE_COMPILE=1` 消除 NaN。模型配置同 REAL-002
（2 层 `KE+E`，TP4 CP2 EP8，seq 65536，hidden 7168，112 experts topk16，seed 20261010，mock-data，bf16，Muon）。

| 证据 | 实测（HCU 待测，NV 标杆） | 为什么继续查这里 |
|---|---|---|
| 5 步 loss（CE compile 已关） | HCU 13.39994/12.87622/11.67400/10.61209/9.97968；NV 13.44723/12.92612/11.72715/10.66549/10.03070；绝对差恒 ~0.05，相对 0.35%→0.51%；grad norm 差 ≤0.012（~0.1%） | 固定偏移 + 梯度近似 → 怀疑起点不同而非算子累积误差 |
| L0 dump 参数统计 | embedding weight `[40960,7168]` bf16 Max 0.11572265625 vs 0.1171875；layer0 in_proj `[9216,7168]` Max 0.10791015625 vs 0.11572265625；KDA `dt_bias [3072]` fp32 Norm 263.42 vs 266.88；`A_log [24]` Max 2.737606 vs 2.710881 | 同 seed 下参数统计已经不同；`scripts/check_init_weights.py` 在该对比中 1552 对参数有 1184 对不同 |
| 本地复现 | seed 20263728（=20261010+2718+tp_rank0）`torch.empty((40960,7168), bf16).normal_(0,0.02)`：HCU Max 0.11572265625、NV 0.1171875，与 dump 精确吻合；行 100 之后 99.9% 元素不同 | 把平台差异缩小到 RNG 本身 |

### 位级 RNG 单测（两端容器内，同 seed 12345）

| 调用 | HCU | NV | 结论 |
|---|---|---|---|
| `rand(3072)` fp32 / `uniform_(1,16)` 24 | 首元素 `3f51fa3f`… | 相同 | 小张量一致 |
| bf16 `normal_(0,0.02)` 3072 / 32768 / 131072 | 首元素 `3c3e0000`… | 相同 | ≤131072 元素一致 |
| bf16 `normal_(0,0.02)` 262144 | sum −17619333611520 | −17196809060352 | **分叉** |
| bf16 `normal_(0,0.02)` 1048576 | sum −67384328912896 | −67896328847360 | 分叉 |
| fp32 `normal_(0,0.02)` 3072 | `3c3d9bf0 bc2bf3bc …` | `3c3d9bf2 bc2bf3b7 …` | **fp32 normal_ 连小张量都不同** |
| CPU `normal_` (40960,7168) fp32 | sum −630.1459、sumsq 117446.2051、Max 0.115329 | 相同 | CPU RNG 一致 |

机制：
- PyTorch `distribution_nullary_kernel`（`DistributionTemplates.h`）grid =
  `min(ceil(numel/256), multiProcessorCount * (maxThreadsPerMultiProcessor/256))`。
  HCU 80 SM × 10 = 800 block（每 pass 204800 元素）；A800 108 SM × 8 = 864 block（221184 元素）。
  超过该长度的张量 RNG 流到元素的映射不同 → bf16 `normal_`/`randn` 在 >~204800 元素后分叉。
- fp32 `normal_` 在 torch 2.13.0 与 2.14.0a0 之间 3072 元素就不同（变换实现/版本差异）。
- `megatron/core/ssm/gated_delta_net/common.py` 的 GDN/KDA 初始化硬编码 CUDA 设备与 `get_cuda_rng_tracker()`
  （conv1d 默认 kaiming、`dt_bias` 的 `torch.rand`、`A_log` 的 `uniform_`），即使 `use_cpu_initialization=True`
  也不走 CPU RNG；这是 `dt_bias`/`A_log` 两个小张量也与 NV 不同的原因。
- 本次使用固定种子生成的 mock-data。初始化对照支持初始权重差异是固定偏移的主要来源，不能据此解释所有残余误差。

## 开关与验证

项目侧 launcher（默认关闭 = 完全不变）设 `K3_USE_CPU_INIT=1`：
`parse_and_validate_args` 后置 `use_cpu_initialization=True`（TE 各层与 `layers.py` 的 master weight 在 CPU 上由
`init_method` 生成），并重写 `_GDNBase.reset_parameters` 与 `KimiDeltaAttention._reset_dt_bias`：
conv1d weight/bias、`dt_bias`、`A_log` 按同公式在 CPU 抽样后 `copy_` 回参数，不消费 CUDA RNG。

验证（两端 8 卡均被占用，用 4 卡代理配置：TP2 CP2 EP4、seq 16384，其余模型/hidden/专家/router/Muon 不变；
两端加 `K3_DISABLE_CE_COMPILE=1 K3_USE_CPU_INIT=1`，L0 statistics dump 4 rank，1 个 iter）：

| 指标 | HCU | NV | 差值 |
|---|---|---|---|
| 参数指纹（2448 条 模块名+参数名+dtype+shape+Max+Min 的 MD5） | `aa2971f001c515a90e53edc513e07b07` | 同左 | 0 |
| lm loss | 13.49530 | 13.49525 | 相对 3.7e-6（0.00037%，修前 0.35%） |
| grad norm | 7.931 | 7.931 | 0 |

官方 compare（rank0 L0 statistics，14256 模块行：pass 11958 / error 2296 / warning 2）：
- 所有参数统计一致（NormRelativeErr 0.000%，Max/Min 逐位相同）；前向输出中位 NormRelativeErr 0.000%。
- 首个不同模块 `layers.0...beta_proj.TELinear.forward.0.output.0`（Max diff 0.03125，bf16 1 ulp），随后 out_proj /
  KimiDeltaAttention 输出 Max diff 0.015625（1 ulp）：只是 GEMM/归约顺序的 bf16 舍入差。
- 剩余 error 行均为已知跨平台差异：MoE grouped-linear 形状不一致（如 `[65861,3584]` vs `[65389,3584]`，
  router logits 差 ~7e-4 / NRE 0.00038% 导致 ~0.5–0.7% 近平局 token 换专家）；FlashAttention MLA 的 v 形状差
  （HCU `[..,128]` vs NV `[..,192]`，NV 的 TE 在 DotProductAttention 内 pad 再 trim，源码两端一致，属 TE 版本差异）；
  16 条 `Triton.kda_gate_bwd_kernel.*.forward.input.dg` dtype 差（fp32 vs bf16，fla 0.5.2 vs 0.6.0 内部入参）。

## 补测：2026-12-28，8 卡 64K 原配置

两端均为 TP4、CP2、PP1、EP8、ETP1，序列 65536，GBS 16、MBS 1。保留 `K3_DISABLE_CE_COMPILE=1`，在此基础上启用 `K3_USE_CPU_INIT=1`。以下只比较 `shared_w` 组，和 [REAL-004](k3-muon-medium-bf16-ns.md) 的独立 high/medium 对照分开。

| 训练步 | HCU loss | NV loss | 相对差（以 NV 为基准） | HCU / NV grad norm |
|---:|---:|---:|---:|---:|
| 1 | 13.45362 | 13.45344 | 0.00134% | 8.295 / 8.295 |
| 2 | 12.90485 | 12.90537 | 0.00403% | 8.343 / 8.342 |
| 3 | 11.64059 | 11.64413 | 0.03040% | 8.372 / 8.372 |
| 4 | 10.52803 | 10.53184 | 0.03618% | 8.426 / 8.426 |
| 5 | 9.85725 | 9.859456 | 0.02237% | 8.284 / 8.284 |

5 步都有限且无跳步。按日志打印值复算，loss 平均绝对差 0.0020512，grad norm 最大绝对差 0.001。原来从首步起约 0.05 的固定偏移已明显缩小。没有验证长期收敛。

step 0 的 8 个 rank 每个有 1552 条参数记录，两端按相同 rank 核对统计指纹均匹配。不要与 EP4 代理组的 2448 条直接配对。rank 0 官方 Compare 共 43424 行，40398 pass、3025 error、1 warning；其中还存在未配对及形状或类型不同的记录。不能把所有 error 都计作独立故障，也不能用 loss 接近代替对剩余差异的核查。

## 用自己的数据复核

在 Skill 根目录执行。`check_init_weights.py` 直接比较两份 L0 statistics dump 里所有 `parameters` 的
dtype/shape/Max/Min 并给出指纹 MD5；相同的 Max/Min 是强指纹（非逐元素位比对）。

```bash
python scripts/check_init_weights.py "$HCU/step0/rank0/dump.json" "$NV/step0/rank0/dump.json"
python scripts/check_init_weights.py "$HCU/step0/rank0/dump.json" "$NV/step0/rank0/dump.json" --limit 5
```

若两端参数已经不同，先固定权重（CPU 初始化或加载同一份 checkpoint）再比较 forward/loss；
否则后续模块差异都会被不同权重放大，compare 排名无法区分根因。CUDA RNG 是否分叉可先用本端容器的
小规模位级单测确认（同 seed 下 `normal_` 大张量/ fp32 张量的首元素或 hash）。

原档 SHA-256（仅供持有者校验）：

- 排查文档：`2d1a312e54a37e0dec4d59c2629fd00c76e1017a75032f53d7ed293728c33e93`
- HCU loss 行/参数 digest：`82b3c8cbf6608572cd359bf48c8596050cd133fbfc256295a556cdd75484ba9b`
- NV loss 行：`0bbb4383f3af682bb4819e6185ef73d278c1e419aa08fd139c5966ef254ef485`
- compare 摘要：`1e12bc4abceb191d8463108dcc2da45e273788014126a73c800741294e54d8da`
- 首差模块列表：`f47b170848a10cf781547bed43e0c9049ced7052fca9d24a6038914b8db9f6ab`
- 8 卡补测记录：`77e2bccf228234aa2e4c09dd05c4538455c6cdeb0da8cba58ba7c4bbde5cdd92`
- 8 卡 Compare 筛查摘要：`04453cda19090d609e065552768fbc3d59b4f3c348783e153970391c987409a0`
- 8 卡逐步数据：取 REAL-004 归档的 HCU、NV 运行记录中各自的 `k3_shared_w_*_8gpu` 段。
