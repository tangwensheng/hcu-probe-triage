# REAL-004 · Kimi-K3：`--muon-fp32-matmul-prec medium` 让 Muon Newton-Schulz 走 bf16，NS 误差放大约 5 倍

[案例索引](../README.md) · 真实故障 · 训练更新 / 优化器 · **fp64 参考的 NS 微测试 + 源码路径 + step1 参数 Mean 差异**

把 `--muon-fp32-matmul-prec` 从 `high` 改成 `medium`，可复现一个 bf16 精度问题：emerging_optimizers 0.5.0 的
`newton_schulz()` 在 `torch.get_float32_matmul_precision() == "medium"` 时显式把归一化后的输入转成 bf16，
5 步 quintic NS（`@`/`addmm`）全程 bf16、每步结果舍入到 bf16，再转回 fp32。NS 输出相对 fp64 参考的 max rel 误差
从 high 的 ~0.2% 放大到 ~1%（两端一致）；两端 bf16 GEMM 累加顺序不同，medium 下 NS 输出在 HCU/NV 间 md5 全不同。
5 步训练 loss 的可见影响 ≤0.024%（同端 medium vs high），无 NaN；这不是平台 bug，是同配置对比应保持 `high` 的原因。

## 主证据：2026-12-28 至 29 日

前置 [REAL-002](k3-fused-ce-compile.md) `K3_DISABLE_CE_COMPILE=1`、[REAL-003](k3-weight-init-rng.md)
`K3_USE_CPU_INIT=1`。模型配置同 REAL-002（2 层 `KE+E`，TP4 CP2 EP8，seq 65536，hidden 7168，112 experts topk16，
seed 20261010，mock-data，bf16，Muon）。probe 公共脚本第 194 行改为
`--muon-fp32-matmul-prec ${K3_MUON_PREC:-high}`（默认 high；`train_kimik3_large_common.sh` 仍 `high`），
运行设 `K3_MUON_PREC=medium`。日志：`muon_fp32_matmul_prec ........................... medium` 与
`Using BF16 I/O kernels for Newton-Schulz iteration.`（high 运行 0 次）。

| 证据 | 实测（HCU / NV） | 为什么继续查这里 |
|---|---|---|
| NS 对 fp64 参考（1024×1024 fp32，quintic 5 步，`scripts/check_ns_precision.py`） | HCU high max_rel 0.0024 / **medium 0.0114**；NV high 0.0014 / **medium 0.0082**；medium 输出 md5 `625ed50862c2` vs `480391a087af`（high `bdc42c10cffb` vs `6314f3e452c3`） | medium 误差是 high 的 4.8 倍；两端 medium 输出不同 |
| NS 逐 step（medium bf16） | HCU md5 `98cdd40fff7e`→…→`39c0bdb143ad`，sum −2.0381/−7.4861/−8.9511/−14.8163/−11.2643；NV `9918603b7668`→…→`02af88a6898b`，sum −2.0380/−7.4866/−8.9436/−14.8066/−11.2770 | 第 0 步（`A = X @ X.mT`）起两端就不同 |
| 8 个真实权重形状（9216×7168、6144×3584、3584×3072、3072×7168、7168×1536、4608×1536、6144×512、128×7168） | med_rel 0.0098–0.0146（HCU）/ 0.0098–0.0135（NV）；high_rel 0.0015–0.0060；medium md5 两端全不同，sum 差 ~0.3%（high ~0.02%） | 所有 Muon 矩阵形状都受影响，非特定形状 |
| bf16 GEMM 本身 | `[1, 1e-3×1023]` bf16 点积两端都 2.015625（fp32 累加）；K=8192 bf16 vs fp64 mean 0.1015（HCU）/ 0.1623（NV）；7168×9216 `X@X.T` rel 0.0033/0.0034 | 两端都是正常 fp32 累加，差异是累加顺序/分块的逐位舍入 |
| 8 卡 64k 5 步 loss（`K3_DISABLE_CE_COMPILE=1 K3_USE_CPU_INIT=1`） | HCU high 13.45363→9.857338，med 13.45362→9.859295；NV high 13.45344→9.859489，med 13.45344→9.859007；grad norm 四组一致 | 同端 medium vs high ≤0.024%（HCU 略升、NV 略降）；跨端 medium ≤0.014%，小于 high 跨端 0.02%–0.04% |
| 4 卡 16k 代理 5 步 | HCU high 10.00166 vs med 10.00348（+0.018%）；NV high 10.00896 vs med 10.00870（−0.003%） | 与 8 卡一致 |
| step0/step1 参数指纹（dtype/shape/Max/Min MD5，1552 条） | step0 四组都 `7be32b7f…`；step1 HCU med = HCU high = `f4b3ed8a…`；NV med `e569466e…` vs high `11eff5bb…`；跨端 step1 medium/high 都 80/1552 不同（64 `pseudo_query` + 16 `A_log`，1 ulp） | lr=1e-5 时 1 步更新量 < bf16 ulp，Max/Min 指纹看不到 medium 差异 |
| step1 Max/Min/Mean/Norm 比较 | 排除 pseudo_query 后 medium 144 / high 112 个参数不同；medium 多出的 32 个全是 Mean 差异：`experts.linear_fc1` 16 个 `weight6`、`shared_experts.linear_fc2` 16 个 `weight`；bf16 权重 Max/Min/Norm 相同 | medium 的 bf16 NS 差异最先体现在这几组大权重 |
| 官方 compare + skill 视图（step1 rank0，HCU vs NV） | med8_s1 与 high8_s1 几乎一致：screen pass 40325/40425、error 3096/2996；modules review 都是 4 条（`layers.0...f_a_proj.TELinear.backward.0/1/2`、`f_b_proj...backward.2`）；plan selected 都是 `layers.3...TopKRouter.forward.0`（gain 0.0013pp） | 标准 L0 compare 区分不出 medium/high：bf16 NS 差异被前向/反向跨端 bf16 舍入差掩盖 |

机制：
- `megatron/core/optimizer/layer_sharded_muon.py:873/886`、`emerging_optimizers.py:610/831` 用
  `eo_utils.fp32_matmul_precision(self.fp32_matmul_prec)` 包住 NS；emerging_optimizers 0.5.0
  `muon_utils.py:265-285` 在 `torch.get_float32_matmul_precision() == "medium"` 时
  `X = X.to(torch.bfloat16)` → 5 步 `newton_schulz_step`（`A = X @ X.mT`、`B = addmm(A, A, A, alpha=c, beta=b)`、
  `X = addmm(X, B, X, alpha=1.0, beta=a)`，均 bf16，结果每步舍入 bf16）→ `X.to(torch.float32)`。
- `torch.set_float32_matmul_precision` 本身两端 high 与 medium 结果相同（HCU high/medium maxdiff vs highest 都 0.2617，
  NV 都 0.0988）；差异完全来自显式 bf16 分支。`--muon-use-syrk` 默认 False，未走 Triton SYRK。
- Megatron `docs/developer/tensor-parallel-muon.md` 写明 medium 会把 NS 输入转 BF16，诊断更新精度用 highest。
- 正交性：1024×1024 `mean|sv−1|` fp64ref 0.04337 / high 0.04346 / medium 0.04352，`||YᵀY−I||_F/√n` 0.17011/0.17030/0.17016
  （两端一致）——NS 收敛几乎不受影响，误差是元素级 ~1%。

## 结论与建议

- 非平台 bug；medium 是有意的 bf16 NS 路径（约 1% NS 误差 + 两端 Muon 更新的 bf16 GEMM 舍入差）。
- HCU/NV 同配置对比保持原脚本 `--muon-fp32-matmul-prec high`；诊断更新精度用 `highest`。
- 标准 L0 statistics compare 在 step 0/1 区分不出 medium/high，定位靠 fp64 参考的 NS 微测试、step1 参数 Mean 差异与源码。
- 未验证：更长时间（>5 步）的累积效应；`--muon-use-syrk` Triton SYRK 路径（默认关）。

## 用自己的数据复核

在 Skill 根目录执行。脚本用同一份固定输入跑 fp64 参考 / fp32(high) / bf16(medium，镜像 emerging_optimizers
medium 分支) 三种 NS，输出对 fp64 参考的 max/mean 误差、输出 md5 和逐 step md5；若装有 emerging_optimizers
会额外跑其 `newton_schulz` 的 high/medium 对照。

```bash
python scripts/check_ns_precision.py --shape 1024x1024 --device cuda
python scripts/check_ns_precision.py --shape 64x64 --device cpu      # 无 GPU 时的冒烟检查
```

若目标训练里出现"前向/反向统计与另一端一致、loss 只在第一次优化器更新后才分开"或"换优化器精度开关后 loss 曲线变化"，
先查优化器内部精度开关：Muon 的 `--muon-fp32-matmul-prec`（medium→bf16 NS、high→fp32/TF32、highest→fp32），
以及日志里是否出现 `Using BF16 I/O kernels for Newton-Schulz iteration.`；再用 fp64 参考微测试量化 NS 误差。
`tests/test_triage_ns_precision.py` 覆盖脚本的 fp64 参考、bf16 误差大于 fp32、非方阵转置和 CLI 行为。

原档 SHA-256（仅供持有者校验）：

- 排查文档：`docs/k3_muon_medium_bf16.md` — `89e48130b914ca5dd836b5b99040a668fbc4262ef14f0ccd9979a4cf74b2e2a1`
- HCU 运行与微测试输出：`result/k3_muon_bf16_20261228/hcu_runs_and_micro.txt` — `4d305d9203401e7ec0922629477ed88dca78876450e1528a0d21ffadddfdc06e`
- NV 运行与微测试输出：`result/k3_muon_bf16_20261228/nv_runs_and_micro.txt` — `2690bd1f78d5f7d48d76f26802a3f22341704c82081c608ee6473873a65d471e`
- skill 视图：`med8_s1_screen.json` `46c8d467671fd121a3c565367c7e4319afb8195fb47a2c8447c98f568c909380`、
  `med8_s1_plan.json` `78b82f442a5129fbb0f0fc66cf5d6f487321cd08aa0c58e680636e6ba01f50be`、
  `high8_s1_screen.json` `05a46f94409a3a9dc6274fbc5d07729262ce38e2344fdebe6a250c01a68d9b50`、
  `high8_s1_plan.json` `ac9958330798c094297711022d1bb1bd9f56b500303c697ed469572cfb97e8b4`
- compare CSV（HCU 侧）：med8_s1 `2f493d3c41e3718ec50b74b563bfe4c576bfc2cf5989aa9b9183106829cd4a01`、
  high8_s1 `6685949c9a828699600eb58b35bc1e0961ab2573ebc2fcb19a47299018e6c00a`
