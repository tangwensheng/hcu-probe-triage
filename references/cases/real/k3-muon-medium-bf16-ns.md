# REAL-004 · Kimi-K3：首步 Muon 更新异常，第二步梯度范数 NaN

[案例索引](../README.md) · 真实故障 · 优化器更新 → 下一步前向 → 反向 · 2026-12-30 复测

**结论限于目标镜像及已测调用。** 在第 0 层 KDA 输入投影的逐头 Newton–Schulz（NS）迭代中，特定 BF16 批量矩阵运算的两个乘数起始地址相同，结果错误但仍有限。错误经迭代放大后写入权重，第二步才出现梯度 NaN。证据未区分 PyTorch、底层库和设备内核的责任。旧镜像的精度实验保留在文末，不能用它排除本次问题。

## 运行分组与可比性

- 目标 HCU BW 镜像 `megatron0192-ci:811-torch213-te219-test`，ID 前缀 `13c60cea344e`；PyTorch 2.13.0。NV A800 为 2.14.0a0。Megatron-Core 0.21.0、Emerging Optimizers 0.5.0、Probe 26.2.0+hcu.0.2.0（分发包不同）。8 卡，序列 65536，TP4 CP2 EP8 PP1，GBS16 MBS1，BF16，mock，seed 20261010，5 步。
- 沿用 [REAL-002](k3-fused-ce-compile.md) 的 CE eager 和 [REAL-003](k3-weight-init-rng.md) 的 CPU 初始化。跨端实际输入 2560/2560 份指纹一致，初始参数只对齐 808/824 份，A_log、dt_bias 共 16 份不同。跨端曲线只描述现象。HCU 回退与最小干预组 824 份初始参数、2560 份输入、并行坐标、学习率及累计样本对齐，优先做同端因果验证。

## 1. 第一轮 Probe 之前就能缩小时间范围

| 关 Probe | 首步 loss / grad norm | 第二步 loss / grad norm |
|---|---|---|
| HCU medium，base01 | 13.45363 / 8.295 | 13.41818 / NaN |
| NV medium，base02 | 13.45344 / 8.295 | 12.90479 / 8.342 |

首步打印接近，不能证明梯度逐元素一致。第二步前向已偏，先怀疑首步梯度生成至更新写回。竞争解释包括第二批输入不同、首步某个局部梯度已错、第二步独立反向或归约异常。第 3–5 步缺 loss 字段，不能报成 loss NaN。退出码、跳步和 NaN 计数均为 0，不能代替逐步核验。

## 2. 为什么试 highest，为什么不能到这里就停

1. 原始 medium 的 L0 statistics：rank 0、4，step 0、1（训练第 1、2 步），全部微批。首步 overflow_check 无命中；第二步 rank 0 的 KimiDeltaAttention.backward.0 输入有限、输出 NaN，rank 4 的 Q/K 归一化反向也有异常，部分实参达 10²¹–10²³。反向可能读到了异常前向保存值。关 Probe 仍复现。
2. 当时已有优化器精度排查经验。日志出现 `Using BF16 I/O kernels for Newton-Schulz iteration.`，现场 Megatron 的 `core/optimizer/emerging_optimizers.py:610,831` 把精度参数传入 NS；`training/arguments.py:3598–3603` 明示 highest 保留完整 FP32。确认实际参数后，预先写下预测：若该路径相关，首步边界应接近，第二步异常应消失；否则回查更新前梯度、其他状态、反向和归约。
3. 同端保持 L0 不变，仅把 `--muon-fp32-matmul-prec medium` 改为 `highest`（不是 high）。high01 正常后才做 medium / highest Compare。**选择开关依据是日志、代码和可证伪的假设；Compare 用来验证，不会凭空推荐参数。**

### 两次读取之间，谁写了权重？

HCU l001 对 high01，step 1、rank 0、首个 `self_attention.in_proj` 前向调用。取 max(abs(Min), abs(Max))。下列编号与 boundary.csv 的 record 和 Skill 的原表行号一致，表头算第 1 行，内嵌换行不另计。

| 记录 | 端口 | medium | highest | 判断 |
|---:|---|---:|---:|---|
| 15 | 输入 | 5.53125 | 5.53125 | 输入统计接近，不能认定位级相同 |
| 16 | 权重 | 5.246 × 10¹⁹ | 0.11426 | 读取时已异常，Result=pass，NormRelativeErr=inf |
| 17 | 输出 | 9.334 × 10²¹ | 9.5625 | 传播至前向，暂缓追下游反向 |

step 0 权重峰值均为 0.11426。rank 4 也有同样放大。先查首步 optimizer.step；范数溢出不等于原元素已非有限。换档覆盖多个计算，不能据此把问题定为 BF16 舍入。

## 3. 先分项替换，再用精确答案验证

在相同合成输入上逐项以逐头计算替代批量运算。HCU 原输出峰值 4.685×10²¹；只换 G=WWᵀ 仍为 6.161×10²¹，只换末项 W′=aW+PW 仍为 5.866×10²¹；只换 P=bG+cG² 恢复到 0.066895，和 NV 同量级。该项调用 `torch.baddbmm(G, G, G, alpha=c, beta=b)`。第一个 G 是加数，后两个是乘数。

令 G 为两份 128 阶单位矩阵，−3I+2I² 必须逐元素等于 −I。原调用 → 只把第三个参数换为 G.clone() → 恢复原调用，HCU 错误元素数 378 → 0 → 384，NV 均为 0。扩展实验中，不同对象同起始地址仍错，同存储不同偏移正常。HCU 同址 18/18 次错、异址 0/12，NV 0/30。并非所有形状均复现。错误数可能变化，判据是与精确答案是否一致。

在 Skill 根目录、选定的可用设备上复核。以下程序是根据案例提炼的回归工具，包含额外的 view 与 offset 对照，次数和顺序与历史实验分开统计。

~~~bash
python scripts/repro_baddbmm.py --device cuda --batch 2 --size 128 --repeats 3
python scripts/repro_baddbmm.py --device cuda --batch 72 --size 128 --repeats 3
~~~

所有条件 different=0 才通过；若异址也错，不能归纳成同址特有。CPU 仅可冒烟验证。闭式测试通过也不能排除其他布局、系数或训练环境问题。

## 4. 单卡算错如何联系到训练

通过 Megatron 的 tensor_metric_observer 在首步更新前进入 Probe，使用公开接口 `debugger.register_custom_api(TensorParallelMuon, "_orthogonalize_split_qkv", "Muon")`，结束后 stop 并 restore_custom_api。先核对当前版本的实际函数和注册结果。仅写 JSON 不能注册 API；每组换新目录。

~~~json
{
  "task": "tensor", "level": "L1", "rank": [0], "step": [0],
  "async_dump": false, "extra_info": true, "dump_path": "./fresh_muon_step0",
  "tensor": {"scope": [], "list": ["_orthogonalize_split_qkv"], "data_mode": ["all"]}
}
~~~

- **对照变了**：opt01 和 alias01 都是 HCU medium；后者只让目标 BF16、[72,128,128]、三实参同一对象的 baddbmm 右乘数使用独立副本，保持数值、系数和步幅。仅用于实验，不全局改所有调用。
- 官方 API 表含 2 个可配对张量端口，直接用 screen.json 和原张量核验。rank 0、step 0，input.1 为 FP32 [9216,7168]，66,060,288 个元素逐位相同。output.0 全部不同，峰值 3.778×10²⁵ 对 5.746，余弦 −0.04510。错误输出仍全部有限。opt01 在第二步触发 TorchDynamo 重编译错误，alias01 只跑一步，均不作五步验收。
- 单卡按真实 72 组、每组 128 行重放。两次只分离右乘数，都与训练修正版的输出逐位相同；原调用放大程度不稳定。每次用当轮实参独立算 FP64 参考，同址一次回放的相对 L2 从 0.00660 升至 1.988，分离后每轮均低于 0.0017。后续迭代已不是同一份输入。

## 5. 关 Probe 回到原规模

| 组别 | 第二步梯度范数 | 第五步 loss |
|---|---:|---:|
| off02，medium | NaN | 未打印 |
| high02，highest | 8.343 | 9.859898 |
| off03，恢复 medium | NaN | 未打印 |
| aliasfull，medium 仅分离右乘数 | 8.343 | 9.859329 |
| NV base02，medium | 8.342 | 9.859121 |

只计 aliasfull 的命中：rank 0–3 每步各 5 次，五步 100 次；rank 4–7 为 0。另 20 次来自 alias01。比较 off03 和 aliasfull，第一次更新后只有第 0 层 in_proj.weight 的 8 份指纹不同。最高精度和单处干预相对 NV 的五步最大 loss 绝对差为 0.00150、0.00183。可临时使用经验证的 highest；性能、长期收敛和底层责任未定。升级后在原始 medium 下依次验证精确答案、真实输入重放及完整训练。

12 月 30 日证据 SHA-256（仅供原档持有者核验）：

- 逐步记录 steps.csv：`1ad5398ed8a64e849d2a10f41d958d6fdbc97097bd32018b72bcd3655d689281`
- L0 关键行 boundary.csv：`631506bf3e6e87753d5ccbbf83805325a91f92140ac2281804254fb1980fa3df`
- 分项替换 substitution.csv：`2e154feba7ae49c9e7f624663a51cf9f3574f4c625ebe933e7df70e077e89633`
- 地址对照 views01.csv：`03b72e34d145b57f2096b4fc025b24a2d88413cbb66cf3fe4b09917f0a4d8d4a`
- L1 官方表：`03e63ebcdde2dd7521e7308f4bf4bb20e241f29bd79bf4974812192602458bcf`
- 张量与回放 proof.json：`f9fec605399684c2fc41abaadde10608c4d284f40975cb83b311b8c983a89711`
- 干预记录 hits.csv：`5854c52e6321b8c9d8d09bca4ff5f4d99f30fa6da951183f1b9ba70704bf7a67`

## 历史对照：12 月 28–29 日，非目标镜像

前一批在另一镜像上测的是 high / medium 换档。四组 8 卡五步 loss 均有限，HCU 同端换档最大相对变化 0.02346%，NV 0.00489%；medium 跨端最大 0.01383%。1024 方阵五轮 NS 对 FP64 参考的峰值归一化误差，HCU 0.2402% → 1.1436%，NV 0.1406% → 0.8151%。这不是逐元素最大相对误差，更不是损失阈值。

当时 L0 跨端表的首选候选在两档相似。比较 step 1 的 Mean 等统计，去掉 pseudo_query 后，medium 相对 high 新增 32 条差异记录，来自两个位置各重复 16 次。小更新可能不改变极值。用 `python scripts/check_ns_precision.py --shape 1024x1024 --device cuda` 复核二维精度差异；它没有复现逐头三维同址调用。旧数据不能证明新镜像正常，也不能从摘要和哈希差异断言底层机制。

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
