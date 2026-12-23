# 原始张量与路由核查

## 选择同一对文件

从 compare CSV 的 Data_name 找到两端 dump_tensor_data 下的对应文件。核对来源、模型权重、实际输入、step、microbatch、并行坐标、调用序号、重计算阶段、方向、布局和 token 顺序。只处理可信的单一稠密实数或布尔张量。用支持 weights_only=True 的 PyTorch 在 CPU 上运行，浮点中间量会转成 FP64，大张量先检查主机内存。脚本补充已有 compare，按需检查少数边界。

在项目根目录执行，先把 H 和 N 指向同一次对照中各自的 dump_tensor_data 目录，按实际文件名修改 M。安装版也可把 S 指向 Skill 的 scripts 目录。

```bash
S=scripts
M=Module.0.module.module.language_model.decoder.layers.7.inner_layer.mlp.router.TopKRouter.forward.0
python "$S/check_tensor.py" "$H/$M.input.0.pt" "$N/$M.input.0.pt"
python "$S/check_tensor.py" "$H/$M.output.0.pt" "$N/$M.output.0.pt"
python "$S/check_tensor.py" "$H/$M.output.1.pt" "$N/$M.output.1.pt" --router-top-k 8
```

- 第一份是待测，第二份是标杆。记录哈希。bitwise_equal 对比同 dtype 的逻辑连续字节，unequal 计算数值不等元素。非有限值先处理溢出。整数仅看一致性。浮点看最大绝对差、标杆非零位置最大相对差、标杆为零的差异数、欧氏距离、余弦和最大差元素的展平下标。零范数时余弦为空。返回 0 表示计算完成，不能作为精度通过判据。
- 只有确认布尔二维矩阵的行是有效 token、列是同序全局专家时才解释为路由。changed_tokens 是至少换过一个专家的行数。assignment_overlap 是交集总数除以行数乘 K 的积，不衡量专家次序。examples 给出双方独有的专家列。若有 padding、丢弃或无效行，先核对两端有效掩码并对齐有效行，禁止直接把全表行数解读为真实 token 数。任一行不满足 K 时保留观测、返回 2 并省略固定 K 重合率。形状或 dtype 不同直接停止。
- 若输入已经偏离，检查上游首次变化，保留同输入复现实验。共同命中的专家概率差和换专家造成的零值差应分开解释。没有原始数据时不能从总体欧氏距离推出具体 token 或专家编号。

## 从源码选择开关

在每台训练机用实际导入的 Megatron-LM 路径运行。以下是本机只读样例。

```bash
LM=Megatron-bridge-das/3rdparty/Megatron-Bridge/3rdparty/Megatron-LM
python "$S/trace_router.py" "$LM/megatron/core/transformer/moe"
```

脚本使用 Python 3.9+ 标准库。核对文件哈希、router_sites 的 defined_at、expression、line 及 fused_returns。支持直接传参和同一顺序代码块的单次局部赋值，包括主开关与 TE 能力条件的逻辑与。保留条件供核实，不能据此认定已执行融合。aux_inherits_main_at 给出相邻 transformer_config.py 中辅助开关随主开关赋值的位置，空数组仍须查实际 YAML。跨分支、别名、动态补丁和其他实现需手查。manual_review 返回 2。静态命中仍需检查运行时导入路径、实际配置、路由类型、TE 版本、是否启用辅助 loss 和容量限制。

## 运行配置审计

使用 PyYAML 和同一 HCU 端的实际运行配置。以下 S 指向 Skill 的 scripts 目录。首条只预览参数，第二条验证实际 B，第三条核对恢复组。

```bash
python "$S/router_config.py" "$A_YAML"
python "$S/router_config.py" "$A_YAML" "$B_YAML"
python "$S/router_config.py" "$A_YAML" "$B_YAML" "$RESTORED_YAML"
```

仅支持 model 或 model.transformer 下的显式布尔字段。主开关必须从 true 开始，辅助开关保持 A 实际值，可能为 false。字段缺失、null 或配置不符时停止自动规划，核查版本。审计忽略 logger.save_config_filepath 与 logger.tensorboard_dir，其他变化一律列出复核。config_only_matched 只证明配置检查通过。固定值使用 [A/B/A 计划](remote.md)。

1. 固定 NV 标杆。HCU 用同一初态分别跑 A 原配置、B 仅关闭 model.moe_router_fusion、A 恢复原值。仅当原配置启用、入口接受覆盖并且运行配置确认生效时执行。各组重复，记录插件关闭与开启无扰动的波动范围。
2. 核验相同 logits、expert_bias、mask、K、分组、打分、精度及 replay 状态。在同一平台对同一份输入分别执行融合和普通实现，先比丢弃前 routing_map 和概率，再比实际派发、辅助 loss 和梯度。存在并列分数时检查 K 与 K+1 边界及选取规则。
3. 若只有 loss 恢复，保留路径级结论。主路由输出一致时单查辅助分支、容量裁剪和反向。若前向已不同，保留首个变化行及其选中专家供独立复现。用原配置恢复异常、修复后通过同输入回归来验证判断。

## 相邻行重复与独立复现

对有效的固定 K 矩阵，check_tensor 的 row_pattern 统计从 0 编号的奇偶行变化和两端分别重复的相邻行对数，末尾单行不计入配对。相同 token 或相同打分也可能自然重复，须用同输入参考值验证。

```bash
python "$S/repro_router.py" --cpu-reference
python "$S/repro_router.py" --rows 128 --experts 288 --k 8 --seed 1234
```

第二条仅在已授权空闲加速卡上执行，使用当前可见默认设备。只覆盖 FP32、单组、sigmoid、expert bias、缩放 2.5 的稠密布尔路由集合。无模型、数据集和插件依赖。CPU 模式仅自检。按 0、1、2 行循环移动相同 logits，看异常跟随位置还是样本，after_undo_vs_initial 为逆移位后相对首次融合输出的变化行数。检查 boundary_ties 和 strict_score_violations，区分截断边界并列与漏选高分专家。返回 2 表示需复核，返回 0 仅代表该样例未见路由集合差异。概率、反向与训练恢复需另验。

## 融合 API 的 L1 覆盖验证

先查当前安装版本的真实调用链，确认所用扩展模块及函数名。GLM-5.3-Flash 的回归样例使用 PyTorch Probe 26.2.0+hcu.0.2.0 和 TE 2.17.1。在独立小进程只包围路由函数，使用 L1 tensor、step 0、rank 0、forward、空 scope 和 list。默认融合路径 0 条、非融合 15 条，不能据此判无异常。初始化 PrecisionDebugger 后、start 前注册实际扩展入口。

```python
import transformer_engine_torch as tex
debugger.register_custom_api(tex, "fused_topk_with_score_function_fwd", "TE")
```

本例注册后采到 1 个 API。以真实参数签名和 dump 为准，核对 logits、bias 以及概率和路由集合。若默认已有覆盖不要重复注册。若版本不同、别名已绑定或接口不存在，先小样本验证。保存原生采集和无采集对照，退出临时进程撤销注册。独立复现只能证明接口级差异，不能代替完整训练回归。
