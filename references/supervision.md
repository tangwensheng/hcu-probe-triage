# 监督目标与损失

## 从哪条路径开始

对齐同一逻辑样本、step、微批、并行坐标和调用。分别记录特征路径与监督信号，二者可能在损失处才汇合。对离散数据先核对 shape、dtype、连续字节摘要和必要的原值。极值、直方图或范数都不能证明顺序一致。

1. 在第一次外层调用前注册 pre-hook，确认入口先于子模块执行、实际调用次数符合调度、初态采于第一次更新之前。遇到负 step、漏采或同一目录多个调用，先核实真实顺序，不能直接修正编号后充当初态。指纹应在边界当场计算，延后保存时要克隆，防止原地修改。保留关闭采集、仅辅助 Hook、开启插件的影响记录。
2. 取批返回 → 分片/模板/packing → 模型入口 → 损失入口。按字段比对 tokens、labels、position IDs、有效位、loss mask、attention mask 和段边界。原始 batch 相同且模型 labels 不同，沿取批到 forward 参数组装补点。模型接收相同、损失入口不同，查模型内布局、切片及 shift。先确认上游是否已经构造下一 token 目标。
3. 用首步 logits、实际生效目标和逐 token loss 分流。logits 已异则沿[前向边界](boundaries.md)追溯。logits 同而标签异则用同一行 logits 分别代入两个目标。都同而逐 token loss 异，核对词表分片、精度、平滑与忽略规则。逐 token loss 同但日志不同，核对 mask、有效 token 数、加权分母、跨 rank 归约及日志窗口。多项损失拆开验证。

## 可执行检查

在 Skill 根目录运行，目标版本在前。文件名按实际记录替换，使用可信 CPU 可读的单张量 pt。

```bash
python scripts/trace_events.py trial reference --flat --ranks 8 --require-first batch.kw.input_ids
python scripts/check_sequence.py trial/0.ce.labels.pt reference/0.ce.labels.pt --axis -1 --masks trial/0.batch.kw.loss_mask.pt reference/0.batch.kw.loss_mask.pt
```

trace_events 的平铺格式见[有序记录](boundaries.md)。check_sequence 支持整型及布尔 labels、token ID、位置或掩码。仅在真实忽略规则对应时传 --ignore-index。可选 --masks 仅接收与标签布局相同的二值 loss mask。脚本分别报告首差坐标、所有差异、有效性改变及双方共同有效位置的差异。没有提供 mask 或 ignore 时按全部位置统计，不能据此断言训练都用了这些位置。浮点权重掩码需另比实际权重。

逐行比较值与计数，按序列轴寻找所有行共同成立的循环映射。只有唯一候选且全张量逐项相等才给 exact_right_shift_mod_length。周期重复可能有多个候选，不能选第一个。无候选时继续查截断、非循环移位、padding、模板或样本重排。检查首尾 token 和段边界，切勿拼平两条样本。打包样本需依据实际段偏移单独核对，整行关系不能证明跨段移动合法。用另一个 batch 验证推断，不要将验证性逆变换写进数据集。

## 因果复核与验收

未加权、无平滑的普通交叉熵，在完整词表同一位置用 FP64 计算 logsumexp(z) − z[y]。排除忽略位置，确认类别索引与词表范围。TP 分片需先还原完整词表或执行等价分布式计算。分别与对应的原始逐 token loss 比较。单个 token 的变化方向与整批均值可以不同。采到的 logits 若仅是片段且词表不全，不做此重放。

盲测先写预测，再在授权副本改一个变量，恢复后同配置复跑，有条件再切回原异常版本。分别报告无采集主指标、前向及监督信号、反向、优化器和未观测状态。若仅余反向摘要差异，固定同样 Hook 重跑同端，按实际反传顺序补抓首个差异梯度、上游梯度及对应输入，量化误差与重复性再定性。没有真实梯度不能声称可忽略。
