# Case2 · Embedding 隐藏通道错位

[案例索引](../README.md) · **人工注入 / 阳性** · GLM-5.3-Flash 减层预训练 · 8 HCU · 前向 / Embedding

**检索现象：** 第 0 层输出异常，投影输入已经不同，范数难区分

## 从现象缩小范围

正常和异常首步 loss 分别为 11.19438 与 13.39047。L0 先看到 HyperConnection 输出不同，继续向上查融合投影输入、四路展开和嵌入，缩到词表查找返回后、Dropout 调用前。

**揭晓与边界：** 最后一维循环右移一位，改变了隐藏通道与后续权重的对应关系。rank 0 有 523824/524288 个元素不同。

## 最小验证与对照

保留 token 顺序，比较查表结果与 Dropout 实参。`python scripts/check_tensor.py target.pt golden.pt --axes` 检查候选轴。本例右移可逐字节复现；对输出通道 0 求和反传，命中的权重梯度列从 0 变为 4095。

仅撤销移位后梯度列回到 0，两步主指标恢复；8 rank 各 32 个采集事件匹配。

**迁移限制：** 部分采集轮首步 grad norm 波动 0.010。不能由两个 batch 推断全程一致。先区分 token 维与隐藏维，不能用相同范数排除置换。

[相关方法](../../boundaries.md) · 原始报告 SHA-256：`d6250d01657aae4afc73fecf2aa6e9354ed22096dd9b98f8e15ab6b9c24512aa`
