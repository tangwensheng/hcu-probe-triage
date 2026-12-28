# Case6 · Router 的专家维度重排

[案例索引](../README.md) · **人工注入 / 阳性** · GLM-5.3-Flash 减层预训练 · 8 HCU · 前向 / MoE 路由

**检索现象：** 专家选择大变，但 gating 返回一致、每行概率和正常

## 从现象缩小范围

第 7 层 gating 返回正确，routing 入参的 294912 个位置符合专家维右移一列。1024 行的选择集合全部变化，共同指派仅 243/8192，概率行和仍为 2.5。

**揭晓与边界：** 从 gating 返回到 routing 调用之间重排了 logits 的最后一维，专家偏置和专家编号没有随行调整。本轮 fused=False。

## 最小验证与对照

对相邻两处的 logits 用 `python scripts/check_tensor.py routing_in.pt gate_out.pt --axes` 检查列映射。随后固定原偏置，以两组 logits 分别重算 sigmoid Top-8。选择矩阵全部命中，概率最大误差 4.77e−7。

仅移除再加回列移位，首步 loss 为 11.04013 → 11.19438 → 11.04013。撤销后八卡首个路由调用的已采张量与正常组一致。

**迁移限制：** 不要直接平移选择图，固定偏置可能改变入选集合。与 [REAL-001](../real/glm53-flash-router.md) 不同，这里路由函数收到的输入已经发生错位。

[相关方法](../../tensor.md) · 原始报告 SHA-256：`fb17ee42526cca0dee1128a42884426e5467de38124f0a9f35861f0432a4eb59`
