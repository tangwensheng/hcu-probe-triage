# 从统计 CSV 生成采集计划

适用于 hcuprobe 的 PyTorch L0 或 mix 统计 CSV。只需 Python 标准库。它读取已存在的结果表，生成配置供人或 Agent 复核，不提交训练。Tensor、MD5、纯 L1、反向及其他格式改用对应工具。

## 复跑本项目示例

从项目根目录执行。路径和名称是本例的观测值。其他项目按自己的表和服务器目录替换。预览时去掉 --out 和 --dump-root 两项。每次输出需使用新目录。

```bash
P=scripts/plan_capture.py
A=result/单节点glm/re13_无精度问题
B=result/单节点glm/te17_精度问题复现
python "$P" "$B/compare_result_glm53_te17.csv" \
  --baseline "$A/compare_result_glm53.csv" \
  --out result/triage_v02/l0 --dump-root /tmp/glm53_triage_v02/moe

python "$P" "$B/compare_result_mix_module.csv" \
  --inside Module.0.module.module.language_model.decoder.layers.7.inner_layer.mlp.MoELayer.forward.0 \
  --out result/triage_v02/mix --dump-root /tmp/glm53_triage_v02/router
```

第一个命令比较 512 长度两组结果，推荐 mix。第二个命令用已有的 128 长度实验独立筛查，默认生成 L0 tensor。传 --inside 前核对本轮实际展开的模块。脚本从完整调用名剥离类名及方向和序号，以对象路径前缀筛子模块。共享模块、重计算和嵌套重复调用可能让路径与真实调用树不符。核对 construct.json 或调用栈后再执行。出现歧义时手工限定边界。

## 指标

- 默认 --call 0，按同名 Module 前向调用配对浮点 input.0、output.0，要求每个槽两端形状和 dtype 相同。只使用有效非负范数，排除零标杆、重复槽和 error。API、权重、辅助输出、标量和错配行不参与排名。用 screen_compare.py 另看漏掉的输出、离散路由和非有限值。
- 每个槽的差异百分比为 100 × |待测范数 − 标杆范数| / 标杆范数。gain_pp 为输出差减输入差，单位为百分点。带正常组时要求同名同形同类型，score_pp 为 gain_pp 减去正常组正向增长部分。仅保留严格高于 --min-pp 的候选，默认 0 供探索，显示前十。没有重复运行数据时不能从该分数推导容差。
- 该指标会漏掉等范数重排、方向变化和非主输出异常，也可能因标杆接近零产生高分。人工核对原表的输入输出绝对值、层间变化及未配对项。核实基线使用相同配置、实际输入、标杆、并行坐标。CSV 自身无法保证这些条件。

## 极值和均值补充筛查

统计表包含双端 max、min、mean 时，取三者绝对差的最大值，除以标杆三项的最大绝对值并换算百分比。用相同的输出减输入和对照扣减方式得到 moment_candidates。优先保留传统范数排名，范数无候选时才使用第二种排名，见 ranking_metric。两种排序冲突时检查各自上游与原始张量。全零标杆、缺字段、同分或无完整配对时复核。重排能同时保持范数和全部统计量，此时用[有序张量诊断](general.md)，不能据统计相等排除问题。

## 输出和下一步

- --rank 0 --step 0 为默认的下一轮采集范围，按真实复现窗口替换。多卡示例为 --rank 0 1 2 3 4 5 6 7。它们不筛选源 CSV。--capture tensor 可直接核对模块张量，--capture mix 可继续展开。
- 成功时标准输出包含推荐模块和每个槽的来源记录。指定输出目录时写入 plan.json、target.json、golden.json。后两份仅输出路径不同。训练机使用各自可写的新目录。将配置交给已有的 Bridge 回调或相应框架入口。模板 rank 和 step 不改变训练长度。撤销时恢复原配置路径、训练参数和环境变量。
- 返回码 0 表示有候选，2 表示需要复核或参数错误，1 表示文件或格式错误。没有候选、最高分并列、主槽范数非有限时只写计划，不生成配置。查看 status、row_counts、example_records 和 excluded_baseline_pairs，优先解决数据覆盖或溢出问题。
- 训练后查两端 dump.json 实际命中的名称和次数。mix 需看到可解释的内部调用，tensor 需保留原始文件并验证 Data_name 等列。若下一轮仍推荐同一处且没有新增证据，停止重复采集，转向同输入复现或共同可见边界。
