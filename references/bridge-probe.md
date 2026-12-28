# Bridge 原生 runner 预训练接入

先按[官方接入选择](official-integration.md)检查现有入口和与当前 Bridge 版本匹配的官方 Skill。下面的静态检查可辅助确认现状。只有确实缺少可用接入时才使用 --apply-copy，不能叠加到官方接入上。

先确认实际 launcher → run_recipe.py → recipe_runner.run_config → pretrain 调用链，运行环境中核对加载路径、hcuprobe 版本及 Callback 生命周期。原生补丁可能覆盖 runner，先在本轮独立副本应用已审核的原生补丁并核对重复启动行为。若启动脚本会反复打补丁冲突，先解决补丁顺序，避免反复修改入口。检查外部 sitecustomize、install、wrapper、命令行和自定义 callback，避免重复插入。只检查本次授权范围，盲测不得借此查看计算实现或比较源码差异。

从 Skill 根目录执行，BRIDGE 指直接包含 scripts/training/recipe_runner.py 的目录。若工程嵌套，不要选未加载的外层仓库。需要 Python 3.9+。

```bash
python scripts/bridge_probe.py "$BRIDGE"
```

- reuse_candidate 表示静态发现已有回调。优先复用，只传它实际支持的配置。无须再套一层 install 或应用补丁。检测没有覆盖外部注入、动态导入和启动器改写，runtime_verified 始终为 false。
- review_* 或找不到文件时，核对真实入口、已有回调和配置传递，不自动覆盖。其他框架、自定义训练循环、仅支持 --probe-config 的脚本分别按其公开接口接入。
- insert_candidate 表示匹配已知的直接 train_func 调用。确认 pretrain 支持 callbacks，训练上下文提供 model、optimizer，安装的 PrecisionDebugger 支持 start/stop/step。只在用户授权的独立完整副本中使用 --apply-copy，禁用共享文件、软链接或直接操作原仓。原仓与副本须平级或在互不包含的路径中。普通检查不写盘。

```bash
python scripts/bridge_probe.py "$BRIDGE" --apply-copy "$COPY" > "$RUN/insert.json"
python scripts/bridge_probe.py "$COPY"
unset HCU_BRIDGE_DUMP_CONFIG HCU_BRIDGE_MONITOR_CONFIG HCU_PROBE_CONFIG HCU_PROBE_MONITOR_CONFIG
# 先沿用 COPY 的原生训练命令跑无采集基线
export HCU_BRIDGE_DUMP_CONFIG="$RUN/probe.json"
# 再用新输出目录沿用同一训练命令
```

插入仅针对 pretrain，关闭时走原调用且不导入插件。只要 dump 就不要设置 monitor。需要 Monitor V2 时先确认公开接口兼容并传 HCU_BRIDGE_MONITOR_CONFIG，配置需显式 patch_optimizer_step=false，使用独立 output_dir。记录运行版本和 insert.json 的原始、修改后文件哈希及补丁哈希。重复执行会检测现有标记。检查各 worker 的环境变量、初始化次数、目标 rank/step 的非空 dump.json、实际调用序号和覆盖率，再对比开关插件前后的指标。插入成功不能替代实测。

确认任务已退出后，只有本轮返回 inserted 的副本才执行恢复。已有接入无需恢复源码，清掉配置环境变量即可。若文件被其他程序改写则拒绝覆盖，保留备份人工核对。

```bash
unset HCU_BRIDGE_DUMP_CONFIG HCU_BRIDGE_MONITOR_CONFIG
python scripts/bridge_probe.py "$BRIDGE" --apply-copy "$COPY" --restore
```

远端自动编排器不会隐式改仓。先在训练环境按上述流程做好接入，再把已验证的独立副本传给控制器。
