# DeepSeek V4.1 Flash 32k 双机场景的 4.3.8 实测配置

## 同事复现入口

[最新实测配置、复测顺序和候选补丁](SJ910_REPRO_AND_NEXT.md)列出两场景的角色、所需资产、启动与计分步骤，以及两项待设备验证的优化。

## 2026-11-30 的十六卡 1P1D 对照

A 使用四行 Indexer 加共享专家 SwiGLU/QDQ，B 复用 D2/q6。完整 A 的 F/R 和 B 的 F，实际长度、逐请求分布与维护中断见本次报告。 [正式报告](SJ910_GUIDE_RESULTS_20261130.md) · [A 的源码、构建与运行](SJ910_REPLAY_20261130.md)

## 2026-12-01 SJ1/SJ4 结果

[2026-12-01 SJ1/SJ4 的 A/B 独立指南复验](SJ14_GUIDE_RESULTS_20261201.md)包含原始统计口径、逐条匿名样本和两侧候选取舍。

## 新一对八卡主机的指南实测

| 场景 | 指南负载 | 完整 F 未舍入均值 | 距严格线 |
| --- | --- | --- | --- |
| A | 32000/1，C1，4 暖＋128 条，rate inf，暖机后 flush | TTFT 1228.8004756710507 ms | +128.80047567105066 ms |
| B | 32000/1000，最大并发 48，1 暖＋480 条，rate 2.8 | TPOT 23.5089074719968 ms/token | +3.5089074719967996 ms/token |

两项均为 4.3.8、P8＋D8 的独立 F。A 使用同一稀疏索引 P ELF 的 Gate 权重缓存配置，B 使用逐点 mHC 和 q6 线性输出投影 D。B 客户端峰值为 48，实际 D 同时生成峰值为 2，按原客户端单列暖机。两项均未过严格线。A 在本机对的上一个完整 F 为 1229.9481738755276 ms。两轮原输入、正文散列和 native token 一致，缓存组本轮均值下降约 1.15 ms，暖后最小空闲显存下降 401 MiB，独立同配置重复证据仍缺。

[A 的逐条匿名数据](prefill_gate_cache_guide_f_samples.json) · [B 的逐条匿名数据](decode_migrated_guide_f_samples.json)

## 上一对主机的指南参考

| 场景 | 指南负载 | 实测 F 均值 | 距严格目标 |
| --- | --- | --- | --- |
| A | 32000/1，最大并发 1，4 暖＋128 条，rate inf，暖机后 flush | TTFT 1249.807883 ms | 距 1100 ms +149.807883 ms |
| B | 32000/1000，最大并发 48，1 暖＋480 条，rate 2.8 | TPOT 23.597927 ms/token | 高于 20 ms/token 3.597927 ms/token |

两轮分别使用各自的 xLLM 1P1D 实现，P 和 D 各八张卡，宿主 MUSA 为 4.3.8，权重为 W4AFP8-mt1017。各场景均完成完整指南 F 轮。表里的两套实载均待同配置独立 R。原客户端计分保留 128 条。A 的 124 条有正文样本均值为 1289.907974 ms，最慢为 1408.885655 ms。其余四条是经服务原生记录核实的 EOS-only 请求，真实首正文无可用时间。A 输出 1 token，TPOT 为 N/A。B 实际客户端峰值为 48，D 稳定生成峰值为 2。

[角色摘要](measured_roles.json)记录上一个窗口实测角色的 ELF、启动参数和开关。A 在原 FP8 发送与 Indexer 的基础上启用查询 RoPE 的原位 warp 旋转，并修正奇数分量舍入。精确 32000/1 快筛中，相同 ELF 开启后平均减少 82.439330 ms。完整指南 F 与上一完整 F 的所有正文及 native token 一致，未舍入均值变化 -74.288343 ms。见 [A 正式逐条记录](prefill_formal_f_samples.json)。B 使用 pointwise mHC、MATE BF16→FP32 Gate 和 q6 线性输出投影。与此前完整 F 的 480 条同原序配对，正文和原生投机计数全部一致。平均 TPOT 从 24.310840 降到 23.597927 ms/token。其中首二正文间隔折合减少 0.208335 ms/token，第二正文后减少 0.504577 ms/token。B 原样负载中实际输入恰为 32000 的有 358 条，实际输出均为 1000 token。见 [B 正式逐条记录](decode_formal_f_samples.json)。

## 复原 P 与 D 源码

下面从固定提交和各角色补丁恢复已测构建的源码。脚本逐一核对全部记录文件的 SHA-256，并核 Git 树对象。A 所用 D 的 G32DRING1、B 所用 P 的 G32RAGP1 从父目录的原构建脚本恢复。

```bash
repo=$(git rev-parse --show-toplevel)
pkg="$repo/tools/musa_deepseek_v41/repro_32k/relay_438"
python3 "$pkg/replay_sources.py" "$repo" prefill_16k_query_rope_r2 "$output_root/a-p-source"
python3 "$pkg/replay_sources.py" "$repo" decode_mhc_q6_linear_output "$output_root/b-d-source"
python3 "$pkg/../build.py" G32DRING1 "$output_root/a-d-source"
python3 "$pkg/../build.py" G32RAGP1 "$output_root/b-p-source"
```

若源码仓库是 Git 的 blobless partial clone，在上述 `replay_sources.py` 命令加上 `--hydrate-remote origin`，按实际远端名替换 `origin`。命令按清单和补丁读取必需的基础 blob，并核验最终 Git 树与全部导出文件 SHA。编译所需的原依赖归档和镜像仍按下文绑定。

A 的 16384 P 和 B 的 mHC／q6 线性投影 D 使用固定 amd64 镜像内的 Python 3.10、PyTorch 和 torch_musa 构建原生 xLLM C++。归档 Ninja 图和规则、MUSA 编译器、Python wheel 及设备 placement-new 兼容头的实测哈希见 [构建输入绑定](verified_build_inputs.json)。

源码重放后，在任意本机复核记录的文件：

```bash
python3 "$pkg/rebuild_verified.py" prefill_16k_query_rope_r2 \
  --mode sources --source "$output_root/a-p-source"
```

实际编译需要原归档 CMake/Ninja 图、生成代码、vcpkg 依赖及兼容层。先把它们放进隔离副本，路径沿用归档图。将已复原源码放到副本的对应位置，在固定镜像内把它挂载为 `/workspace/xllm-mt-main`。依赖归档还提供 PyTorch/torch_musa 和 tvm_ffi 的历史 Ninja 路径绑定、MUSA 映射器及编译包装器。容器按 CPU 构建配置启动，不映射设备。按顺序使用新输出目录做 dry-run 和实际编译：

```bash
/opt/venv/bin/python "$pkg/rebuild_verified.py" prefill_16k_query_rope_r2 \
  --mode dry-run --compatibility-header "$compat_header" --output "$dry_output"
/opt/venv/bin/python "$pkg/rebuild_verified.py" prefill_16k_query_rope_r2 \
  --mode build --compatibility-header "$compat_header" --output "$build_output"
```

B 分别使用 `decode_mhc_pointwise` 或 `decode_mhc_q6_linear_output`。脚本保存计划、编译和动态依赖记录，给出 ELF SHA 及是否与原实测 ELF 相同。若输入依赖变化，先查对应哈希和原布局。仓库提供源码和验证入口，重编所需的专有依赖由原归档提供。

运行需要四角色的权重视图、tokenizer、量化侧车、Engram、动态算子库、Router 和实际角色完整配置。仓库中的哈希及参数摘要可用于核对内部归档。父目录的 `run_role.py` 对应早期 4.3.10 方案。4.3.8 接力中，A 使用保留 EOS 原始语义的 Router，B 使用允许长队列等待的 Router，各自以本场景归档生效配置启动。

## 复原八 rank 启动参数

[角色模板](verified_role_templates.json)保留实测 argv、并行与容量参数、全部环境开关和逐 rank 端口。旧窗口 A 正式 F 用 `A_P_QUERY_ROPE_R2`、`A_D`，上一完整 F 用 `A_P`、`A_D`，当前 B 完整 F 用 `B_P`、`B_D_Q6_LINEAR`。历史 mHC 完整 F 用同一个 `B_P` 和 `B_D`。同一轮两端配置同一模型版本和 etcd namespace，分别填写现场地址、接口、容器内挂载及各自的 ELF。每次独立启动使用新的 namespace 和日志目录。

```bash
python3 "$pkg/render_verified_role.py" A_P --describe-bindings
python3 "$pkg/render_verified_role.py" A_P --bindings "$a_p_assets_json" --output "$a_p_config"
```

按第一条命令列出的键填写每角色的 JSON 绑定。容器内可加 `--verify-assets`，核对 ELF、tokenizer、Router 预初始化库和相关挂载。对已单独验收的重编 ELF，可用 `--rebuilt-elf-sha256` 记录它的实载哈希。`COMPILE_CACHE` 是编译缓存，模型请求仍用模板中的零 prefix 配置。渲染文件供相应 4.3.8 归档角色启动器读取。各场景 Router 的原始配置及启动器在当轮归档中提供。

## 启动已记录的 1P1D 角色

A 用 `A_P_QUERY_ROPE_R2` 和 `A_D`。B 用 `B_P` 和 `B_D_Q6_LINEAR`。先以相同 `NAMESPACE`、P/D 地址和对应模板分别渲染角色。每台在已核验的固定镜像内挂载角色绑定列出的模型、动态库和工作目录。在 D 容器另提供归档控制面目录，A 另提供 legacy Router 构建目录。目录内保留原来的 `bin` 和 `lib` 层级。B 的 Router、A 的 legacy Router、两者使用的 etcd 和 tokenizer 相关文件会在启动前验 SHA。

在 D 的独立 CPU 控制面容器运行，A 另外传入 `--legacy-root "$legacy_router_root"`。

```bash
python3 "$pkg/run_verified_role.py" control --config "$decode_config" \
  --control-root "$control_root" --output "$control_log_dir" --stop-at "$lease_end"
```

然后分别在 P 和 D 各自的八卡角色容器运行。将 `role_config` 分别设为该机的 P 或 D 绑定，给各机使用自己的新日志目录。进程会先等对应控制面就绪，再启动八个 rank。

```bash
python3 "$pkg/run_verified_role.py" ranks --config "$role_config" \
  --output "$role_log_dir" --stop-at "$lease_end"
```

`lease_end` 为带时区的 ISO 时间。到期或收到退出信号时，启动器只收口自己创建的进程。B 使用归档里 6000000 ms 的 Router 时间限制，应给控制面预留足够启动、测试和正常退出时间。加 `--plan-only` 可在起任何进程前检查 argv、环境和资产哈希。新入口已与 A、B 正式原件中的控制面 argv 和每机八 rank 的 argv、环境逐字段离线对照。本轮正式成绩来自原现场控制器。

正式测试需用交付时冻结的文本、顺序及客户端。A 为 32000/1 C1，4 暖＋128 条，rate inf，暖机后 flush，保留原 EOS 处理。B 为 32000/1000，1 暖＋480 条，rate 2.8，最大并发 48。父目录旧 `benchmark.py` 用于它所记录的短组负载。原正式客户端、数据集和实载资产按交付渠道获取。见本目录逐条样本及角色摘要。

## 复原 A 的因果 Indexer

```bash
python3 "$pkg/prepare_indexer_source.py" "$repo" "$output_root/a-indexer-source"
# 在与实测绑定的 PyTorch/Triton 环境里运行。
python3 "$output_root/a-indexer-source/tools/musa_deepseek_v41/build_indexer_aot.py" \
  --output "$output_root/a-indexer-artifacts"
```

核对 [Indexer 绑定](indexer-binding.json)记录的 indexer_score.mubin 和 manifest.json，然后将生成目录绑定至 A 的 XLLM_DSV41_INDEXER_AOT_DIR。启动后在 P 八个 rank 核实该目录及所加载的 ELF。A 使用 16384 分块和 SWA 交接预留。B 延续实际 D2/q6 配置。测速使用固定指南客户端和相同 ShareGPT 原样文本、顺序、长度审计及到达节奏。采集设备 trace 和性能计分使用不同服务窗口。

## 32000/1 精确短组的后续候选

两项均在同一可执行内做关闭／开启配对，各臂含一条暖机和两条正测。输出 RoPE 寄存器路径的配对均值从 1454.099499 降到 1390.279157 ms。以此版本为父版，16K 分块的发送端 FP8 将均值从 1391.013350 降到 1356.4774365 ms。八个 P rank 的 16384 和 15616 两段都命中，载荷字节减半。逐条和源绑定见 [精确短组记录](prefill_exact_screens.json)。上表按完整指南计分，短组有独立口径。

使用上面的复原脚本，分别用 prefill_16k_warp_output_rope 和 prefill_16k_fp8_ep_sender 作为变体名复原两个 P 源码目录。启动时保留原因果 Indexer provider，为两版开启 XLLM_DSV41_PREFILL_INDEXER_ALL_BLOCKS 和 XLLM_DSV41_PREFILL_OUTPUT_ROPE_WARP_LOCAL。FP8 版本再开启 XLLM_DSV41_PREFILL_WIDE_FP8_EP_GATHER。在每个配对的关闭臂将相应单项开关设为 0。

## 32000/1000 六条真实并发短组

在 mHC D 的同一 ELF 上，D2/q6 的线性输出投影开启以后，既有冻结六条的平均 TPOT 从 20.744475 降至 19.708955 ms/token。正文及原生投机次数均保持一致。关闭与开启各有一条暖机和六条实测。此短组的 [逐条记录](decode_q6_exact_screen.json) 单列，完整指南仍按 480 条与实际并发计分。

相同 D ELF 上的冻结 48 条配对，平均 TPOT 从 24.069139 降到 23.630812 ms/token。客户端并发峰值为 48，D 真正重叠生成峰值为 2。逐条正文和投机计数一致。上表中的 B 完整 F 已独立完成 480 条。

使用复原脚本时，D 源码变体为 decode_mhc_q6_linear_output。维持 B 使用的 mHC、MATE Gate 和逐请求 Graph，然后通过 XLLM_DSV41_VERIFY_WOA_Q6_NO_REPACK 选择相同 ELF 的关闭或开启路径。

## 稀疏选择器 4.3.8 独立 A 指南 F

使用相同 P ELF、相同 D、真实精确 32000/1 的关闭／开启配对，正测均值由 1267.5769045 降到 1253.031323 ms，两条分别缩短 16.803167 和 12.287996 ms。两臂各一暖两测，保留实际选路与正文一致性。

同一开启配置的独立完整指南 F 按 4 暖、128 条、rate inf、C1 和暖后 flush 实测。原客户端均值 **1229.9481738755276 ms**，距 <1100 ms 门槛 +129.94817387552757 ms。124 条有正文的请求均值 1269.5891148900807 ms，P50 1261.7828744696453 ms，P95 1348.9054853853304 ms，最慢 1369.3628649925813 ms。其中 2 条正文仅含空白，可见正文为 122 条。另有四条由原生记录确认为 EOS-only，首正文为缺失。93 条实际输入恰好 32000，真实范围 29091–32581。全部实际生成 1 token，TPOT 为 N/A。[逐条匿名数据](prefill_sparse_guide_f_samples.json)

用 `prefill_16k_query_rope_sparse_picks` 重放 P 源码，再用同名构建变体核验。运行使用 `A_P_QUERY_ROPE_SPARSE_PICKS` 和 `A_D` 角色模板。P 的实际 ELF 和 Indexer 资产均需核对。与上表 A 的跨机差异保留为历史参考。同机双臂的差值来自上段精确短组。


## 迁入双机的完整 B 指南 F

固定 SGLang 镜像、宿主 MUSA 4.3.8 和原生 C++ xLLM，在第二组八卡 P＋八卡 D 接续。原顺序、1 暖、480 条、rate 2.8、最大并发 48。客户端峰值 48，D 实际重叠生成峰值 2.0。

平均 TPOT 为 **23.508907472 ms/token**，距严格目标 20 ms/token 的差为 +3.508907472。TPOT P50 23.358873，P95 31.242060，最慢 91.203017 ms/token。保留全部计分样本、实际输入和原终态，暖机单列。[逐条匿名数据](decode_migrated_guide_f_samples.json)

角色使用现有的 `B_P` 和 `B_D_Q6_LINEAR` 偏好配置，绑定当前主机、设备和实载资产。跨机差异按各自实际配置披露。

## 同一 P ELF 的 Gate 权重缓存

两次独立服务各执行一暖两测，输入实为 32000 token，输出实为 1 token。缓存关闭／开启的平均 TTFT 分别为 1264.200194 ms 和 1249.2723115 ms，逐条正文相同。开启后 P 涉及的最小暖后空闲显存由 1422 MiB 降至 1021 MiB，KV 池规格相同。

开启配置另完成 4 暖、128 条、C1、rate inf 和暖后 flush 的完整指南 F。原客户端均值 **1228.80047567 ms**，对应严格线差额 **+128.800475671 ms**。124 条有 SSE 正文，其中 122 条含可见字符。正文计时均值 1268.405631 ms，最慢 1376.298314 ms。4 条原生 EOS-only 的真实首正文仍为缺失。[逐条匿名数据](prefill_gate_cache_guide_f_samples.json)

沿用 `prefill_16k_query_rope_sparse_picks` 同一编译产物，P 运行配置选 `A_P_QUERY_ROPE_SPARSE_GATECACHE`，D 用 `A_D`。

## 24 卡 2P1D 前缀对照

| 正测条数 | 1P1D TPOT | 2P1D TPOT | P1／P2 处理条数 |
| --- | --- | --- | --- |
| 6 | 20.196899 ms/token | 19.523833 ms/token | 3／3 |
| 48 | 23.538735 ms/token | 24.157003 ms/token | 25／23 |

每组独立一暖。两台 P 各用八张卡，D 保持一台八卡。同源 1P1D 的冻结文本、顺序与到达保持一致。按两个 P 的原生请求记录、D 原生终态和客户端 SSE 进行核对。
48 条组实际客户端峰值 48，实际 D 同时生成峰值 2.0。

本段的 24 卡对照与十六卡 480 条正式指南 F 分列。
[同样本逐条匿名结果](decode_two_prefills_prefix_pairs.json)
