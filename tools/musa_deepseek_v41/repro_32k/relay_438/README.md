# DeepSeek V4.1 Flash 32k 双机场景的 4.3.8 实测配置

| 场景 | 指南负载 | 实测 F 均值 | 距严格目标 |
| --- | --- | --- | --- |
| A | 32000/1，最大并发 1，4 暖＋128 条，rate inf，暖机后 flush | TTFT 1324.096226 ms | 高于 1100 ms 224.096226 ms |
| B | 32000/1000，最大并发 48，1 暖＋480 条，rate 2.8 | TPOT 24.310840 ms/token | 高于 20 ms/token 4.310840 ms/token |

两轮分别使用各自的 xLLM 1P1D 实现，P 和 D 各八张卡，宿主 MUSA 为 4.3.8，权重为 W4AFP8-mt1017。各场景均完成完整指南 F 轮。表里的两套实载均待同配置独立 R。原客户端计分保留 128 条。A 的 124 条有正文样本均值为 1366.591645 ms，最慢为 1472.120672 ms。其余四条是经服务原生记录核实的 EOS-only 请求，真实首正文无可用时间。A 输出 1 token，TPOT 为 N/A。B 实际客户端峰值为 48，D 稳定生成峰值为 2。

[角色摘要](measured_roles.json)记录四个实测 ELF 哈希、关键启动参数和若干生效开关。A 的输出 RoPE、全块 Indexer 与 16K 发送端 FP8 组合与先前完整 F 在 128 条中逐条保持正文和 native token ID 一致，原客户端均值下降 103.874331 ms。全部 124 条有正文样本均改善，仍超过 1100 ms。见 [正式逐条记录](prefill_formal_f_samples.json)。B 使用 pointwise mHC 和 MATE BF16→FP32 Gate。

## 复原 P 与 D 源码

下面从固定提交和各角色补丁恢复已测构建的源码。脚本逐一核对全部记录文件的 SHA-256，并核 Git 树对象。A 所用 D 的 G32DRING1、B 所用 P 的 G32RAGP1 从父目录的原构建脚本恢复。

```bash
repo=$(git rev-parse --show-toplevel)
pkg="$repo/tools/musa_deepseek_v41/repro_32k/relay_438"
python3 "$pkg/replay_sources.py" "$repo" prefill_16k_fp8_ep_sender "$output_root/a-p-source"
python3 "$pkg/replay_sources.py" "$repo" decode_mhc_pointwise "$output_root/b-d-source"
python3 "$pkg/../build.py" G32DRING1 "$output_root/a-d-source"
python3 "$pkg/../build.py" G32RAGP1 "$output_root/b-p-source"
```

A 的 16384 P 和 B 的 mHC D 使用固定镜像内的 PyTorch/torch_musa 构建原生 xLLM C++。重编须提供原兼容编译器、依赖和归档 CMake/Ninja 图。将对应复原源码交给经校验的原 CPU 构建流程。运行需要四个角色所用的权重视图、tokenizer、量化侧车、Engram、动态算子库、Router 和实际角色完整配置。仓库中的哈希及参数摘要可用于核对内部归档。父目录的 run_role.py 参数属于 4.3.10 病例，4.3.8 接力启动使用各自归档配置。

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

相同 D ELF 上的冻结 48 条配对，平均 TPOT 从 24.069139 降到 23.630812 ms/token。客户端并发峰值为 48，D 真正重叠生成峰值为 2。逐条正文和投机计数一致。完整指南仍沿用上表中的已验证成绩。

使用复原脚本时，D 源码变体为 decode_mhc_q6_linear_output。维持 B 使用的 mHC、MATE Gate 和逐请求 Graph，然后通过 XLLM_DSV41_VERIFY_WOA_Q6_NO_REPACK 选择相同 ELF 的关闭或开启路径。
