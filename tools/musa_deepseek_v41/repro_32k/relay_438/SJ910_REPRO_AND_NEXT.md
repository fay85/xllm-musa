# 32k 双场景复现与待验证优化

实测平台为 SJ9 P8、SJ10 D8，各八张 MUSA 卡，1P1D，宿主驱动 4.3.8。模型采用完整 DeepSeek V4.1 Flash W4AFP8-mt1017。xLLM 服务是原生 C++，用下列镜像的 Python 3.10 PyTorch/torch_musa 构建。

| 项目 | 绑定 |
| --- | --- |
| amd64 基础镜像 | `registry.mthreads.com/presale/inference/sglang:v0.5.20-dsv4.1flash-amd64-ph1-musa4.3.8-beta` |
| 镜像 manifest | `sha256:df97856006bf521c7174dfb007d3ef7e80398570214a0cf2ac66a9b70be92669` |
| 本地 Image ID | `sha256:1612b9c34896d7efb631975bf49542693c4c6d129554c63f32a31b13edc37337` |
| A，32000/1 C1 | `A_P_16K_FOUR_ROWS_SHARED_QDQ` ＋ `A_D`。P 为 16384 分块、RoPE、发送端 FP8、稀疏选择、Gate 权重缓存、四行 Indexer 和共享专家 SwiGLU/Block32 QDQ |
| B，32000/1000 | `B_P` ＋ `B_D_Q6_LINEAR`。D 为 D2/q6、逐请求 Graph、mHC、线性输出投影、33792 主桶和 41216 回退。C1 基线和 C48 正式 F 用这套角色 |

[角色模板与 ELF SHA-256](verified_role_templates.json) · [编译输入绑定](verified_build_inputs.json) · [四行 Indexer 与共享专家的构建细则](SJ910_REPLAY_20261130.md)

## 现有成绩

| 负载 | 平均 TTFT | 平均 TPOT | 证据与状态 |
| --- | ---: | ---: | --- |
| 32000/1，C1，正式 F | 1210.2079404532587 ms | N/A | [128 条](sj910_20261130_a_f_samples.json) |
| 32000/1，C1，正式 R | 1209.9657687891465 ms | N/A | [128 条](sj910_20261130_a_r_samples.json)，待排除维护重叠 |
| 精确 32000/1000，C1 | 2557.779802 ms | 9.56217077927928 ms/token | [1 暖 2 测](sj910_20261130_b_c1_samples.json) |
| 32000/1000，最大并发 48，正式 F | 374820.08192710835 ms | 23.41798419621284 ms/token | [480 条](sj910_20261130_b_f_samples.json)，TTFT 含排队，客户端峰值 48，D 实际同时生成峰值 2 |

A、B 严格门槛分别为 **TTFT < 1100 ms** 和 **TPOT < 20 ms/token**。SGLang 4.3.8 指南同场景参考分别为 1104.89 ms 和 20.69 ms/token。两场景可分别选优。各场景正式 F/R 同配置、独立启动、两轮分别按未舍入均值审计。B 的旧 R 在 140/480 后中断，正式成绩缺失。A 原客户端保留四条 EOS-only 的统计字段，其真实首正文时延仍为缺失。 [分布与样本审计](SJ910_GUIDE_RESULTS_20261130.md)

## 按实测角色重建和启动

1. 准备固定镜像、授权取得完整模型视图、tokenizer、Engram、量化侧车、20-kernel Indexer 和相关 provider。按归档取得编译依赖、Ninja 图、兼容头、控制面文件、各场景 Router、已冻结客户端/数据集/到达序列与审计脚本。保留原挂载布局。Git 交付源码、补丁、脚本、模板与校验值，专有资产通过原交付渠道取得。
2. 取得完整仓库历史，从仓库根运行下面的源码重放。将 `output_root` 设为已存在的隔离输出目录，以下各子目录由脚本创建。

   ```bash
   repo=$(git rev-parse --show-toplevel)
   pkg="$repo/tools/musa_deepseek_v41/repro_32k/relay_438"

   python3 "$pkg/replay_sources.py" "$repo" prefill_16k_four_rows_shared_qdq "$output_root/a-p"
   python3 "$pkg/../build.py" G32DRING1 "$output_root/a-d"
   python3 "$pkg/../build.py" G32RAGP1 "$output_root/b-p"
   python3 "$pkg/replay_sources.py" "$repo" decode_mhc_q6_linear_output "$output_root/b-d"
   ```

   A-P 与 B-D 按[归档 Ninja 构建流程](README.md)分别用自身变体执行 `rebuild_verified.py --mode sources`、`dry-run` 和 `build`。A-D 与 B-P 如需重建，换用新输出目录，通过 `../build.py` 的相应变体及 `--assets "$asset_root"` 走原构建归档。最终用本场景的角色模板核对每个 ELF。如采用不同 SHA 的重编 ELF，先单独验证模型、数值、通信和 P/D 交接，再记录新实载绑定。
3. 对表中四个角色运行 `render_verified_role.py ROLE --describe-bindings`，填写各角色 JSON 后加 `--bindings`、`--output`、`--verify-assets` 渲染。每轮 P/D 同用一份模型版本和唯一 namespace。D 侧 CPU 控制面先运行 `run_verified_role.py control`，传入 D 配置与归档 `--control-root`。A 另传 legacy Router 的 `--legacy-root`，B 保留长队列时限设置。P/D 各自在自己的八卡容器运行 `run_verified_role.py ranks`。两类入口均传本轮 `--stop-at`、各自日志目录和角色配置，先用 `--plan-only` 核对实际命令。启动后以八 rank 日志及实际加载确认 ELF、MCCL、MATE/mubin、provider 和路径选择。 [完整启动命令](README.md#启动已记录的-1p1d-角色)
4. 按归档控制器和冻结客户端运行对应场景的正式负载。公共参数为 `--backend sglang-oai --dataset-name random --random-input-len 32000 --random-range-ratio 1 --output-details`，另填本轮 Router 地址、ShareGPT 数据集路径、原 tokenizer 的本地路径及归档输出路径。A 的附加参数为 `--random-output-len 1 --num-prompts 128 --request-rate inf --max-concurrency 1 --warmup-requests 4 --flush-cache`。B 的附加参数为 `--random-output-len 1000 --num-prompts 480 --request-rate 2.8 --max-concurrency 48`，用冻结客户端默认的 1 暖（输出 32）和 flush 行为。冻结入口 `bench_serving.py` 的 SHA-256 为 `edb1b5e127b9ba92383df62c56baa9a7c7d64599753da4a0c531a1b2d8030073`，数据 SHA-256 为 `35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4`。实际执行用原 `tap.py`、冻结调度和 warm/measure gate，由控制器审计后授权计分。原样运行保留完整负载、顺序和到达，另跑精确 32000 校验。B C1 前检使用精确 32000/1000、1 暖 2 测。
5. 计分关闭 profiler，双机编译净窗至少 120 秒。逐条记录实际输入输出、SSE/request ID、正文、唯一终态、零 prefix、无思考与可读投机计数。B 另核 D 侧真实生成重叠。保留暖机、失败和慢条，结束核双端释放。原客户端统计、正文时延及实际长度同时保存。

## 接力顺序

维护可能从 2026-11-30 14:44（北京时间）开始，实际时点和性能影响尚未确认。SJ9/SJ10 重新交回后，先读回 4.3.8、八卡、存储和实际容器 runtime，再验固定镜像、角色通信、数值与完整 P/D 交接。随后按 **新 B-F → 新 A 轮 → 新 B-R** 复跑冻结配置。B 的旧 F 跨过风险时段，旧 R 未完，两轮均全量重跑。A 的旧 F 于 13:52 结束，可比性有据成立时可配新 A-R，否则独立完成新 A-F/R。已完成且适用的四行 Indexer、共享专家融合、PCP 和扩块设备原件直接复用。

当前 **两项有离线补丁的待验证优化**。维护后准入及复跑属于基线复验。复验后按 A/B 交替做单变量。

| 场景 | 可接续方案 | 数值与性能门槛 |
| --- | --- | --- |
| A | 本地 MoE Gate 与发送端 FP8 激活收集重叠 | 在 A 现有 P 父版上加 `gate-activation-overlap`。同一候选 ELF 用 `XLLM_DSV41_PREFILL_GATE_ACTIVE_OVERLAP=0/1` 配对。独立启动以 `XLLM_DSV41_PREFILL_GATE_ACTIVE_OVERLAP_VERIFY=1` 对八个 rank 做真实 Gate payload 逐位核对，确认通信次序、设备事件、容量及 P/D 交接。关审计后每臂精确 32000/1 C1、1 暖 2 测 |
| B | D2/q6 的 DSpark 贪心验证输出头按词表分片 | 在 B 的 D 父版上加 `sharded-greedy`。本地词表分片取候选后，只汇总候选值和 token ID。开关 `XLLM_DSV41_DSPARK_SHARDED_GREEDY=0/1`。独立开 `XLLM_DSV41_DSPARK_SHARDED_GREEDY_AUDIT=1`，对八个 rank 与完整词表验证逐项比较，核 token、并列与 NaN 次序、正文及投机提交。关审计后先让两条请求真实同时生成，再按同一冻结 48 条前缀对照，容量与收益成立再排正式 |

两项可用 [候选源码和 ELF 校验入口](replay_candidate.py)重放到独立目录，逐一核对所有父源码、补丁和修改后源码 SHA。当前已完成离线源码重放校验，尚无候选的 MUSA 构建、设备数值或性能成绩。对应[父版本与补丁清单](candidates/bindings.json)。

```bash
python3 "$pkg/replay_candidate.py" gate-activation-overlap sources "$repo" "$output_root/a-overlap"
python3 "$pkg/replay_candidate.py" sharded-greedy sources "$repo" "$output_root/b-greedy"
```

需要编译候选时，按实测版的隔离布局把已校验的候选源及该角色的构建归档放到 `/workspace/xllm-mt-main`。候选入口复用同一份 Ninja 构建规则，要求编译出含候选标识的独立 ELF。将下列 `candidate` 设为上面的一个候选名，分别使用新的输出目录。审阅 dry-run 的重编和链接动作后再实际编译。A 应含模型注册编译，B 应含模型注册、`row_argmax.cu`、LLM worker 与 DFlash worker，并各重链一次服务 ELF。新增 ELF 做完设备资格后，用对应角色模板的 `--rebuilt-elf-sha256` 记录新绑定。

```bash
/opt/venv/bin/python "$pkg/replay_candidate.py" "$candidate" dry-run \
  --compatibility-header "$compat_header" --output "$dry_output"
/opt/venv/bin/python "$pkg/replay_candidate.py" "$candidate" build \
  --compatibility-header "$compat_header" --output "$build_output"
```

### 有条件再开的方向

| 场景 | 重开所需的证据 |
| --- | --- |
| A 真 PCP 与因果行均衡 | 先恢复 H16 未命中的低精度、RoPE 和 provider 快路，再对照同一全局 chunk。实测 H16 仍比 H64 慢约 907 ms |
| A 扩块或 P Graph/融合 | 16384→20000 修好 FP8 后仍退步。先解决工作区/选路或用设备关键路径证明可消除的开销，再评估扩块。Graph 先验实际 capture/replay、tail 及状态生命周期 |
| B 持久元数据、长上下文读或通信和投机 | 根据两条真实同时生成时的设备跨度定位。单发最终 verify 元数据曾慢于同机父配置，只有更换上游假设或证据时再试 |
| 页槽、continuous batching、PD 交接 | 先看到可改善的空槽、入批等待或交接设备证据。D2→3、宽度 5→4、联合 Graph 和直接 DP2×TP4 已有退步或不合格，保留原试验结论 |

需要补设备 trace 时采能改变下一组决策的最小范围，保存请求、角色和 kernel 时间线绑定。性能以关闭 profiler 后的端到端实测判定。
