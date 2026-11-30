# DSpark MATE v3 MUBIN 1P1D 多 Batch 复现手册

本文档对应 2026-09-17 已验证的 MATE v3 MUBIN + MLA 版本。它不是当前工作区的默认构建，也不提交模型、AOT 或 496 MB 二进制。

## 1. 已验证产物

| 项目 | 值 |
|---|---|
| 运行目录 | `/data/nfs_shared/jiaming.wang/dspark_pd_1p1d_goal_20260913/perf_20260917_1045` |
| 二进制 | `mate_v3_mubin_bridge_build/xllm` |
| 二进制 SHA256 | `2992a5e6a8ccefd15e9b944f5e3106c322ea816984a7fed0d0381e0261ab87d3` |
| 模型 | `/data/nfs_shared/models/DeepSeek-V4-Flash-0731-FP8-mt` |
| MATE/TVM-FFI/TileLang | MATE 0.3.0 / TVM-FFI 0.1.11.post1+musa.1 / TileLang 0.1.12+musa.2 |
| 依赖目录 | `new_deps_2fd3cf37_438b5a03` |
| 关键开关 | `XLLM_DSV4_MATE_V3_MUBIN=1`, `XLLM_DSV4_MATE_V3_MLA=1` |

该构建通过 `mate_v3_mubin_bridge.patch` 在 `ragged_moe_gemm_fp8()` 增加 MUBIN v3 dispatch；其余 GEMM/MLA AOT 依赖保持在共享盘，不应提交到 Git。

## 2. 目标性能

协议：TP8/EP1、DSpark K=5、2500 输入 / 1500 输出、cached tokens=1536、严格计数 `1..750`、Graph 开启、standalone overlap 关闭。

| Batch | 严格通过 | TTFT 两轮中位数 (ms) | TPOT 两轮中位数 (ms) | 总输出 tok/s |
|---:|---:|---:|---:|---:|
| B1 | 2/2 | 204.403 / 206.730 | 7.071 / 7.026 | 138.836 / 139.666 |
| B2 | 4/4 | 295.542 / 298.255 | 8.037 / 7.963 | 242.589 / 245.190 |
| B4 | 8/8 | 434.729 / 440.923 | 9.118 / 9.094 | 423.966 / 424.797 |
| B8 | 16/16 | 526.503 / 535.985 | 12.256 / 12.367 | 619.841 / 614.037 |
| B16 | 32/32 | 1155.249 / 1155.259 | 18.685 / 16.907 | 804.770 / 880.329 |

总计 62/62 严格通过。B1 的稳定 TPOT 低于 8 ms；B2 约 8 ms，B4 以上是并发延迟，不应宣称仍低于 8 ms。

## 3. 运行前检查

以下命令在可 SSH 到 90/92/94/96 的 Linux 控制端执行。不要 reset GPU，也不要使用 `killall`/`pkill`；只停止 manifest 中属于本实验的精确二进制。

```bash
export ROOT=/data/nfs_shared/jiaming.wang/dspark_pd_1p1d_goal_20260913
export TASK=$ROOT/perf_20260917_1045
export DEPS=$TASK/new_deps_2fd3cf37_438b5a03
export BIN=$TASK/mate_v3_mubin_bridge_build/xllm
export MODEL=/data/nfs_shared/models/DeepSeek-V4-Flash-0731-FP8-mt

sha256sum "$BIN"
test "$(sha256sum "$BIN" | awk '{print $1}')" = \
  2992a5e6a8ccefd15e9b944f5e3106c322ea816984a7fed0d0381e0261ab87d3

PYTHONPATH="$DEPS/python" MATE_MUSA_ARCH_LIST=3.1 python3 - <<'PY'
import importlib.metadata as metadata
for name in ("mate", "apache-tvm-ffi", "tilelang-musa", "torch", "torch_musa"):
    print(name, metadata.version(name))
PY
```

确认 90 Prefill、94 Decode、92 Control 端口可用，并确认目标目录尚不存在：

```bash
curl -fsS http://10.121.38.90:18861/v1/models
curl -fsS http://10.121.38.94:18862/v1/models
curl -fsS http://10.121.38.92:29888/health
test ! -e "$TASK/pd_mate_v3"
```

## 4. 准备并启动 1P1D

以下脚本已在共享盘保存；它们会生成带完整环境和日志的 `pd_mate_v3` 目录。必须按 Control → Decode → Prefill 顺序启动；这里的 `refresh_control` 只会精确重启本实验对应的 Control。

```bash
# 96 容器内准备 P/D 配置及新版依赖
docker exec -u 0 wjm_xllm bash \
  "$ROOT/.codex-perf-20260917/prepare_pd_mate_v3.sh"

# 92 宿主/Control 容器：先确认 Control 已就绪；如需刷新，运行共享盘脚本
bash "$ROOT/.codex-perf-20260917/refresh_control_mate_v3.sh"

# 94 Decode；必须先于 Prefill 启动；K=5、Graph=true、Overlap=false、Prefix Cache=true
ssh 10.121.38.94 \
  "docker exec -d -u 0 wjm_xllm bash $ROOT/.codex-perf-20260917/restart_pd_mate_v3_decode.sh"

# 90 Prefill；最后启动；该脚本使用 max_tokens_per_batch/chunk=16384、16 handler threads
ssh 10.121.38.90 \
  "docker exec -d -u 0 wjm_xllm bash $ROOT/.codex-perf-20260917/restart_pd_mate_v3_prefill.sh"

curl -fsS http://10.121.38.92:29888/v1/models
```

如果共享盘脚本在容器内没有执行权限，先执行：

```bash
docker exec -u 0 wjm_xllm chmod +x \
  "$ROOT/.codex-perf-20260917/"{prepare_pd_mate_v3,refresh_control_mate_v3,restart_pd_mate_v3_prefill,restart_pd_mate_v3_decode,launch_pd_mate_v3_full}.sh
```

## 5. 复现实验命令

启动 P/D 后，在 96 的 `wjm_xllm` 中运行完整矩阵。脚本会先做 B1–B16 的 64-token warm-shape 预热，再做 2500/1500 的完整回归：

```bash
bash "$ROOT/.codex-perf-20260917/launch_pd_mate_v3_full.sh"
```

等价的 benchmark 核心命令如下；`--batches` 控制并发数，`--rounds 2` 保持报告口径：

```bash
export BENCH=$ROOT/../dspark_28/repro_scripts/benchmark_prefix_batch.py
export URL=http://10.121.38.92:29888/v1/chat/completions
export METRICS=http://10.121.38.94:18862/vars

python3 "$BENCH" \
  --benchmark-dir "$ROOT/../dspark_28/repro_scripts" \
  --url "$URL" \
  --metrics-url "$METRICS" \
  --model-path "$MODEL" \
  --output-tokens 64 --count-to 32 \
  --expected-cached-tokens 1536 \
  --start-variant 5600 \
  --batches 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 \
  --rounds 1 --output-dir "$TASK/pd_mate_v3/warm_shapes"

python3 "$BENCH" \
  --benchmark-dir "$ROOT/../dspark_28/repro_scripts" \
  --url "$URL" \
  --metrics-url "$METRICS" \
  --model-path "$MODEL" \
  --output-tokens 1500 --count-to 750 \
  --expected-cached-tokens 1536 \
  --start-variant 5900 \
  --batches 1 2 4 8 16 \
  --rounds 2 --output-dir "$TASK/pd_mate_v3/full"
```

验收条件：每个请求 usage 必须为 2500/1500，cached tokens 为 1536，输出严格为 `1..750`；任何请求失败、截断或 usage 不符都不能计入“通过”。

## 6. 停止与结果位置

```bash
# 只停止本实验的精确二进制；不要 GPU reset
bash "$ROOT/.codex-pd-stop-exact-20260917.sh" "$BIN" PREFILL
bash "$ROOT/.codex-pd-stop-exact-20260917.sh" "$BIN" DECODE

find "$TASK/pd_mate_v3" -maxdepth 2 -type f | sort
```

主要结果目录：

```text
$TASK/pd_mate_v3/warm_shapes/
$TASK/pd_mate_v3/full/
$TASK/mate_v3_96/
```

## 7. 重新编译说明

优先使用已验证的 `xllm`。若必须编译，复用现有 `new_deps_2fd3cf37_438b5a03` 和 CMake/Ninja 缓存；MATE v3 MUBIN 的源码补丁见 [mate_v3_mubin_bridge.patch](patches/mate_v3_mubin_bridge.patch)。远端原构建命令等价于：

```bash
cd /data/nfs_shared/jiaming.wang/dspark_pd_1p1d_goal_20260913/dspark_28
export BUILD=$PWD/build/cmake.linux-x86_64-cpython-310
ninja -C "$BUILD" -j4 xllm
sha256sum "$BUILD/../lib.linux-x86_64-cpython-310/xllm/xllm"
```

该补丁只在 `ragged_moe_gemm_fp8()` 中增加 MUBIN dispatch，依赖 `mate_v3_mubin_ragged128_hint0/1`；对应 AOT 不在 Git 中，必须从共享盘的 `new_deps.../ops` 复用。

## 8. 结果边界

该版本证明的是 2026-09-17 的 1P1D 多 Batch 性能和严格计数回归，不代表当前工作区源码已完全等价，也不包含二进制/AOT。若复测结果不同，优先检查二进制 SHA、MATE 版本、AOT manifest、P/D 启动顺序和缓存命中，再比较性能。
