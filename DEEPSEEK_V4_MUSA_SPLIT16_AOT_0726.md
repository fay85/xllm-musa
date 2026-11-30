# DeepSeek-V4 MUSA h64 split-K=16 AOT 试验记录

日期：2026-07-26 21:12--21:25

## 目的

验证 h64 MODEL1 DSA decode 的 `max_num_splits=64` 是否过于保守，尝试使用
`max_num_splits=16` 降低 split/reduction 开销。

## 构建与独立验收

使用 `tools/mate_dsa_ops/build_mate_model1_dsa_ops.py`，donor 为
`/data/nfs_shared/jiaming.wang/test/workspace_fp8/mate`，输出 URI 为
`dsa_model1_h64_topk512_extra128_bs128_splits16`。

系统 Python 的 editable `apache-tvm-ffi` 指向已经不存在的
`/workspace/tvm-ffi/python/tvm_ffi/__init__.py`，第一次构建因此失败。没有修改系统包，
而是临时解包同版本 wheel 并用 `python -S` 绕过失效 editable finder，之后 AOT 成功导出。

独立 MUSA smoke：

```text
MATE_MODEL1_DSA_SMOKE_PASS max_abs=0.000061
MATE_MODEL1_DSA_BENCH fused_ms=0.028963 reference_ms=0.183848 speedup=6.348x
```

这只证明固定随机输入下单 kernel 的数值和性能，不代表模型级 cache、stream、跨 rank 或长
decode 正确性。

## 模型级 A/B

固定新 binary、`/data/nfs_shared/models/DeepSeek-V4-Flash-FP8`、8 卡 EP8、prefill SP、
eager、TP custom allreduce=1、Mate HC=1、C4/C128 decode-compression=0，仅切换
`XLLM_DSV4_MUSA_MATE_FUSED_DSA_URI`。SSE URL 使用
`/v1/chat/completions`；省略该路径时 benchmark 会收到无 content token 的响应，不能当作
模型或算子失败。

| 配置 | TTFT | TPOT | TGS | 精度 |
|---|---:|---:|---:|---|
| split16，64+32 cold | 3,874.484 ms | 75.389 ms | 13.265 tok/s | `1..16` 通过 |
| split16，64+32 warm | 583.074 ms | 44.282 ms | 22.582 tok/s | `1..16` 通过 |
| split16，2.5K+64 | 9,565.024 ms | 74.191 ms | 13.479 tok/s | `1..32` 通过 |

对照的当前默认 h64 AOT（max splits=64）为 64+32 warm 约
`579.613 ms / 41.037 ms / 24.368 tok/s`，2.5K+64 warm 约
`1,974.719 ms / 70.652 ms / 14.154 tok/s`。split16 在短 decode 慢约 7.9%，长 KV decode
慢约 5.0%，没有收益，因此没有继续跑完整 1.5K，也没有把该 URI 设为默认。

## split-K=32 补充实验

随后用相同 donor 和构建方式生成
`dsa_model1_h64_topk512_extra128_bs128_splits32`。独立验收同样通过：

```text
MATE_MODEL1_DSA_SMOKE_PASS max_abs=0.000061
MATE_MODEL1_DSA_BENCH fused_ms=0.029047 reference_ms=0.186538 speedup=6.422x
```

同一服务配置下的模型级结果：

| 配置 | TTFT | TPOT | TGS | 精度 |
|---|---:|---:|---:|---|
| split32，64+32 cold | 3,888.176 ms | 73.580 ms | 13.591 tok/s | `1..16` 通过 |
| split32，64+32 warm | 574.905 ms | 44.517 ms | 22.463 tok/s | `1..16` 通过 |
| split32，2.5K+64 | 9,552.144 ms | 78.927 ms | 12.670 tok/s | `1..32` 通过 |

split32 的短 decode 比 split64 基线慢约 8.5%，长 KV decode 慢约 11.7%，也不进入默认
配置。split16 和 split32 都未改善端到端性能，因此后续不再把 DSA split 数作为当前主要
优化方向。

## 结论

split-K=16 AOT 本身正确且单 kernel 很快，但模型端 page/split reduction、stream 交接和长
KV 调度成本超过 kernel 本体收益。继续保留 max-splits=64 AOT 和已有正确性 fallback。

当前可信长序列基线仍为 2.5K+1.5K warm 约 `2,476 ms TTFT / 71.09 ms TPOT /
14.07 tok/s`，完整 `1..750` 通过；TTFT<1s、TPOT<50ms、TGS>25 尚未达到。
