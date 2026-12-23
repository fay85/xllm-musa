# Qwen4-35B-A3B-FP8 在 dev10 上的 PD 服务

本目录与 xLLM 主树一起使用。目标容器为 qwen4-verify-xhigh201，依赖容器已有的 MUSA 4.3.10、xllm-deps、SDK 兼容头、Rust、FlashInfer 算子、xllm-service-issue3 源码和对应编译缓存。模型在 /mnt/nfs_shared/models/Qwen4-35B-A3B-FP8。服务端及 worker 必须使用同一版传输协议，旧版 IPC 描述符不包含分配内偏移。

## 构建和启动

```bash
cd /workspace/xllm-mt-main
D=tools/musa/qwen4_dp
JOBS=8 bash "$D/build.sh"
JOBS=6 bash "$D/build_service.sh"
PORT_BASE=27100 bash "$D/start.sh"
```

build.sh 的 prepare.sh 根据校验和向 Mooncake 和 minja 源码应用补丁。它不会重新安装 vcpkg。build_service.sh 在 build/musa4310/service 中以固定版本源码和构建图为基础编译服务，运行 10 项定向校验后安装。服务与两个 worker 组都从 build/musa4310 取二进制，无需历史 overlay 对象。外部模型和已有算子库仍是运行依赖。安装新文件后须重启相应服务才能生效。

默认 1P(DP5)1D(DP3)，P 用卡 0、1、2、4、5，D 用卡 3、6、7。设置 TOPOLOGY=3+1 或 TOPOLOGY=2+2 可仅使用 0 至 3 卡（可用 PREFILL_GPUS=4,5,6 DECODE_GPUS=7 指定其他四卡）；3+1 默认 PREFILL_HOST_BLOCKS_FACTOR=2、DECODE_LINEAR_SLOTS=24、DECODE_MAX_SEQS=24。默认端口 25100。启动脚本独占 qwen4-state/start.lock，前台运行，Ctrl-C 停止本次启动的进程。等待 READY 后发请求。日志在 /workspace/qwen4-state/current/logs。启动脚本检查两个 worker 组入口、router 和 coordinator 的 LinkInstance 以及 /readyz。

默认双侧前缀缓存、MTP K=2、Prefill piecewise graph、FA3 Decode 8 splits、官方模板和 qwen3_coder 解析器。同机 PD 固定使用 MTLink，Mooncake 通过 musaMemcpyBatchAsync 拉取 KV。启动器强制选择 MUSA IPC，不会根据 HCA 数量切换至 RDMA。KV_DIAGNOSTICS=1 记录槽位和传输诊断。PROMPT_PROBE=1 会记录输入末尾及首个输出的 token ID，只供本地授权诊断，日志按请求数据保护。

### PLE 诊断

启动脚本默认使用同步 PLE。仅在做对照时设置 `XLLM_QWEN4_FAST_PD_PLE=1`，让同一请求的连续多 token 校验复用内存状态。在此基础上再设 `XLLM_QWEN4_ASYNC_PLE=1`，才会在 MUSA 的 PD 校验路径排入异步查表回调。单独开启后者仍会被 PD 状态检查挡住。切换到 eager、跨流执行以及槽位迁移的正确性需要单独验证。

用下面的命令在测试前后各采一次，比较计数增量。完成计数应在排空后与提交计数一致。默认端口对应 Decode 主进程，不能用它推算所有 rank 的总次数。每个 Decode 日志的首条 `Qwen4 PLE graph lookup` 只表示该次分支选择。

```bash
curl -fsS "http://127.0.0.1:$((${PORT_BASE:-25100} + 30))/vars?console=1" | grep -a '^musa_qwen4_ple_'
```

## 测试

```bash
cd /workspace/xllm-mt-main/tools/musa/qwen4_dp
python3 -B tests/test_stream.py --url http://127.0.0.1:27100 --run --out /workspace/stream-new
python3 -B tests/accept.py --url http://127.0.0.1:27100 --run --out /workspace/accept-new --logs /workspace/qwen4-state/current/logs
PORT_BASE=27100 bash bench.sh /workspace/poc-new c24
```

每次使用新输出目录。流式测试覆盖字节级响应、停止词、单 token 上限和非法编码，务必在隔离服务中执行。生成结果要核查首词、工具参数、停止原因和长度，不能只看 HTTP 状态。bench.sh 校验原版客户端 SHA256 后运行单档 C24，游标 177，预热 20 秒、稳态 120 秒。定向重放中的温度和输出上限变体不用于正式性能计分。

在 0 和 3 号卡都空闲时可单独执行 IPC 映射测试。测试逐字节校验映射起点和 2 MiB 偏移处的两块数据。

```bash
source /workspace/musa4310_1202/activate.sh
MUSA_VISIBLE_DEVICES=0 MTHREADS_VISIBLE_DEVICES=0 python3 -B tests/ipc_offset.py
```

服务子项目的固定版本、依赖和已知失败见 service/README.md。客户场景的测试说明见 tests/README.md 和 tests/issue34/README.md。AGGREGATED.md 仅描述独立的融合部署试验，与本目录默认 PD 拓扑分开使用。

## 长上下文注意力对照

默认保留 1217 的 dense 执行路径和 DP 等待策略。需要实验性分页 QSA 时仅在独立、未分片的 DP 组上启用，且 P 与 D 同时配置。已有脚本通过环境透传给两个组。

```bash
XLLM_QWEN4_QSA_PAGED=1 XLLM_QWEN4_QSA_PAGED_DENSE_FAST=0 \
XLLM_QWEN4_QSA_SKIP_INDEXER_WRITE=0 PORT_BASE=27100 bash start.sh
```

该模式为 target 的 10 层额外分配 INDEX 缓存，改变图分桶和调度适用条件。短序列也写索引，使长序列能读到已有分组。须独立验证性能和准确性。使用该模式不能根据首个输出 token 直接判定对错。

正式九档对照可在启动时设置 TOOL_DIAGNOSTICS=1，记录每个请求在网关完成时的工具名、工具序号和结构化输出写入时间。该设置仅用于本地核对，记录按照业务数据保管。原始 POC 客户端不会保存 SSE 正文。工具参数合法性仍需独立执行流式和非流式用例，保留模型原始采样配置。

```bash
cd /workspace/xllm-mt-main
PORT_BASE=27100 TOPOLOGY=5+3 DP_SPLITS=8 DECODE_CACHE=true \
  DP_WARM=1 KV_DIAGNOSTICS=1 PROMPT_PROBE=1 TOOL_DIAGNOSTICS=1 \
  bash tools/musa/qwen4_dp/start.sh
# 另一个终端，确认 READY、8 个 MTLink 初始化记录及两个实例均已注册
PORT_BASE=27100 bash tools/musa/qwen4_dp/bench.sh /workspace/poc-nine-new sweep
```

### Qwen4 工具调用的生成约束

MUSA 多副本 PULL 分离服务在 K=2、固定长度校验、greedy draft 下，根据请求的工具声明自动启用生成约束。目标模型仍使用请求的采样参数。未声明工具或指定 `tool_choice=none` 时不安装约束。普通内容可以自由生成，生成 `<tool_call>` 后才在两个 draft 步及 target 的三个校验位置按当前分支限制函数名、参数名和结构标签。请求之间按序列槽和请求 ID 区分状态，只有实际接受的 token 才推进下一轮状态。严格流式解析仍由网关负责。该机制不判断是否应当调用工具、参数语义、必填字段和整段正文格式。

更新时将 Prefill、Decode 的主进程和所有 worker 一起换成同一构建。MUSA 共享内存描述符已更新至 v4，PD 通过 DisaggRequest 第 45 号字段传递每个请求的工具声明。不要把新旧 worker 混用。可以在 Decode 日志中查看 `[QWEN4_TOOL_MASK]` 的 step 0、1、2，分别对应两步草稿与目标验证。仅出现 `[QWEN4_TOOL]` 批次计数不足以确认实际进入过工具块。
