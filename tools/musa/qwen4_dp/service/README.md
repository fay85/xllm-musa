# Qwen4 Service 客户修复和 KV 调度额度

本目录仅包含源码差异、哈希、构建和 CPU 测试脚本。目标是重现 dev10 上的 12 月 22 日 Service 修复。worker 的独立源码和运行参数由主工程管理。这里只编译 router 和测试，不启动服务，不访问 GPU。

## 版本和范围

| 组成 | 基线 |
| --- | --- |
| xllm-service | 885ca54f0458a4a540ae2b3bd88fea6d0ee38175 |
| third_party/xllm 实际快照 | cd9d6625631ab57dc9f81b385ec3557bbd468db9，tree 5801c4b92e1217bb96fd696f9552c5e4755f5d39 |
| Service 记录的 xllm gitlink | 881994be88e94475bca0be48a3fb2376a158b6e6，与实际快照不同。应使用上述快照，避免手动更新子模块覆盖它 |
| third_party/minja | gitlink 1e65bd7254aa974d4bc01f9819acec0a0f7bb2d3。本机只有展开文件，原始头文件以备份 SHA256 ab9bb305bf458774a05dad965ff7ab312ae0e6c3bd41794bdea45eca0cf6e519 为准 |
| 模型自带 chat_template.jinja | SHA256 fa5c7fb06ab489f810663114f507c0473460162d89721c3b6b85081a1b65da4f |
| 现有依赖 | dev10 的 xllm-service-issue3-build、/workspace/xllm-deps、torch 头文件、/workspace/xllm-mt-main/third_party/spdlog/include |
| rust_tokenizers 静态库 | /workspace/xllm-deps/rust/librust_tokenizers.a，SHA256 1d60dd93baf05dc5ad09d9d3510c01cd754a86d8afc0b33819f79c466c4ed760 |

- BASE.sha256 记录原始基线涉及的 29 个文件。service.patch、xllm.patch 和 minja.patch 分别相对于三个根目录生成。
- DONOR.sha256 记录现有客户工作树。donor-service.patch 和 donor-xllm.patch 只包含该树还缺的改动。已有 minja 和 detector 修复无须重复套用。
- apply.sh 自动选择整套补丁，先核对全部目标文件并预演，再应用和核对 PATCHED.sha256。重复运行会识别已应用状态。未知版本直接报错。哈希覆盖改动文件，完整依赖与未改动源码仍需取自匹配的环境。
- 这套补丁仅作用于 router 源码。不要向生产 worker 再套一遍 xllm.patch。

## 修复说明

**KV 准入。** 旧 router 的 PerDpEngineState 只定义到字段 9。worker 的物理空闲块在字段 6，可同步驱逐的 prefix 块在字段 10，准入预留在字段 11。字段 10 由 worker 限制为 min(前缀块数, 总量 − 空闲 − 活跃占用)。Service 只使用明确上报的计数，不根据使用率推算，不把前缀命中率当作可回收率。

每个 DP 分别计算 available = max(0, free + reclaimable − reserve)，capacity = total − reserve。检查 free ≤ total、reclaimable ≤ total − free、reserve ≤ total 和 total ≤ 2^40 后再相加。缺少 10 或 11 时各自按零处理。旧版只上报 free 而没有 total 时，仍允许保留路由提示，但不提供权威调度额度。所有 DP 容量均被预留时不发额度。vLLM 的序列槽位不接受这两个 Native 字段。

provider_contract.h 统一定义计算规则。batch_credit.cpp 按 DP 饱和累加，Coordinator 的实时更新和快照重建均通过 batch_credit_capacity_observation。安全系数、已发放额度扣减和生命周期策略保持原有行为。instance_mgr.cpp 的路由评分取各 DP 可用量最小值，独立的 prefill 路由保护参数仍生效。EngineRegistry 保留物理空闲和总量，并在 Scheduler 日志新增 engine_kv_total_reclaimable_blocks 与 engine_kv_total_admission_reserve_blocks。

**Issue 3。** public_http_error.cpp 生成 OpenAI 和 Anthropic 错误 JSON 时替换非法 UTF-8。原有 chat_json_parser.cpp 和 common/call_data.cpp 已包含异常捕获。单测验证错误体可解析，线上异常请求并发稳定性需另测。

**Issue 4。** scheduler.cpp 的 Chat、Anthropic 和 Completion 三个非流式回调均按 finished 发送终态，覆盖 Prefill 第一个 token 即终止的情形。中间 Prefill 输出仍由 finished 门控。线上需按同一请求成对验证流式和非流式，至少含 max_tokens=1，检查状态、非空包体、finish_reason 和 usage。该项的线上验证不在 CPU 单测内。

**Issue 5。** 使用模型自带官方模板，保留 sort(attribute='position')。不要使用会跳过排序的 chat_template.minja_compat.jinja。补齐 minja 稳定排序，detector 同时识别带外层标记和裸露的 <function=...>。router 启动需要传入 `--tool_call_parser=qwen3_coder`，仅把该参数设在 worker 上不能替代 router 解析。文本请求在 protobuf 解码前将历史 arguments 对象编码成 JSON 字符串，多模态原始请求投影也接受对象。已有字符串不重复转义。现有 Jinja 层再将参数还原为对象，官方模板按调用 ID 排序。原始模板从模型目录读取，不改模型文件。流式拆片、工具语义与具体模型生成准确率仍需在线验证。

## 网关工具解析补丁

gateway-tool-tail.patch 作用于网关使用的 Qwen3CoderDetector 和响应结束路径。带工具的请求中，若独立的 \`</parameter>\` 和 \`</invoke>\` 后紧跟工具调用起始标记，则在流式和非流式输出中过滤这一对闭标签。两个标记之间及之后各允许至多 64 个 ASCII 空白字符。普通 XML 示例、参数中的文本和没有后续工具调用的候选文本保留。裸函数内部的结构空白不再作为正文发送。PREVIOUS.sha256 允许已经套用 12 月 22 日补丁的构建目录增量更新。新增 CPU 用例覆盖跨分片、逐字节、普通 XML 和结束时刷新。

## Qwen4 文本与工具历史

qwen4-prompt.patch 对 OpenAI 模型名 Qwen4 或 Qwen4-* 生效，忽略大小写及路径前缀。纯文本分片按官方模板直接拼接。入口在多模态请求转发前验证历史工具参数，接受对象、编码为 JSON 对象的字符串和空白字符串，拒绝无效值并返回 HTTP 400。合法字符串不会重复编码。网关用模型自带的 Qwen4 Jinja 模板渲染时保留历史字符串参数的字段顺序，按 worker RequestParams 的规则还原 schema 中安全范围内的整数。TOOL_TAIL.sha256 支持已应用闭标签修复的目录增量更新。

## Qwen4 工具输出安全检查

qwen4-tool-guard.patch 对网关的 qwen3_coder 解析器生效。PROMPT.sha256 标识已集成 qwen4-prompt.patch 的版本，旧版升级仍支持 BASE、DONOR、PREVIOUS 和 TOOL_TAIL。应用后需重新编译网关及测试，FunctionCallParser 依赖检测器的类布局，不能只替换检测器的对象文件。

- 流式与非流式共用一套工具解析逻辑。名称必须与声明完全相等，且不含空白、尖括号或控制字符。不猜测、纠正或替换错误名称。合法名称在解析到起始标记的末尾时立即发出，参数仍按声明类型转换。裸函数和带外层标记的函数均受支持，普通文本、XML、行内及围栏反引号示例保留。
- 参数可由下一个参数标签或函数闭标签明确分隔。函数或外层工具标记未闭合，名称非法、参数重复或工具结构错误时返回 invalid_tool_output。首个响应提交前返回 HTTP 500 错误 JSON。流式 HTTP 已经提交后不能收回已发送的合法名称、参数分片或正文，此时返回错误 SSE，随后中断，不发送成功结束标记。客户端必须等到流正常结束且实参已拼成合法 JSON 后才能执行工具。
- 测试使用内存中的 SSE 接收器。覆盖空名称、未声明名称、标签混入、跨分片、正常多调用、参数类型、普通 XML、代码示例、仅使用量尾包和错误终止。测试不会向服务发请求。解析器执行名称和结构检查，完整业务 schema 验证仍由工具端负责。

## 可选的 Qwen 工具标记诊断

服务启动前明确设置 TOOL_DIAGNOSTICS=1 才启用。进程首次创建解析器时读取开关。网关原有 request_stages 的采样也受该开关控制。诊断代码本身不记录正文、工具名称、参数、请求 ID 或指针。解析器原有的参数转换告警也改为固定类别，以免在诊断时写出实参。

- 每个出现工具结构的解析器在终态或拒绝时至多写一行 [QWEN_TOOL_DIAG]。没有工具结构的正常正文不写。过早取消、未进入终态的解析器可能没有记录。
- open 和 close 分别统计已被结构解析接受的 <tool_call> 和 </tool_call>。计数不包含代码示例、参数值中的字面标记或被拒绝的结构。wrapped 和 naked 分别统计带外层标记与裸函数中已经通过声明校验的名称。它们不等于完整且成功送达的调用数。
- byte 是检测器输入中从零开始的 UTF-8 字节位置，表示当前结构或未消费片段的起始位置。终态无余留片段时等于已消费字节数。reason 为固定类别，ok 表示结构解析通过，undeclared_name 表示名称不在声明列表，tag_in_name 表示名称混入标签，incomplete_* 表示流结束时仍有未闭合结构。
- 文本和多模态请求可分别串行复测。并发日志只能作聚合分析，不能按时间戳强行绑定到具体请求。诊断不能单独证明生成的 token ID，也不能区分模型没有生成标记与解码阶段提前剥离标记。
- SERVICE4.sha256 对应加入工具校验后的源码。更新后需正常增量编译相关目标，避免新旧检测器类布局混用。

## 在原开发容器内重现

在本补丁目录执行以下命令。创建独立工作目录并保留构建输出。需要 bash、GNU patch、sha256sum、Python 3.10、Ninja 和已有编译缓存。建议先检查 CPU 占用，再相应调整并行度。

```bash
set -euo pipefail
pkg=$PWD
sha256sum -c SHA256SUMS
stage=$(mktemp -d /workspace/service-repro.XXXXXX)
cd "$stage"
mkdir tmp cache
export TMPDIR="$stage/tmp" HOME="$stage/cache"
cp -a --reflink=auto /workspace/xllm-service-issue3 src
cp -a --reflink=auto /workspace/xllm-service-issue3-build build
bash "$pkg/apply.sh" "$stage/src"
python3 "$pkg/build_service.py"
nice -n 10 ninja -C out -j8 -f service-only.ninja xllm_service/xllm_master_serving tests/check_service
sha256sum out/xllm_service/xllm_master_serving
export QWEN4_CHAT_TEMPLATE=/mnt/nfs_shared/models/Qwen4-35B-A3B-FP8/chat_template.jinja
bash "$pkg/check.sh" focused
bash "$pkg/check.sh" all
```

build_service.py 校验已知 build.ninja 和目标命令列表哈希，只读取缓存的生成规则和第三方依赖。所有 service protobuf、对象和静态库都由当前 src 在独立 out 中生成。重复构建使用 Ninja 的 depfile 跟踪增量。编译工作目录会写入部分文件路径与链接搜索路径，换目录构建的二进制哈希可能变化。现有依赖和缓存没有随补丁分发。其他环境需要先具备同一套环境或单独适配 CMake 依赖。

## 12 月 22 日基线结果与遗留项

- 两套基线都完成应用、重复应用和 23 个文件哈希复验。以 donor 重新打补丁后在空 out 构建 27 份协议、158 个 service 对象、82 个静态库，链接 router 和 CPU 测试。再次执行 Ninja 无待构建目标。
- focused 的 10 项全部通过，覆盖实际 protobuf 线号、旧版与新版 DP 混合、安全系数、预留与溢出、Coordinator 的更新和重建、错误 JSON、历史参数、官方模板的逆序工具结果及 detector。线号测试中三个 DP 的可用量为 60、0、20，75% 安全系数下两个 Coordinator 入口均实际发放 60 个块。
- all 运行选取的 8 组测试，共 263 项，261 通过，2 失败，退出码为 1。原始 donor 另行从源码编译后运行相同测试组和模板，258 项中 256 通过，失败项完全相同。保留原有断言并如实返回失败状态。
- BatchCreditTest.LongHeldRequestRenewsCoordinatorAccounting 与旧实现持有超时后回收额度的 guard 冲突。BatchCreditTest.ExpiredHeldGenerationSurvivesSameRouterReplacement 与旧实现过期且仅有持有量时的释放规则冲突。本补丁没有改动这两个 TTL 策略。以上结果不能替代实际服务验收和性能回归。
