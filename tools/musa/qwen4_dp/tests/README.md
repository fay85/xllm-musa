# Qwen4 客户问题验收

以下路径都在 dev10 的 qwen4-verify-xhigh201 内。accept.py 仅显式传 --run 时向指定模型端点串行发送合成请求。没有工具执行、异常输入注入、服务启停或模型改动。默认 URL 为 http://127.0.0.1:25100。日志目录使用启动时解析后的绝对路径，需要对应同一服务实例。

## 运行方法

每次指定新目录。先离线查看审计和请求计划，再在隔离且空闲的目标实例验收。不要把现有历史目录当作实时日志目录。

```bash
cd /workspace/xllm-mt-main/tools/musa/qwen4_dp/tests
python3 -B test_offline.py
python3 -B accept.py --out ./plan_only
python3 -B accept.py --out ./run_2p2d --run --url http://127.0.0.1:25100 --logs /workspace/qwen4-state/current/logs
python3 -B accept.py --out ./run_transfer --run --suites pd,suffix --lengths 28257 --pd-repeats 12
python3 -B accept.py --out ./run_tools --run --suites tools,vlm --tool-rounds 3
python3 -B accept.py --out ./run_bodies --run --suites nonstream --rounds 12 --budgets 1,16
python3 -B accept.py --out ./run_mtp --run --suites mtp,vlm --mtp-rounds 4
```

可重复传 --artifact 指定实际部署的 worker、router、serve.py 等文件，记录 SHA256。--service-source 默认检查 /workspace/xllm-mt-main/build/musa4310/service/src/xllm_service，请按实际部署代码指定。--seed 可用于隔离的冷启动间复用相同输入。每次缺省使用新值，防止冷请求读到此前前缀。默认全套 53 次。默认 --wait 0.18 秒等待每个响应后日志落盘，可按日志延迟调大。该等待不计入请求时延。

audit.json 保存模板、词表、模型索引、入口防御性源码片段和有效启动日志。plan.jsonl 记录各请求 SHA256、目标长度及服务设置对应的代号。requests.jsonl 包含逐请求测量。raw/ 保存 HTTP 响应和按窗口提取的服务日志。summary.json 给出分组统计和明确缺口。返回码 1 表示至少一个请求不符合响应或内容预期。返回码 0 仅说明响应检查未报错，需另外核对性能阈值、证据覆盖和部署条件。两次连接失败提前停止，需核对计划和实际行数。

## 对照 2026-12-21 客户报告

1. **Issue 1**。按官方模板离线计算 57、7857、16257、28257 和 39057 token。以服务 usage 的实际值为准。关闭 thinking，限制输出 9 token 并核对。仅非空 delta.content 计入首二片间隔，忽略角色、空帧、reasoning、工具及 usage。第 3 到 6 片间隔同时保留。多 token 可合成一片，片间隔和每 token 时延分开报告。约 700 MB 完整拉取取 28257 token 且至少 690 MB，后者为脚本分组下界。逐条检查 move_ms < 25 及 bytes / move_ms / 10^6 >= 28 GB/s。bind_ms 单列。客户的 210 ms 是业务场景，未擅自设为验收线。强制 MUSA、自动 MUSA、RDMA、TCP 分别标记。还需完整零 HCA 日志、无设备挂载和云容器非特权证明。dev10 的 11 HCA 上强制成功无法证明自动回退。另需完成非 PD 验证。
2. **Issue 2**。同一随机长前缀重复请求，先完全相同，再改变末块标签。串行采集每次新增的 decode_N.log [PDTransfer] direction=pull。按日志文件来源认定 Decode rank，按 remote 与启动 data_endpoint 对应 Prefill。仅唯一成功拉取、匹配请求 ID 的 Decode 统计且没有其他请求干扰的窗口参与配对。建议 Decode 在验收时配置 GLOG_vmodule=disagg_pd_scheduler=1，读取 Decode KV restore 的 rank、skipped_shared_blocks 及 pulled_kv_blocks。日志缺失不按零传输处理。要求每个有证据的同 D rank 热请求相对该 rank 首个完整冷拉取字节数下降至少 90%，同时核对成功返回和实际共享块。Prefill usage.cached_tokens 不能直接证明 D 命中。脚本不强制服务路由，未覆盖 rank 要列为缺证。可用 --pd-repeats 18 补足，必要时在独立实例上逐 rank 重测。suffix 额外在同一前缀下轮换 RED、BLUE、GREEN 检查过期回复。
3. **Issue 3**。只读检查 chat_json_parser、call_data 和 public_http_error 的 catch 与 error_handler_t::replace。没有构造异常请求。仅凭源码和现有日志不宣称线上进程稳定性或并发容错达标。
4. **Issue 4**。23600 token 下成对请求，奇偶轮切换流和非流顺序。比对 HTTP 状态、Content-Length、实际响应字节、OpenAI 结构、内容、finish_reason、usage、[DONE]，统计空 200 和错误 JSON。单 token 预算为补充边界检查。默认 6 次非流对照只能发现明显异常，客户原始 1200 多轮业务样本及正常超时、取消、引擎错误分支仍需客户回放和隔离单元测试。
5. **Issue 5**。14 个工具，真实 schema 名称只出现在工具列表，检查流和非流结构化调用、名称、参数、ID、类型和 finish_reason。历史分别覆盖 string/dict 和反序结果，要求返回 Shanghai 对应的 26。按 index 拼接 arguments 和 content，再检查 XML 残片和思考泄漏。另记录官方与运行中 tokenizer/template 哈希及特殊 token 属性。无须改模型文件。
6. **Issue 6**。读取 safetensors 头部，不加载权重。检查官方 MTP 层数、张量类型、FP8 每块 128×128 对应的 scale_inv 形状、子词表范围、重复项、特殊 ID 及分片可能裁剪。按请求 ID 关联 worker 接受和提议数。按总 accepted / 总 proposed 报接受率。仅确认固定 K=2 且提议数为偶数时估计 1 + 2 * accepted/proposed，不是实测 step 计数。短、中、长三组合成样本均附相同 14 个工具，表中长度分组为未加 schema 前的长度，实际 token 请看 actual_prompt_tokens。短回答易受截断影响。no_retry 和内嵌已知纯红 PNG 的 no_inspect 检查误调，不能外推客户误调率。使用 --model-dir、--model、--draft 指定客户真实文件。官方导出模式只能作为参考，不能证明微调权重最佳量化方案。

## 非 PD 验证方案

先按客户允许的 4×DP1 或 8×DP1，在独立设备和端口运行 DEFAULT 实例。每实例 --enable_disagg_pd=false --instance_role=DEFAULT --dp_size=1 --nnodes=1 --backend=vlm --enable_prefix_cache=true --num_speculative_tokens=2 并保留匹配的 draft 模型及词表。启动由部署方完成，脚本不接触设备。llm_engine.cpp 的 DEFAULT 分支走 allocate_kv_cache_async。仅此代码分支无法证明已提供可用的融合启动 profile。

逐实例指定 --url 和 --logs，--suites pd,suffix,vlm,mtp,tools,nonstream，重复统一 --seed。此处 pd 仅复用同一组固定长度客户端输入。核对 summary.colocated 的 DEFAULT/VLM/MTP-2/Prefix 开关、各实例实际请求、图像答对、接受计数、长前缀命中及无跨进程拉取。对照 PD 组的首二片间隔，核对所有实例和整机启动证据。融合时 pd 传输项应显示 insufficient，无须满足该项。缺日志不能证明零拉取。

TP4 有潜在阻断。目标 248320 行在 4 个等宽 LM head 分片下，当前 98304 项子词表的行数为 [62080,35968,0,256]，第三个分片为空。mtp_worker_impl.cpp 的 load_draft_vocab_ids 要求每个本地分片至少保留一个 128 行块。复制子词表的现有分支仅 source_group->world_size()==2 生效。TP4 需另证完整词表加载路径或实现分片适配。优先采用独立 DP1。

## BF16 与 FP8 证据对照

compare6.py 仅从可信本地数据读取。按同一微调源、输入 token、图像、采样位置、模板和词表建立 teacher-forcing 对照。先固定模型精度改变引擎，再固定引擎比较量化。单独控制 MTP、GDN fenced 与 singlepass，每次只改一项。冻结相同层、相同输入和相同位置，分别导出图像预处理、视觉编码、MoE router logits/top-k、GDN prefill 输出及最终 logits。此工具不执行模型或提取张量。

每个 NPZ 含相同 token_ids、positions、case_id、image_sha256、vocab_sha256、checkpoint_id。无图时标记一致的 none。可附 logits、vision_pixels、vision_embeddings、gdn_prefill、router_logits、expert_ids。logits 和 router_logits 为 [抽取位置数,类别数]，expert_ids 为 [抽取位置数,top_k]。推荐取首 token、chunk 边界和工具触发前位置，以小批样本逐一对比。只报已提供的类型，误差阈值需由参考精度确定。

评分用两份 JSONL，每题包含 case_id、request_sha256、checkpoint_id、forbid_tool、called_tool、status、correct。三个判断字段为布尔。校验题集和请求匹配，统计禁调工具子集的误调率及新增和消失的错误 ID。总分为无权正确率，客户加权指标以客户评分器为准。

```bash
python3 -B compare6.py --ref bf16.npz --candidate fp8.npz --out ./tensor_case1
python3 -B compare6.py --scores --ref bf16.jsonl --candidate fp8.jsonl --out ./score_pairs
```

## MTLink 碎片搬运核对

选择同机、空闲、可以相互访问的两张卡。激活 SDK 后从源码根目录执行。

```bash
source /workspace/musa4310_1202/activate.sh
out=$(mktemp -d)
"$MUSA_HOME"/bin/mcc -x musa --offload-arch=mp_31 -O3 -fPIC -shared \
  xllm/core/kernels/musa/mtlink_pull.cu -o "$out/rows.so" -lmusart
IPC_SRC_GPU=0 IPC_DST_GPU=3 IPC_TEST_LIB="$out/rows.so" \
  python3 -B tools/musa/qwen4_dp/tests/ipc_rows.py
```

测试用独立进程共享 IPC 句柄，随机排列 8192 个目标区间。校验整个目标缓冲区，包括非对齐地址、不完整向量和未写入区域的保护字节。另用 ipc_offset.py 验证导出子分配的段内偏移。测业务搬运时还需先在真实服务上加载多轮请求使 KV 碎片化，串行对照冷、热 28257 token 请求，确认 Decode 的 PDTransfer 记录中 packed_regions、bytes、move_ms、success 和三个 rank 的实际路径。

启动脚本的 mtlink 模式默认设置 MC_FORCE_MUSA=1 和 XLLM_MUSA_PD_IPC_ROWS=0，保留 MTLink 的常规批拷贝。MUSA 4.3.10 上，实验性分行内核与独立的 HC 图并行时曾出现计算结果不一致。单独校验传输目标不能覆盖这个问题。只在隔离对照时显式设置 XLLM_MUSA_PD_IPC_ROWS=1。切换前停止配对的两端，保持 Mooncake 版本一致。
