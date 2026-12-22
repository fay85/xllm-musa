# Qwen4 Issue 3 和 Issue 4 离线回归

本补充包以同批次的 Service 补丁包为前提，仅向两个现有 gtest 源文件添加测试与夹具支持，不修改生产代码。运行范围限定为 Qwen4OfflineIngressTest 和 Qwen4OfflineNonStreamTest。测试通过内存 bRPC Controller 调用 C++ 方法，不启动网络服务、注册中心、进程间 RPC 或模型推理。run_offline.py 在执行测试前使用 libseccomp 拒绝 connect、bind、listen、sendto、sendmsg 和 sendmmsg，安装失败即退出。

## 已验证结果

| 场景 | 预期及实际 |
| --- | --- |
| 独立高代理项 \uD83D | 400，非空 OpenAI 错误 JSON |
| 独立低代理项 \uDC00 | 400，非空 OpenAI 错误 JSON |
| 字符串中的原始字节 0xBF | 400，非空 OpenAI 错误 JSON |
| 同一 HTTP 入口并发提交三类异常和三条正常文本 | 异常均 400，正常均进入调度并由离线替身回复 200 |
| 23,600 个模拟 token，REMOTE_PD，非流式 Prefill 首 token 即结束 | 200，完整 choices、message、finish_reason=length 和 usage |
| 同样长度的中间 Prefill 以及后续 Decode 终态 | 中间结果不提前关闭，最终 200，finish_reason=stop 和完整用量 |
| 上游超时、取消、引擎不可用 | 分别为 504、500、503 和非空 JSON 错误体 |
| Scheduler 主动超时与主动取消 | 分别为 504、500 和非空 JSON 错误体，重复终止只关闭一次 |

修复后 11 项通过，连续重复 100 轮共 1,100 项全部通过。每轮包含一次六路并发控制测试。错误日志中的 JSON parse_error.101 在三个异常输入场景中属于预期现象。程序退出码和 gtest 断言共同决定测试结果。

对照实验另建源码副本，仅将 xllm_service/common/public_http_error.cpp 和 xllm_service/scheduler/scheduler.cpp 还原为 Service 基线 885ca54f0458a4a540ae2b3bd88fea6d0ee38175 的版本，其余文件和工具链相同。重新编译后 8 项通过，3 项失败。原始裸字节和并发混合场景触发 json.exception.type_error.316，原因是解析错误消息里仍含 0xBF，输出错误 JSON 时再次抛异常。两类未配对代理项在此对照版本也返回 400。原始非流式回调忽略 REMOTE_PD 的 Prefill 终态，实际出现 HTTP 200、响应体零字节、call->finished() 为 false。gtest 在本地捕获异常，不用进程崩溃模拟线上行为。

## 复现

先按主 Service 补丁包的 README 在独立工作目录准备已打补丁的 src 和复制的 build，保留同一套编译依赖。把 PKG 和 BUNDLE 分别设为本目录与主 Service 补丁目录的绝对路径。从独立工作目录运行以下命令。建议使用独立的 out 目录，避免覆盖其他单元测试目标。

~~~bash
set -euo pipefail
(cd "$PKG" && sha256sum -c SHA256SUMS)
git -C src apply --check "$PKG/issue34-tests.patch"
git -C src apply "$PKG/issue34-tests.patch"
(cd src && sha256sum -c "$PKG/EXPECTED.sha256")
python3 "$PKG/prepare.py" "$BUNDLE"
nice -n 12 ninja -C out -j8 -f service-only.ninja tests/check_service
timeout 45 python3 "$PKG/run_offline.py"
timeout 45 python3 "$PKG/run_offline.py" 100
~~~

prepare.py 校验主包 build_service.py 的版本，只替换其测试输入列表。全部 Service 源码、protobuf 和测试目标沿用主包的隔离构建方式。不要无过滤器运行链接后的测试程序，原有文件还包含本任务范围外的网络相关夹具。

## 验证边界

Issue 3 使用真实 XllmHttpServiceImpl::ChatCompletions 和错误响应路径，对合法请求通过模拟依赖回写入站确认。Issue 4 将 23,600 个模拟 token ID 交给 Scheduler::record_new_request，测试其实际注册的非流式回调和 ChatCallData 响应序列化。两个额外的硬终止用例复用 SchedulerMediaTestPeer 的 RECEIVED 状态请求及上述回调，在没有真实套接字的情况下模拟客户端保持连接，执行 fail_output_dispatch_locked 的实际终止逻辑。验证未覆盖真实客户端已断链后的网络交付、真实 GPU/PD 传输、线上进程稳定性或客户 1,200 题回放。这些结果只证明离线错误处理和终态输出行为。
