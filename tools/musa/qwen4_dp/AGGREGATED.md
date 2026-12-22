# Qwen4 单机融合验收候选

本目录在 dev10 容器 qwen4-verify-xhigh201 中。每张卡单独运行主树的 build/musa4310/xllm/xllm，使用模型目录的官方 chat_template.jinja、VLM 后端、MTP K=2、Prefix Cache、2048 token 分块和 Prefill Piecewise Graph。每进程都以 DEFAULT、DP1、单节点和 rank 0 启动，同一进程负责 Prefill 和 Decode。无 etcd、router、coordinator 或 Mooncake PD 服务。每端点有独立前缀缓存；多轮请求需在客户端保持端点亲和性。

## 离线检查

```bash
cd /workspace/xllm-mt-main/tools/musa/qwen4_dp
python3 -B serve_agg.py --dry-run > plan4.json
python3 -B serve_agg.py --dry-run --gpus 0,1,2,3,4,5,6,7 > plan8.json
python3 -B test_agg_offline.py
```

## 运行

仅在目标 GPU 和端口已分配给本轮、无其他活动服务时启动。每次选择一个配置，使用不存在的新目录。建议先做单卡启动验证。前台 supervisor 接收 Ctrl-C 或 TERM 后回收自己的进程。默认示例端口 31100 起，内部 master 端口 31200 起每个实例相隔 20。--host 用于内部通信，brpc 以端口监听，不能把 --host 当作访问控制。

```bash
cd /workspace/xllm-mt-main/tools/musa/qwen4_dp
python3 -Bu serve_agg.py --gpus 0 --base 31100 --run-dir trial1
```

四卡和八卡的命令分别为

```bash
python3 -Bu serve_agg.py --gpus 0,1,2,3 --base 31100 --run-dir trial4
python3 -Bu serve_agg.py --gpus 0,1,2,3,4,5,6,7 --base 31100 --run-dir trial8
```

在第二个 shell 运行对应实例的验证。脚本会等待 READY 文件，默认上限 1200 秒。

```bash
cd /workspace/xllm-mt-main/tools/musa/qwen4_dp
python3 -B smoke_agg.py --run-dir trial4
```

每个端点验证一个约 28K 的非流式请求、一个更改答案的同前缀流式请求以及一个内嵌 PNG 请求，检查实际内容、SSE 终止、前缀命中、MTP 提案、运行时参数和请求日志。结果保存在 trial4/smoke-*/summary.json。再看 piecewise_replay_seen，配置打开不代表已经命中。若需对照客户首二片间隔及工具，可用现有验收套件逐端点补测。

```bash
python3 -B tests/accept.py --run --url http://127.0.0.1:31100 --logs trial4/logs --suites pd,suffix,tools,vlm --lengths 28257 --out trial4/detail0
```

## 范围和限制

默认用真实请求按需捕图，保留图执行并关闭调度重叠。主树针对 PLE 的合成 Decode 预热特例仅覆盖 DP3 的 PD 解码进程，融合形态可单独用 --synthetic-warmup 对照。首次请求可能包含捕图成本。SSE 的首二片间隔仍包含本卡调度和模型计算。未经线上实测，不能宣称满足 SLA。当前启动器提供四或八个独立 HTTP 接口，未实现跨端点负载均衡。DP1 每卡各加载一套权重。直连接口由引擎内置 VLM API 处理，独立于 PD router 的协议修复。需单独验证工具历史 dict、特殊 token 保留与 XML 片段等行为。

## 四卡运行复核

2026-12-23 在 dev10 上以主树引擎、GPU 4 至 7 和 4×DP1 运行。24 GiB 的 KV 预算容纳不了初案的 128 个 LINEAR 槽和保留槽，已将每卡上限调为 48。四个实例各自完成 28K 非流式、同前缀流式与 PNG 请求。每个端点第二问命中 28224 token，日志均出现 Prefill graph replay。此测试覆盖单机融合的基本运行，未验证多副本路由或客户工具精度。八卡 DP1 只做了离线配置检查。
