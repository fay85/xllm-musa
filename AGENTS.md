# xLLM Coding Agent Instructions

## Directory Structure

```
├── xllm/
|   : main source folder
│   ├── api_service/               # code for api services
│   ├── c_api/                     # code for c api
│   ├── cc_api/                    # code for cc api 
│   ├── core/  
│   │   : xllm core features folder
│   │   ├── common/                
│   │   ├── distributed_runtime/   # code for distributed and pd serving
│   │   ├── framework/             # code for execution orchestration
│   │   ├── kernels/               # adaption for npu kernels adaption
│   │   ├── layers/                # model layers impl
│   │   ├── platform/              # adaption for various platform
│   │   ├── runtime/               # code for worker and executor
│   │   ├── scheduler/             # code for batch and pd scheduler
│   │   └── util/
│   ├── function_call              # code for tool call parser
│   ├── models/                    # models impl
│   ├── parser/                    # parser reasoning
│   ├── processors/                # code for vlm pre-processing
│   ├── proto/                     # communication protocol
│   ├── pybind/                    # code for python bind
|   └── server/                    # xLLM server
├── examples/                      # examples of calling xLLM
├── tools/                         # code for npu time generations
└── xllm.cpp                       # entrypoint of xLLM
```

## Code Style Guide

* Before editing, creating, refactoring, or reviewing any file under `xllm/`, you **MUST** read [custom-code-style.md](.agents/skills/code-review/references/custom-code-style.md).
* The file above is a **required instruction file**, not an optional reference. Do not skip reading it.
* Apply the rules in [custom-code-style.md](.agents/skills/code-review/references/custom-code-style.md) to **both code generation and code review**.
* Follow DDD (Domain Driven Design) principles, and keep the codebase clean and maintainable.
* If [custom-code-style.md](.agents/skills/code-review/references/custom-code-style.md) specifies a rule, that rule takes precedence over the Google C++/Python Style Guide.
* Use the Google C++/Python Style Guide only for cases not specified in [custom-code-style.md](.agents/skills/code-review/references/custom-code-style.md).

## Review Instructions

* For code review tasks, you **MUST** first read [code-review/SKILL.md](.agents/skills/code-review/SKILL.md).
* Then read [custom-code-style.md](.agents/skills/code-review/references/custom-code-style.md) and apply it during the review.
* Review code changes for quality, security, performance, correctness, and maintainability following the project-specific standards.
* Review code changes for DDD (Domain Driven Design) principles, and keep the codebase clean and maintainable.
* Use the review workflow, checklist, severity rules, and output format defined in [code-review/SKILL.md](.agents/skills/code-review/SKILL.md).
* Apply the Google C++/Python Style Guide only when the project-specific style guide does not define the rule.
* Focus the review on the requested diff or changed files. Do not comment on unrelated code.

## AI 协作协议（多 AI 共享，所有会话必读）

本项目由多个 AI（Claude Code、Codex 等）轮流/并行开发。为避免断连丢上下文、实验被重复做、性能口径对不齐，所有 AI 会话必须遵守：

1. **开工先读** `.ai/STATE.md`（当前目标/机器占用/坑）+ `.ai/EXPERIMENTS.md` 最近 10 行。要做的实验若台账已有同名/同目标记录，先读结论再决定是否重跑。
2. **做完必记**：每个 build / benchmark / profile / deploy 实验完成后，**立即**向 `.ai/EXPERIMENTS.md` 追加一行（日期/AI/实验/机器/分支commit/协议/数值/结论/产物）。数值**原样抄录运行输出**，禁止凭记忆或换算；对比实验必须注明口径。新基准同步 `.ai/METRICS.md`（带完整口径才进基线表）；同 target 数字冲突先查口径差异。
3. **结束回写**：会话结束把进展、结论、未竟事项、机器释放情况追加到 `.ai/STATE.md` 的"会话接力记录"（新的在上），让下一个接手的 AI——可能是另一个——无缝续上。
4. **自治任务**（`tools/ai-mgr/supervisor.ps1` 驱动，或人工认领 `.ai/TASKS/<id>/`）：
   * 按 `spec.md` 执行；**每完成一个子步骤立即更新 `status.json`**（status/last_step/ts/progress_notes）——这是心跳，断线重启与看门狗都靠它。
   * 自主推进，**不要停下来问"下一步做什么"**；只有硬阻塞（权限/文件锁/必须人工决策）才置 `status=blocked` 并写 `blocked_reason`。
   * 达成成功判据 → `status=done` 并写 `report.md`（结论+证据+已登记实验清单）。无论如何收尾都要给出具体结论。
   * 人工停止开关：在仓库根创建 `.ai/STOP` 文件。
5. **机器互斥**：占用机器（benchmark/长编译）前后在 `.ai/STATE.md` 的占用表登记/释放，避免多会话互踩。
6. 完整说明、工具用法与并行实验队列见 `.ai/README.md`。
7. **任务树与子 AI**：管理 AI 建根任务（`status.json` 的 `role:"manager"`），把可并行的子任务拆成独立 `.ai/TASKS/<id>/`（`role:"worker"`，`parent` 填根任务 id，`assigned_to` 填 claude/codex，各自跑各自的 supervisor）；面板按 parent 渲染任务树。当前管理 AI 登记在 `.ai/MANAGER.json`（ai/session_id/current），换班或结束会话时必须更新；**被唤醒处理完事务后也更新 ts/current**（看门狗据此判断活性）。**管理 AI 看门狗**：`tools/ai-mgr/manager_watchdog.ps1` 每 15 分钟巡检——有 blocked/待评审/心跳停滞/pending-无-running 且管理 AI 静默>15 分钟时自动 `--resume` 唤醒（继承上下文）；唤醒失败拉新管理 AI 会话从黑板继承；再失败写 `.ai/ALERT`。状态见 `.ai/MANAGER_WATCHDOG.json` 与 `.ai/watchdog.log`。
8. **完成后评审**：spec 标 `review.required=true` 的任务，worker 达成成功判据后置 `status:"done"` **且** `review.status:"pending"`；管理 AI（或指定 `role:"reviewer"` 的任务）评审 report.md 与台账登记，写 `review.status:"passed" | "changes-requested"` + notes；changes-requested 则把 status 改回 running 并在 last_step 注明返工点。评审结论摘要追加 EXPERIMENTS.md。

### 硬规则（历史审计实证，违反必损失）

* **先查再做（两步必查，缺一不可）**：任何任务动手前先查 (a) **所有 AI（Claude+Codex）的历史会话记录里是否已有相关记录**——首选 grep `._tmp_hist_digests/`（56 会话精华，claude+codex 全量，2026-11-28 生成；用 `._tmp_ai_hist_scan.py` 可重扫收录新会话），需要细节再 grep 原始日志（`~/.claude/projects/*/​*.jsonl`、`~/.codex/sessions/**/rollout-*.jsonl`），以及 `.ai/EXPERIMENTS.md` 台账与 memory——做过/踩过的坑别重做；(b) **容器/镜像里是否已支持该功能**——战役镜像（如 xllm:1124-dev）是冻结环境，`/workspace` 下通常已有 build 脚本（BUILD.md）、依赖、流程文档（实测 2026-11-28：worker 自建环境 apt/Go/vcpkg 跑偏 5 轮，实际 `/workspace/build_xllm.sh` 现成）。**禁止在镜像内 apt 装依赖/下工具链/自建 vcpkg**，除非先确认容器内确实没有。
* **禁用 webReader MCP** 抓网页一律 curl/WebFetch——它的 mcp_tool_use 块触发网关 422，已报废 5 个会话（根因：aicode-proxy Pydantic 白名单缺 mcp 块，修复前此规则强制）。
* **长任务断连免疫**：下载/构建/长测一律 `nohup`/`setsid` + 日志落盘 + 断点续传；挂交互终端会被 SIGHUP 杀（实测 codex 下载 3 天反复死、claude chain.sh 46 分钟解决）。
* **噪声纪律**：效应 <15% 的性能主张必须同机同日 n≥3 交替复测并报区间（实测协议噪声 ±13~20%、跨机漂移 18%、C16 ±13~30%）；单轮只能标"信号"不能标"结论"。
* **会话卫生**：上下文约 70% 时主动 compact，且 compact 前先把关键结论写进 `.ai/`（台账/STATE）；上下文爆掉（Prompt too long · compaction failed）会话即死。
* **禁止并行 agent 共享同一 git 工作区写**（现场被毁 ×2 实测）；需要并行改代码用独立 worktree。
* **负结果必入档**：被门禁拒掉的候选/失败实验同样登记台账——那是"别再做"清单，防止下个 AI 重跑。