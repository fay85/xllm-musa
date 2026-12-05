# DSV4.1-Flash S1 优化分支：性能 / 运行环境 / 复现命令（2026-12-03）

> 分支：`perf/dsv41-flash-s1-20261203`（fay85/xllm-musa，base = v24 stock `9896b301` + 32 个实测验证 commits，HEAD = `05ca284d`（含 R61 merge））
> 口径：**单机单并发（S1 C1）**，random-32000 输入 / 1 输出 token
> 客户端：`sglang.bench_serving`（与 5-suite SLA 报告同款协议）

## 一、当前性能（S1 C1）

| 状态 | mean TTFT | 来源 |
|---|---|---|
| **R62 入账（免构建测量轮，无新 commit——R61 补丁 prefill 侧收益实测；二进制=sj5 `build_r61a_snapshot` 冻结快照 prefill sha `a56aafc9ac5099c8` 部署 sj1 `build_r62`，逐块 sha 中继）** | **R61 warp 补丁（`XLLM_DSV41_HC_METADATA_WARP` 默认 ON）prefill S1 侧收益实测入账（TTFT 战役目标；R61 的 A/B 是 decode 波协议未覆盖 prefill）**：S1 C1 配对 Δ **−10.19ms（−1.07%），SEM 3.03（3.4σ），4/4 负**（ON 942.41 vs OFF 952.59 mean_ttft_ms，记分 r1-r4；保险 r5-r6 **−7.86ms 2/2 负**；全 6 对 −9.41ms 4.6σ 6/6 负；OFF 臂均值 953.37 vs R58 实测锚 945.80 漂 **+0.80%<1%** 无需追加保险对；warmup 臂 944.93 落锚带） | 机制 census（同二进制 env 翻转，32k/1 profiled 请求 rank0 trace，脚本 246/247）：hc_metadata 族 **204 调用/请求 1:1 纯交换**（ON=WARP_ACTIVE warp 204/2.97ms vs OFF=BLOCK_ACTIVE block 204/13.51ms = **族 GPU −10.54ms/请求，−78%**），grid 形态双臂同（(2000/663/131/128,1,1)）、守卫族计数同（pair_pool 228/park 228/precombine_v2 205）、总 kernel 发射 11702=11702（纯替换零重排）；每调用 block mean 66.2/p50 50.1/p90 96.8/max 99.6µs → warp mean 14.6/p50 12.2/p90 20.0/max 21.8µs（~4.5×）；**warp 核大 n 表现如实记录：最大 grid (2000,1,1)≈n16000（R61 探针仅覆盖 n≤2000），warp p90 20.0µs vs block p90 96.6µs=族差主力，缩放健康无探针外回退**；R61 预期池 ~15ms/请求（204×~74µs 预测）vs 实测 block 族 13.51ms=预测带内；E2E −10.19 vs 族 GPU −10.54 = **~97% 兑换率**（R52 82% 主流饱和档）；profiled 单请求墙 1127.8→1116.3ms 独立旁证；门：M0 双臂 GSM18 18/18 + 算术 8/8 全过（ON 臂拆除后 60s 额外 GPU 释放等待，R57 教训）；A/B round-1 机制门双臂激活判据复核（ON warp204/block0、OFF block204/warp0）；工件 `logs/r62_census_{on,off}_v1`、`logs/r62m0_20261205T212628`、`logs/r62_ab_v1`、`logs/r62_verdict.md` + `scripts_5g/246-249` |
| **R61 落地（`207f3a74`，merge `05ca284d`；二进制 worktree set 20261205_r61a 快照 prefill sha `a56aafc9ac5099c8`）** | **decode 侧 mHC metadata prepare warp 路由（任务书 pair_pool 池 Phase 1 复证死亡后的备选 hc_pre_metadata 攻坚；R50b 模式=既有 env + 树内 stock kernel + 默认翻转 + 门扩展）**：C8 配对 Δ **−0.56ms（−1.38%），SEM 0.16（3.5σ），4/4 负**（ON **40.00** vs OFF 40.56 mean_tpot；OFF 臂=R60 代码态（c800048f）+ 补丁 env=0 复刻 R60 ON 锚 40.37 漂 +0.47%<1% 无需保险对；ITL 同向 −1.4%；吞吐 +0.9%；WAVE_BODY 分叉 1/32=A/A 噪声底）；C1 **−0.63ms（−2.69%）2/2 负——本轮无微退**（池表预测 −0.59 命中；C1 TPOT 23.49→22.84），env=0 位复刻逃生口保留 | Phase 1 复证（双窗 + 236/236b 相关性归因）：**任务书首选 pair_pool 死亡**（decode C8 刷新 1.45+0.25=1.70ms/步 <3ms 门；R52-era「14.30ms」系 prefill S1 归因；孤立探针地板 ~55µs、无树内替代核——记档 C16+ 池重估）；备选 hc_pre_metadata 活：**4.22ms/步 ≥3ms 串行主流 GPU-busy 核池**、86 调用/步（步内 verify 80 + gap draft 6）、launch site V41/mHC/prepare、grid (48,1,1)×32 步内 + (40,1,1)×32 draft；手术（单文件 +8/−2）：`XLLM_DSV41_HC_METADATA_WARP` 默认 false→true + 撤 num_tokens≤6 门（纯保守残留，warp 核 per-token 可扩）——warp 变体（dsa_cache_ops.cu 树内 stock）=寄存器+__shfl_sync 替代 20 轮 sinkhorn 的 ~42 次 CTA 屏障（MUSA 单 warp 块 ~1µs/次=绑定态：block 斜率 1.95µs/iter vs warp 0.25）；探针（R44/R45 纪律）：位级对抗电池 **0 fails**（FMA 收缩梯/sigmoid 中点/denormal/±1e30/ties × n=1..2000 × 3 seeds × 2 eps）+ 3.6-4.4×/调用（n=48: 50.1→13.6µs；block 固有 49-50µs=引擎态精确一致）；机制门（同二进制 env 翻转）：block 1892/92.82ms/4.22ms/步/p50 49.0µs → warp 1806/20.60ms/0.98ms/步/p50 11.2µs **1:1 交换**、家族 GPU −3.24ms/步（**−77%**）、守卫族不变（pair_pool 1.46→1.47/park 0.25→0.25/precombine_v2 0.56→0.55）；兑换率 ~86%（−3.24ms GPU/步 ÷ ~4.95 accepted/步 ≈ 预期 −0.65 vs 实测 −0.56，R45 档）；门：GSM18 18/18 双臂 + 算术 8/8 双臂 + **GSM18 正文 SHA 0/18 分歧**；prefill S1 侧预期 ~15ms/请求（204 调用 × ~74µs，decode A/B 未测如实记）；R62 移交：pre-draft 剩余 idle 无 >3ms 单点（R60 延续）/ C16+ pair_pool 池重估（行数×2 或超门）/ D2H 回读同步族 / GATE_BF16_FP32 / GSM8K-1319 复验 |
| **R60 落地（`c800048f`，merge `53ffbda9`；二进制 worktree set 20261205_r60a 快照 prefill sha `50dabc40f1464b35`）** | **decode 侧步间 pre-draft 输入构建 idle 收口（R59 移交头号集中位；R58 纪律先复证 GPU-idle 归因再动手）**：C8 配对 Δ **−0.42ms（−1.03%），SEM 0.084（5.0σ），4/4 负**（ON 40.37 [40.255-40.448 sd 0.08] vs OFF 40.79 mean；OFF 臂=R59 代码态（74f21f72）+ R60 补丁 env=0 复刻 R59 ON 锚 40.70 漂 +0.22% 无需保险对；ITL 同向 −0.97%；吞吐 +1.0%）；C1 **−0.25ms（−1.06%）2/2 负——R59 的 C1 +0.10 微退被治愈**（num_reqs==1 时 3 层 commit 链仍有 1/8 规模收益而融合读的 per-call int64 H2D 成本不存在），env=0 逃生口保留 | Phase 1 复证（双窗 n=21）：pre-draft 段 idle 8.40ms/窗（R59 移交 8.71 归因确认；成分=verify logits/accept ~2.2 + D2H 回读同步 ~1.4 + **3× draft-context KV 提交链 ~2.7（集中可融合位）** + clone ~0.9 + spec_input_builder ~1.9）；手术（R49/R25 接线模式——生产 kernel 已在树内）：`XLLM_DSV41_DRAFT_SMALL_COMMIT` 默认翻 true，`commit_draft_context`（paged_attention.h:441，每步 3 个 draft 层各一次）从 aten 提交链（argsort+sort+ge/lt/logical_and/ne+aten::index→nonzero（D2H 计数同步 149-291µs）+index_select×2+index_copy_）改走既有融合核 `deepseek_v41_scatter_small_cache_native`（dsa_cache_ops.cu:661，一次发射/层、确定性 latest-wins、越界过滤=构造性位级等价）；门 slots.numel()>1 且 ≤48（C8 ~8×5=40-48 行恒过，C16+ 安全回退 argsort）；机制门（二元裁决）：pre-draft 墙 10.75→8.87ms/gap（−1.88）、idle 8.40→7.16、argsort/sort/nonzero/aten::index 3→0/窗、musaLaunchKernel 174→63、small_context_commit 66 注记全 fired（3/gap×22 gap，门可达性构建前 R59 二进制 env=1 预证=规避 R36 no-op 模式）；门：GSM18 18/18 双臂 + 算术 8/8 双臂 + **GSM18 正文 SHA 双臂逐题相同**；幅度档：A/B −0.42 vs census idle −1.24/gap=兑换率 ~34%（straggler max + 段内串行掩盖 + profiled 口径，R57 2.4%/R59 >100% 先例带内如实记）；R61 移交：pre-draft 剩余 idle 7.16ms/窗无 >3ms 集中位（成池难）/ C16+ 行门 kernel 分块扩展 / D2H 回读同步族 |
| **R59 落地（`74f21f72`，merge `267e7ad3b`；二进制 worktree set 20261205_r59a 快照 prefill sha `8e71ccaa36e65b0b`）** | **decode 侧 eager draft 链融合读（R58 教训执行轮：先判 GPU-idle vs GPU-busy drain 再动手）**：C8 配对 Δ **−0.61ms（−1.49%），SEM 0.08（7.6σ），4/4 负**（ON 40.70 [40.65-40.78 sd 0.06 极稳] vs OFF 41.31 mean；OFF 锚 vs R56 41.498 漂 −0.45% 无需保险对；ITL 同向 −1.6%）；C1 +0.10ms（+0.42%，2/2 微正）如实记——num_reqs==1 时链坍缩收益 ~1/8 而 per-call int64 H2D 为净增，收益随 batch 放大（C8 收益绝对值为 C1 成本 6×），env=0 逃生口保留 | Phase 1 双窗归因（**R59 结构性发现：R57 池表只覆盖步内，步间 DSpark draft 段另有 21-27ms/步 GPU idle；R54「draft 46.1ms」= 步间段本体确认，两口径互补不重叠**）：手术=eager per-request aten 窗口链（arange/index_select/where/cat 风暴，24 实例/窗，draft-forward 段 13.81ms/窗 host-paced idle）→ stock 融合 singular 读 kernel（`deepseek_v41_swa_draft_read`，经 `paged.forward_draft_block_static`，attention 入口不变）；构造性位级等价（0.0f 行/同 slot 算术/同 picks 掩码 int64 精确宽度）+ GSM18 正文 SHA 双臂逐题同（A/B 无 accept-length 混淆）；机制门（二元裁决）：fused 528/eager 0（ON）vs 0/504（OFF 基线复现）、步间 where 145→49/窗、draft-forward 墙 27.08→18.83、busy 13.27→8.93、步间总墙 45.01→33.42（−11.6ms/窗 profiled；MECHANISM_GATE 打印 FAIL 系 where<10 阈值误校准把 pre/post 残余 49 误判，如实记录）；门：GSM18 18/18 双臂 + 算术 8/8 双臂；env `XLLM_DSV41_DRAFT_FUSED_READ` 默认开、=0 位复刻逃生口；幅度档：A/B 隐含节奏增益超 census 单 rank 步间墙口径 ~5×=8 rank straggler 复合候选（R37/R40 >100% 兑现先例）；R60 移交：pre-draft input build 8.71ms idle（跨模型通用 worker）/ 步间尾 draft kernel 排空 8-10ms（GPU-busy drain 不可转化）/ 步内 idle 作用域全 <3.5ms 无集中位 |
| **R57 落地（`d0970a0c`，merge `14cbf369c`；二进制 worktree set 20261205_r57a 快照 prefill sha `f4d6c399f78639ec`）** | **decode 侧 snapshot-prefix 持久分配 arena（R56 移交的 R50 T2 host 池路线；Phase 1 归因=池仍在（decode idle 42.8-44.8ms/步 profiled）但成分换代——R47 的 .item()/H2D 已死（0.93/4.6ms/步），池=分配派发+aten 小算子链+launch 节拍，top-1 idle 段双 rank=`V41/DSpark/snapshot_target_state`：407 次/步 snapshot_prefix 调用各分配 3 个 tiny 输出张量=1628 次全新分配/步（全被 kernel 整量覆写）→ `DeepseekV41SnapshotArena` 持久 carve（1MB u8 块、16B 对齐 first-fit、逐步复位；section-1 restore 先于 section-3 snapshot、同一 host 线程=有序安全复用）**：C8 配对 Δ **−0.34ms（−0.82%），SEM 0.12（2.8σ），4/4 负**（ON 41.264 vs OFF 41.601 mean）；C1 −0.05ms（2/2 负，sem 0.01） | 机制门 PASS（二元裁决）：snapshot scope 分配族 1628 次/9.95ms→**0/0**（scope 仅剩 launch 345.7 次/1.482ms，kernel 发射保留）；decode 分配族 8763→6571 次/步、CPU 57.0→43.2ms（profiled，窗口成分差异如实记）；**gap 归因：host −13.8ms/步只兑 −0.34ms TPOT=分配派发大部分被 GPU 异步执行覆盖（兑换率 ~2.4%），为后续 alloc 复用轮定量预期档**；门：GSM18 18/18 双臂 + 算术 8/8 双臂 + body SHA 跨臂 **0/64 分歧**（同臂 A/A 亦 0，低于 R49/R50b 的 1/32 噪声底）+ M0 C1 23.674/23.726（R56 锚 23.729 零漂移）；env `XLLM_DSV41_SNAPSHOT_ARENA` 默认开、=0 位复刻逃生口；R58 移交：prefill ragged legacy `.item()` 链（~98ms item + 289ms 事件同步/prefill 步，moe.h:274 非 >127 行分区路径未覆盖 R32 async 家族——同步阻塞型预期 1:1 兑换）> 剩余 decode 分配族（batched_decode 2076 次/步、SWA commit 2263 次/步，本轮已定量 ~2-3% 兑换率档） |
| **R50b 落地（`6588f0de`，merge `62a50f15a`；二进制 worktree set 20261205_r50b2 prefill sha `413bcb2920730cb9`）** | **decode 侧 gate 投影后端默认化（R50 归因发现→R50b 落地；sj1/3.3.10 帧执行——驱动事件后 5.1.0 帧失守：sj3/sj4/sj9 均被换 5.3.0-server，5.1.0 栈 MCCL ABI 死路，A/B 迁 sj1（R33/R38 先例））**：C8 配对 Δ **−2.215ms（−4.58%），SEM 0.455（4.9σ），4/4 负**（ON 46.200 vs OFF 48.416 mean）；C1 −0.201ms（9.7σ）2/2 负；**主量化证据=R50 归因 SIMT 臂 5.1.0 帧实测（C8 TPOT 38.03→35.81ms −5.8%、ITL −10.5ms/步、吞吐 192.9→203.9 tok/s、机制 1:1）**，sj1 帧配对为同向佐证（3.3.10 偏移如实记，两帧分开记） | 根因=5-guard 起服链漏设 `XLLM_DSV41_GATE_SIMT`（官方 v24 launch env 有）→ decode rows≤48 走 fp32 torch::linear 回退=sgemm_nt_256_128x128_robust64 46 次/步@C8 24.8ms/步（~2 CTA grid 饥饿 ~9.7GB/s；C1 的 M=6 muBLAS 自动选快核无此病理）；修复=native.h 代码默认翻转（R46 守卫默认化同款——launch 链再漏防住）+ env=0 位复刻逃生口；机制门 PASS（二元裁决）：OFF sgemm 46/步+gemv 0 → ON sgemm 6/步（40 次 MoE gate 调用全消，6 残余=compressor gate GEMM 后续候选）+ gate_gemv 40/步；门：GSM18 18/18 双臂 + 算术 8/8 双臂 + body SHA C8 1/32=A/A 噪声底 / C1 0/16；GATE_BF16_FP32（MATE tensor core）未测候选；驱动事件（战役级基建）：zhangyu VLM 战役把 sj1-4 组 5.1.0 帧全换 5.3.0（实证=已知良好 build_r49 二进制同签名 MCCL 崩溃），后续 decode 轮（graph/compressor/BF16_FP32）均需 3.3.10/5.3.0 帧口径 |
| **R52 落地（`a5ec2ddf`，merge `2671439b0`；二进制 worktree set 20261205T004129_r52 快照 prefill sha `1c522c02068d1b75`）** | sj11/3.3.10 口径配对 **−15.83ms（−1.62%），SEM 3.40（4.65σ），4/4 负**：ON 951.95/961.16/960.54/958.23（mean **957.97**）vs OFF 977.08/972.26/970.94/974.90（mean 973.80——OFF=HC_PRE_COMBINE_V2=0 位复刻 e13c284f 态）；GSM8K 双臂 18/18 输出**字节一致**；391/Paris 全 9 臂过 | R52 A/B 4 对配对（**hc_pre_combine vec8 块几何**：每线程 1 输出元素 2B 标量装载 424GB/s 离地板 3.8×（205 调用/请求全在主计算流，家族 25.06ms）→ 每线程 8 连续 hidden 元素 uint4 16B + hc_mult=4 特化 + pre 值寄存器缓存；逐元素累加序与表达式形状同基线=构造性位级精确（探针 165 字节级验证 4/4 对抗用例 + 2.98×/2000-token 形状）；机制证据（round-1 门 PASS）：家族 GPU 25.06→8.52ms（**−66.0%**）、发射数 1:1（205/205）、总核数 11702=11702 纯替换、guard 族与 aten 普查全等；env `XLLM_DSV41_HC_PRE_COMBINE_V2` 默认开、=0 位复刻、形状守卫回退（非 2 字节标量/hc_mult≠4/未对齐/hidden%8≠0）；R22 unroll4 探针 2.15× 当时因 1140ms 栈 70% busy 吸收撤回——现栈主流 82% busy 前提翻转、E2E 兑现 ~96%；同轮 comp1（Tf32HcPrenormGemm→融合 custom kernel）**探针级负结果闭环**：fp32 标量实测 2.05 TFLOPS（微基准 0.51-0.65 + 实际内核 2.05）vs 15% 门需 14.1 TF（MATE TF32 MMA 管道不可达，R17 时代「33.12→~1.5-2ms」预期机制级证伪：池非 launch 开销是 TF32 MMA 真工作）；机器事件：sj9 驱动已被换 5.3.0-server + zhangyu VLM 波次化占用（2688x 端口抢占 EADDRINUSE 实证）→ A/B 迁 sj11（R33/R34/R38/R40 先例，+215ms 偏移如实记档；sj9 headline 复核待窗口，R45 态 746.5ms 口径位待 R52 −15.83 并入） |
| **R49 落地（`e13c284f`，merge `1f371ace1`；二进制 worktree set 20261204_r49b 快照 prefill sha `3b17abaaa4aa7311` / decode `0a60d941e68ce1d8`）** | **decode 侧首个大额收益（R47 T1 钦点池，sj4/5.1.0 TP8/EP8 单节点，10k/1000×32，R38b 加固配对协议）**：C8 TPOT 96.15→37.91ms（配对 Δ **−58.25ms/−60.5%**，SEM 0.60=96.5σ，4/4 负）；C1 20.58→14.80ms（**−5.78ms/−28.1%**，SEM 0.06=95.1σ，2/2 负）；OFF 臂精确复现 R47 基线（C8 96.15 vs 96.84 / C1 20.58 vs 21.22，同 5.1.0 驱动帧）；C8 吞吐 76.2→192.9 tok/s（2.53×） | 机制（round-1 机制门六项全过）：launches/步 32727→6501（−80.1%）、argsort 三件套 2584→24/步（−99.1%）、FloorMod −96.7%/FloorDiv −89.9%、elementwise GPU 155.1→11.7ms/步、dsa/indexer 按步归一持平（计算主体零变化）；新核：picks 320/步 + scatter_wide 640/步（两遍所有权）+ paged_ring 320/步 + paged_scatter/gather 64/步；门：GSM18 双臂 18/18 + 算术 8/8 双臂 + GSM18 bodysha ON==OFF；decode 波 body SHA 1/32 分叉=A/A 噪声底（AA_ON/AA_OFF 判别实验同 1/32=跨实例非确定性）；实现：`XLLM_DSV41_DECODE_FUSED_SLOTS` 默认开（=0 位复刻）+ 宽核 CHECK >6→≥1（核本体行通用）；ON 臂含 Layer A env 对齐（PREFILL_FUSED_SLOTS/INDEXER_PLAN_FUSED=1，R47 基线为 C-sweep parity 显式关） |
| **R45 落地（`7174c8ca`，merge `8fd67d197`；二进制 worktree 隔离构建 set 20261204_r45b 快照 prefill sha `b1bf6f6acdb9d7e2`）** | sj9/5.1.0 口径配对 **−10.03ms（−1.33%），SEM 0.86（11.6σ 配对系历史最强分离），4/4 负**：ON 747.28/742.73/749.83/746.28（mean **746.53**）vs OFF 757.58/752.45/757.78/758.42（mean 756.56——OFF=ATTN_QUANT_V2=0 位复刻 R42 态、复现 R42 OFF 带 756.90 会话漂 −0.3ms 如实记录）；vs stock 945.61 累计 −199.1ms（−21.1%；A/B 二进制为 5c1018d6+R45，不含 R46 守卫默认——R46 判决 S1 parity 统计零，叠加安全） | R45 A/B 4 对配对（**attention FP4 rope QDQ 多组几何**：warp-per-group（每 warp 1 组/每 lane 1 元素、延迟受限 issue 2%、有效带宽 23GB/s）→ 每 warp 覆盖 32×ElemsPerLane 连续元素（行内 4-8 量化组）：rope token warp-uniform（每 warp 1 次 positions 装载替代每 pair 2 次 gather）、rope pair 寄存器内（消 partner 双装载）、独立 table gather MLP、uint2 向量访存、寄存器 fmaxf + 子 warp butterfly 组归约、64 位整除从每 lane 3 次降到每 warp 2 次；**rope 算术 = 基线编译出的 fmaf 收缩形态逐字**（独立位级探针 4 模式矩阵锁定 mode2：fp4 中点阶梯×已知组 scale、±0、denormal、±inf、NaN、全幅随机，9 形状案例全过）；env `XLLM_DSV41_ATTN_QUANT_V2` 默认开、=0 位复刻；机制证据（round-1 双臂 trace 门 PASS）：家族 20.01→10.65ms（**−46.8%**）、attention 侧 gs=16 10.44→3.84（−63%）/indexer 侧 gs=32 9.57→6.81（−29%）、发射数 1:1（家族 625=625、总核 11702=11702 纯替换）、审计族全等、激活签名 ON v2=625/基线=0；GSM8K 双臂 18/18 输出**字节一致**；391/Paris 全 8 臂过；机器全清 |
| **R46 落地（`2cb83550`，merge `4dde92014`；二进制 worktree set 20261204_r46a 快照 prefill sha `d3fe990ca1a0eea5` / decode `3e1cdde7fe67e25d`）** | **5-guard 并发能力默认化（5-guard 实验判决落地轮）**：S1 parity 统计零（sj11，4 对 R38b 加固协议：Δ +1.72/+7.66/−1.03/−11.86 = mean −0.88ms，SEM 4.09 = −0.21σ，单请求口径不改）；**C1 TPOT spot-check（sj2，random 10k/1000×32，conc=1）：ON（新默认+seqs=8）31.61ms vs OFF（escape 全 0+seqs=1）70.07ms = 2.22×，与 5-guard 参考（31.54/70.30=2.23×）精确复现**；TTFT 490.7/489.2ms、吞吐 31.18/14.19 tok/s 同口径吻合 | 4 守卫 env 默认 ON（`XLLM_DSV41_BATCHED_DECODE`/`XLLM_DSV41_SPEC_SELECTIVE_COMMIT`/`XLLM_DSV41_FUSED_SPEC_SNAPSHOT` + 调度侧 `XLLM_DSV4_SINGLE_SEQUENCE_PREFILL` unset=on），**=0 逃生口全部保留**（get_bool_env 语义：非 1/true 值即 false）；崩溃位加固：native.h:419 运行时全 rank abort → `initialize_decode_batch_policy()` 启动期 fail-fast 可读校验（守卫关+max_seqs>1 组合，指名 env 与两条修复路径；纯 PD prefill 角色豁免；运行时 CHECK 保留为最后防线+升级文案）；负测试 PASS（escape 全 0+seqs=8 → 权重加载后 ~2s 启动期可读错误退出，非运行中 core dump）；精度：GSM8K 单题双臂 exact + GSM18 18/18 双臂（answer 级；7/18 正文 byte 级分叉=路径级 decode 变化预期，与 5-guard 同验收口径）+ 并发算术 8/8；**pending GSM8K-1319 milestone certification**；1P1D 拓扑未验证（诚实标注；5-guard 判决与 R46 三件套均为单节点 TP8/EP8 口径） |
| **R42 落地（`5c1018d6`，二进制 set 20261204_r42a 快照 prefill sha `cd057adf`）** | sj9/5.1.0 口径配对 **−4.65ms（−0.61%），SEM 1.61（2.88σ），4/4 负**：ON 751.60/752.09/749.49/755.81（mean **752.25**）vs OFF 757.98/759.69/753.88/756.05（mean 756.90——OFF=Q_EMPTY=0 位复刻 R40c 态、复现 R41 headline 758.08 会话轻漂 −1.2ms 如实记录）；**headline 差 758.08→752.25 = −5.83ms；vs stock 945.61 累计 −193.4ms（−20.4%）** | R42 A/B 4 对配对（**q=zeros pad 消除**：ragged S4FP8 专家路径每 MoE 周期两次零填充（q [total,5120] + activated [total,2304]）只为 alignment pad 行服务——pack 只写真行、swiglu/combine 源码级跳过 pad、双 GEMM 输出本就 torch::empty；唯一不可源码验证消费者=mubin，构造性验证 **96/0 PASS**（真实 launcher.so/kernel.mubin + 引擎同款 11 参调用，4 provider 变体×2 GEMM 形状×3 seed×4 垃圾模式（NaN 0xFF/0x7F、+448、随机字节），真行输出位级一致、pad_out_diff>0 全场（垃圾确实流入 mubin pad 行计算但从不跨行）、NaN canary 未触发、determinism 对照过；scripts/113 + logs/r42_pad_semantics.txt）；zeros→empty（env `XLLM_DSV41_Q_EMPTY` 默认开、=0 位复刻）；机制证据（round-1 双臂 trace + 证伪门 PASS）：fill 核 1429→1229（**−200=100 周期×2 精确**）、fill GPU −4.44ms/请求、总核 11902→11702（−200 纯消除零替换，pack/swiglu/combine/shared_swiglu 100=100 全等数）、aten::zeros host op −200；GSM8K 双臂输出**字节一致**（18/18, 151 tokens）；391/Paris 全 8 臂过 |
| **分支 HEAD sj9/5.1.0 复核（R41 前奏，R40 栈 `ddcfe98f` 冻结快照 set 20261204_r40c，prefill sha `dad4afdf`）** | **758.08ms**（ON 4 轮：760.99/752.29/760.61/758.43；OFF=810.13 态位复刻（五 env 关：ROPE_VEC8/RAGGED_VEC8/CED_TAIL_FUSED/OUTPUT_ROPE_V2/KEY_ROPE_VEC8）4 轮 800.72/803.38/802.84/797.22 均值 801.04——会话轻漂 −9.1ms 与 R39 的 −7.4 同形态如实记录；**配对 Δ −39.73/−51.09/−42.23/−38.79 → mean −42.96ms ± 2.81（15.3σ，4/4 负）= R35+R37+R40 合并配对（预期 R39 −30.25 + R40 −14.42 ≈ −44.7 ✓）**；headline 差 772.50→758.08 = **−14.42ms 与 R40 的 sj11 配对 Δ 精确一致**；vs stock 945.61 累计 **−187.5ms（−19.8%）**） | R41 前奏 sj9 清洁机复核 4+4 轮配对（112 号驱动：frozen r40c 快照 + sha 守卫、IP=10.121.32.7 本机、uncounted warmup；GSM8K 双臂 18/18 **字节一致 True**、391/Paris 全过、机器全清 REMAINING_CONTAINERS:[]。首次尝试 r1 ON 臂瞬时栈死亡（探针 391=0/Paris=0、8 rank 仅 3 存活、GSM8K 挂起——启动 race 家族，同二进制 warmup 已过）→ 杀驱动清容器重跑全程干净（R30 管线笔记「偶发重试即可」先例）——**新 official headline** |
| **分支 HEAD（R40 落地，`ddcfe98f`）** | sj11/3.3.10 口径配对 **−14.42ms（−1.43%），SEM 5.43（2.65σ），4/4 负**：ON 988.56/994.42/995.13/987.67（mean 991.44）vs OFF 1015.25/999.67/1000.42/1008.12（mean 1005.87）；r2/r3 中心 −5.3ms、r1/r4 −26.7/−20.5（轮位噪声，加固协议臂序交替下如实记录） | R40 A/B 4 对配对（**rope QDQ 硬件转换 vec8v2**：R35 vec8 核实测 522-527GB/s 离 1.6TB/s 地板 3×、100% 占用、16B 访存已最优——真瓶颈=逐元素 QDQ 转换指令链（c10 软件 fp8→f32 反量化 + 软件 f32→bf16 RNE），每 SM 指令预算 853K vs 771K 周期@1.5GHz 精确吻合 ~500µs 大调用；v2 核同几何同数学链（同 uint4 16B/同 32 列组/同 shuffle max/同 fp32 除法/同 clamp），换 MUSA 硬件 intrinsic（fp8→half→f32 两步数学精确、`__float2bfloat16_rn` 同 RNE），量化步 `kSoftwareQuant` 模板按各 baseline 精确复刻（warp/v1=硬件 `scaled_fp8_conversion`；key rope=smem 字面 clamp+c10 软件构造器逐字——两链 NaN clamp 方向相反 −448 vs +448）；**意外发现搭车：key rope 正向族（heads=1）R35 从未覆盖，103 次 3.25ms@71GB/s → v2 1.55ms（−52%）**；机制证据（round-1 双臂 trace + 自动证伪门 41.0%≥25% PASS）：output-rope 家族 24.17→14.33ms（−40.7%，大调用 497.7→287.3µs=−42.3%，有效带宽 522→~910GB/s）、核计数 100→100/103→103/总数 11902=11902 纯替换；GSM8K 双臂输出**字节一致**；E2E −14.42 超过 GPU 家族节省 −11.54（>100% 兑现，R37 pack 同款二阶效应，诚实标注）；env `XLLM_DSV41_PREFILL_OUTPUT_ROPE_V2`/`XLLM_DSV41_KEY_ROPE_VEC8` 默认开；sj9 headline 复核待下窗（772.50 @R35+R37 态 − R40 14.42 预期 ~758） |
| **分支 HEAD（R38 落地，`fb1b595b`）** | sj11/3.3.10 口径统计零：加固协议（不计入 warmup + 臂序交替）配对 Δ **+1.28ms ± 1.34（0.95σ，1/4 负）**：ON 997.27/1003.06/1002.13/997.05（mean 999.88）vs OFF 999.20/1000.64/997.85/996.71（mean 998.60）——首轮 +39.8 均值被 r1 冷首臂（+104.6）与 r4 未解释均匀抬升（+67.9）污染 | R38 A/B 4+4 对（**CED 尾窗融合**：R36 双 no-op 根因闭环=static_verify 全负载从不发生（marker 8-rank 运行时证据；fd 域实为 partitioned q=16/kv=128，ring 本就 R25-fused）；picks 门 q>48 与 wide commit 门 !partitioned 两行门控扩展（`XLLM_DSV41_CED_TAIL_FUSED` 默认开）；机制全证：fd 域 20→0、fused picks 80→100、wide commit 160→200、fallback scatter 20→0、ring 100=100、GSM8K 双臂字节一致；严格减功 ~150 host op + ~33 kernel/fd 域，E2E 统计零=R22 host-pace 吸收物理，R30/R32/R34 先例口径提交） |
| **分支 HEAD sj9/5.1.0 复核（R39，`2a61644b` 栈 worktree 隔离构建 set 20261204T024711_r37c，prefill `29ca3846`）** | **772.50ms**（ON 4 轮：775.68/779.39/765.71/769.22；OFF=810.13 态位复刻 4 轮 801.19/800.77/801.91/807.12 均值 802.75——OFF 臂稳 ±1.5ms、vs 810.13 会话轻漂 −7.4ms 如实记录；**配对 Δ −30.25ms ± 4.03（7.5σ，4/4 负）**；headline 差 810.13→772.50 = **−37.63ms**；vs stock 945.61 累计 **−173.1ms（−18.3%）**） | R39 sj9 清洁机复核 4+4 轮配对协议（GSM8K 双臂 18/18 精确、391/Paris 全过）——**R35+R37 收益在 sj9/5.1.0 强复现成立**，新 official headline |
| **分支 HEAD（R37 落地，`2a61644b`）** | sj11/3.3.10 口径配对 **−18.81ms ± 2.47（7.6σ，4/4 负，配对系历史最强分离）**：ON 998.82/996.16/999.35/1000.77（mean **998.78**，首次破千）vs OFF 1021.33/1018.58/1017.63/1012.79（mean 1017.58） | R37 A/B 4 对配对（**ragged expert pack vec8**：1B/线程标量拷贝 ~515GB/s → 16B 向量，家族 GPU 14.76→6.53ms/2.26×，总核数 12482=12482 纯替换，guard 家族 swiglu/combine 计数不变——**机制证据先行纪律**在 round-1 单臂 trace 即拦截了 combine vec8 的 3× 回退与 swiglu 的地板平价（已归档 r37_aborted_archive），轮内收窄为 pack-only）；GSM8K 双臂输出字节一致；sj9 绝对 headline 待下次复核（当前 810.13ms @R33+R34 态 − 27.47 − 18.81） |
| **分支 HEAD（R35 落地，`5555f245`）** | sj11/3.3.10 口径配对 **−27.47ms ± 9.12（3.0σ，4/4 负）**：ON 1012.80/1049.60/1013.98/1009.74（mean 1021.53）vs OFF 1067.58/1067.64/1033.87/1026.91（mean 1049.00） | R35 A/B 4 对配对（**output_rope QDQ vec8**：warp 标量核 LSU 受限 ~290-350GB/s 离地板 5.5×，60 大批 43-47ms 主流 GPU；vec8 位级精确构造，家族 GPU 46.63→24.13ms/1.93×，总核数 12482=12482 纯替换，GSM8K 双臂输出字节一致）；sj9 绝对 headline 待下次复核（当前 810.13ms @R33+R34 态 − R35 的 27.47） |
| **分支 HEAD sj9/5.1.0 复核（R35，`b37e2fbc` 栈二进制 set 20261203T235108）** | **810.13ms**（ON 4 轮：801.23/820.85/803.54/814.92；OFF=R32 态位复刻 4 轮 857.06/828.85/818.63/821.45 均值 831.50，r2-r4 中心 822.98 **精确复现 823.19 headline=机器零漂移**；配对 Δ −21.36ms±11.64（4/4 负，r1 冷态离群主导、r2-r4 中心 −9.9）；headline 差 823.19→810.13 = **−13.06ms**） | R35 sj9 清洁机复核 4+4 轮配对协议（GSM8K 双臂 18/18 精确、trace/GSM8K/391/Paris 全过）——**R33+R34 收益在 sj9/5.1.0 复现成立**，新 official headline |
| **分支 HEAD（R34 落地，`b37e2fbc`）** | sj11/3.3.10 口径统计零：配对 Δ −2.53ms（SEM 2.67，0.95σ，3/4 负）vs OFF 均值 1032.72ms（ON 1030.20ms） | R34 A/B 4 对（**机制全证**：hash_lookup host 墙 18.7→9.6ms、flip 72→3、aten op 4002→2232、AOT 发射数不变；E2E 统计零=R30/R32 先例口径提交） |
| 分支 HEAD（R33 落地，`b867e9ae`） | sj11/3.3.10 口径 ON 臂 4 轮：1024.12/1033.16/1029.59/1026.20（配对 **−10.46ms** vs OFF 均值 1038.73ms；机器偏移 +215ms vs sj9 参考系，绝对值不可跨机比） | R33 A/B 4 对配对（3.7σ，4/4 负；GSM8K 双臂字节级一致） |
| 分支 HEAD（R32 落地，`9cb3d78e`） | ON 臂 4 轮：831.79/820.17/825.65/815.15（均值 823.19ms） | R32 A/B 4 对配对（E2E −0.96ms 统计零；机制全证见链注） |
| R31 状态（`316621a4`，R32 OFF 臂） | 824.15ms（830.63/817.69/823.37/824.92） | R32 A/B 同会话 |
| R28 状态（`9d6ef3c8`） | 823.1ms（ON 臂 4 轮：825.49/822.31/824.11/820.40） | R28 A/B 4 对配对，清洁 sj9，8-prompt 协议 |
| R27 状态（`1afa595a`，R28 OFF 臂） | 829.15ms | R28 A/B 同会话 |
| R26 状态（`6807b75e`，R27 OFF 臂） | 872.26ms | R27 A/B 同会话 |
| 9 commits（`4a4ad044`，R26 OFF 臂） | 882.25ms | R26 A/B 同款协议 |
| 8 commits（`e752e024`，二进制 `e62ceee4`） | 893.0ms（med 880.1 / p90 940.7 / p99 960.8） | 清洁 sj9 绝对值（R25 基准） |
| v24 stock（`9896b301`） | 945.61ms | zhangyu 480-prompt 口径（**跨协议参考**） |

**链内严格可比数字**（同 8-prompt 清洁机协议）：893.0 → 875.3（R25，−17.1ms，2.6σ）→ 869.5（R26，−12.72ms，3.3σ）→ 842.6（R27，−29.69ms，3.0σ，战役最大单项）→ **823.1**（R28，−6.07ms，SEM 1.66 = **3.7σ 配对协议最强分离**）→ 820.88（R31，−4.58ms，2.2σ，4/4 负，配对累计 **−70.2ms**）→ R32 统计零（−0.96ms，0.33σ：ON 823.19 vs OFF 824.15，r1-r3 微 +1~2.5ms 形态 vs r4 −9.77ms；**机制全证**：MoE 域 musaStreamSynchronize 60 次/495.3ms→**0**、aten::item host 时间 518.9→11.7ms、kernel 计数双臂逐位一致 13005=13005 纯重排零替换）→ R33 −10.46ms（SEM 2.80 = 3.7σ，4/4 负，配对系累计 **−80.7ms**；sj11/3.3.10 机器口径——OFF 基线 1038.73ms 对 sj9 参考系 +215ms 偏移如实记录，配对 Δ 为判决量：shared 专家 RS 后串行尾压缩，机制见下表 R33 行）→ R34 统计零（−2.53ms 0.95σ 3/4 负，sj11 口径：engram 分 tile hash 链 per-chunk 提升，机制全证 scope host 墙 −51%）→ **R35 sj9/5.1.0 复核 810.13ms**（新 official headline：R33+R34 栈绝对值复核，ON 4 轮均值 810.13 vs R32 态 OFF 位复刻 831.50——r2-r4 中心 822.98 精确复现 823.19=机器零漂移；配对 Δ −21.36±11.64（4/4 负，r2-r4 中心 −9.9）；headline 差 −13.06ms 与 sj11 配对系 R33 −10.46 + R34 −2.53 一致）→ **R35 −27.47ms（SEM 9.12=3.0σ，4/4 负，配对系累计 −108.2ms；sj11/3.3.10 口径：output_rope QDQ vec8——warp 标量核 LSU 受限 5.5× 离地板的带宽病理，R33 同款打法；机制证据：rope 家族 GPU 46.63→24.13ms、总核数 12482=12482 纯替换、GSM8K 双臂字节一致）→ R37 −18.81ms（SEM 2.47=7.6σ=配对系历史最强分离，4/4 负，配对系累计 −127.0ms；sj11 口径：ragged expert pack vec8——1B/线程标量 ~515GB/s → 16B 向量，pack 家族 GPU 14.76→6.53ms/2.26×、总核数 12482=12482、guard 家族不变、GSM8K 双臂字节一致；ON mean 998.78 首次破千。机制证据先行纪律在 round-1 单臂 trace 拦截了 combine vec8 3× 回退与 swiglu 地板平价（原核 1.42TB/s 已近极限），轮内收窄 pack-only——R36 移交的另两个 mover 手术位经实测为假阳性）→ **R39 sj9/5.1.0 复核 772.50ms**（新 official headline：R35+R37 栈绝对值复核，ON 4 轮均值 772.50 vs 810.13 态 OFF 位复刻 802.75（OFF 臂稳 ±1.5ms、会话轻漂 −7.4ms 如实记录）；配对 Δ −30.25±4.03（7.5σ，4/4 负）——R35+R37 收益 sj9 强复现；headline 差 810.13→772.50 = −37.63ms；vs stock 945.61 累计 **−173.1ms/−18.3%**）**→ R38 统计零（+1.28ms 0.95σ 1/4 负，sj11 加固协议口径：CED 尾窗 picks/commit 融合——R36 双 no-op 根因=static_verify 从不发生、真手术位=两行门控；机制全证 fd 域 20→0/picks 80→100/wide 160→200/fallback 20→0/ring 100=100，GSM8K 字节一致；严格减功先例提交）→ **R40 −14.42ms（SEM 5.43=2.65σ，4/4 负，配对系累计 −141.4ms；sj11/3.3.10 口径：rope QDQ 硬件转换 vec8v2——R37 教训执行（GPU 手术前先实测原核带宽）：527GB/s 残余瓶颈=逐元素 QDQ 转换指令吞吐（c10 软件反量化/RNE）非访存模式；output-rope 家族 24.17→14.33ms（522→~910GB/s）+ key-rope 新发现家族（R35 未覆盖，heads=1 正向）3.25→1.55ms；机制证据先行：round-1 双臂 trace + 自动证伪门（≥25% 大调用降幅）41.0% PASS、核计数 11902=11902 纯替换、GSM8K 双臂字节一致；E2E −14.42 vs GPU −11.54 的 >100% 兑现如实标注）→ **R41 sj9/5.1.0 复核 758.08ms**（新 official headline：R40 栈绝对值复核，frozen r40c 快照 dad4afdf+sha 守卫，ON 4 轮均值 758.08 vs 810.13 态五 env 关 OFF 位复刻 801.04（会话轻漂 −9.1 如实记录）；配对 Δ −42.96±2.81（**15.3σ**，4/4 负）=R35+R37+R40 合并（预期 −44.7 ✓）；headline 差 772.50→758.08 = −14.42 与 R40 sj11 配对 Δ 精确一致；vs stock 945.61 累计 **−187.5ms/−19.8%**；GSM8K 双臂字节一致；首次尝试 r1 ON 臂瞬时栈死亡（3/8 rank 存活、启动 race 家族）重跑全程干净）**→ **R42 −4.65ms（SEM 1.61=2.88σ，4/4 负，配对系累计 −146.1ms；sj9/5.1.0 口径：q=zeros pad 消除——mubin pad 语义构造性验证 96/0（NaN canary，scripts/113）+ fill 核精确 −200/总核 −200 纯消除 + fill GPU −4.44ms/请求；E2E −4.65 vs GPU 池 −4.44（>100% 兑现，R37/R40 同款二阶效应）；ON mean 752.25 = **新 official headline 口径位**（headline 差 −5.83，vs stock 945.61 累计 −193.4ms/−20.4%）**；吞吐 +5.7%（R27 实测 38956 vs 36852 tok/s）。vs stock 的 −122.5ms 含跨协议 caveat（8 vs 480 prompt、跨会话漂移：R28 OFF 臂复测 R27 态 = 829.15ms）。→ **R52 −15.83ms（SEM 3.40=4.65σ，4/4 负，配对系累计 −171.9ms；sj11/3.3.10 口径：hc_pre_combine vec8 块几何——家族 GPU 25.06→8.52ms（−66.0%）、发射 1:1（205/205）、总核 11702=11702 位级精确替换、GSM8K 双臂字节一致；E2E 兑现 ~96%（GPU −16.5 → E2E −15.83，82% 主流饱和前提翻转的实证）；同轮 comp1 mhc_prenorm custom kernel 探针级负闭环（fp32 标量 2.05 TFLOPS vs 15% 门需 14.1 TF，TF32 MMA 管道不可达）；机器事件：sj9 驱动已换 5.3.0-server + zhangyu 波次占用 → A/B 迁 sj11**

**decode 系账本（R49 开线）**：R49 C8 −60.5%/C1 −28.1%（sj4/5.1.0）→ R50b C8 配对 −2.215ms −4.58% 4.9σ / C1 −0.201ms 9.7σ（sj1/3.3.10 帧，gate SIMT 默认化；R50 归因地图：剩余 195ms/步 = 计算 142 + AR 地板 4.4 + straggler host ~48，T2 .item()/H2D 清单已死，下一杠杆=decode graph ~30-45ms/步；graph 路线 R56 已定论关闭（C8 1.90×，步墙结构性不随融合下降）→ R57 实际执行快照链分配 arena）→ R57 C8 配对 −0.34ms −0.82% 2.8σ 4/4 / C1 −0.05ms 2/2（sj1/3.3.10 帧，快照链 carve arena 1628→0 分配/步纯消除；host CPU −13.8ms/步仅兑 −0.34ms TPOT=分配派发被 GPU 异步执行覆盖，alloc 复用路线兑换率档定量 ~2.4%）→ **R59 C8 配对 −0.61ms −1.49% 7.6σ 4/4 / C1 +0.10ms 2/2 微正如实记**（sj1/3.3.10 帧，eager draft 融合读：步间 draft 段 host-paced aten 链 24 实例/窗坍缩为 stock 融合 singular kernel，GSM18 正文 SHA 双臂逐题同=构造性位级等价经验确认；A/B 隐含节奏增益超 census 单 rank 步间墙口径 ~5×=8 rank straggler 复合候选，R37/R40 >100% 兑现先例） → **R60 C8 配对 −0.42ms −1.03% 5.0σ 4/4 / C1 −0.25ms 2/2（R59 C1 微退治愈）**（sj1/3.3.10 帧，步间 pre-draft 段 3× draft-context commit aten 链（argsort+nonzero D2H 同步 149-291µs）坍缩为 stock 融合 small-row scatter 核一次发射/层，GSM18 正文 SHA 双臂逐题同=位级等价经验确认；步间池集中位收口，剩余 idle 无 >3ms 单点） → **R61 C8 配对 −0.56ms −1.38% 3.5σ 4/4 / C1 −0.63ms −2.69% 2/2（本轮无微退）**（sj1/3.3.10 帧，hc_pre_metadata warp 路由默认化：任务书 pair_pool 池 Phase 1 复证死亡（decode 刷新 1.70ms/步<3ms 门，R52-era 14.30 系 prefill S1 归因）→ 备选 hc_pre_metadata 4.22ms/步 86 调用/步；树内 stock warp 核（__shfl_sync 替代 20 轮 sinkhorn 的 ~42 次 CTA 屏障）+ `XLLM_DSV41_HC_METADATA_WARP` 默认翻 true + 撤 num_tokens≤6 门，位级对抗电池 0 fails，家族 GPU −77% 1:1 交换，兑换率 ~86%（R45 档）；C8 TPOT 40.37→40.00 档、C1 23.49→22.84；GSM18 正文 SHA 0/18 分歧=位级等价经验确认；prefill S1 侧预期 ~15ms/请求未测如实记）

**S1 prefill 系账本（R62 开线，sj1/3.3.10 帧，R58 锚口径）**：R61 warp 补丁 prefill 侧收益实测入账 = 配对 **−10.19ms（−1.07%）SEM 3.03=3.4σ 4/4 负**（记分 r1-r4；保险 r5-r6 −7.86ms 2/2 负；全 6 对 −9.41ms 4.6σ 6/6；ON 943.96 vs OFF 953.37 全 6 均值；OFF 锚漂 +0.80%<1% 无需追加保险对）——机制：hc_metadata 族 GPU −10.54ms/请求（block 13.51→warp 2.97，204 调用 1:1 纯交换，−78%），**~97% 兑换率**（族在 prefill 关键路径，R52 82% 主流饱和档）；warp 大 n 实测健康（最大 grid (2000,1,1)≈n16000 下 warp max 21.8µs vs block max 99.6µs，R61 探针仅覆盖 n≤2000）；M0 双臂 GSM18 18/18 + 算术 8/8；免构建测量轮（R61 冻结快照二进制 `build_r61a_snapshot` 部署 sj1 `build_r62`，无新代码 commit，docs-only 入账；判决全量证据 `logs/r62_verdict.md`）

**精度**：R23 全量 GSM8K-1319 认证 **96.59% strict（1274/1319）/ 0 request error / 1319 完整**；每轮门全过（R25-R28 双臂 18/18；R30/R31/R32 单题门 + 双臂输出字节一致；R35 复核双臂 18/18 精确）。注：R27 尾窗截断窗口是语义变化（上游按 V4.1 报告口径三基准背书），完整 GSM8K-1319 认证留里程碑复验。

**1-prompt 稳态**（1 warmup + 1 measured）：~1105ms @ 8-commit 状态（负载态机器对照值）。

## 二、运行环境

| 项 | 值 |
|---|---|
| 机器 | 单机 8×X10000（79.92GB/卡），driver `5.1.0-server`，zjlab-gmi 2.4.1 |
| 容器 | `registry.mthreads.com/presale/devtech/xllm:1102-dev`（`--runtime=mthreads --privileged --net=host --shm-size=80g`） |
| 引擎拓扑 | TP8/EP8 单节点：`nnodes=8 dp_size=1 ep_size=8 cp_size=1`，每 rank 1 卡，MCCL 后端 |
| 模型 | `/data/nfs_shared/models/DeepSeek-V4.1-Flash-1017-W4AFP8-mt`（W4AFP8，MATE w4a8 + mubin） |
| 二进制 | 引擎 prefill 角色 `xllm`（从本分支构建；参考 sha：`1c522c02068d1b75`=R52 prefill（worktree set 20261205T004129_r52）、`3b17abaaa4aa7311`=R49 prefill /`0a60d941e68ce1d8`=R49 decode（worktree set 20261204_r49b）、`d3fe990ca1a0eea5`=R46 prefill /`3e1cdde7fe67e25d`=R46 decode（worktree set 20261204_r46a）、`cd057adf`=R42 prefill（set 20261204_r42a）、`dad4afdf`=R40 prefill /`07cd8f80`=R40 decode（set 20261204_r40c）、`29ca3846`=R37 prefill /`c6061801`=R37 decode（worktree 隔离构建 set 20261204T024711_r37c）、`aedc0e0c`=R35 prefill /`89692213`=R35 decode、`122b8f2a`=R34 prefill /`1643c3e7`=R34 decode、`33de4420`=R33 prefill /`956daf53`=R33 decode、`7998f497`=R32 / `b0fa7fbf`=R28 / `65bedd89`=R27 / `4b06a342`=R26 / `95f24713`=R25 构建实测用、重建 sha 可能不同、性能等价） |
| 客户端 | sglang 镜像 `registry.mthreads.com/presale/inference/sglang:v0.5.20-dsv4.1flash-amd64-ph1-musa4.3.8-beta` |

**外部运行时依赖（不在本 repo 内）**：
- v24 pack（bootstrap/mate_mubin/cached_ops，只读引用）：`/data/nfs_shared/zhangyu/xllm/xllm-build/artifacts/release/20261201T021256_61650_dsv41-stage4-v24`
- AOT 算子资产（engram_hash_state/engram AOT/indexer AOT/mhc/sparse SO/w4a8 SO/ragged s4fp8）：`/data/nfs_shared/zhangyu/xllm/v41_assets`
- dense_prequant_fused（R10 FP8 稠密投影 AOT 对）：`$W/assets/dense_prequant_fused`（战役工作目录）

**构建**：1102-dev 容器内引擎构建管线（cmake+Ninja，依赖 rust 工具链 1.100.0 + vcpkg_installed/Boost 1.84.0 + MUSA musamapping；战役构建入口 `$W/scripts/04_launch_build.sh`，$W=/data/nfs_shared/jiaming.wang/dsv41_flash_opt）。

## 三、复现命令

### 步骤 1：机器清洁检查
```bash
ssh <gpu机器> "mthreads-gmi | grep -c 'No running processes found'"   # 期望 1
ssh <gpu机器> "mthreads-gmi | grep -m1 'Driver Version'"              # 期望 5.1.0-server
```

### 步骤 2：构建分支二进制
```bash
# 在 1102-dev 容器内（战役 sj5 构建容器示例）：
git clone -b perf/dsv41-flash-s1-20261203 git@github.com:fay85/xllm-musa.git
# 引擎构建管线（cmake 配置 + ninja xllm，角色=prefill；依赖 rust/vcpkg 环境）
# 战役已验证入口：bash $W/scripts/04_launch_build.sh（自动容器内执行 03_build_engine.sh）
# 产物：build/engine/prefill/output/xllm + libasio.so
```

### 步骤 3：起栈（完整命令，容器 + 8 rank + 全 env 链）
```bash
W=/data/nfs_shared/jiaming.wang/dsv41_flash_opt   # 战役工作目录（脚本与资产根）
PACK=/data/nfs_shared/zhangyu/xllm/xllm-build/artifacts/release/20261201T021256_61650_dsv41-stage4-v24
ASSETS=/data/nfs_shared/zhangyu/xllm/v41_assets
MODEL=/data/nfs_shared/models/DeepSeek-V4.1-Flash-1017-W4AFP8-mt
P_IP=<GPU机器IP>

# 容器
docker run -d --name dsv41_opt_smoke --runtime=mthreads --net=host --ipc=host --privileged \
  --shm-size=80g --entrypoint sleep -e MTHREADS_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e MTHREADS_DRIVER_CAPABILITIES=all -v /data:/data:rslave \
  registry.mthreads.com/presale/devtech/xllm:1102-dev infinity

# 容器内（每个 rank r ∈ 0..7，完整 env 精简为关键链；完整清单见 $W/scripts/05_smoke_single_node.sh）
export LD_LIBRARY_PATH="$W/build/engine/prefill/output:$PACK/prefill:/workspace/mudnn_3.4.0/lib:/workspace/MCCL_2.3.0/mccl/lib:/usr/local/lib/python3.10/dist-packages/torch_musa/lib:/usr/local/lib/python3.10/dist-packages/torch/lib:/usr/local/musa/lib:/opt/intel/oneapi/mkl/lib/intel64"
export LD_PRELOAD="/usr/local/lib/python3.10/dist-packages/torch_musa/lib/libmusa_python.so:$PACK/bootstrap/libmusa_backend_init.so"
export MUSA_BACKEND_INIT_SO="$PACK/bootstrap/libmusa_backend_init.so"
export FLASHINFER_OPS_PATH="$PACK/cached_ops"
export MATE_HOME=/opt/mate_0.2.7 MATE_MUBIN_DIR="$PACK/mate_mubin" MATE_MUSA_ARCH_LIST=3.1
export MUSA_HOME=/usr/local/musa MUSA_DEVICE_ORDER=PCI_BUS_ID MUSA_MODULE_LOADING=EAGER TORCH_MUSA_ARCH_LIST=31
export XLLM_USE_FA3=1 XLLM_PIECEWISE_CAPTURE_FA3=1 XLLM_PACKED_PREFILL_PIECEWISE=0
export XLLM_MUSA_NATIVE_COLLECTIVES_TP_ONLY=1 XLLM_MUSA_NATIVE_SYNC_COLLECTIVES=1 XLLM_MUSA_POOL_COMPUTE_STREAM=1
export XLLM_DSV41_SINGLE_NODE_PREFILL_ONLY=1 XLLM_DSV41_DSPARK_NATIVE=1 XLLM_DSV41_EXPERT_FORMAT=w4afp8_mt
export XLLM_DSV41_W4A8_STATIC_ACTIVATION=1 XLLM_DSV41_MUSA_ATTENTION_QUANT=original_qdq XLLM_DSV41_MODEL_NONDEFAULT_STREAM=1
export XLLM_DSV41_ENGRAM_HASH_STATE="$ASSETS/engram_hash_state.native"
export XLLM_DSV41_ENGRAM_HASH_AOT_DIR="$ASSETS/engram_hash_aot" XLLM_DSV41_ENGRAM_AOT_DIR="$ASSETS/engram_gather_aot"
export XLLM_DSV41_INDEXER_AOT_DIR="$ASSETS/indexer_aot" XLLM_DSV41_INDEXER_LONG_RADIX=1 XLLM_DSV41_INDEXER_MAX_SELECT_WIDTH=32768
export XLLM_DSV41_PREFILL_MATE_FP8_INDEXER_SO="$ASSETS/indexer_mate/mate_fp8_mqa_logits_h32_d128_q4_kv128_full_out.so"
export XLLM_DSV41_MATE_SPARSE_SO="$ASSETS/sparse_h8_028/libdeepseek_v41_sparse_h8_bf16.so"
export XLLM_DSV41_TARGET_MATE_SPARSE_SO="$ASSETS/sparse_h64_028/libdeepseek_v41_sparse_h64_bf16.so"
export XLLM_DSV41_MATE_W4A8_SO="$ASSETS/libdeepseek_v41_w4a8_static.so" XLLM_DSV41_MATE_MHC_DIR="$ASSETS/mhc"
export XLLM_DSV41_PREFILL_RAGGED_S4FP8_DIR="$ASSETS/prefill_ragged_s4fp8" XLLM_DSV41_PREFILL_RAGGED_M256=1
export XLLM_DSV41_PREFILL_ALLOW_10240=0 XLLM_DSV41_PREFILL_ALLOW_16384=1 XLLM_DSV41_BOUNDED_PREFILL_REPLAY=1 XLLM_DSV41_SKIP_INTERMEDIATE_CED=1
export XLLM_DSV41_PREFILL_QUERY_PARTITION=1 XLLM_DSV41_PREFILL_CONTEXT_KV_PARTITION=1 XLLM_DSV41_PREFILL_COMPRESSOR_PROJECTION_PARTITION=1
export XLLM_DSV41_PREFILL_RESIDUAL_PARTITION=1 XLLM_DSV41_PREFILL_GATE_ROW_PARTITION=1 XLLM_DSV41_PREFILL_SHARED_ROW_PARTITION=0
export XLLM_DSV41_PREFILL_COMPACT_EXPERTS=0 XLLM_DSV41_REPLICATED_ATTENTION=1 XLLM_DSV41_PREFILL_FFI_SYNC=1
export XLLM_DSV41_PREFILL_DIRECT_ROPE_TABLE=1 XLLM_DSV41_PREFILL_ROPE_QDQ=1 XLLM_DSV41_PREFILL_FP8_EP_GATHER=1
export XLLM_DSV41_PREFILL_BF16_EP_REDUCE=1 XLLM_DSV41_PREFILL_CACHE_READ_REUSE=1 XLLM_DSV41_PREFILL_FUSED_SWA_COMMIT=1
export XLLM_DSV41_PREFILL_WIDE_SWA_COMMIT=1 XLLM_DSV41_PREFILL_MHC_FUSED_REDUCE=1 XLLM_DSV41_PREFILL_PARALLEL_SWIGLU=1
export XLLM_DSV41_PREFILL_GATE_BF16_FP32=1 XLLM_DSV41_GATE_CACHE_FP32_WEIGHT=1
export XLLM_DSV41_DENSE_PREQUANT_DIR="$W/assets/dense_prequant_fused"
export XLLM_PROCESS_GROUP_ASYNC_TIMEOUT_SECONDS=60
# （R25-R32 的 env 门控默认 ON，无需显式设置：XLLM_DSV41_PREFILL_FUSED_SLOTS / XLLM_DSV41_PREFILL_AG_GATE_OVERLAP / XLLM_DSV41_CED_TAIL_SOURCE_KV / XLLM_DSV41_INDEXER_PLAN_FUSED / XLLM_DSV41_PREFILL_TAIL_FUSED（R25-R28）+ XLLM_DSV41_PREFILL_FUSED_STARTS / XLLM_DSV41_GATE_FUSED_VISION_BIAS（R30）+ XLLM_DSV41_MHC_FUSED_FP8（R31）+ XLLM_DSV41_RAGGED_ASYNC_ITEM（R32；=0 逐位回退基线 .item() 同步路径））

"$W/build/engine/prefill/output/xllm" \
  --enable_native_service_adapter=true --backend=llm --task=generate --model_impl=native \
  --nnodes=8 --dp_size=1 --ep_size=8 --cp_size=1 --communication_backend=mccl --block_size=128 \
  --max_memory_utilization=0.98 --max_cache_size=1825361100 --kv_cache_dtype=auto \
  --enable_prefix_cache=false --enable_in_batch_prefix_cache=false \
  --max_tokens_per_batch=24576 --max_seqs_per_batch=1 --max_concurrent_requests=16 \
  --max_tokens_per_chunk_for_prefill=16000 --enable_chunked_prefill=true \
  --num_speculative_tokens=5 --speculative_algorithm=DSpark --enable_graph=false --enable_disagg_pd=false \
  --enable_schedule_overlap=false --kv_split_size=1 \
  --instance_role=DEFAULT --model="${MODEL}" --model_id=DeepSeek-V4.1-Flash-1017-W4AFP8-mt --draft_model="${MODEL}" \
  --host="${P_IP}" --port=25880 --master_node_addr="${P_IP}:26880" --node_rank=${r} \
  > /tmp/rank${r}.log 2>&1 &
```
就绪判定：`curl http://$P_IP:25880/v1/models` → 200（模型加载 ~1-2 分钟，NFS 热缓存）。内置算术/短文探针返回 391/Paris 即正确。
> 实操建议：直接用 `$W/scripts/05_smoke_single_node.sh <P_IP> $W/assets/dense_prequant_fused`（生成上述全部 env + 8 rank + 就绪等待 + 探针）。

### 步骤 4：基准客户端
```bash
docker rm -f dsv41_sla_client 2>/dev/null
docker run -d --name dsv41_sla_client --net=host --ipc=host -v /data:/data:rslave \
  registry.mthreads.com/presale/inference/sglang:v0.5.20-dsv4.1flash-amd64-ph1-musa4.3.8-beta sleep infinity
```

### 步骤 5：S1 C1 基准（8 prompts / 1 warmup / 并发 1）
```bash
OUT=<输出目录>; mkdir -p $OUT
docker exec -d dsv41_sla_client bash -c "HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /opt/venv/bin/python -m sglang.bench_serving \
  --backend sglang-oai --base-url http://$P_IP:25880 \
  --model $MODEL --tokenizer $MODEL --served-model-name DeepSeek-V4.1-Flash-1017-W4AFP8-mt \
  --dataset-name random --random-input-len 32000 --random-output-len 1 --random-range-ratio 1 \
  --num-prompts 8 --warmup-requests 1 --max-concurrency 1 --request-rate inf \
  --dataset-path /workspace/code/ShareGPT_V3_unfiltered_cleaned_split.json \
  --output-file $OUT/s1_8prompt.jsonl --output-details \
  2>&1 | tail -60 > $OUT/s1_driver.log"
# ~30 秒后读结果：jsonl 末行聚合字段 mean_ttft_ms / median_ttft_ms / p90_ttft_ms / p99_ttft_ms
```

## 四、分支 19 commits 清单（全部实测验证）

| Commit | 轮 | 优化点 | 实测收益 |
|---|---|---|---|
| eb9f220c + d0579f92 | R3/R4 | DP 控制面 AG 缓存 | C48 TPOT −0.53ms |
| 46f637bb | R8 | AOT 导出器重建 | 工具交付 |
| 6e870122 | R10 | MATE mubin FP8 稠密投影 | S1 −31ms |
| 99a24b18 | R13 | 激活池预分配 | 冷启动 113→7.4ms |
| 8a98e7e1 | R14 | ragged combine 块几何 | S1 −45ms |
| 5c0509e5 | R16 | RS skew 测量基建 | 测量工具 |
| 7826f7a1 | R18 | pack 单同步内核 | S1 −19.6ms |
| e752e024 | R21 | mHC big-tile GEMM | S1 −23.2ms |
| 1e62bf6a | C32 | 单请求守卫链放宽（多并发实验解锁） | 8/8 并发正确性 |
| 4a4ad044 | R25 | 分页索引 op 风暴融合（3 个单发射内核） | 配对 −17.1ms；op 数 −86% |
| 6807b75e | R26 | EP AG 提前发射（AG∥gate 重叠） | 配对 −12.72ms；trace 重叠 39.5ms |
| 1afa595a（merge 6487b3d09） | R27 | CED 层 20 尾窗分离（sglang #42901 移植：全行压缩 KV 写 + 尾窗 128 行计算） | 配对 **−29.69ms（3.0σ）**；层 20 query_partition_local 86.9→0ms；吞吐 +5.7% |
| 9d6ef3c8（merge 8e472bf17） | R28 | indexer 计划/元数据融合（sglang #45752/#45791 移植：每前向一次计划 + 尾部 picks/commit 融合） | 配对 **−6.07ms（SEM 1.66=3.7σ 配对最强分离）**；家族 op 1021→667（−35%） |
| a8a6d4e2（merge c664642ac） | R30 | compressor starts 填充 + gate vision-bias 行选双微融合（上游挖掘 Tier1 残余） | E2E 统计零（−3.28ms 0.72σ）；家族 op 667→415（−252 精确对应） |
| 316621a4（merge ca23b3993） | R31 | mHC→MoE 生产者融合（sglang #45632/#46163 移植：MoE 输入 norm epilogue 产出 FP8 EP-gather payload，独立 pack 内核 60→0） | 配对 **−4.58ms（2.2σ，4/4 负）**；pack_gather_fp8_kernel 60/3.85ms→0，总 kernel −60 |
| 9cb3d78e（merge 9ba9a41cd） | R32 | ragged `.item()` 同步链非阻塞化（sglang #45472 host-sync 家族：元数据链 route counts→offsets→total 前置于 EP all-gather join + pinned 异步 D2H 事件回读；R30 五证据钦点最大 host 杠杆 480.3ms） | E2E 统计零（−0.96ms 0.33σ）；**机制全证**：MoE 域 musaStreamSynchronize 60/495.3ms→**0/0**、aten::item 604/518.9ms→544/11.7ms、kernel 计数逐位一致（纯重排零替换） |
| b867e9ae（merge 180b88ea） | R33 | shared 专家 RS 后串行尾压缩（MATE 路径拆分 quantize-once + 两输入除法消除 SwiGLU 核消 cat 物化；r32 trace 锚定 611µs/层 × 59 层 ≈ 34.5ms 主流 join 空闲；XLLM_DSV41_SHARED_FUSED_SWIGLU 默认开，=0 位复刻基线） | 配对 **−10.46ms（SEM 2.80=3.7σ，4/4 负，sj11/3.3.10 口径）**；swiglu 100/13.23ms→100/3.70ms（3.6×）、quant128/cat 各 −100、总核 13005→12805（−200 精确）、GEMM/RS 计数等数、shared 尾 spill 18.9→2.7ms |
| b37e2fbc（merge f49f1667） | R34 | engram 分 tile hash 包装链 per-chunk 提升（int64 转换/flip/输出与 scratch 整 chunk 预分配切片传入 AOT 包装器；75 tile × ~18 host op → ~5 op/tile；XLLM_DSV41_ENGRAM_TILED_HOIST 默认开，=0 位复刻基线） | E2E 统计零（−2.53ms 0.95σ 3/4 负，sj11 口径）；**机制全证**：scope host 墙 18.7→9.6ms、flip 72→3、empty −288/expand/copy 族 −216×4、AOT 发射数不变、GSM8K 双臂字节一致 |
| 5555f245（merge 366628336） | R35 | output_rope QDQ vec8（warp 标量核 LSU 受限 ~290-350GB/s=离 1.6TB/s 地板 5.5×、60 大批 43-47ms 主流 GPU 在 R33 验证的关键路径上；vec8 位级精确构造=同逐元素算术/同 32 列量化组边界/同 bf16 往返 + 16B uint4 向量访存 + 寄存器内组归约单 shuffle；XLLM_DSV41_PREFILL_OUTPUT_ROPE_VEC8 默认开，=0 位复刻 warp 路径） | 配对 **−27.47ms（SEM 9.12=3.0σ，4/4 负，sj11/3.3.10 口径）**；rope 家族 GPU 46.63→24.13ms（1.93×）、总核数 12482=12482 纯替换、家族 delta 仅 warp−100/vec8+100、aten op 计数双臂相同、GSM8K 双臂输出字节一致 |
| 2a61644b（merge d4b3ee24c） | R37 | ragged expert pack vec8（token-block 几何/slot 解析/route_value 调用不变=位级精确；16B 向量替代 1B/线程标量拷贝 ~515GB/s；XLLM_DSV41_RAGGED_VEC8 默认开，=0 位复刻 + 形状/对齐守卫回退；**轮内机制证据先行拦截**：round-1 单臂 trace 发现 combine vec8 3× 回退（寄存器压力）与 swiglu 地板平价（原核 1.42TB/s 已近极限）→ 轮内收窄 pack-only，三 mover 家族原始运行归档 r37_aborted_archive） | 配对 **−18.81ms（SEM 2.47=7.6σ 配对系历史最强分离，4/4 负，sj11/3.3.10 口径）**；pack 家族 GPU 14.76→6.53ms（2.26×）、总核数 12482=12482 纯替换、guard 家族（swiglu/combine 等）计数不变、aten op 计数双臂相同、GSM8K 双臂输出字节一致、ON mean 998.78 首次破千 |

## 五、已知注意事项
1. **探针/基准紧跟栈就绪执行，不留空闲**：BATCHED_DECODE-only 变体栈空闲 ~2.5min 后有 comm_channel E112 hang（MATE 0.2.7 家族；本分支默认栈未见触发，仍建议不留空闲窗）。
2. **HF_HUB_OFFLINE=1 必设**（sj 段无外网）；客户端必须 `/opt/venv/bin/python`。
3. `--max_cache_size=1825361100` 是**字节**（1.70GB KV 池，SWA 地板 1.03GB）；`max_memory_utilization` 是 no-op。
4. **R46（`2cb83550`）起并发守卫链默认 ON（=0 逃生口保留）**：多并发只需调高 `max_seqs_per_batch`/`max_concurrent_requests`，无需再设 4 守卫 env；守卫显式关闭 + max_seqs>1 会在启动期以可读错误 fail-fast（非运行中崩溃）。C32 实测参考 `logs/sla_c32_sj9/C32_RESULTS.md`（32k/1 mean 13896.4ms）；5-guard/R46 判决：C1 TPOT 70.07→31.61ms（2.22×）、C8 吞吐 ×4.88。单请求冒烟栈保持 `max_seqs_per_batch=1`（与 OFF 基线兼容，不起动期校验）。
5. 精度回归门：GSM8K 18 题（Janet-ducks 单题 + 全套）；R23 全量认证在案（96.59% strict）。