# MUSA 实验占卡工具

## 用途

`musa_gpu_reservation.py` 在指定的 MUSA 设备上分配并长期持有显存，防止实验 GPU 被其他任务抢占。`musa_gpu_reservation.sh` 提供 start/stop/restart/status 控制。

默认设备为物理卡 `4,5,6,7`，默认每卡占用 70 GiB；占卡程序只持有显存，不执行计算 kernel。

## 日常流程

普通终端中：

```bash
# 启动占卡
tools/musa_gpu_reservation.sh start 4,5,6,7 70

# 实验前释放显存
tools/musa_gpu_reservation.sh stop

# 实验完成后重新占卡
tools/musa_gpu_reservation.sh start 4,5,6,7 70

# 查看 PID、日志和最近心跳
tools/musa_gpu_reservation.sh status
```

本容器的命令执行器会在非交互命令结束时清理后台进程；在该环境中需要用持久终端会话运行：

```bash
tools/musa_gpu_reservation.sh foreground 4,5,6,7 70
```

另一个终端仍可用 `stop` 释放它。前台会话退出后，程序收到 `SIGTERM`/`SIGINT`，释放所有 tensor 并调用 `torch.musa.empty_cache()`。

## 安全检查

```bash
tools/musa_gpu_reservation.sh status
mthreads-gmi --query
```

实验启动前必须看到 reservation 为 `STOPPED` 且目标 GPU 的 Used 显存已回落；实验结束后再启动 reservation，并确认每卡出现约 70 GiB Used。若设备已有其他任务，降低最后一个参数，例如 `60`，不要强行申请到 OOM。

## 本次验证记录（2026-07-24）

- `start 4,5,6,7 70` 成功分配 4×70 GiB；
- `stop` 收到 `STOP signal=15`，日志出现 `RELEASED`，4 张卡 Used 均为 `0MiB`；
- 再次 `foreground 4,5,6,7 70` 成功恢复，4 张卡 Used 均约为 `71728MiB`；
- 运行日志和 PID 位于 `/tmp/xllm_musa_gpu_reservation_${UID}/`，不会进入 Git 工作树。
