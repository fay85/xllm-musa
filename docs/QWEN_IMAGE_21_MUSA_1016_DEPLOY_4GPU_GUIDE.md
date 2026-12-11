# Qwen-Image-2.1 4 卡 BF16 生产部署说明（`xllm-base:musa-1016-deploy`）

> 面向 **4× MTT S5000 / X10000（80 GiB）** 的 **4 卡 `TP1×SP4` 全能 BF16 服务** 部署手册。  
> 基于纯净未修改镜像 `registry.mthreads.com/presale/devtech/xllm-base:musa-1016-deploy`（`MUSA 5.1.0 + muDNN 3.4.0 + MCCL 2.3.0 + torch_musa 2.9.1`），**单套 4 卡服务同时通吃 `512 / 1024 / 2048` 全分辨率与 `CFG=1.0 / CFG=3.0`（默认官方 Diffusers BF16 严格对齐）**，无需修改容器内任何环境，也无需额外 `.so` / `.mubin` 算子包。

---

## 1. 部署所需全部产物清单与获取路径

运行期仅需 **3 样东西**：① 基础镜像、② 单文件原生二进制 `xllm_1016_native`、③ `Qwen-Image-2.1` BF16 权重目录。**不需要**额外挂载自定义 `.so` / `.mubin`，也**不需要**升级容器内的 `mate 0.2.7`。

| 产物 | 大小 / 标识 | 存放路径 / 获取方式 | 是否运行时必需 |
|---|---|---|---|
| **① 部署镜像** | `17.9 GB`（Image ID `f4fe17414db8`） | `registry.mthreads.com/presale/devtech/xllm-base:musa-1016-deploy` | **必需** |
| **② 原生 `xllm` 单文件二进制** | `333 MB`<br>SHA-256: `3fd1498009293473b9faf6f5a9e514f32857ff53a6d54be93babd34d2f658918` | - **dev3 共享盘（`10.20.120.3:/data/training`，推荐）**：<br>`/mnt/his_test/jiaming.wang/qwen_image21_1016_deploy/xllm_1016_native`<br>- **dev3 (`10.20.36.91`) 本地**：<br>`/data/ag_dev3_28c_opt/build1016/xllm_1016_native`<br>- **内网 HTTP 直下（任意内网机可用）**：<br>`http://10.20.34.28:8888/qwen-image-2.1/deploy_1016/xllm_1016_native` | **必需**（挂载到容器 `/opt/xllm/bin/xllm`） |
| **③ 模型权重目录 (`Qwen-Image-2.1` BF16)** | `31 GB`（含 `transformer / text_encoder / vae / processor / scheduler`） | - **dev3 共享盘（`10.20.120.3:/data/training`，推荐）**：<br>`/mnt/his_test/jiaming.wang/qwen_image21_1016_deploy/Qwen-Image-2.1`<br>- **dev3 (`10.20.36.91`) 本地**：<br>`/data/ag_dev3_28c_opt/qwen_image21/models/Qwen-Image-2.1`<br>- **公网官方源**：ModelScope `Qwen/Qwen-Image-2.1` / HuggingFace `Qwen/Qwen-Image-2.1` | **必需**（挂载到容器 `/mnt/models/Qwen-Image-2.1`） |
| **④ 4 卡启停脚本（可选，方便运维）** | `2.6 KB`<br>SHA-256: `648741cd469568597f85a3a57bdbd6fb1bd2c820c33425557df9185930a3d375` | - **dev3 共享盘**：`/mnt/his_test/jiaming.wang/qwen_image21_1016_deploy/qwen21_4gpu_ctl.sh`<br>- **内网 HTTP**：`http://10.20.34.28:8888/qwen-image-2.1/deploy_1016/qwen21_4gpu_ctl.sh` | 可选（下文亦附完整脚本） |
| **⑤ `mate 0.2.8` 纯头文件（仅重编源码时用）** | `5.4 MB`（`data/mutlass/include` + `data/include`） | - **dev3 共享盘**：`/mnt/his_test/jiaming.wang/qwen_image21_1016_deploy/mate028_hdrs`<br>- **dev3 本地**：`/data/ag_dev3_28c_opt/build1016/mate028_hdrs` | **运行时不需要**（已静态编入 `xllm_1016_native`） |
| **⑥ 源码分支（仅重编时用）** | GitHub 分支 | `https://github.com/fay85/xllm-musa/tree/perf/qwen-image21-musa-wave8-bf16` | **运行时不需要** |

> **说明**：`dev3` 上的 `/mnt/nfs_shared`（`10.20.34.24:/data/nfs_shared`）当前剩余空间为 `0`（100% 满），因此统一将全部部署产物存放在同机挂载的共享盘 **`/mnt/his_test/jiaming.wang/qwen_image21_1016_deploy/`**（`10.20.120.3:/data/training`，余量 `7.6 TB`），并同步保留 `10.20.34.28:8888` HTTP 下载入口。

> **为什么不能复用 `musa-4310-dev-1208` 编出的 `xllm`？**  
> `1208` 基于 `torch_musa 2.9.0`（7 参 Flash SDPA + `RegisteredMemPool`），而 `musa-1016-deploy` 内置 `torch_musa 2.9.1`（8 参 Flash SDPA + `MemPool` + 新 `MUSAAllocator` 虚函数签名）。上述 `xllm_1016_native` 是在 `musa-1016-deploy` 内原生编译链接的，已验证在纯净容器内 `ldd` **0 缺失依赖**。

---

## 2. 宿主机前置要求

- **GPU**：至少 4 张 MTT S5000 / X10000（80 GiB），4 卡部署峰值显存约 **`41.3 GiB / 卡`**（单台 8 卡机可并行起 2 套互不干扰的 4 卡实例，分别绑定 `0,1,2,3` 与 `4,5,6,7`）。
- **宿主机驱动**：MUSA Server Driver `>= 3.3.10` 或 `5.1.0`（需支持 MUSA 5.1.0 runtime；可通过 `mthreads-gmi` 查看）。
- **Docker**：已安装 `mthreads` 容器运行时（`--runtime=mthreads`），并配置 `--ipc=host --shm-size=64g`。

---

## 3. 4 卡一步步部署步骤

### Step 1：拉取镜像并准备产物路径（宿主机执行）

```bash
# 1. 拉取基础镜像
docker pull registry.mthreads.com/presale/devtech/xllm-base:musa-1016-deploy

# 2. 若宿主机已挂载共享盘 /mnt/his_test（10.20.120.3:/data/training），直接校验并复用：
export DEPLOY_DIR=/mnt/his_test/jiaming.wang/qwen_image21_1016_deploy
(cd "$DEPLOY_DIR" && sha256sum -c SHA256SUMS)
mkdir -p /opt/qwen21_deploy/logs
```

> **若宿主机未挂载 `/mnt/his_test`**，可通过内网 HTTP 下载二进制与启停脚本（模型目录替换为本地权重路径即可）：
> ```bash
> mkdir -p /opt/qwen21_deploy/logs
> curl -fL http://10.20.34.28:8888/qwen-image-2.1/deploy_1016/xllm_1016_native \
>   -o /opt/qwen21_deploy/xllm_1016_native
> curl -fL http://10.20.34.28:8888/qwen-image-2.1/deploy_1016/qwen21_4gpu_ctl.sh \
>   -o /opt/qwen21_deploy/qwen21_4gpu_ctl.sh
> chmod +x /opt/qwen21_deploy/xllm_1016_native /opt/qwen21_deploy/qwen21_4gpu_ctl.sh
> echo "3fd1498009293473b9faf6f5a9e514f32857ff53a6d54be93babd34d2f658918  /opt/qwen21_deploy/xllm_1016_native" | sha256sum -c -
> ```

### Step 2：启动纯净 `musa-1016-deploy` 容器（宿主机执行）

```bash
export DEPLOY_DIR=/mnt/his_test/jiaming.wang/qwen_image21_1016_deploy

docker run -d --name qwen21_1016_4gpu \
  --runtime=mthreads --privileged --ipc=host --shm-size=64g \
  -e MTHREADS_VISIBLE_DEVICES=all \
  -e MTHREADS_DRIVER_CAPABILITIES=all \
  -p 29100:29100 \
  -v "${DEPLOY_DIR}/xllm_1016_native":/opt/xllm/bin/xllm:ro \
  -v "${DEPLOY_DIR}/qwen21_4gpu_ctl.sh":/usr/local/bin/qwen21_4gpu_ctl.sh:ro \
  -v "${DEPLOY_DIR}/Qwen-Image-2.1":/mnt/models/Qwen-Image-2.1:ro \
  -v /opt/qwen21_deploy/logs:/var/log/qwen21 \
  registry.mthreads.com/presale/devtech/xllm-base:musa-1016-deploy \
  sleep infinity
```

> **快速校验容器内依赖（可选）**：
> ```bash
> docker exec qwen21_1016_4gpu bash -c 'ldd /opt/xllm/bin/xllm | grep "not found" || echo "ALL LIBS OK"'
> ```

### Step 3：在容器内启动 4 卡 `TP1×SP4` 服务

镜像内置入口 `/opt/xllm/bin/run_xllm.sh` 会自动加载 `LD_PRELOAD=/opt/artifacts/libmusa_backend_init.so`，**无需 `source activate.sh`**。

#### 方式 A：使用配套启停脚本（推荐）

```bash
# 默认使用 GPU 0,1,2,3，监听 0.0.0.0:29100（官方 BF16 默认对齐）
docker exec qwen21_1016_4gpu /usr/local/bin/qwen21_4gpu_ctl.sh start

# 查看状态 / 重启 / 停止
docker exec qwen21_1016_4gpu /usr/local/bin/qwen21_4gpu_ctl.sh status
docker exec qwen21_1016_4gpu /usr/local/bin/qwen21_4gpu_ctl.sh restart
docker exec qwen21_1016_4gpu /usr/local/bin/qwen21_4gpu_ctl.sh stop
```

> **同一台 8 卡机起第 2 套 4 卡实例（绑定 GPU 4,5,6,7，端口 29200）**：
> ```bash
> docker exec -e GPUS=4,5,6,7 -e PORT=29200 -e LOG_DIR=/var/log/qwen21_inst2 \
>   qwen21_1016_4gpu /usr/local/bin/qwen21_4gpu_ctl.sh start
> ```

#### 方式 B：直接命令行拉起（附完整 `qwen21_4gpu_ctl.sh` 内容）

```bash
#!/usr/bin/env bash
set -euo pipefail

RUNNER="${RUNNER:-/opt/xllm/bin/run_xllm.sh}"
MODEL="${MODEL:-/mnt/models/Qwen-Image-2.1}"
PORT="${PORT:-29100}"
GPUS="${GPUS:-0,1,2,3}"
LOG_DIR="${LOG_DIR:-/var/log/qwen21}"
PID_FILE="$LOG_DIR/qwen21_4gpu.pids"
# 默认官方 BF16 对齐（TE_TP=1）；若切至 4 卡高精度低显存版，可设：
# TE_TP=4 XLLM_DIT_TE_FP32=auto XLLM_DIT_FP32_LATENTS=1
TE_TP="${TE_TP:-1}"

start_svc() {
  mkdir -p "$LOG_DIR"
  if [[ -f "$PID_FILE" ]] && xargs -r kill -0 < "$PID_FILE" 2>/dev/null; then
    echo "Service already running ($PID_FILE). Run stop/restart first."
    exit 1
  fi

  export MUSA_VISIBLE_DEVICES="$GPUS"
  export OMP_NUM_THREADS=8
  export QWEN_IMAGE21_CONDITION_AREA=4194304
  ulimit -c 0

  : > "$PID_FILE"
  for r in 0 1 2 3; do
    HOST=$([ "$r" -eq 0 ] && echo "0.0.0.0" || echo "127.0.0.1")
    RPORT=$([ "$r" -eq 0 ] && echo "$PORT" || echo $((PORT + 50 + r)))
    "$RUNNER" --model="$MODEL" --model_id=qwen-image21 --backend=dit \
      --host="$HOST" --port="$RPORT" --master_node_addr="127.0.0.1:$((PORT + 100))" \
      --nnodes=4 --node_rank="$r" --tp_size=1 --sp_size=4 --cfg_size=1 \
      --vae_size=4 --text_encoder_tp_size="$TE_TP" --dit_enable_text_encoder=true \
      --dit_vae_dtype=bfloat16 --dit_vae_image_size=4194304 --dit_cache_policy=None \
      --max_body_size=268435456 --enable_graph=false --enable_graph_vmm_pool=false \
      --enable_schedule_overlap=false --max_requests_per_batch=1 \
      --enable_online_profile=false --logtostderr=true \
      > "$LOG_DIR/r${r}.log" 2>&1 &
    echo $! >> "$PID_FILE"
  done

  for i in $(seq 1 180); do
    if curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
      echo "[OK] Qwen-Image-2.1 4-GPU SP4 ready on 0.0.0.0:${PORT} (${i}s, GPUS=${GPUS}, TE_TP=${TE_TP})"
      grep -m1 "QwenImage21 loaded:" "$LOG_DIR/r0.log" || true
      return 0
    fi
    sleep 1
  done
  echo "[ERR] Startup timed out; check $LOG_DIR/r0.log"
  exit 1
}

stop_svc() {
  if [[ -f "$PID_FILE" ]]; then
    while read -r pid; do kill -TERM "$pid" 2>/dev/null || true; done < "$PID_FILE"
    sleep 2
    while read -r pid; do kill -KILL "$pid" 2>/dev/null || true; done < "$PID_FILE"
    rm -f "$PID_FILE"
    echo "[OK] Stopped."
  else
    echo "[INFO] No PID file found ($PID_FILE)."
  fi
}

status_svc() {
  if [[ -f "$PID_FILE" ]]; then
    echo "PIDs: $(tr '\n' ' ' < "$PID_FILE")"
    curl -sf "http://127.0.0.1:${PORT}/v1/models" && echo "" || echo "[WARN] HTTP not responding"
  else
    echo "[INFO] Not running."
  fi
}

case "${1:-}" in
  start) start_svc ;;
  stop) stop_svc ;;
  restart) stop_svc; start_svc ;;
  status) status_svc ;;
  *) echo "Usage: $0 {start|stop|restart|status}"; exit 1 ;;
esac
```

### Step 4：上线前预热与健康检查 / 生图验证

首次请求会触发算子缓存与 JIT 初始化（耗时约 `4 s`），建议上线前对常用分辨率各预热 1 次：

```bash
# 1. 健康检查
curl -sf http://127.0.0.1:29100/v1/models && echo ""

# 2. 上线前预热
for sz in "512*512" "1024*1024" "2048*2048"; do
  curl -sf http://127.0.0.1:29100/v1/image/generation \
    -H "Content-Type: application/json" \
    -d "{\"model\":\"qwen-image21\",\"input\":{\"prompt\":\"warmup\"},\"parameters\":{\"size\":\"${sz}\",\"num_inference_steps\":40,\"true_cfg_scale\":1.0,\"seed\":\"42\",\"output_type\":\"base64\"}}" \
    >/dev/null && echo "[WARMUP OK] ${sz}"
done

# 3. 正式生图：CFG=1.0（不传 negative_prompt）
curl -sf http://127.0.0.1:29100/v1/image/generation \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen-image21","input":{"prompt":"A neon shop sign that reads \"QWEN IMAGE 2.1\", rainy night, reflections on wet pavement"},"parameters":{"size":"1024*1024","num_inference_steps":40,"true_cfg_scale":1.0,"seed":"42","output_type":"base64"}}' \
  | python3 -c 'import sys,json,base64; open("out_1024_cfg1.png","wb").write(base64.b64decode(json.load(sys.stdin)["output"]["results"][0]["image"]))'

# 4. 正式生图：CFG=3.0（同一端口，传入 negative_prompt 与 true_cfg_scale=3.0）
curl -sf http://127.0.0.1:29100/v1/image/generation \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen-image21","input":{"prompt":"A neon shop sign that reads \"QWEN IMAGE 2.1\", rainy night, reflections on wet pavement","negative_prompt":"blurry, distorted"},"parameters":{"size":"1024*1024","num_inference_steps":40,"true_cfg_scale":3.0,"seed":"42","output_type":"base64"}}' \
  | python3 -c 'import sys,json,base64; open("out_1024_cfg3.png","wb").write(base64.b64decode(json.load(sys.stdin)["output"]["results"][0]["image"]))'
```

---

## 4. 实测性能、显存与精度验收基线（纯净 `musa-1016-deploy` 容器）

在 `dev3`（28-Core MTT S5000，Driver `3.3.10`）纯净 `musa-1016-deploy` 容器中实测（40 步严格无损，官方 BF16 默认对齐，冷启动加载 **`17 s`**）：

| 测试 Case（4 卡 `TP1×SP4` Eager） | 实测热耗时（`dev3` 28c 风冷） | 单卡峰值显存 | 连续复现确定性 | 参考说明（30c 液冷预期） |
|---|---:|---:|---|---|
| **`512×512`, `CFG=1.0`** | **`1,042.2 ms`** | `<= 41.3 GiB` | `100%` 逐字节一致 | 30c 液冷约 `~900–960 ms` |
| **`1024×1024`, `CFG=1.0`** | **`2,771.3–2,801.2 ms`** | `<= 41.3 GiB` | `100%` 逐字节一致 | 30c 液冷约 `~2,500–2,650 ms` |
| **`1024×1024`, `CFG=3.0`** | **`5,611.0–5,614.2 ms`** | `<= 41.3 GiB` | `100%` 逐字节一致 | 相比 4 卡 `CFG2×SP2` 更快且省显存 |
| **`2048×2048`, `CFG=1.0`** | **`14,366.8 ms`** | **`41.3 GiB`** | `100%` 逐字节一致 | 30c 液冷约 `~12.0–13.0 s` |

> **为什么 4 卡统一推荐 `TP1×SP4 Eager`（而非 `CFG2×SP2` 或开 Graph）？**  
> 1. 同一套服务同时支持 `CFG=1.0` 与 `CFG=3.0`，且 `512 / 1024 / 2048` 全分辨率通吃；  
> 2. 即使跑 `1024/2048 CFG=3.0`，4 卡 `SP4` 的激活显存更低、且速度反而快于 `CFG2×SP2`（`SP2` 通信效率与长序列显存占用均更差）；  
> 3. BF16 下 `SP4` 单卡算子粒度已较大，`--enable_graph=false` 启动快且避免 Graph 额外显存池占用。

---

## 5. 可选：切换到「4 卡高精度 + 低显存版」（零重编）

默认启动为 **官方 Diffusers BF16 严格对齐**（`TE_TP=1`，全链路 BF16）。若业务希望把 `1024` 精度进一步推高（接近 FP32 级别 `~41+ dB`）同时把单卡显存再降 `~6–8 GiB`，**无需重新编译**，只需带环境变量重启即可：

```bash
docker exec \
  -e TE_TP=4 \
  -e XLLM_DIT_TE_FP32=auto \
  -e XLLM_DIT_FP32_LATENTS=1 \
  qwen21_1016_4gpu /usr/local/bin/qwen21_4gpu_ctl.sh restart
```

---

## 6. 常见问题排查

1. **启动报 `MUSA_BACKEND_INIT_SO missing` 或 `undefined symbol`**：确认是使用 **`/opt/xllm/bin/run_xllm.sh`** 启动（而不是直接运行 `/opt/xllm/bin/xllm`），且挂载的是 `xllm_1016_native`（SHA-256 `3fd14980...`），而非 `1208` 编译的旧二进制。
2. **多卡建连卡住或 P2P 报错**：检查 `docker run` 是否包含 `--ipc=host --shm-size=64g --privileged`，以及 `MUSA_VISIBLE_DEVICES` 指定的 4 张卡当前无残留进程占用（用 `mthreads-gmi` 检查）。
3. **单机跑多套 4 卡实例端口冲突**：除主服务 `--port`（如 `29100` vs `29200`）外，脚本会自动把各 rank 内部端口与 `master_node_addr` 按 `PORT + 50 + r`、`PORT + 100` 错开，保证两套实例 `PORT` 间隔 `>= 200`（如 `29100` 与 `29300`）即可完全隔离。
4. **如需从源码重新在 `musa-1016-deploy` 内编译**：详见同目录 [QWEN_IMAGE_21_MUSA_OPTIMIZATION_GUIDE.md](QWEN_IMAGE_21_MUSA_OPTIMIZATION_GUIDE.md) 第 `4.5` 节。
