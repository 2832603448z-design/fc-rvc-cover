# 阿里云 FC 3.0 GPU AI 翻唱后端（Demucs + RVC + ffmpeg + FastAPI）

专为 **阿里云高校计划 300 元抵扣金 + 函数计算 FC 3.0 GPU 弹性实例 + ACR 个人版 + NAS** 优化的无状态翻唱微服务：

- **镜像瘦身**：模型权重全部放 NAS（`/mnt/models`），镜像只保留运行环境与业务代码。
- **低显存防 OOM**：Demucs 人声分离在独立子进程执行，退出即由操作系统 100% 回收 CUDA 显存，再进行 RVC 推理，并默认开启 `--segment 7`。
- **热实例缓存**：同一音色连续点歌不重复加载 `.pth` / `.index`；单实例内置互斥锁避免并发抢显存。
- **离线防卡顿**：`hubert_base.pt`、`rmvpe.pt`、`htdemucs` 预置在 NAS，启动时自动软链接进 `rvc-python` 的 `base_model` 目录，不依赖运行时外网下载。
- **QQ 机器人友好**：支持直接传音频 URL（`POST /cover/url`）或上传文件（`POST /cover`），并支持 `max_duration_sec=58` 在 GPU 推理前提前截断音频以省时省钱、适配 QQ 语音时长上限。

---

## 目录结构

```text
fc-rvc-cover/
├── Dockerfile
├── .dockerignore
├── requirements.txt
├── app/
│   ├── __init__.py
│   ├── config.py        # 环境变量配置、NAS 音色扫描与防路径穿越校验
│   ├── audio_utils.py   # URL 流式下载、ffmpeg 规范化/截断、混音与 MP3 编码
│   ├── pipeline.py      # Demucs 子进程 + RVC 缓存推理 + 互斥锁流水线
│   └── main.py          # FastAPI 接口 (/health, /models, /cover, /cover/url)
└── scripts/
    ├── prepare_nas_models.py  # 一键下载基础权重并生成 NAS 上传目录
    └── test_client.py         # 零依赖命令行测试脚本
```

---

## 第一步：准备模型并上传到阿里云 NAS

在本地电脑运行（无需安装第三方库）：

```bash
python scripts/prepare_nas_models.py
```

脚本会生成 `./nas_models` 目录，请按相同结构通过阿里云 NAS 控制台【文件浏览】上传到挂载根目录（对应容器内 `/mnt/models`）：

```text
/mnt/models/
├── base/
│   ├── hubert_base.pt
│   └── rmvpe.pt
├── torch_cache/
│   └── hub/
│       └── checkpoints/
│           └── 955717e8-8726e21a.th
├── cache/
├── hf_cache/
└── voices/
    └── hajimi/              # 你的音色名（调用接口时 voice="hajimi"）
        ├── hajimi.pth       # 必需
        └── hajimi.index     # 可选（推荐保留，音色还原度更高）
```

> 你可以随时往 `/mnt/models/voices/` 新增更多音色子目录，**不需要重新打包镜像**。

---

## 第二步：构建并推送镜像到阿里云 ACR 个人版

假设你的 ACR 个人版仓库地址为 `registry.cn-hangzhou.aliyuncs.com/<命名空间>/fc-rvc-cover:v1`：

```bash
# 1. 登录阿里云 ACR（密码为你在 ACR 控制台设置的固定密码）
docker login --username=<你的阿里云账号名> registry.cn-hangzhou.aliyuncs.com

# 2. 构建镜像（默认使用官方源，适合阿里云 ACR 海外机器构建）
docker build -t registry.cn-hangzhou.aliyuncs.com/<命名空间>/fc-rvc-cover:v1 .

# 3. 推送镜像
docker push registry.cn-hangzhou.aliyuncs.com/<命名空间>/fc-rvc-cover:v1
```

> **提示**：
> - **ACR 云端构建（推荐，无需本地 Docker）**：推送代码到 GitHub 后，在阿里云 ACR 个人版绑定 GitHub 并开启 **「海外机器构建」**，默认 `Dockerfile` 即可直接构建。
> - **国内本地 Docker 构建**：可传入阿里云镜像源加速：
> ```bash
> docker build \
>   --build-arg APT_MIRROR=mirrors.aliyun.com \
>   --build-arg PIP_INDEX_URL="https://mirrors.aliyun.com/pypi/simple/" \
>   -t registry.cn-hangzhou.aliyuncs.com/<命名空间>/fc-rvc-cover:v1 .
> ```

---

## 第三步：阿里云 FC 3.0 GPU 函数关键配置清单

| 配置项 | 推荐值 | 说明 |
| :--- | :--- | :--- |
| 实例类型 | **弹性实例** | 绝对不要选常驻实例 |
| 最小实例数 | **0** | 没人点歌时自动缩容为 0，不扣费 |
| GPU 规格 | **8 GB 显存**（或 4 GB + `DEMUCS_SEGMENT=7`） | 8 GB 最稳；4 GB 可靠子进程回收 + 分段推理运行 |
| 单实例并发度 | **1** | 防止多个点歌请求同时抢同一张 GPU 显存 |
| 函数代码 | 使用 ACR 自定义镜像 | 选择上面推送的镜像 tag（建议同地域内网） |
| 监听端口 | **9000** | 与 `Dockerfile` `CMD` 一致 |
| 执行超时时间 | **180 秒** | 避免首次冷启动拉起 GPU 时超时 |
| 挂载 NAS | 开启，本地目录填 **`/mnt/models`** | 与环境变量 `MODELS_ROOT` 对应 |

建议在函数【配置 -> 环境变量】中添加：

| 变量名 | 推荐值 | 说明 |
| :--- | :--- | :--- |
| `MODELS_ROOT` | `/mnt/models` | NAS 挂载路径 |
| `DEMUCS_MODEL` | `htdemucs` | 人声分离模型名 |
| `DEMUCS_SEGMENT` | `7` | 分段大小（4GB 显存建议 `5`~`7`，8GB 可设 `0` 提速） |
| `DEMUCS_SHIFTS` | `1` | 设为 `1` 最快最省钱 |
| `API_TOKEN` | `<自定义随机密钥>` | **强烈推荐配置**，避免公网 URL 被他人盗刷扣费 |
| `MAX_UPLOAD_MB` | `25` | 单曲上传/下载上限 |
| `UNLOAD_AFTER_REQUEST` | `0` | 设为 `1` 可在每次请求后彻底卸载 RVC 模型（极致省显存） |

> **必做防扣费**：在阿里云【费用与成本】中设置消费预警（例如超过 10 元发短信）。

---

## 第四步：接口说明与调用示例

开启 `API_TOKEN` 后，除 `/health` 外所有接口均需携带请求头：
- `X-API-Token: <你的密钥>` 或 `Authorization: Bearer <你的密钥>`

### 1. 健康检查与音色列表

```bash
# 健康检查（无需 token）
curl https://xxx.cn-hangzhou.fcapp.run/health

# 查看 NAS 上可用的音色列表
curl -H "X-API-Token: mysecret" https://xxx.cn-hangzhou.fcapp.run/models
```

### 2. URL 点歌模式（最适合 QQ 机器人：`POST /cover/url`）

```bash
curl -X POST "https://xxx.cn-hangzhou.fcapp.run/cover/url" \
  -H "Content-Type: application/json" \
  -H "X-API-Token: mysecret" \
  --max-time 180 \
  -d '{
    "audio_url": "https://example.com/song.mp3",
    "voice": "hajimi",
    "pitch": 0,
    "f0_method": "rmvpe",
    "index_rate": 0.5,
    "protect": 0.33,
    "vocal_gain_db": 1.0,
    "inst_gain_db": 0.0,
    "max_duration_sec": 58,
    "bitrate": "128k",
    "vocals_only": false
  }' \
  --output cover.mp3
```

### 3. 文件上传模式（`POST /cover`）

```bash
curl -X POST "https://xxx.cn-hangzhou.fcapp.run/cover" \
  -H "X-API-Token: mysecret" \
  --max-time 180 \
  -F "voice=hajimi" \
  -F "audio_file=@song.mp3" \
  -F "pitch=0" \
  -F "max_duration_sec=58" \
  --output cover.mp3
```

### 4. Python（含测试脚本）调用

```bash
# 检查服务与 NAS 挂载状态
python scripts/test_client.py --endpoint https://xxx.cn-hangzhou.fcapp.run --check --token mysecret

# URL 模式测试（截断前 58 秒适配 QQ 语音）
python scripts/test_client.py --endpoint https://xxx.cn-hangzhou.fcapp.run --token mysecret \
  --voice hajimi --url "https://example.com/song.mp3" --max-duration 58 --out cover.mp3
```

响应为 `audio/mpeg` 二进制流，同时返回以下诊断头：
- `X-Voice-Model`：本次使用的音色名
- `X-Process-Time`：服务端总耗时（秒）
- `X-Stage-Timing`：各阶段耗时（`normalize=...,separate=...,rvc=...,mix=...`）

---

## 常见问题排查

1. **4 GB 显存仍提示 CUDA OOM**：
   - 将环境变量 `DEMUCS_SEGMENT` 调低为 `5`（甚至 `3`）。
   - 将 `UNLOAD_AFTER_REQUEST` 设为 `1`。
   - 或直接切到 **8 GB 显存**规格。
2. **首次请求冷启动超时（504 / 超时）**：
   - FC 函数超时时间调到 `180` 秒或更高，机器人端 HTTP 超时同样设为 `180` 秒。
   - 确认 ACR 仓库与 FC 函数在**同一地域**，拉取内网镜像更快。
   - 确认 `hubert_base.pt`、`rmvpe.pt`、`955717e8-8726e21a.th` 都在 `/mnt/models` 对应路径（调用 `/health` 检查 `base_models` 和 `demucs_cache_ready` 均为 `true`）。
3. **返回音频超过 FC 同步 HTTP 响应大小限制**：
   - 整首长歌请降低 `bitrate`（如 `96k` 或 `64k`），或在发 QQ 语音条场景传 `max_duration_sec=58`（约 0.9 MB）。
4. **本地音频上传后报 413**：
   - 优先使用 `POST /cover/url` 传直链；或按需调高 `MAX_UPLOAD_MB`。
