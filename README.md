# GPU 推理服务（2025 秋季国科大《GPU架构与编程》大作业 2）

本仓库用于完成 2025 年秋季中国科学院大学《GPU架构与编程》课程的大作业 2：在评测机（judge）环境中提供一个可被 HTTP 调用的批量推理服务，并配套本地评测脚本。

## 技术与实现要点

- **推理框架**：`vLLM`（连续批处理/高吞吐调度，KV Cache 管理），在 `serve.py` 中通过 `vllm.LLM.generate()` 进行批量推理。
- **量化与算子后端**：默认启用 **FP8 推理**（`quantization="fp8"`，`dtype="bfloat16"`），并优先使用 `FLASHINFER` 注意力后端（`VLLM_ATTENTION_BACKEND=FLASHINFER`）。
- **服务框架**：`FastAPI` + `Uvicorn`，提供 `GET /` 健康检查与 `POST /predict` 推理接口。
- **提示词构造**：使用 `transformers` 的 tokenizer `apply_chat_template` 拼接 system/user 消息，且对 prompt 构造做了缓存（减少重复模板化开销）。
- **离线运行**：默认设置 `TRANSFORMERS_OFFLINE=1`、`HF_HUB_OFFLINE=1`，服务端不依赖外网下载。
- **模型下载**：`download_model.py` 使用 `ModelScope` 的 `snapshot_download` 下载权重，并“实体化”到 `./local-model/<model_id>/`，避免仅留下 cache 软链接。
- **本地评测**：`eval_local.py` 以 batch 方式请求 `/predict`，并使用 `jieba` 分词 + `rouge_score` 计算 **ROUGE-L F1**（与 `get_accuracy.py` 同口径）。

## 目录结构

- `Dockerfile`：构建镜像（基于 `vllm/vllm-openai`）；默认在 build 阶段下载模型（可用参数跳过）。
- `serve.py`：推理服务入口（加载 tokenizer 与 vLLM，引擎预热，暴露 HTTP API）。
- `download_model.py`：构建期/本地拉取模型权重脚本（ModelScope）。
- `eval_local.py`：本地评测脚本（请求服务并计算 ROUGE-L）。
- `get_accuracy.py`：ROUGE-L 计算函数（jieba + rouge_score）。
- `requirements.txt`：仅放与服务框架/下载脚本相关的轻依赖（`vllm/torch/transformers` 由基础镜像提供）。
- `大作业二加分题测试集示例.json`：示例数据（也可作为预热输入来源）。

## API 契约（评测要求）

评测系统会向 `/predict` 发送 `POST` 请求，JSON body：

```json
{ "prompt": "Your question here" }
```

也支持 batch：

```json
{ "prompt": ["q1", "q2", "q3"] }
```

服务返回：

```json
{ "response": "Your model's answer here" }
```

或 batch 返回：

```json
{ "response": ["a1", "a2", "a3"] }
```

`GET /` 作为健康检查端点，需至少返回 `{"status":"batch"}`。

## 使用方式

### 1) 构建镜像

建议开启 BuildKit（可复用 ModelScope 缓存层）：

```bash
DOCKER_BUILDKIT=1 docker build -t gpu-paratera .
```

可选构建参数（用于 ModelScope 下载）：

- `--build-arg MODEL_ID=Hjw112358/823198992_v12`
- `--build-arg MODEL_REVISION=master`
- `--build-arg MODELSCOPE_API_TOKEN=...`（仅通过环境变量/构建参数注入，不要写进仓库）
- `--build-arg ENABLE_DRAFT_MODEL=1` + `--build-arg DRAFT_MODEL_ID=...`（如需下载草稿模型）

若希望跳过构建期下载（改为运行时挂载本地模型）：

```bash
DOCKER_BUILDKIT=1 docker build -t gpu-paratera --build-arg SKIP_MODEL_DOWNLOAD=1 .
```

### 2) 运行服务

直接运行（镜像内已包含模型时）：

```bash
docker run --rm --gpus all -p 8000:8000 gpu-paratera
```

运行时挂载模型（配合 `SKIP_MODEL_DOWNLOAD=1` 构建）：

```bash
docker run --rm --gpus all -p 8000:8000 \
  -e MODEL_PATH=/app/local-model/Hjw112358/823198992_v12 \
  -v /your/local-model-root:/app/local-model \
  gpu-paratera
```

### 3) 本地评测（可选）

在服务启动后执行：

```bash
python3 eval_local.py --data ./大作业二加分题测试集示例.json --url http://127.0.0.1:8000/predict
```

## 可配置项（环境变量）

- `MODEL_PATH`：本地模型目录（默认 `./local-model/Hjw112358/823198992_v12`）
- `DATASET_PATH`：预热数据集路径（默认 `./大作业二加分题测试集示例.json`）
- `ENABLE_WARMUP`：是否预热（默认 `1`）
- `WARMUP_MAX_PROMPTS`：最多用多少条样本预热（默认 `0` 表示不截断）
- `WARMUP_REPEATS`：预热重复次数（默认 `1`）
- `WARMUP_MAX_TOKENS`：预热生成 token 上限（默认 `256`）
- `LOCAL_TIMING`：是否输出启动/预热耗时统计（默认 `1`）
- `LOCAL_TIMING_LOG_PATH`：将 timing JSON 写入文件（默认空）
- `LOCAL_HEALTH_BUDGET_S` / `LOCAL_WARMUP_BUDGET_S`：启动/预热预算秒数（超预算打印告警；可配合 `LOCAL_TIMING_FAIL_FAST=1` 直接失败）
- `CHECK_INTERNET`：是否做联网探测（默认 `0`；不影响离线推理，仅用于自检）

### judge平台的配置说明

judge机器的配置如下：

``` text
os: ubuntu24.04
cpu: 14核
内存: 120GB
磁盘: 492GB（已用72GB）
GPU: RTX5090(显存：32GB)
网络带宽：100Mbps，这个网络延迟的波动性比较大，所以给build阶段预留了25分钟的时间
```

judge系统的配置如下：

``` text
docker build stage: 1500s
docker run - health check stage: 420s
docker run - predict stage: 360s
```
