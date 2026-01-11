# FROM swr.cn-north-4.myhuaweicloud.com/ddn-k8s/docker.io/vllm/vllm-openai:v0.11.0
# FROM vllm/vllm-openai:latest
FROM m.daocloud.io/docker.io/vllm/vllm-openai:v0.13.0

# 清除原有的ENTRYPOINT,非常重要，避免CMD被覆盖
ENTRYPOINT []

# 设置工作目录
WORKDIR /app

# 复制依赖文件并安装依赖
# 这一步单独做可以利用Docker的层缓存机制，如果requirements.txt不变，则不会重新安装
COPY requirements.txt .
RUN pip config set global.index-url https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple
RUN pip install --no-cache-dir -r requirements.txt

# 本地开发：允许跳过“构建期下载模型”，改为 docker run 时挂载宿主机/volume（方案A）
# - 默认 0：不影响评测（仍会把模型准备到镜像内）
# - 设为 1：切换不同基础镜像时也不会重复下载
ARG SKIP_MODEL_DOWNLOAD=0

# ModelScope 下载可通过 build-arg 覆盖（避免改代码）
ARG MODEL_ID
ARG MODEL_REVISION
ARG MODELSCOPE_API_TOKEN
ARG ENABLE_DRAFT_MODEL
ARG DRAFT_MODEL_ID
ARG DRAFT_MODEL_REVISION

COPY download_model.py . 
# 模型下载缓存（需要 BuildKit：DOCKER_BUILDKIT=1）
# - 将 ModelScope 缓存目录挂载为 build cache：即使该层因代码改动重跑，也不会重新走网络下载
# - 同时把模型“实体化”到 /app/local-model（以及可选 /app/local-eagle），避免只留下指向 cache 的软链接
RUN --mount=type=cache,id=modelscope-cache,target=/root/.cache/modelscope \
    if [ "${SKIP_MODEL_DOWNLOAD}" = "1" ]; then \
        echo "SKIP_MODEL_DOWNLOAD=1：跳过构建期模型下载（请在 docker run 时挂载 /app/local-model）"; \
    else \
        export MODELSCOPE_CACHE_DIR=/root/.cache/modelscope; \
        if [ -n "${MODEL_ID}" ]; then export MODEL_ID; fi; \
        if [ -n "${MODEL_REVISION}" ]; then export MODEL_REVISION; fi; \
        if [ -n "${MODELSCOPE_API_TOKEN}" ]; then export MODELSCOPE_API_TOKEN; fi; \
        if [ -n "${ENABLE_DRAFT_MODEL}" ]; then export ENABLE_DRAFT_MODEL; fi; \
        if [ -n "${DRAFT_MODEL_ID}" ]; then export DRAFT_MODEL_ID; fi; \
        if [ -n "${DRAFT_MODEL_REVISION}" ]; then export DRAFT_MODEL_REVISION; fi; \
        python3 download_model.py; \
    fi


# 声明容器对外暴露的端口
EXPOSE 8000

COPY . .

# 容器启动时运行的命令
# 使用uvicorn启动FastAPI服务，并监听所有网络接口的8000端口
CMD ["uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "8000"]
