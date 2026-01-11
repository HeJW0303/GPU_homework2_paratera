import os
import time
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0"
os.environ.setdefault("VLLM_ATTENTION_BACKEND", "FLASHINFER")
import torch
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline, set_seed
from transformers import AutoModelForCausalLM, AutoTokenizer
import socket
import json
from vllm import LLM, SamplingParams
from typing import Union, List
from functools import lru_cache

def _is_truthy(value: str | None) -> bool:
    if value is None:
        return False
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


_TIMING_ENABLED = _is_truthy(os.getenv("LOCAL_TIMING", "1"))
_TIMING_FAIL_FAST = _is_truthy(os.getenv("LOCAL_TIMING_FAIL_FAST", "0"))
_HEALTH_BUDGET_S = float(os.getenv("LOCAL_HEALTH_BUDGET_S", "0") or "0")
_WARMUP_BUDGET_S = float(os.getenv("LOCAL_WARMUP_BUDGET_S", "0") or "0")
_TIMING_LOG_PATH = (os.getenv("LOCAL_TIMING_LOG_PATH", "") or "").strip()

_t_process_start = time.perf_counter()
_timing: dict = {
    "process_start_epoch_s": time.time(),
}


def _timing_set(key: str, value) -> None:
    if not _TIMING_ENABLED:
        return
    _timing[key] = value


def _timing_check_budget(phase: str, elapsed_s: float, budget_s: float) -> None:
    if not _TIMING_ENABLED or not budget_s or budget_s <= 0:
        return
    if elapsed_s <= budget_s:
        return
    msg = f"{phase} 用时 {elapsed_s:.3f}s 超过预算 {budget_s:.3f}s"
    print(f"[LOCAL_TIMING] WARNING: {msg}", flush=True)
    if _TIMING_FAIL_FAST:
        raise TimeoutError(msg)


SYSTEM_PROMPT = (
    "你是一位CUDA编程与GPU架构领域的教科书作者。请针对问题撰写严谨、客观的标准参考答案。要求严格使用专业术语，采用“定义+机制+细节”的单段式结构，避免口语化及分点列表。"
)

def check_internet(host="8.8.8.8", port=53, timeout=3):
    try:
        socket.setdefaulttimeout(timeout)
        socket.socket(socket.AF_INET, socket.SOCK_STREAM).connect((host, port))
        return True
    except Exception:
        return False

@lru_cache(maxsize=10000)
def format_prompt(tokenizer, msg:  str) -> str:
    message = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": msg},
    ]
    try:
        return tokenizer.apply_chat_template(
            message,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            message,
            tokenize=False,
            add_generation_prompt=True,
        )

# 本地模型路径
LOCAL_MODEL_PATH = os.getenv("MODEL_PATH", "./local-model/Hjw112358/823198992_v12")
DATASET_PATH = os.getenv("DATASET_PATH", "./大作业二加分题测试集示例.json")

# --- 网络连通性测试 ---
internet_ok = check_internet()
print("【Internet Connectivity Test】:",
      "CONNECTED" if internet_ok else "OFFLINE / BLOCKED")

# --- 模型加载（从本地加载，无需网络）---
print(f"从本地加载模型：{LOCAL_MODEL_PATH}")
################################### 初始化部分 ###################################
# 1. 设置路径
model_dir = LOCAL_MODEL_PATH

_t0 = time.perf_counter()
tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
_timing_set("tokenizer_load_s", time.perf_counter() - _t0)

# 2. 准备 Prompt 预热推理
json_path = DATASET_PATH
try:
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    input_text = [item["instruction"] for item in data]
except FileNotFoundError:
    print(f"预热数据集不存在：{json_path}，跳过数据集预热")
    input_text = ["你好", "请用一句话介绍你自己。", "1+1等于多少？"]

ENABLE_WARMUP = _is_truthy(os.getenv("ENABLE_WARMUP", "1"))
WARMUP_MAX_PROMPTS = int(os.getenv("WARMUP_MAX_PROMPTS", "0") or "0")
WARMUP_REPEATS = int(os.getenv("WARMUP_REPEATS", "1") or "1")
WARMUP_MAX_TOKENS = int(os.getenv("WARMUP_MAX_TOKENS", "256") or "256")

_t0 = time.perf_counter()
prompt_list = [format_prompt(tokenizer, item) for item in input_text]
_timing_set("warmup_build_prompts_s", time.perf_counter() - _t0)

if WARMUP_MAX_PROMPTS and WARMUP_MAX_PROMPTS > 0:
    prompt_list = prompt_list[:WARMUP_MAX_PROMPTS]
warmup_prompt_list = prompt_list * max(0, WARMUP_REPEATS)


# 3. 配置采样参数 (SamplingParams)
sampling_params = SamplingParams(
    temperature=0,
    top_k=1,
    max_tokens=256,
    stop=["<|im_end|>", "</s>", "<|endoftext|>"],
)

# 4. 初始化 vLLM 引擎
_t0 = time.perf_counter()
llm = LLM(
    model=model_dir,
    dtype="bfloat16",
    quantization="fp8",         
    # kv_cache_dtype="fp8",
    trust_remote_code=True,
    tensor_parallel_size=1,
    gpu_memory_utilization=0.90,
    enforce_eager=False,
    max_model_len=1024,
    max_num_seqs=1024,
    enable_prefix_caching=True,
    disable_log_stats=True,    
)
_timing_set("vllm_init_s", time.perf_counter() - _t0)

# 5. 执行预热推理

print(f"开始预热推理")
if ENABLE_WARMUP and warmup_prompt_list:
    warmup_params = SamplingParams(
        temperature=0,
        top_k=1,
        max_tokens=WARMUP_MAX_TOKENS,
        stop=["<|im_end|>", "</s>", "<|endoftext|>"],
    )
    _t0 = time.perf_counter()
    outputs = llm.generate(warmup_prompt_list, warmup_params)
    warmup_elapsed_s = time.perf_counter() - _t0
    _timing_set("warmup_generate_s", warmup_elapsed_s)
    _timing_check_budget("warmup_generate", warmup_elapsed_s, _WARMUP_BUDGET_S)
else:
    print("已关闭预热（ENABLE_WARMUP=0）或无预热样本。", flush=True)
    outputs = []

startup_elapsed_s = time.perf_counter() - _t_process_start
_timing_set("startup_total_s", startup_elapsed_s)
_timing_check_budget("startup_total", startup_elapsed_s, _HEALTH_BUDGET_S)
if _TIMING_ENABLED:
    print(f"[LOCAL_TIMING] {json.dumps(_timing, ensure_ascii=False)}", flush=True)
    if _TIMING_LOG_PATH:
        try:
            os.makedirs(os.path.dirname(_TIMING_LOG_PATH) or ".", exist_ok=True)
            with open(_TIMING_LOG_PATH, "w", encoding="utf-8") as f:
                json.dump(_timing, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[LOCAL_TIMING] 写入 { _TIMING_LOG_PATH } 失败：{type(e).__name__}: {e}", flush=True)

set_seed(42)

# --- API 定义 ---
# 创建FastAPI应用实例
app = FastAPI(
    title="Simple Inference Server",
    description="A simple API to run a small language model."
)

# 定义API请求的数据模型
class PromptRequest(BaseModel):
    prompt: Union[str, List[str]]

# 定义API响应的数据模型
class PredictResponse(BaseModel):
    response: Union[str, List[str]]


# --- API 端点 ---
@app.post("/predict", response_model=PredictResponse)
async def predict(request: PromptRequest):
    """
    接收一个prompt，使用加载的模型进行推理，并返回结果。
    """

    ################################### 正式推理部分 ###################################
    is_single = isinstance(request.prompt, str)
    if is_single:
        real_input_list = [request.prompt]
    else:
        real_input_list = request.prompt
    
    final_prompt_texts = [format_prompt(tokenizer,msg) for msg in real_input_list]
    # vLLM 自动进行高效的批量推理
    outputs = llm.generate(final_prompt_texts, sampling_params)
    
    generated_list = [output.outputs[0].text for output in outputs]
    print(f"成功生成 {len(generated_list)} 条结果")

    if is_single:
        return PredictResponse(response=generated_list[0] if generated_list else "")
    return PredictResponse(response=generated_list)


@app.get("/")
def health_check():
    """
    健康检查端点，用于确认服务是否启动成功。
    """
    if _TIMING_ENABLED:
        return {
            "status": "batch",
            "uptime_s": round(time.perf_counter() - _t_process_start, 3),
            "timing": _timing,
        }
    return {"status": "batch"}
