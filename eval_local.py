#!/usr/bin/env python3
import argparse
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, List, Optional, Sequence, Tuple


def _rouge_l_f1_per_item(predictions: Sequence[str], ground_truths: Sequence[str]) -> List[float]:
    # 与 get_accuracy.py 保持同口径：jieba 分词 + rouge_score 的 rougeL fmeasure
    try:
        here = Path(__file__).resolve().parent
        sys.path.insert(0, str(here))
        import get_accuracy as ga  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "无法导入同目录下的 get_accuracy.py（请确保已安装 jieba、rouge_score）。"
        ) from e

    preds = list(predictions)
    diff = len(ground_truths) - len(preds)
    if diff > 0:
        preds.extend([""] * diff)

    scorer = ga.rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    scores: List[float] = []
    for pred, ref in zip(preds, ground_truths):
        pred_tokens = " ".join(ga.jieba.lcut(str(pred)))
        ref_tokens = " ".join(ga.jieba.lcut(str(ref)))
        if not pred_tokens.strip() or not ref_tokens.strip():
            scores.append(0.0)
            continue
        score = scorer.score(ref_tokens, pred_tokens)
        scores.append(float(score["rougeL"].fmeasure))
    return scores


def _iter_json_files(path: Path) -> List[Path]:
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(str(path))
    files = sorted([p for p in path.iterdir() if p.is_file() and p.suffix.lower() in {".json", ".jsonl"}])
    if not files:
        raise FileNotFoundError(f"目录下未找到 .json/.jsonl 文件: {path}")
    return files


def _load_records(file_path: Path) -> List[dict]:
    text = file_path.read_text(encoding="utf-8")
    if file_path.suffix.lower() == ".jsonl":
        records: List[dict] = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
        return records
    data = json.loads(text)
    if isinstance(data, list):
        return data
    raise ValueError(f"不支持的 JSON 结构（期望 list 或 jsonl）：{file_path}")


def _pick_str(rec: dict, key: str) -> str:
    value = rec.get(key, "")
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)


def _build_prompt(rec: dict, instruction_key: str, input_key: str, sep: str) -> str:
    instruction = _pick_str(rec, instruction_key).strip()
    user_input = _pick_str(rec, input_key).strip()
    if instruction and user_input:
        return f"{instruction}{sep}{user_input}"
    return instruction or user_input


def _post_json(url: str, payload: dict, timeout_s: int) -> Tuple[dict, dict]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url=url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            headers = dict(resp.headers.items())
            data = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace") if e.fp else str(e)
        raise RuntimeError(f"HTTP {e.code}: {detail}") from e
    return json.loads(data), headers


def _get_json(url: str, timeout_s: int) -> dict:
    req = urllib.request.Request(url=url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = resp.read().decode("utf-8", errors="replace")
    return json.loads(data)


def _wait_health(url: str, total_timeout_s: int) -> dict:
    deadline = time.perf_counter() + max(1, int(total_timeout_s))
    last_err: Optional[BaseException] = None
    last_body: Optional[dict] = None
    while time.perf_counter() < deadline:
        try:
            health = _get_json(url, timeout_s=min(5, max(1, int(total_timeout_s))))
            last_body = health
            if isinstance(health, dict) and health.get("status") == "batch":
                return health
        except urllib.error.HTTPError as e:
            last_err = e
            try:
                detail = e.read().decode("utf-8", errors="replace")
                last_body = json.loads(detail) if detail else None
            except Exception:
                pass
        except Exception as e:
            last_err = e
        time.sleep(1)
    if last_err:
        raise RuntimeError(f"健康检查超时：{type(last_err).__name__}: {last_err} last={last_body}") from last_err
    raise RuntimeError(f"健康检查超时：last={last_body}")


@dataclass
class EvalResult:
    n: int
    avg_rouge_l_f1: float
    wall_s: float
    qps: float


def _chunks(seq: Sequence[Any], size: int) -> Iterable[Tuple[int, int, Sequence[Any]]]:
    for i in range(0, len(seq), size):
        j = min(len(seq), i + size)
        yield i, j, seq[i:j]


def main() -> None:
    ap = argparse.ArgumentParser(
        description=(
            "本地模拟评测：batch /predict + ROUGE-L（jieba + rouge_score）+ 耗时统计。"
            "同时输出“评测系统口径”的速度：sum(len(str(answer))) / sum(POST /predict 耗时)。"
        )
    )
    ap.add_argument(
        "--data",
        default="./大作业二加分题测试集示例.json",
        help="训练/测试数据路径（文件或目录）。",
    )
    ap.add_argument("--url", default="http://127.0.0.1:8000/predict", help="服务 /predict 地址")
    ap.add_argument("--health-url", default="http://127.0.0.1:8000/", help="服务 / 健康检查地址")
    ap.add_argument("--timeout", type=int, default=1200, help="HTTP 超时秒数")
    ap.add_argument("--max-samples", type=int, default=0, help="最多评测多少条（0 表示全部）")
    ap.add_argument("--shuffle", action="store_true", help="评测前随机打乱样本（建议配合 --max-samples 做抽样）")
    ap.add_argument("--seed", type=int, default=42, help="随机种子（用于 --shuffle）")
    ap.add_argument("--batch-size", type=int, default=0, help="每次请求的 batch 大小（0 表示一次性发完，最接近评测）")
    ap.add_argument("--instruction-key", default="instruction", help="问题字段名")
    ap.add_argument("--input-key", default="input", help="补充输入字段名")
    ap.add_argument("--output-key", default="output", help="参考答案字段名")
    ap.add_argument("--sep", default="\n", help="instruction 与 input 之间的拼接分隔符")
    ap.add_argument(
        "--out",
        default="./eval_local_outputs.json",
        help="默认写出详细结果 JSON（问题/参考答案/预测答案）到该路径；设为空字符串可关闭",
    )
    args = ap.parse_args()

    data_path = Path(args.data)
    files = _iter_json_files(data_path)

    records: List[dict] = []
    for f in files:
        records.extend(_load_records(f))

    if args.shuffle:
        rng = random.Random(int(args.seed))
        rng.shuffle(records)

    if args.max_samples and args.max_samples > 0:
        records = records[: args.max_samples]

    prompts = [_build_prompt(r, args.instruction_key, args.input_key, args.sep) for r in records]
    refs = [_pick_str(r, args.output_key) for r in records]

    if not prompts:
        raise RuntimeError("未加载到任何样本")

    health = _wait_health(args.health_url, total_timeout_s=args.timeout)
    is_batch = isinstance(health, dict) and health.get("status") == "batch"
    if not is_batch:
        print(f"警告：健康检查返回非 batch（评测 batch 模式要求返回 {{\"status\":\"batch\"}}）：{health}")

    t0 = time.perf_counter()

    preds: List[str] = [""] * len(prompts)
    last_headers: dict = {}
    post_wall_s_total = 0.0
    if args.batch_size and args.batch_size > 0:
        for i, j, chunk in _chunks(prompts, args.batch_size):
            t_req0 = time.perf_counter()
            resp, headers = _post_json(args.url, {"prompt": list(chunk)}, timeout_s=args.timeout)
            post_wall_s_total += max(0.0, time.perf_counter() - t_req0)
            last_headers = headers
            out = resp.get("response")
            if not isinstance(out, list):
                raise RuntimeError(f"/predict 返回的 response 不是 list（batch 模式）：{type(out)}")
            if len(out) != (j - i):
                raise RuntimeError(f"/predict 返回数量不匹配：want={j-i}, got={len(out)}")
            preds[i:j] = [str(x) if x is not None else "" for x in out]
    else:
        t_req0 = time.perf_counter()
        resp, headers = _post_json(args.url, {"prompt": prompts}, timeout_s=args.timeout)
        post_wall_s_total += max(0.0, time.perf_counter() - t_req0)
        last_headers = headers
        out = resp.get("response")
        if not isinstance(out, list):
            raise RuntimeError(f"/predict 返回的 response 不是 list（batch 模式）：{type(out)}")
        if len(out) != len(prompts):
            raise RuntimeError(f"/predict 返回数量不匹配：want={len(prompts)}, got={len(out)}")
        preds = [str(x) if x is not None else "" for x in out]

    wall = time.perf_counter() - t0
    answer_chars_total = sum(len(str(x)) for x in preds)
    judge_like_tps = (answer_chars_total / post_wall_s_total) if post_wall_s_total > 0 else 0.0

    rouge_l_f1_list = _rouge_l_f1_per_item(preds, refs)
    avg = (sum(rouge_l_f1_list) / len(rouge_l_f1_list)) if rouge_l_f1_list else 0.0
    qps = len(prompts) / wall if wall > 0 else 0.0
    headers_lc = {str(k).lower(): str(v) for k, v in (last_headers or {}).items()}
    generated_tokens = int(headers_lc.get("x-generated-tokens", "0") or "0")
    server_s = float(headers_lc.get("x-server-seconds", "0") or "0")
    speculative_method = headers_lc.get("x-speculative-method", "") or ""
    speculative_num_tokens = headers_lc.get("x-speculative-num-tokens", "") or ""
    speculative_prompt_lookup_max = headers_lc.get("x-speculative-prompt-lookup-max", "") or ""
    speculative_prompt_lookup_min = headers_lc.get("x-speculative-prompt-lookup-min", "") or ""
    gen_tps_client = (generated_tokens / wall) if wall > 0 else 0.0
    gen_tps_server = (generated_tokens / server_s) if server_s > 0 else 0.0

    result = EvalResult(n=len(prompts), avg_rouge_l_f1=avg, wall_s=wall, qps=qps)
    print(
        json.dumps(
            {
                "n": result.n,
                "avg_rouge_l_f1": round(result.avg_rouge_l_f1, 6),
                "wall_s": round(result.wall_s, 3),
                "qps": round(result.qps, 3),
                "generated_tokens": generated_tokens,
                "gen_tps_client": round(gen_tps_client, 3),
                "server_s": round(server_s, 3),
                "gen_tps_server": round(gen_tps_server, 3),
                "speculative_method": speculative_method,
                "speculative_num_tokens": speculative_num_tokens,
                "speculative_prompt_lookup_max": speculative_prompt_lookup_max,
                "speculative_prompt_lookup_min": speculative_prompt_lookup_min,
                "answer_chars_total": int(answer_chars_total),
                "post_wall_s_total": round(post_wall_s_total, 3),
                "judge_like_tokens_per_second": round(judge_like_tps, 3),
                "batch_size": int(args.batch_size),
                "url": args.url,
            },
            ensure_ascii=False,
        )
    )
    if generated_tokens <= 0:
        print(
            "提示：未获取到服务端 token 统计响应头（X-Generated-Tokens/X-Server-Seconds），"
            "tokens/s 为 0；请确认容器已用最新镜像启动，或用 curl -i 检查响应头。"
        )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        detail = []
        for i, (rec, prompt, pred, ref, rouge_l_f1) in enumerate(
            zip(records, prompts, preds, refs, rouge_l_f1_list)
        ):
            instruction = _pick_str(rec, args.instruction_key)
            user_input = _pick_str(rec, args.input_key)
            detail.append(
                {
                    "i": i,
                    # "instruction": instruction,
                    # "input": user_input,
                    "question": prompt,
                    "reference": ref,
                    "prediction": pred,
                    "rouge_l_f1": round(float(rouge_l_f1), 6),
                    # "prompt": prompt,
                    # "ref": ref,
                    # "pred": pred,
                }
            )
        out_path.write_text(
            json.dumps(
                {
                    "summary": {
                        "n": result.n,
                        "avg_rouge_l_f1": result.avg_rouge_l_f1,
                        "wall_s": result.wall_s,
                        "qps": result.qps,
                        "batch_size": int(args.batch_size),
                        "url": args.url,
                    },
                    "items": detail,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
