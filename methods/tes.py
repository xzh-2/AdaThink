"""
Token-level Entropy Stopping (TES) — 变体 A

核心思想：在逐 token 生成过程中，监控每步预测分布的熵。
当连续 k 步熵低于阈值 τ 时，说明模型已经"确定"，提前停止生成。

实现策略（vLLM 离线模式）：
1. 先生成完整输出（max_tokens=2048），收集每步 token 的熵
2. 后处理分析：找到首次满足"连续 k 步 H_t < τ 且 token 数 > min_tokens"的位置
3. 在该位置截断输出，模拟提前停止的效果
4. 在验证集上 grid search τ 确定最优阈值
"""

import math
import logging
from typing import List, Dict, Optional, Tuple

from models.vllm_inference import VLLMInferenceAPI, GenerationResult, TokenInfo
from models.extract_answer import extract_answer

logger = logging.getLogger(__name__)


def calculate_token_entropy(logprobs_dist: Dict[int, float]) -> float:
    """
    从 log-probability 分布计算熵。

    H = -Σ p_i * log(p_i)

    Args:
        logprobs_dist: {token_id: logprob, ...}
    """
    entropy = 0.0
    for logprob in logprobs_dist.values():
        prob = math.exp(logprob)
        if prob > 0:
            entropy -= prob * logprob
    return entropy


def find_stopping_point(
    tokens_info: List[TokenInfo],
    tau: float,
    window_size: int = 5,
    min_tokens: int = 10,
) -> int:
    """
    找到满足 TES 停止条件的最早位置。

    条件：
    1. 已生成 token 数 > min_tokens
    2. 连续 window_size 步熵 < tau

    Returns:
        截断位置（从 1 开始计数），-1 表示不满足条件（不截断）
    """
    if len(tokens_info) <= min_tokens:
        return -1

    for i in range(min_tokens, len(tokens_info) + 1):
        if i < window_size:
            continue

        # 检查最近 window_size 步是否都低于 τ
        window = tokens_info[i - window_size : i]
        if all(t.entropy < tau for t in window):
            return i  # 在此位置截断

    return -1  # 从未满足条件，不截断


def tes_decode(
    api: VLLMInferenceAPI,
    prompt: str,
    correct_answer: str,
    tau: float = 0.5,
    window_size: int = 5,
    min_tokens: int = 10,
    max_tokens: int = 2048,
    task_type: str = "multiple_choice",
    valid_options: Optional[List[str]] = None,
) -> Dict:
    """
    TES 方法：基于 token 熵的提前停止。

    Args:
        tau: 熵阈值
        window_size: 连续低熵窗口大小 k
        min_tokens: 最小生成 token 数（防止过早停止）
        max_tokens: 最大生成 token 数

    Returns:
        {
            "answer": str | None,
            "is_correct": bool,
            "num_tokens": int,
            "stopped_early": bool,
            "stop_position": int,
            "full_tokens": int,
            "generated_text": str,
            "latency_ms": float,
        }
    """
    # 1. 完整生成（收集全部 token 的熵信息）
    full_result = api.engine.generate_single(
        prompt=prompt,
        temperature=0.0,
        max_tokens=max_tokens,
        logprobs=20,
    )

    # 2. 找到 TES 停止点
    stop_pos = find_stopping_point(
        full_result.tokens_info,
        tau=tau,
        window_size=window_size,
        min_tokens=min_tokens,
    )

    stopped_early = stop_pos > 0

    # 3. 截断输出
    if stopped_early:
        # 截取前 stop_pos 个 token
        truncated_text = "".join(
            full_result.generated_tokens[:stop_pos]
            if isinstance(full_result.generated_tokens, list)
            else full_result.generated_text[:stop_pos]
        )
        effective_tokens = stop_pos
    else:
        truncated_text = full_result.generated_text
        effective_tokens = full_result.num_tokens

    # 4. 提取答案
    answer = extract_answer(
        truncated_text,
        task_type,
        valid_options,
    )

    # 估算延迟（按 token 比例：实际延迟 ≈ 全量延迟 × 截断比例）
    if full_result.num_tokens > 0:
        estimated_latency = (
            full_result.latency_ms
            * effective_tokens
            / full_result.num_tokens
        )
    else:
        estimated_latency = full_result.latency_ms

    return {
        "answer": answer,
        "is_correct": (
            answer == correct_answer if answer else False
        ),
        "num_tokens": effective_tokens,
        "stopped_early": stopped_early,
        "stop_position": stop_pos,
        "full_tokens": full_result.num_tokens,
        "generated_text": truncated_text,
        "latency_ms": estimated_latency,
        "tau": tau,
        "method_name": f"TES-τ={tau}",
    }


def tes_grid_search(
    api: VLLMInferenceAPI,
    val_data: List[Dict],
    tau_candidates: List[float],
    window_size: int = 5,
    min_tokens: int = 10,
    max_tokens: int = 2048,
    task_type: str = "multiple_choice",
    valid_options: Optional[List[str]] = None,
) -> Tuple[float, Dict]:
    """
    在验证集上 grid search 最优 τ 值。

    目标：最大化 token 节省率，同时保持准确率下降 < 1%。

    Returns:
        (best_tau, results_dict) 其中 results_dict 记录每个 tau 的指标
    """
    logger.info(
        f"TES grid search: τ ∈ {tau_candidates}, "
        f"{len(val_data)} val samples"
    )

    results = {}
    for tau in tau_candidates:
        correct = 0
        total_tokens = 0
        full_tokens = 0
        stopped_count = 0

        for item in val_data:
            r = tes_decode(
                api=api,
                prompt=item["prompt"],
                correct_answer=item["answer"],
                tau=tau,
                window_size=window_size,
                min_tokens=min_tokens,
                max_tokens=max_tokens,
                task_type=task_type,
                valid_options=valid_options,
            )

            if r["is_correct"]:
                correct += 1
            total_tokens += r["num_tokens"]
            full_tokens += r["full_tokens"]
            if r["stopped_early"]:
                stopped_count += 1

        n = len(val_data)
        accuracy = correct / n if n > 0 else 0
        reduction = (
            (full_tokens - total_tokens) / full_tokens
            if full_tokens > 0
            else 0
        )

        results[tau] = {
            "accuracy": accuracy,
            "avg_tokens": total_tokens / n if n > 0 else 0,
            "token_reduction": reduction,
            "stopped_ratio": stopped_count / n if n > 0 else 0,
        }

        logger.info(
            f"  τ={tau:.1f}: acc={accuracy:.4f}, "
            f"avg_tok={total_tokens/n:.1f}, "
            f"reduction={reduction:.1%}, "
            f"stopped={stopped_count/n:.1%}"
        )

    # 选择策略：在准确率不低于 best_acc - 1% 的前提下，选 token reduction 最大的 τ
    best_acc = max(r["accuracy"] for r in results.values())
    acc_threshold = best_acc - 0.01

    best_tau = None
    best_reduction = -1
    for tau, metrics in results.items():
        if metrics["accuracy"] >= acc_threshold:
            if metrics["token_reduction"] > best_reduction:
                best_reduction = metrics["token_reduction"]
                best_tau = tau

    logger.info(
        f"Best τ = {best_tau} (reduction={best_reduction:.1%}, "
        f"acc={results[best_tau]['accuracy']:.4f})"
    )

    return best_tau, results
