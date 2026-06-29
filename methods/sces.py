"""
Self-Consistency Early Stopping (SCES) — 变体 C

核心思想：
1. 用 temperature=0.7 生成多个候选回答
2. 前 3 个候选一致 → 提前停止，使用该答案
3. 3 个不一致 → 继续生成到最多 N=10 个，多数投票

优势：
- 简单问题上，3 个样本就能达成一致，节省大量 compute
- 困难问题上，用更多样本保证可靠性
"""

import logging
from typing import List, Dict, Optional, Tuple
from collections import Counter

from models.vllm_inference import VLLMInferenceAPI, GenerationResult
from models.extract_answer import extract_answer

logger = logging.getLogger(__name__)


def majority_vote(answers: List[Optional[str]]) -> Optional[str]:
    """
    多数投票：返回出现次数最多的答案。
    平票时返回第一个出现的。
    """
    valid = [a for a in answers if a is not None]
    if not valid:
        return None

    counter = Counter(valid)
    return counter.most_common(1)[0][0]


def sces_decode(
    api: VLLMInferenceAPI,
    prompt: str,
    correct_answer: str,
    n_initial: int = 3,
    n_max: int = 10,
    temperature: float = 0.7,
    max_tokens: int = 2048,
    task_type: str = "multiple_choice",
    valid_options: Optional[List[str]] = None,
) -> Dict:
    """
    SCES 方法：自一致性提前停止。

    流程：
    1. 生成 n_initial=3 个候选（temperature=0.7）
    2. 提取答案
    3. 全部一致 → 停止，使用该答案
    4. 不一致 → 继续生成到 n_max=10，多数投票

    Returns:
        {
            "answer": str | None,
            "is_correct": bool,
            "num_tokens": int,         # 总 token 数
            "num_samples": int,        # 实际使用了多少样本
            "stopped_early": bool,
            "vote_distribution": dict, # 投票分布
            "generated_text": str,     # 最优候选的文本
            "latency_ms": float,
        }
    """
    all_answers = []
    all_texts = []
    total_tokens = 0
    total_latency = 0.0
    stopped_early = False
    num_samples = 0

    # Phase 1: 初始 3 个候选
    phase1_results = api.sample_generate(
        prompt=prompt,
        n_samples=n_initial,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    for r in phase1_results:
        answer = extract_answer(
            r.generated_text, task_type, valid_options
        )
        all_answers.append(answer)
        all_texts.append(r.generated_text)
        total_tokens += r.num_tokens
        total_latency += r.latency_ms
    num_samples = n_initial

    # 检查一致性
    unique_answers = set(a for a in all_answers if a is not None)

    if len(unique_answers) <= 1 and len(all_answers) > 0:
        # 全部一致（或全是 None）→ 提前停止
        stopped_early = True
        logger.debug(
            f"SCES: all {n_initial} samples agree, "
            f"answer={all_answers[0]}"
        )
    else:
        # Phase 2: 继续生成到 n_max
        remaining = n_max - n_initial
        logger.debug(
            f"SCES: {n_initial} samples disagree, "
            f"generating {remaining} more"
        )

        if remaining > 0:
            more_results = api.sample_generate(
                prompt=prompt,
                n_samples=remaining,
                temperature=temperature,
                max_tokens=max_tokens,
            )

            for r in more_results:
                answer = extract_answer(
                    r.generated_text, task_type, valid_options
                )
                all_answers.append(answer)
                all_texts.append(r.generated_text)
                total_tokens += r.num_tokens
                total_latency += r.latency_ms
            num_samples = n_max

    # 多数投票
    final_answer = majority_vote(all_answers)

    # 投票分布
    vote_dist = dict(Counter(
        a for a in all_answers if a is not None
    ))

    # 选择最优候选文本（多数答案的第一个匹配文本）
    best_text = ""
    for ans, text in zip(all_answers, all_texts):
        if ans == final_answer:
            best_text = text
            break
    if not best_text and all_texts:
        best_text = all_texts[0]

    return {
        "answer": final_answer,
        "is_correct": (
            final_answer == correct_answer
            if final_answer else False
        ),
        "num_tokens": total_tokens,
        "num_samples": num_samples,
        "stopped_early": stopped_early,
        "vote_distribution": vote_dist,
        "generated_text": best_text,
        "latency_ms": total_latency,
        "method_name": "SCES",
    }


def sces_batch_decode(
    api: VLLMInferenceAPI,
    items: List[Dict],
    n_initial: int = 3,
    n_max: int = 10,
    temperature: float = 0.7,
    max_tokens: int = 2048,
    task_type: str = "multiple_choice",
    valid_options: Optional[List[str]] = None,
) -> List[Dict]:
    """批量 SCES 解码"""
    results = []
    for item in items:
        r = sces_decode(
            api=api,
            prompt=item["prompt"],
            correct_answer=item["answer"],
            n_initial=n_initial,
            n_max=n_max,
            temperature=temperature,
            max_tokens=max_tokens,
            task_type=task_type,
            valid_options=valid_options,
        )
        results.append(r)
    return results
