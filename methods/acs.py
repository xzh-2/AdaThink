"""
Answer Confidence Stopping (ACS) — 变体 B

核心思想：
1. few-shot 引导模型输出"分析过程"然后以"答案是 X"结尾
2. 监控"答案是 X"中 X 的 log-probability 作为置信度
3. P(X) > τ_high → 高置信度，立即使用该答案
4. P(X) < τ_low → 低置信度，触发深入推理（追加 CoT prompt）
5. 中间情况 → 使用原答案

实现策略：
- Phase 1: 用 ACS 格式 prompt 生成，收集所有 token logprobs
- Phase 2: 在生成文本中定位"答案是 X"，提取 X 的 logprob
- Phase 3: 根据置信度决定是否追加推理
"""

import math
import logging
from typing import List, Dict, Optional, Tuple

from models.vllm_inference import VLLMInferenceAPI, GenerationResult
from models.extract_answer import (
    extract_mc_answer,
    extract_mc_answer_with_confidence,
)

logger = logging.getLogger(__name__)

# ACS few-shot 提示模板
ACS_PROMPT_TEMPLATE = (
    "请先分析问题，然后以"答案是 X"的格式给出最终答案。\n\n"
    "问题：{question}\n"
    "选项：{options}"
)

# CoT deep reasoning 追加提示
ACS_DEEP_REASONING_PROMPT = (
    "这个问题比较复杂，让我们一步步思考：\n"
    "1. 首先理解问题的核心要点\n"
    "2. 分析每个选项的合理性\n"
    "3. 排除明显错误的选项\n"
    "4. 给出最终判断\n\n"
    "请详细推理后，以"答案是 X"的格式给出最终答案。"
)


def acs_decode(
    api: VLLMInferenceAPI,
    prompt: str,
    correct_answer: str,
    question: str,
    options_str: str,
    tau_high: float = 0.95,
    tau_low: float = 0.5,
    max_tokens: int = 512,
    task_type: str = "multiple_choice",
    valid_options: Optional[List[str]] = None,
) -> Dict:
    """
    ACS 方法：基于答案置信度的动态推理。

    流程：
    1. 用 ACS 格式 prompt 生成分析 + 答案
    2. 提取"答案是 X"中的 X 及其 logprob
    3. 根据置信度 P(X) 决定是否触发深入推理
    4. 如需深入推理，追加 CoT prompt 后重新生成

    Returns:
        {
            "answer": str | None,
            "is_correct": bool,
            "num_tokens": int,
            "triggered_deep": bool,
            "confidence": float,
            "confidence_level": "high" | "medium" | "low",
            "generated_text": str,
            "latency_ms": float,
        }
    """
    # Phase 1: 初始生成（ACS 格式）
    acs_prompt = ACS_PROMPT_TEMPLATE.format(
        question=question,
        options=options_str,
    )

    phase1_result = api.engine.generate_single(
        prompt=acs_prompt,
        temperature=0.0,
        max_tokens=max_tokens,
        logprobs=20,
    )

    # Phase 2: 提取答案与置信度
    conf_info = extract_mc_answer_with_confidence(
        phase1_result.generated_text,
        phase1_result,
        valid_options,
    )

    probability = conf_info["probability"]
    answer = conf_info["answer"]
    triggered_deep = False
    total_tokens = phase1_result.num_tokens
    total_latency = phase1_result.latency_ms
    final_text = phase1_result.generated_text

    # Phase 3: 置信度决策
    if probability > tau_high:
        # 高置信度 → 直接使用当前答案
        confidence_level = "high"
        logger.debug(
            f"ACS: high confidence P={probability:.3f} > {tau_high}, "
            f"answer={answer}"
        )

    elif probability < tau_low and probability > 0:
        # 低置信度 → 触发深入推理
        confidence_level = "low"
        triggered_deep = True
        logger.debug(
            f"ACS: low confidence P={probability:.3f} < {tau_low}, "
            f"triggering deep reasoning"
        )

        # 追加深入推理 prompt
        deep_prompt = (
            phase1_result.generated_text
            + "\n\n"
            + ACS_DEEP_REASONING_PROMPT
        )
        # 或者重新构建更清晰的 prompt:
        deep_prompt_v2 = (
            acs_prompt + "\n\n" + ACS_DEEP_REASONING_PROMPT
        )

        phase2_result = api.engine.generate_single(
            prompt=deep_prompt_v2,
            temperature=0.0,
            max_tokens=max_tokens * 2,  # 深入推理给更多 tokens
            logprobs=20,
        )

        total_tokens += phase2_result.num_tokens
        total_latency += phase2_result.latency_ms
        final_text = phase2_result.generated_text

        # 重新提取答案
        deep_conf = extract_mc_answer_with_confidence(
            phase2_result.generated_text,
            phase2_result,
            valid_options,
        )
        answer = deep_conf["answer"] or answer
        probability = max(probability, deep_conf["probability"])

    else:
        # 中间置信度 → 使用初始答案
        confidence_level = "medium"
        logger.debug(
            f"ACS: medium confidence P={probability:.3f}, "
            f"answer={answer}"
        )

    return {
        "answer": answer,
        "is_correct": (
            answer == correct_answer if answer else False
        ),
        "num_tokens": total_tokens,
        "triggered_deep": triggered_deep,
        "confidence": probability,
        "confidence_level": confidence_level,
        "generated_text": final_text,
        "latency_ms": total_latency,
        "method_name": "ACS",
    }


def acs_batch_decode(
    api: VLLMInferenceAPI,
    items: List[Dict],
    tau_high: float = 0.95,
    tau_low: float = 0.5,
    max_tokens: int = 512,
    task_type: str = "multiple_choice",
    valid_options: Optional[List[str]] = None,
) -> List[Dict]:
    """
    批量 ACS 解码。

    注意：由于需要条件分支（低置信 → 重新生成），
    这里逐样本处理。Phase 1 可以批量，Phase 2 的 deep reasoning 按需触发。
    """
    results = []

    for item in items:
        r = acs_decode(
            api=api,
            prompt=item["prompt"],
            correct_answer=item["answer"],
            question=item.get("question", item["prompt"]),
            options_str=item.get("options_str", ""),
            tau_high=tau_high,
            tau_low=tau_low,
            max_tokens=max_tokens,
            task_type=task_type,
            valid_options=valid_options,
        )
        results.append(r)

    return results
