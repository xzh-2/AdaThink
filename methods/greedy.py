"""
Baseline 推理方法

1. Greedy Decoding：标准贪心解码（max_tokens=2048）
2. Fixed Budget：固定 token 预算截断（256/512/1024）
3. Standard CoT：链式思维推理（Cot 提示 + 贪心）
4. FrugalGPT-style：简单问题路由到小模型（Qwen2.5-1.5B）
"""

import logging
from typing import List, Dict, Optional
from dataclasses import dataclass, field

from models.vllm_inference import VLLMEngine, VLLMInferenceAPI, GenerationResult
from models.extract_answer import extract_answer

logger = logging.getLogger(__name__)


@dataclass
class MethodResult:
    """统一的方法结果"""
    prompt: str
    generated_text: str
    extracted_answer: Optional[str]
    correct_answer: str
    is_correct: bool
    num_tokens: int
    latency_ms: float
    method_name: str
    extra_info: Dict = field(default_factory=dict)


def greedy_decode(
    api: VLLMInferenceAPI,
    prompt: str,
    correct_answer: str,
    max_tokens: int = 2048,
    task_type: str = "multiple_choice",
    valid_options: Optional[List[str]] = None,
) -> MethodResult:
    """
    Baseline: 标准贪心解码。
    """
    result = api.greedy_generate(prompt, max_tokens=max_tokens)
    answer = extract_answer(result.generated_text, task_type, valid_options)

    return MethodResult(
        prompt=prompt,
        generated_text=result.generated_text,
        extracted_answer=answer,
        correct_answer=correct_answer,
        is_correct=(answer == correct_answer if answer else False),
        num_tokens=result.num_tokens,
        latency_ms=result.latency_ms,
        method_name="Greedy",
        extra_info={"result_obj": result},
    )


def fixed_budget_decode(
    api: VLLMInferenceAPI,
    prompt: str,
    correct_answer: str,
    budget: int = 512,
    task_type: str = "multiple_choice",
    valid_options: Optional[List[str]] = None,
) -> MethodResult:
    """
    Baseline: 固定 token 预算截断。

    Args:
        budget: 256 / 512 / 1024
    """
    result = api.greedy_generate(prompt, max_tokens=budget)
    answer = extract_answer(result.generated_text, task_type, valid_options)

    return MethodResult(
        prompt=prompt,
        generated_text=result.generated_text,
        extracted_answer=answer,
        correct_answer=correct_answer,
        is_correct=(answer == correct_answer if answer else False),
        num_tokens=result.num_tokens,
        latency_ms=result.latency_ms,
        method_name=f"FixedBudget-{budget}",
        extra_info={"budget": budget, "result_obj": result},
    )


# ============== Standard CoT ==============

COT_PROMPT_TEMPLATE = (
    "问题：{question}\n"
    "选项：{options}\n\n"
    "请一步步思考，推理过程结束后，以"答案是 X"的格式给出最终答案。"
)


def standard_cot_decode(
    api: VLLMInferenceAPI,
    prompt: str,
    correct_answer: str,
    question: str,
    options_str: str,
    max_tokens: int = 2048,
    valid_options: Optional[List[str]] = None,
) -> MethodResult:
    """
    Baseline: 标准 Chain-of-Thought 推理。

    将原始 prompt 替换为 CoT 格式，鼓励模型先推理再回答。
    """
    cot_prompt = COT_PROMPT_TEMPLATE.format(
        question=question,
        options=options_str,
    )

    result = api.greedy_generate(cot_prompt, max_tokens=max_tokens)
    answer = extract_answer(
        result.generated_text,
        task_type="multiple_choice",
        valid_options=valid_options,
    )

    return MethodResult(
        prompt=cot_prompt,
        generated_text=result.generated_text,
        extracted_answer=answer,
        correct_answer=correct_answer,
        is_correct=(answer == correct_answer if answer else False),
        num_tokens=result.num_tokens,
        latency_ms=result.latency_ms,
        method_name="StandardCoT",
        extra_info={"result_obj": result},
    )


# ============== FrugalGPT-style ==============

FRUGAL_ROUTER_PROMPT = (
    "判断以下问题是否属于简单问题（只需常识或简单计算，无需专业知识）。\n"
    "如果是简单问题，输出"简单"。如果是困难问题，输出"困难"。\n\n"
    "问题：{question}\n"
    "请只输出"简单"或"困难"。"
)


def frugal_gpt_decode(
    primary_api: VLLMInferenceAPI,
    simple_api: VLLMInferenceAPI,
    prompt: str,
    correct_answer: str,
    question: str,
    max_tokens: int = 2048,
    task_type: str = "multiple_choice",
    valid_options: Optional[List[str]] = None,
) -> MethodResult:
    """
    Baseline: FrugalGPT 风格路由。

    策略：
    1. 用主模型判断问题难度（"简单" / "困难"）
    2. 简单问题 → 路由到 Qwen2.5-1.5B（小模型）
    3. 困难问题 → 路由到主模型（7B/8B/9B）

    注意：路由本身也有开销（一次短的推理），但可节省大量复杂问题的 compute。
    """
    # Step 1: 路由判断
    router_prompt = FRUGAL_ROUTER_PROMPT.format(question=question)
    router_result = primary_api.greedy_generate(
        router_prompt,
        max_tokens=10,
    )

    is_simple = "简单" in router_result.generated_text

    # Step 2: 实际推理
    if is_simple:
        result = simple_api.greedy_generate(prompt, max_tokens=256)
        method_label = "FrugalGPT-Simple"
    else:
        result = primary_api.greedy_generate(prompt, max_tokens=max_tokens)
        method_label = "FrugalGPT-Complex"

    answer = extract_answer(
        result.generated_text,
        task_type,
        valid_options,
    )

    total_tokens = result.num_tokens + router_result.num_tokens
    total_latency = result.latency_ms + router_result.latency_ms

    return MethodResult(
        prompt=prompt,
        generated_text=result.generated_text,
        extracted_answer=answer,
        correct_answer=correct_answer,
        is_correct=(answer == correct_answer if answer else False),
        num_tokens=total_tokens,
        latency_ms=total_latency,
        method_name=method_label,
        extra_info={
            "is_simple": is_simple,
            "router_result": router_result,
            "result_obj": result,
        },
    )
