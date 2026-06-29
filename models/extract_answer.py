"""
答案提取模块
从模型生成文本中提取结构化答案

支持：
1. 多选提取：匹配 "答案是 X" / "选 X" / 纯字母等模式
2. 数值提取：从 GSM8K 格式（#### N）或末尾数字提取
3. 置信度：返回提取位置对应的 log-probability
"""

import re
import logging
from typing import Optional, Tuple, List, Dict

from .vllm_inference import GenerationResult, TokenInfo

logger = logging.getLogger(__name__)

# 多选答案提取的正则模式（按优先级排列）
MC_PATTERNS = [
    # "答案是 X" 格式
    (re.compile(r"答案是\s*([A-F])", re.IGNORECASE), 1),
    # "答案：X" / "答案: X"
    (re.compile(r"答案[：:]\s*([A-F])", re.IGNORECASE), 1),
    # "正确选项是 X" / "正确的是 X"
    (re.compile(r"正确(?:选项)?(?:是|为)?\s*([A-F])", re.IGNORECASE), 1),
    # "选 X" / "选择 X"
    (re.compile(r"[选選擇]\s*([A-F])", re.IGNORECASE), 1),
    # "选项 X" / "选项X"
    (re.compile(r"选项\s*([A-F])", re.IGNORECASE), 1),
    # "X是正确的" / "X是对的"
    (re.compile(r"([A-F])\s*(?:是)?正确", re.IGNORECASE), 1),
    # 最后一行单独的字母
    (re.compile(r"\n\s*([A-F])\s*$"), 1),
    # 文本末尾单独的字母（兜底）
    (re.compile(r"(?:^|\s)([A-F])(?:\s|$|\.|。)", re.IGNORECASE), 1),
]


def extract_mc_answer(
    text: str,
    valid_options: Optional[List[str]] = None,
) -> Tuple[Optional[str], Optional[int], Optional[str]]:
    """
    从模型输出中提取多选题答案。

    Args:
        text: 模型生成文本
        valid_options: 有效选项列表，如 ["A","B","C","D"]

    Returns:
        (answer_letter, pattern_index, matched_text)
        answer_letter: 提取的选项字母，None 表示失败
        pattern_index: 匹配的模式索引
        matched_text: 匹配的原始文本片段
    """
    if not valid_options:
        valid_options = ["A", "B", "C", "D"]

    valid_set = set(o.upper() for o in valid_options)

    for idx, (pattern, group) in enumerate(MC_PATTERNS):
        match = pattern.search(text)
        if match:
            letter = match.group(group).upper()
            if letter in valid_set:
                return letter, idx, match.group(0)

    # 最后兜底：找文本中最后一个出现的有效字母
    for ch in reversed(text.upper()):
        if ch in valid_set:
            return ch, -1, ch

    return None, -1, None


def extract_mc_answer_with_confidence(
    text: str,
    result: GenerationResult,
    valid_options: Optional[List[str]] = None,
) -> Dict:
    """
    提取多选答案并关联 log-probability（用于 ACS 方法）。

    Returns:
        {
            "answer": str | None,
            "confidence": float,    # log-probability
            "probability": float,   # exp(logprob)
            "match_text": str,
            "position": int,        # 答案在 token 序列中的位置
        }
    """
    answer, pat_idx, match_text = extract_mc_answer(text, valid_options)

    confidence = float("-inf")
    probability = 0.0
    position = -1

    if answer and result.tokens_info:
        # 在 token 序列中找对应答案字母的 logprob
        answer_token_text = answer
        for i, tinfo in enumerate(result.tokens_info):
            token_text = (
                tinfo.text.strip() if tinfo.text
                else ""
            )
            if answer_token_text in token_text.upper():
                confidence = tinfo.logprob
                probability = __import__("math").exp(confidence)
                position = i
                break

        # 如果没找到精确匹配，用最后一个 token 的 logprob
        if position == -1 and result.tokens_info:
            confidence = result.tokens_info[-1].logprob
            probability = __import__("math").exp(confidence)

    return {
        "answer": answer,
        "confidence": confidence,
        "probability": probability,
        "match_text": match_text,
        "position": position,
    }


def extract_numerical_answer(text: str) -> Optional[str]:
    """
    从 GSM8K 格式的输出中提取最终数值。

    支持的格式：
    - "#### 42"
    - "最终答案是 42"
    - "答案是 42"
    - 末尾的数字
    """
    if not text:
        return None

    # 尝试匹配 #### N 格式
    match = re.search(r"####\s*(.+)", text)
    if match:
        return match.group(1).strip()

    # 尝试匹配 "最终答案是 N" / "答案是 N"
    patterns = [
        r"最终答案[是为]*\s*(\d+(?:\.\d+)?)",
        r"答案[是为]*\s*(\d+(?:\.\d+)?)",
        r"结果是\s*(\d+(?:\.\d+)?)",
    ]
    for pat in patterns:
        match = re.search(pat, text)
        if match:
            return match.group(1).strip()

    # 返回末尾数字
    numbers = re.findall(r"\d+(?:\.\d+)?", text)
    if numbers:
        return numbers[-1]

    return None


def extract_answer(
    text: str,
    task_type: str = "multiple_choice",
    valid_options: Optional[List[str]] = None,
) -> Optional[str]:
    """
    统一答案提取接口。

    Args:
        text: 模型生成文本
        task_type: "multiple_choice" | "generation"
        valid_options: 多选题有效选项

    Returns:
        提取的答案字符串
    """
    if task_type == "multiple_choice":
        answer, _, _ = extract_mc_answer(text, valid_options)
        return answer
    elif task_type == "generation":
        return extract_numerical_answer(text)
    else:
        raise ValueError(f"Unknown task_type: {task_type}")


def batch_extract_answers(
    texts: List[str],
    task_type: str = "multiple_choice",
    valid_options: Optional[List[str]] = None,
) -> List[Optional[str]]:
    """批量提取答案"""
    return [
        extract_answer(t, task_type, valid_options)
        for t in texts
    ]
