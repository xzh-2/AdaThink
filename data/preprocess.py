"""
数据预处理公共工具
统一格式化、选项提取、数据集安全加载、分层采样
"""

import random
from typing import List, Dict, Tuple, Optional, Any
from collections import defaultdict


def format_mc_question(
    question: str,
    options: Dict[str, str],
    template: str = None,
) -> str:
    """
    将多选题目格式化为统一 prompt。

    Args:
        question: 问题文本
        options: {"A": "选项A内容", "B": "选项B内容", ...}
        template: 自定义模板，None 则使用默认

    Returns:
        格式化后的完整 prompt 字符串
    """
    if template is None:
        template = (
            "问题：{question}\n"
            "选项：{options}\n"
            "请直接输出正确选项的字母。"
        )

    # 构建选项字符串 "A. xxx B. yyy C. zzz D. www"
    option_parts = []
    for key in sorted(options.keys()):
        option_parts.append(f"{key}. {options[key]}")
    options_str = " ".join(option_parts)

    return template.format(question=question, options=options_str)


def extract_options(data_item: Dict[str, Any]) -> Dict[str, str]:
    """
    从原始数据项中提取选项字典。

    支持多种字段命名：
    - "A"/"B"/"C"/"D" 直接在顶层
    - "choices" 字段是 list[str]
    - "options" 字段是 dict 或 list

    Returns:
        {"A": "...", "B": "...", ...}
    """
    option_keys = ["A", "B", "C", "D", "E", "F"]

    # 情况1：键直接在顶层
    if all(k in data_item for k in option_keys[:2]):
        opts = {}
        for k in option_keys:
            if k in data_item and data_item[k]:
                opts[k] = str(data_item[k])
        return opts

    # 情况2：choices 是 list
    if "choices" in data_item:
        choices = data_item["choices"]
        if isinstance(choices, list):
            return {
                option_keys[i]: str(choices[i])
                for i in range(len(choices))
                if i < len(option_keys)
            }
        elif isinstance(choices, dict):
            return {str(k): str(v) for k, v in choices.items()}

    # 情况3：options 是 dict 或 list
    if "options" in data_item:
        opts = data_item["options"]
        if isinstance(opts, list):
            return {
                option_keys[i]: str(opts[i])
                for i in range(len(opts))
                if i < len(option_keys)
            }
        elif isinstance(opts, dict):
            return {str(k): str(v) for k, v in opts.items()}

    # 最后尝试：从 top-level 找所有大写字母键
    opts = {}
    for k in option_keys:
        if k in data_item and data_item[k] is not None:
            opts[k] = str(data_item[k])
    if opts:
        return opts

    raise ValueError(
        f"无法从数据项中提取选项。可用字段: {list(data_item.keys())}"
    )


def load_dataset_safe(
    hf_path: str,
    subset: Optional[str] = None,
    split: str = "test",
    cache_dir: Optional[str] = None,
    max_samples: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    安全加载 HuggingFace 数据集，返回 list[dict]。

    Args:
        hf_path: HuggingFace 数据集路径
        subset: 子集名称（如 CMMLU 的学科）
        split: 数据分割
        cache_dir: 缓存路径
        max_samples: 最大样本数（调试用），None=全部

    Returns:
        list of dict
    """
    from datasets import load_dataset

    dataset = load_dataset(
        hf_path,
        subset,
        split=split,
        cache_dir=cache_dir,
        trust_remote_code=True,
    )

    if max_samples is not None and max_samples > 0:
        dataset = dataset.select(range(min(max_samples, len(dataset))))

    return [dict(item) for item in dataset]


def stratified_split(
    data: List[Dict[str, Any]],
    val_ratio: float,
    group_key: str,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    按 group_key 分层抽样划分训练/验证集。

    Args:
        data: 数据列表
        val_ratio: 验证集比例
        group_key: 分层键（如 "subject"）
        seed: 随机种子

    Returns:
        (train_data, val_data)
    """
    random.seed(seed)

    groups = defaultdict(list)
    for item in data:
        key = item.get(group_key, "unknown")
        groups[key].append(item)

    train_data, val_data = [], []
    for key, items in groups.items():
        random.shuffle(items)
        split_idx = max(1, int(len(items) * (1 - val_ratio)))
        train_data.extend(items[:split_idx])
        val_data.extend(items[split_idx:])

    return train_data, val_data
