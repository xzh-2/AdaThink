"""
CEval 数据集加载器
HuggingFace: ceval/ceval-exam
val 集约 13,948 道，覆盖 50+ 学科
用于主实验和跨数据集泛化验证
"""

import logging
from typing import List, Dict, Optional

from .preprocess import (
    load_dataset_safe,
    extract_options,
    format_mc_question,
)

logger = logging.getLogger(__name__)


class CEvalLoader:
    """CEval 数据集加载器"""

    def __init__(
        self,
        cache_dir: Optional[str] = None,
    ):
        self.cache_dir = cache_dir
        self.data: List[Dict] = []

    def load(self) -> "CEvalLoader":
        """加载 CEval val 集"""
        items = load_dataset_safe(
            hf_path="ceval/ceval-exam",
            split="val",
            cache_dir=self.cache_dir,
        )

        logger.info(f"CEval loaded: {len(items)} items")
        self.data = items
        return self

    def get_prompts(
        self,
        template: Optional[str] = None,
    ) -> List[Dict]:
        """
        将 CEval 数据转换为统一 prompt 格式。

        注意：CEval 原始数据中 answer 字段可能是 'A'、数字索引等，
        这里统一处理为选项字母。
        """
        formatted = []
        for item in self.data:
            options = extract_options(item)

            # 确定学科标签
            subject = item.get("subject", "unknown")

            prompt = format_mc_question(
                item["question"], options, template
            )

            # 统一答案格式
            raw_answer = item.get("answer", "")
            if isinstance(raw_answer, int):
                # 数字索引转字母
                option_keys = sorted(options.keys())
                if 0 <= raw_answer < len(option_keys):
                    answer = option_keys[raw_answer]
                else:
                    answer = str(raw_answer)
            elif isinstance(raw_answer, str) and raw_answer.isdigit():
                idx = int(raw_answer)
                option_keys = sorted(options.keys())
                if 0 <= idx < len(option_keys):
                    answer = option_keys[idx]
                else:
                    answer = raw_answer
            else:
                answer = str(raw_answer).strip().upper()

            formatted.append({
                "prompt": prompt,
                "answer": answer,
                "options": options,
                "subject": subject,
                "question": item["question"],
                "raw": item,
            })

        return formatted


def load_ceval(
    cache_dir: Optional[str] = None,
) -> CEvalLoader:
    """
    便捷函数：加载 CEval。

    Usage:
        loader = load_ceval()
        prompts = loader.get_prompts()
    """
    return CEvalLoader(cache_dir=cache_dir).load()
