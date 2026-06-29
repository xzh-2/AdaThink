"""
GSM8K-Zh 数据集加载器
中文数学应用题，用于生成式任务验证
约 1,319 道数学推理题

GSM8K 原版格式：
- question: 数学问题
- answer: 包含逐步推理和最终答案（如 "#### 42"）

中文版本适配处理。
"""

import re
import logging
from typing import List, Dict, Optional

from datasets import load_dataset

logger = logging.getLogger(__name__)

# 尝试的中文 GSM8K 数据集路径列表
GSM8K_ZH_CANDIDATES = [
    "Caskets/gsm8k-zh",
    "hongzimao/gsm8k-chinese",
    "meta-math/GSM8K_zh",
]

# 如果以上都不可用，用英文 GSM8K 作降级方案
GSM8K_FALLBACK = "openai/gsm8k"


class GSM8KZhLoader:
    """GSM8K 中文数据集加载器"""

    def __init__(
        self,
        cache_dir: Optional[str] = None,
        hf_path: Optional[str] = None,
    ):
        self.cache_dir = cache_dir
        self.hf_path = hf_path
        self.data: List[Dict] = []

    def load(self) -> "GSM8KZhLoader":
        """自动尝试中文版本，fallback 到英文"""
        paths_to_try = (
            [self.hf_path] if self.hf_path
            else GSM8K_ZH_CANDIDATES
        )

        loaded = False
        for path in paths_to_try:
            try:
                items = self._load_from_hf(path, split="test")
                self.data = items
                loaded = True
                logger.info(
                    f"GSM8K-Zh loaded from '{path}': {len(items)} items"
                )
                break
            except Exception as e:
                logger.warning(
                    f"Failed to load GSM8K-Zh from '{path}': {e}"
                )

        if not loaded:
            logger.warning(
                f"All Chinese GSM8K sources failed, "
                f"falling back to English GSM8K: {GSM8K_FALLBACK}"
            )
            self.data = self._load_from_hf(GSM8K_FALLBACK, split="test")

        return self

    def _load_from_hf(
        self, path: str, split: str = "test"
    ) -> List[Dict]:
        """从 HuggingFace 加载并标准化"""
        dataset = load_dataset(
            path,
            split=split,
            cache_dir=self.cache_dir,
            trust_remote_code=True,
        )
        items = []
        for entry in dataset:
            entry_dict = dict(entry)
            entry_dict["final_answer"] = self._extract_final_answer(
                entry_dict.get("answer", "")
            )
            items.append(entry_dict)
        return items

    @staticmethod
    def _extract_final_answer(answer_text: str) -> str:
        """
        从 GSM8K 格式的答案中提取最终数值。
        格式: "... 推理过程 ... #### 42"
        """
        if not answer_text:
            return ""

        # 匹配 #### N 格式
        match = re.search(r"####\s*(.+)", answer_text)
        if match:
            return match.group(1).strip()

        # 匹配末尾数字
        numbers = re.findall(r"\d+(?:\.\d+)?", answer_text)
        if numbers:
            return numbers[-1]

        return answer_text.strip()

    def get_prompts(self) -> List[Dict]:
        """
        返回标准化的 prompt 列表。

        Returns:
            list of {"prompt": str, "answer": str, "final_answer": str}
        """
        formatted = []
        for item in self.data:
            question = item.get("question", "")
            prompt = (
                f"问题：{question}\n"
                f"请逐步推理并给出最终答案。"
            )

            formatted.append({
                "prompt": prompt,
                "question": question,
                "answer": item.get("answer", ""),
                "final_answer": item.get("final_answer", ""),
                "raw": item,
            })

        return formatted


def load_gsm8k_zh(
    cache_dir: Optional[str] = None,
    hf_path: Optional[str] = None,
) -> GSM8KZhLoader:
    """
    便捷函数：加载 GSM8K-Zh。

    Usage:
        loader = load_gsm8k_zh()
        prompts = loader.get_prompts()
    """
    return GSM8KZhLoader(
        cache_dir=cache_dir,
        hf_path=hf_path,
    ).load()
