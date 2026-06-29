"""
CMMLU 数据集加载器
HuggingFace: haonan-li/cmmlu
test 集约 11,528 道，覆盖 60+ 学科
按学科分层抽样 20% 验证集 / 80% 测试集
"""

import logging
from typing import List, Dict, Optional, Tuple

from .preprocess import (
    load_dataset_safe,
    extract_options,
    format_mc_question,
    stratified_split,
)

logger = logging.getLogger(__name__)

# CMMLU 所有学科子集（基于 haonan-li/cmmlu）
CMMLU_SUBJECTS = [
    "agronomy", "anatomy", "ancient_chinese", "arts", "astronomy",
    "business_ethics", "chinese_civil_service_exam", "chinese_driving_rule",
    "chinese_food_culture", "chinese_foreign_policy",
    "chinese_history", "chinese_literature",
    "chinese_teacher_qualification", "clinical_knowledge",
    "college_actuarial_science", "college_education",
    "college_engineering_hydrology", "college_law",
    "college_mathematics", "college_medical_statistics",
    "college_medicine", "computer_science", "computer_security",
    "conceptual_physics", "construction_project_management",
    "economics", "education", "electrical_engineering",
    "elementary_chinese", "elementary_commonsense",
    "elementary_information_and_technology", "elementary_mathematics",
    "ethnology", "food_science", "genetics", "global_facts",
    "high_school_biology", "high_school_chemistry",
    "high_school_geography", "high_school_mathematics",
    "high_school_physics", "high_school_politics",
    "human_sexuality", "international_law", "journalism",
    "jurisprudence", "legal_and_moral_basis", "logical",
    "machine_learning", "management", "marketing",
    "marxist_theory", "modern_chinese", "nutrition",
    "philosophy", "professional_accounting",
    "professional_law", "professional_medicine",
    "professional_psychology", "public_relations",
    "security_study", "sociology", "sports_science",
    "traditional_chinese_medicine", "virology",
    "world_history", "world_religions",
]


class CMMLULoader:
    """CMMLU 数据集加载器，支持分层抽样"""

    def __init__(
        self,
        cache_dir: Optional[str] = None,
        subjects: Optional[List[str]] = None,
        val_ratio: float = 0.2,
        seed: int = 42,
    ):
        self.cache_dir = cache_dir
        self.subjects = subjects or CMMLU_SUBJECTS
        self.val_ratio = val_ratio
        self.seed = seed

        self.train_data: List[Dict] = []
        self.val_data: List[Dict] = []
        self.all_data: List[Dict] = []

    def load(self) -> "CMMLULoader":
        """加载所有学科数据并分层划分"""
        all_items = []

        for subject in self.subjects:
            try:
                items = load_dataset_safe(
                    hf_path="haonan-li/cmmlu",
                    subset=subject,
                    split="test",
                    cache_dir=self.cache_dir,
                )
                # 添加学科标签
                for item in items:
                    item["subject"] = subject
                all_items.extend(items)
                logger.debug(
                    f"Loaded CMMLU subject '{subject}': {len(items)} items"
                )
            except Exception as e:
                logger.warning(
                    f"Failed to load CMMLU subject '{subject}': {e}"
                )
                continue

        logger.info(
            f"CMMLU total loaded: {len(all_items)} items "
            f"across {len(self.subjects)} subjects"
        )

        self.all_data = all_items
        self.train_data, self.val_data = stratified_split(
            all_items,
            val_ratio=self.val_ratio,
            group_key="subject",
            seed=self.seed,
        )

        logger.info(
            f"CMMLU split: train={len(self.train_data)}, "
            f"val={len(self.val_data)}"
        )
        return self

    def get_prompts(
        self,
        data: Optional[List[Dict]] = None,
        template: Optional[str] = None,
    ) -> List[Dict]:
        """
        将数据转换为统一的 prompt 格式。

        Returns:
            list of {"prompt": str, "answer": str, "options": dict, "subject": str, ...}
        """
        if data is None:
            data = self.train_data

        formatted = []
        for item in data:
            options = extract_options(item)
            prompt = format_mc_question(item["question"], options, template)

            formatted.append({
                "prompt": prompt,
                "answer": str(item.get("answer", "")).strip().upper(),
                "options": options,
                "subject": item.get("subject", "unknown"),
                "question": item["question"],
                "raw": item,
            })

        return formatted


def load_cmmlu(
    cache_dir: Optional[str] = None,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> CMMLULoader:
    """
    便捷函数：加载 CMMLU 并返回已划分的 Loader。

    Usage:
        loader = load_cmmlu()
        train_prompts = loader.get_prompts(loader.train_data)
        val_prompts = loader.get_prompts(loader.val_data)
    """
    return CMMLULoader(
        cache_dir=cache_dir,
        val_ratio=val_ratio,
        seed=seed,
    ).load()
