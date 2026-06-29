"""
AdaThink 统一配置模块
所有超参数、模型路径、数据集参数集中管理
"""

import os
from dataclasses import dataclass, field
from typing import List, Dict, Optional


@dataclass
class ModelConfig:
    """单个模型的配置"""
    name: str                          # 模型显示名称
    hf_path: str                       # HuggingFace 路径
    max_model_len: int = 8192          # vLLM 最大上下文长度
    dtype: str = "bfloat16"            # 推理精度


@dataclass
class DatasetConfig:
    """单个数据集的配置"""
    name: str                          # 数据集名称
    hf_path: str                       # HuggingFace 路径
    hf_subset: Optional[str] = None    # 子集（如 cmmlu 的学科）
    hf_split: str = "test"            # split 名
    task_type: str = "multiple_choice" # multiple_choice / generation
    few_shot_count: int = 0            # few-shot 示例数


@dataclass
class TESConfig:
    """Token-level Entropy Stopping 超参数"""
    window_size: int = 5               # 连续低熵窗口 k
    min_tokens: int = 10               # 最小生成token数
    tau_candidates: List[float] = field(
        default_factory=lambda: [0.3, 0.5, 0.7, 1.0, 1.5]
    )


@dataclass
class ACSConfig:
    """Answer Confidence Stopping 超参数"""
    tau_high: float = 0.95             # 高置信度阈值
    tau_low: float = 0.5               # 低置信度阈值（触发深入推理）
    max_tokens_think: int = 512        # 思考过程最大token
    max_tokens_answer: int = 256       # 答案生成最大token
    deep_reasoning_prompt: str = "让我们一步步思考。"


@dataclass
class SCESConfig:
    """Self-Consistency Early Stopping 超参数"""
    n_candidates: int = 3              # 前几轮检查一致性
    temperature: float = 0.7           # 多样性采样温度
    max_samples: int = 10              # 最大采样轮数


@dataclass
class Config:
    """全局配置"""
    # ========== 项目路径 ==========
    project_root: str = os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
    output_dir: str = ""               # 实验输出目录（__post_init__ 设置）
    cache_dir: str = ""                # HF 缓存目录

    # ========== 模型列表 ==========
    models: List[ModelConfig] = field(default_factory=lambda: [
        ModelConfig(
            name="Qwen2.5-7B-Instruct",
            hf_path="Qwen/Qwen2.5-7B-Instruct",
        ),
        ModelConfig(
            name="Llama-3.1-8B-Instruct",
            hf_path="meta-llama/Llama-3.1-8B-Instruct",
        ),
        ModelConfig(
            name="GLM-4-9B-Chat",
            hf_path="THUDM/glm-4-9b-chat",
        ),
    ])

    # ========== 路由模型（FrugalGPT） ==========
    simple_model: ModelConfig = field(default_factory=lambda: ModelConfig(
        name="Qwen2.5-1.5B-Instruct",
        hf_path="Qwen/Qwen2.5-1.5B-Instruct",
    ))

    # ========== 数据集列表 ==========
    datasets: List[DatasetConfig] = field(default_factory=lambda: [
        DatasetConfig(
            name="CMMLU",
            hf_path="haonan-li/cmmlu",
            hf_split="test",
            task_type="multiple_choice",
        ),
        DatasetConfig(
            name="CEval",
            hf_path="ceval/ceval-exam",
            hf_split="val",
            task_type="multiple_choice",
        ),
        DatasetConfig(
            name="GSM8K-Zh",
            hf_path="meta-llama/Meta-Llama-3.1-8B-Instruct",  # 待替换为真实路径
            hf_split="test",
            task_type="generation",
        ),
    ])

    # ========== 方法配置 ==========
    tes: TESConfig = field(default_factory=TESConfig)
    acs: ACSConfig = field(default_factory=ACSConfig)
    sces: SCESConfig = field(default_factory=SCESConfig)

    # ========== 基线配置 ==========
    greedy_max_tokens: int = 2048
    fixed_budgets: List[int] = field(
        default_factory=lambda: [256, 512, 1024]
    )

    # ========== vLLM 通用配置 ==========
    vllm_gpu_memory_utilization: float = 0.90
    vllm_tensor_parallel_size: int = 1
    vllm_max_num_seqs: int = 16      # 批处理并发数

    # ========== 实验配置 ==========
    validation_split_ratio: float = 0.2  # CMMLU 验证集比例
    random_seed: int = 42
    difficulty_bins: int = 3             # Easy/Medium/Hard 三分类
    error_case_count: int = 20           # 错误案例分析数量
    num_experiment_repeats: int = 1      # 实验重复次数

    # ========== 输出格式化 ==========
    mc_prompt_template: str = (
        "问题：{question}\n"
        "选项：{options}\n"
        "请直接输出正确选项的字母。"
    )
    cot_prompt_template: str = (
        "问题：{question}\n"
        "选项：{options}\n"
        "请一步步思考，最后给出正确选项的字母。"
    )
    acs_prompt_template: str = (
        "问题：{question}\n"
        "选项：{options}\n"
        "请先分析问题，然后以"答案是 X"的格式给出最终答案。"
    )

    def __post_init__(self):
        if not self.output_dir:
            self.output_dir = os.path.join(self.project_root, "outputs")
        if not self.cache_dir:
            self.cache_dir = os.path.join(
                self.project_root, ".cache", "huggingface"
            )
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.cache_dir, exist_ok=True)

    def get_model_by_name(self, name: str) -> ModelConfig:
        for m in self.models:
            if m.name == name:
                return m
        raise ValueError(f"Unknown model: {name}")

    def get_dataset_by_name(self, name: str) -> DatasetConfig:
        for d in self.datasets:
            if d.name == name:
                return d
        raise ValueError(f"Unknown dataset: {name}")
