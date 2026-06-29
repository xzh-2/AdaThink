"""
实验指标计算模块

记录每项实验的：
- Accuracy（准确率）
- Avg Output Tokens（平均输出 token 数）
- Token Reduction Ratio（相对于 Greedy baseline 的节省比例）
- Latency (ms)
- Calibration Error（ECE: Expected Calibration Error）
- Difficulty 分层统计（Easy / Medium / Hard）
"""

import math
import logging
from typing import List, Dict, Optional, Any
from collections import defaultdict
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class ExperimentMetrics:
    """单组实验的完整指标"""
    # 基础信息
    model_name: str = ""
    dataset_name: str = ""
    method_name: str = ""

    # 准确率
    accuracy: float = 0.0
    num_correct: int = 0
    num_total: int = 0

    # Token 统计
    avg_output_tokens: float = 0.0
    total_output_tokens: int = 0
    min_tokens: int = 0
    max_tokens: int = 0

    # 节省率（相对于 Greedy baseline）
    token_reduction_ratio: float = 0.0
    baseline_avg_tokens: float = 0.0

    # 延迟
    avg_latency_ms: float = 0.0
    total_latency_ms: float = 0.0

    # 校准误差（ECE）
    ece: float = 0.0

    # 难度分层指标
    difficulty_metrics: Dict[str, Dict] = field(default_factory=dict)

    # 详细结果（用于错误分析）
    per_sample_results: List[Dict] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "model": self.model_name,
            "dataset": self.dataset_name,
            "method": self.method_name,
            "accuracy": self.accuracy,
            "num_correct": self.num_correct,
            "num_total": self.num_total,
            "avg_output_tokens": self.avg_output_tokens,
            "token_reduction_ratio": self.token_reduction_ratio,
            "avg_latency_ms": self.avg_latency_ms,
            "ece": self.ece,
            "difficulty_metrics": self.difficulty_metrics,
        }


def compute_accuracy(
    predictions: List[Optional[str]],
    ground_truth: List[str],
) -> Tuple[float, int, int]:
    """计算准确率"""
    correct = sum(
        1 for p, g in zip(predictions, ground_truth)
        if p is not None and p.strip().upper() == g.strip().upper()
    )
    total = len(ground_truth)
    return correct / total if total > 0 else 0.0, correct, total


def compute_calibration_error(
    confidences: List[float],
    predictions: List[Optional[str]],
    ground_truth: List[str],
    n_bins: int = 10,
) -> float:
    """
    计算 Expected Calibration Error (ECE)。

    将置信度分为 n_bins 个区间，计算每个区间内
    平均置信度与准确率的差距的加权平均。

    Args:
        confidences: 每个样本的预测置信度（需对齐 predictions）
        predictions: 预测结果
        ground_truth: 真实标签
        n_bins: 分箱数量
    """
    if not confidences or len(confidences) == 0:
        return 0.0

    is_correct = [
        1 if p is not None and p.strip().upper() == g.strip().upper()
        else 0
        for p, g in zip(predictions, ground_truth)
    ]

    bin_size = 1.0 / n_bins
    ece = 0.0

    for i in range(n_bins):
        lower = i * bin_size
        upper = (i + 1) * bin_size

        bin_indices = [
            j for j, c in enumerate(confidences)
            if lower <= c < upper
        ]

        if not bin_indices:
            continue

        bin_conf = sum(confidences[j] for j in bin_indices) / len(bin_indices)
        bin_acc = sum(is_correct[j] for j in bin_indices) / len(bin_indices)
        ece += (len(bin_indices) / len(confidences)) * abs(bin_acc - bin_conf)

    return ece


def compute_token_stats(
    token_counts: List[int],
    baseline_tokens: Optional[float] = None,
) -> Dict:
    """计算 token 统计信息"""
    if not token_counts:
        return {
            "avg_tokens": 0.0,
            "total_tokens": 0,
            "min_tokens": 0,
            "max_tokens": 0,
            "reduction_ratio": 0.0,
        }

    avg = sum(token_counts) / len(token_counts)
    total = sum(token_counts)

    reduction = 0.0
    if baseline_tokens and baseline_tokens > 0:
        reduction = (baseline_tokens - avg) / baseline_tokens

    return {
        "avg_tokens": avg,
        "total_tokens": total,
        "min_tokens": min(token_counts),
        "max_tokens": max(token_counts),
        "reduction_ratio": reduction,
    }


def assign_difficulty(
    confidences: List[float],
    n_bins: int = 3,
) -> Tuple[List[str], List[float]]:
    """
    基于置信度（= 1 - 难度）将样本分为 Easy / Medium / Hard 三等。

    Args:
        confidences: 模型对每个样本答案的 P(answer)
        n_bins: 分档数（默认 3）

    Returns:
        (labels, thresholds)
        labels: ["Easy", "Medium", "Hard", ...]
        thresholds: 分档的置信度阈值
    """
    if not confidences:
        return [], []

    sorted_conf = sorted(confidences)
    n = len(sorted_conf)
    thresholds = []

    for i in range(1, n_bins):
        idx = i * n // n_bins
        thresholds.append(sorted_conf[idx])

    labels = []
    for c in confidences:
        assigned = False
        for i, t in enumerate(thresholds):
            if c <= t:
                labels.append(["Hard", "Medium", "Easy"][i])
                assigned = True
                break
        if not assigned:
            labels.append("Easy")

    return labels, thresholds


def compute_difficulty_metrics(
    predictions: List[Optional[str]],
    ground_truth: List[str],
    token_counts: List[int],
    confidences: List[float],
    n_bins: int = 3,
) -> Dict[str, Dict]:
    """
    按难度分层计算指标。

    Returns:
        {
            "Easy": {"accuracy": ..., "avg_tokens": ..., "count": ...},
            "Medium": {...},
            "Hard": {...},
        }
    """
    labels, thresholds = assign_difficulty(confidences, n_bins)

    difficulty_order = ["Easy", "Medium", "Hard"]
    bins = defaultdict(lambda: {
        "correct": 0,
        "count": 0,
        "total_tokens": 0,
    })

    for i, label in enumerate(labels):
        bins[label]["count"] += 1
        bins[label]["total_tokens"] += (
            token_counts[i] if i < len(token_counts) else 0
        )

        p = predictions[i] if i < len(predictions) else None
        g = ground_truth[i] if i < len(ground_truth) else ""
        if p is not None and p.strip().upper() == g.strip().upper():
            bins[label]["correct"] += 1

    results = {}
    for level in difficulty_order:
        if bins[level]["count"] > 0:
            results[level] = {
                "accuracy": (
                    bins[level]["correct"] / bins[level]["count"]
                ),
                "avg_tokens": (
                    bins[level]["total_tokens"]
                    / bins[level]["count"]
                ),
                "count": bins[level]["count"],
            }

    return results


def aggregate_metrics(
    results: List[Dict],
    model_name: str,
    dataset_name: str,
    method_name: str,
    baseline_avg_tokens: float = 0.0,
) -> ExperimentMetrics:
    """
    从逐样本结果列表聚合为 ExperimentMetrics。

    Args:
        results: list of per-sample dicts with keys:
            {"answer", "is_correct", "num_tokens", "latency_ms",
             "confidence", "difficulty"}

    Returns:
        ExperimentMetrics
    """
    answers = [r.get("answer") for r in results]
    corrects = [r.get("correct_answer") or r.get("correct_answer", "") for r in results]
    is_correct_list = [r.get("is_correct", False) for r in results]
    tokens = [r.get("num_tokens", 0) for r in results]
    latencies = [r.get("latency_ms", 0.0) for r in results]
    confidences = [
        r.get("confidence", 0.0) or r.get("probability", 0.0)
        for r in results
    ]

    acc, num_correct, num_total = compute_accuracy(answers, corrects)
    token_stats = compute_token_stats(tokens, baseline_avg_tokens)
    avg_latency = (sum(latencies) / len(latencies)
                   if latencies else 0.0)
    ece = compute_calibration_error(confidences, answers, corrects)

    diff_metrics = {}
    if confidences:
        diff_metrics = compute_difficulty_metrics(
            answers, corrects, tokens, confidences
        )

    return ExperimentMetrics(
        model_name=model_name,
        dataset_name=dataset_name,
        method_name=method_name,
        accuracy=acc,
        num_correct=num_correct,
        num_total=num_total,
        avg_output_tokens=token_stats["avg_tokens"],
        total_output_tokens=token_stats["total_tokens"],
        min_tokens=token_stats["min_tokens"],
        max_tokens=token_stats["max_tokens"],
        token_reduction_ratio=token_stats["reduction_ratio"],
        baseline_avg_tokens=baseline_avg_tokens,
        avg_latency_ms=avg_latency,
        total_latency_ms=sum(latencies),
        ece=ece,
        difficulty_metrics=diff_metrics,
        per_sample_results=results,
    )
