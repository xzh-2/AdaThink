"""
实验分析与可视化模块

支持：
1. 难度分层分析图（Easy/Medium/Hard token savings）
2. 阈值敏感度热力图（TES τ grid search）
3. 跨模型一致性验证
4. 错误案例分析（Top-20 greedy 对但 adaptive 错）
"""

import os
import json
import logging
from typing import List, Dict, Optional, Tuple
from collections import defaultdict

logger = logging.getLogger(__name__)

# 全局控制是否画图（无 GUI 环境可设为 False）
ENABLE_PLOTTING = True
try:
    import matplotlib
    matplotlib.use("Agg")  # 非交互式后端
    import matplotlib.pyplot as plt
    import numpy as np
except ImportError:
    ENABLE_PLOTTING = False
    logger.warning(
        "matplotlib not available, plotting disabled. "
        "Install with: pip install matplotlib"
    )


def plot_difficulty_analysis(
    all_metrics: List[Dict],
    output_path: str,
    title: str = "Difficulty-Level Analysis",
):
    """
    难度分层分析图：Easy / Medium / Hard 三组分别的 accuracy 和 token savings。

    Args:
        all_metrics: list of ExperimentMetrics dicts（需含 difficulty_metrics）
        output_path: 图片保存路径
        title: 图表标题
    """
    if not ENABLE_PLOTTING:
        logger.warning("Plotting disabled, skipping difficulty_analysis")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 收集数据
    methods = []
    easy_acc, med_acc, hard_acc = [], [], []
    easy_tok, med_tok, hard_tok = [], [], []

    for m in all_metrics:
        dm = m.get("difficulty_metrics", {})
        if not dm:
            continue

        methods.append(m.get("method", "unknown"))
        easy_acc.append(dm.get("Easy", {}).get("accuracy", 0))
        med_acc.append(dm.get("Medium", {}).get("accuracy", 0))
        hard_acc.append(dm.get("Hard", {}).get("accuracy", 0))
        easy_tok.append(dm.get("Easy", {}).get("avg_tokens", 0))
        med_tok.append(dm.get("Medium", {}).get("avg_tokens", 0))
        hard_tok.append(dm.get("Hard", {}).get("avg_tokens", 0))

    if not methods:
        logger.warning("No difficulty metrics to plot")
        plt.close(fig)
        return

    x = np.arange(len(methods))
    width = 0.25

    # 子图1：Accuracy by difficulty
    ax1 = axes[0]
    ax1.bar(x - width, easy_acc, width, label="Easy", color="#2ecc71")
    ax1.bar(x, med_acc, width, label="Medium", color="#f39c12")
    ax1.bar(x + width, hard_acc, width, label="Hard", color="#e74c3c")
    ax1.set_xlabel("Method")
    ax1.set_ylabel("Accuracy")
    ax1.set_title("Accuracy by Difficulty")
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods, rotation=45, ha="right")
    ax1.legend()
    ax1.set_ylim(0, 1.0)
    ax1.grid(axis="y", alpha=0.3)

    # 子图2：Avg tokens by difficulty
    ax2 = axes[1]
    ax2.bar(x - width, easy_tok, width, label="Easy", color="#2ecc71")
    ax2.bar(x, med_tok, width, label="Medium", color="#f39c12")
    ax2.bar(x + width, hard_tok, width, label="Hard", color="#e74c3c")
    ax2.set_xlabel("Method")
    ax2.set_ylabel("Avg Output Tokens")
    ax2.set_title("Token Usage by Difficulty")
    ax2.set_xticks(x)
    ax2.set_xticklabels(methods, rotation=45, ha="right")
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)

    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Difficulty analysis saved to: {output_path}")


def plot_threshold_heatmap(
    grid_search_results: Dict[float, Dict],
    output_path: str,
    title: str = "TES Threshold Sensitivity",
):
    """
    阈值敏感度热力图：展示不同 τ 值下的 accuracy 和 token reduction。

    Args:
        grid_search_results: {tau: {"accuracy": ..., "token_reduction": ...}, ...}
        output_path: 图片保存路径
    """
    if not ENABLE_PLOTTING:
        logger.warning("Plotting disabled, skipping threshold_heatmap")
        return

    taus = sorted(grid_search_results.keys())
    n = len(taus)
    if n == 0:
        logger.warning("Empty grid search results")
        return

    accuracies = [grid_search_results[t]["accuracy"] for t in taus]
    reductions = [grid_search_results[t]["token_reduction"] for t in taus]
    stopped_ratios = [
        grid_search_results[t].get("stopped_ratio", 0) for t in taus
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 子图1：Accuracy vs τ
    ax1 = axes[0]
    ax1.plot(taus, accuracies, "o-", color="#3498db", linewidth=2, markersize=8)
    ax1.set_xlabel("τ (Entropy Threshold)")
    ax1.set_ylabel("Accuracy")
    ax1.set_title("Accuracy vs τ")
    ax1.grid(alpha=0.3)
    # 标注最优
    best_idx = max(range(len(accuracies)), key=lambda i: accuracies[i])
    ax1.annotate(
        f"Best: τ={taus[best_idx]:.1f}\nAcc={accuracies[best_idx]:.3f}",
        xy=(taus[best_idx], accuracies[best_idx]),
        xytext=(taus[best_idx] + 0.2, accuracies[best_idx] - 0.02),
        arrowprops=dict(arrowstyle="->", color="red"),
        fontsize=9,
    )

    # 子图2：Token Reduction vs τ
    ax2 = axes[1]
    ax2.plot(taus, reductions, "s-", color="#e74c3c", linewidth=2, markersize=8)
    ax2.set_xlabel("τ (Entropy Threshold)")
    ax2.set_ylabel("Token Reduction Ratio")
    ax2.set_title("Token Reduction vs τ")
    ax2.grid(alpha=0.3)

    # 子图3：双 Y 轴对比（Accuracy + Reduction）
    ax3 = axes[2]
    color1 = "#3498db"
    color2 = "#e74c3c"
    line1 = ax3.plot(taus, accuracies, "o-", color=color1, linewidth=2,
                     markersize=8, label="Accuracy")
    ax3.set_xlabel("τ (Entropy Threshold)")
    ax3.set_ylabel("Accuracy", color=color1)
    ax3.tick_params(axis="y", labelcolor=color1)

    ax3b = ax3.twinx()
    line2 = ax3b.plot(taus, reductions, "s-", color=color2, linewidth=2,
                      markersize=8, label="Token Reduction")
    ax3b.set_ylabel("Token Reduction", color=color2)
    ax3b.tick_params(axis="y", labelcolor=color2)

    ax3.set_title("Accuracy vs Reduction Trade-off")
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax3.legend(lines, labels, loc="center right")
    ax3.grid(alpha=0.3)

    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Threshold heatmap saved to: {output_path}")


def plot_cross_model_comparison(
    all_metrics: List[Dict],
    output_path: str,
    metric_key: str = "accuracy",
    title: str = "Cross-Model Comparison",
):
    """
    跨模型一致性对比：不同模型在同一方法/数据集下的表现。

    横向排列（3 模型 × 方法 的 grid）。

    Args:
        all_metrics: list of ExperimentMetrics dicts
        output_path: 图片保存路径
        metric_key: 要对比的指标 ("accuracy", "token_reduction_ratio", "avg_output_tokens")
    """
    if not ENABLE_PLOTTING:
        logger.warning("Plotting disabled, skipping cross_model_comparison")
        return

    # 按模型分组
    models = sorted(set(m.get("model", "") for m in all_metrics))
    datasets = sorted(set(m.get("dataset", "") for m in all_metrics))

    if not models or not datasets:
        logger.warning("Insufficient data for cross-model comparison")
        return

    n_datasets = len(datasets)
    fig, axes = plt.subplots(
        1, n_datasets, figsize=(6 * n_datasets, 5)
    )
    if n_datasets == 1:
        axes = [axes]

    for di, dataset in enumerate(datasets):
        ax = axes[di]
        dataset_metrics = [
            m for m in all_metrics if m.get("dataset") == dataset
        ]

        # 收集数据
        method_names = sorted(set(
            m.get("method", "") for m in dataset_metrics
        ))

        x = np.arange(len(method_names))
        width = 0.8 / len(models)

        for mi, model in enumerate(models):
            values = []
            for method in method_names:
                found = [
                    m for m in dataset_metrics
                    if m.get("model") == model
                    and m.get("method") == method
                ]
                v = found[0].get(metric_key, 0) if found else 0
                values.append(v)

            offset = (mi - len(models) / 2 + 0.5) * width
            ax.bar(x + offset, values, width, label=model, alpha=0.8)

        # 如果是 accuracy，标记 1% 降幅线
        if metric_key == "accuracy" and "Greedy" in method_names:
            greedy_idx = method_names.index("Greedy")
            if greedy_idx < len(values):
                greedy_acc = [
                    m.get("accuracy", 0)
                    for m in dataset_metrics
                    if m.get("method") == "Greedy"
                ]
                if greedy_acc:
                    threshold = greedy_acc[0] - 0.01
                    ax.axhline(
                        y=threshold, color="red", linestyle="--",
                        alpha=0.5, label=f"Greedy-1% ({threshold:.3f})"
                    )

        ax.set_xlabel("Method")
        ax.set_ylabel(metric_key.replace("_", " ").title())
        ax.set_title(f"{dataset}")
        ax.set_xticks(x)
        ax.set_xticklabels(method_names, rotation=45, ha="right")
        ax.legend(fontsize=8, loc="best")
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Cross-model comparison saved to: {output_path}")


def analyze_error_cases(
    greedy_results: List[Dict],
    adaptive_results: List[Dict],
    top_k: int = 20,
    output_path: Optional[str] = None,
) -> List[Dict]:
    """
    错误案例分析：找出 greedy 对但 adaptive 错的样本。

    Args:
        greedy_results: Greedy 推理的逐样本结果
        adaptive_results: 自适应推理的逐样本结果
        top_k: 分析前 k 个错误案例
        output_path: 可选，将分析保存为 JSON

    Returns:
        list of error case dicts
    """
    error_cases = []

    for i, (g, a) in enumerate(zip(greedy_results, adaptive_results)):
        g_correct = g.get("is_correct", False)
        a_correct = a.get("is_correct", False)

        if g_correct and not a_correct:
            error_cases.append({
                "index": i,
                "greedy_answer": g.get("answer", g.get("extracted_answer")),
                "adaptive_answer": a.get("answer"),
                "correct_answer": g.get("correct_answer"),
                "greedy_text": g.get("generated_text", "")[:500],
                "adaptive_text": a.get("generated_text", "")[:500],
                "greedy_tokens": g.get("num_tokens", 0),
                "adaptive_tokens": a.get("num_tokens", 0),
                "method": a.get("method_name", "adaptive"),
                "prompt": g.get("prompt", "")[:300],
            })

    # 按 token 差异排序（自适应方法用了多少 token 却答错了）
    error_cases.sort(
        key=lambda x: x["adaptive_tokens"] - x["greedy_tokens"],
        reverse=True,
    )

    top_cases = error_cases[:top_k]

    logger.info(
        f"Error cases: {len(error_cases)} total, "
        f"analyzing top {len(top_cases)}"
    )

    if output_path and top_cases:
        output_data = {
            "total_error_cases": len(error_cases),
            "top_cases": top_cases,
            "summary": {
                "avg_greedy_tokens": (
                    sum(c["greedy_tokens"] for c in error_cases)
                    / len(error_cases)
                ) if error_cases else 0,
                "avg_adaptive_tokens": (
                    sum(c["adaptive_tokens"] for c in error_cases)
                    / len(error_cases)
                ) if error_cases else 0,
            },
        }
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        logger.info(f"Error case analysis saved to: {output_path}")

    return top_cases


def plot_metrics_summary(
    all_metrics: List[Dict],
    output_path: str,
    title: str = "Experiment Summary",
):
    """
    综合指标雷达图/柱状图对比。
    """
    if not ENABLE_PLOTTING:
        logger.warning("Plotting disabled, skipping metrics_summary")
        return

    methods = [m.get("method", "unknown") for m in all_metrics]
    accuracies = [m.get("accuracy", 0) for m in all_metrics]
    reductions = [m.get("token_reduction_ratio", 0) for m in all_metrics]
    eces = [m.get("ece", 0) for m in all_metrics]
    latencies = [m.get("avg_latency_ms", 0) for m in all_metrics]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    x = np.arange(len(methods))

    colors = plt.cm.Set2(np.linspace(0, 1, len(methods)))

    # Accuracy
    axes[0, 0].bar(x, accuracies, color=colors)
    axes[0, 0].set_title("Accuracy")
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(methods, rotation=45, ha="right")
    axes[0, 0].set_ylim(0, 1.0)
    axes[0, 0].grid(axis="y", alpha=0.3)

    # Token Reduction
    axes[0, 1].bar(x, reductions, color=colors)
    axes[0, 1].set_title("Token Reduction Ratio")
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(methods, rotation=45, ha="right")
    axes[0, 1].grid(axis="y", alpha=0.3)

    # ECE
    axes[1, 0].bar(x, eces, color=colors)
    axes[1, 0].set_title("Expected Calibration Error (ECE)")
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(methods, rotation=45, ha="right")
    axes[1, 0].grid(axis="y", alpha=0.3)

    # Latency
    axes[1, 1].bar(x, latencies, color=colors)
    axes[1, 1].set_title("Avg Latency (ms)")
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(methods, rotation=45, ha="right")
    axes[1, 1].grid(axis="y", alpha=0.3)

    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Metrics summary saved to: {output_path}")


def generate_latex_table(
    all_metrics: List[Dict],
    output_path: str,
    caption: str = "Experiment Results",
):
    """
    生成 LaTeX 格式的实验结果表格。

    Columns: Model | Dataset | Method | Accuracy | Tokens | Reduction | Latency | ECE
    """
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{" + caption + r"}",
        r"\label{tab:experiment_results}",
        r"\begin{tabular}{lllrrrrr}",
        r"\toprule",
        r"模型 & 数据集 & 方法 & 准确率 & Token数 & 节省率 & 延迟(ms) & ECE \\",
        r"\midrule",
    ]

    for m in all_metrics:
        row = (
            f"{m.get('model', '')} & "
            f"{m.get('dataset', '')} & "
            f"{m.get('method', '')} & "
            f"{m.get('accuracy', 0):.4f} & "
            f"{m.get('avg_output_tokens', 0):.1f} & "
            f"{m.get('token_reduction_ratio', 0):.1%} & "
            f"{m.get('avg_latency_ms', 0):.0f} & "
            f"{m.get('ece', 0):.4f} \\\\"
        )
        lines.append(row)

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    logger.info(f"LaTeX table saved to: {output_path}")
