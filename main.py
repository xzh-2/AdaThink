"""
AdaThink 主实验运行器

实验矩阵：3 模型 × 3 数据集 × 7 方法 = 63 组实验
每组记录：Accuracy / Avg Tokens / Token Reduction / Latency / ECE

用法：
    python main.py --model Qwen2.5-7B-Instruct --dataset CMMLU --method all
    python main.py --method greedy --max_samples 100  # 快速调试
    python main.py --all  # 跑全部实验
"""

import os
import sys
import json
import argparse
import logging
import time
from typing import List, Dict, Optional, Tuple
from datetime import datetime

# 添加项目根目录到 path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.config import Config
from utils import Config as ConfigClass

from data import (
    load_cmmlu,
    load_ceval,
    load_gsm8k_zh,
    format_mc_question,
    extract_options,
)

from models import (
    VLLMEngine,
    VLLMInferenceAPI,
    extract_answer,
)

from methods import (
    greedy_decode,
    fixed_budget_decode,
    standard_cot_decode,
    frugal_gpt_decode,
    tes_decode,
    tes_grid_search,
    acs_decode,
    sces_decode,
)

from eval.metrics import aggregate_metrics
from eval.analyze import (
    plot_difficulty_analysis,
    plot_threshold_heatmap,
    plot_cross_model_comparison,
    analyze_error_cases,
    plot_metrics_summary,
    generate_latex_table,
)

# ============== 日志 ==============
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("AdaThink")


# ============== 实验引擎 ==============

class ExperimentRunner:
    """实验运行器，管理模型加载、数据准备、方法执行、结果收集"""

    def __init__(
        self,
        config: Config,
        models: Optional[List[str]] = None,
        datasets: Optional[List[str]] = None,
        methods: Optional[List[str]] = None,
        max_samples: Optional[int] = None,
        output_dir: Optional[str] = None,
    ):
        self.config = config
        self.models_to_run = models or [m.name for m in config.models]
        self.datasets_to_run = datasets or [d.name for d in config.datasets]
        self.methods_to_run = methods or [
            "Greedy", "FixedBudget-256", "FixedBudget-512",
            "FixedBudget-1024", "CoT", "FrugalGPT",
            "TES", "ACS", "SCES",
        ]
        self.max_samples = max_samples
        self.output_dir = output_dir or config.output_dir
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # 引擎缓存
        self.engines: Dict[str, VLLMEngine] = {}
        self.apis: Dict[str, VLLMInferenceAPI] = {}

        # 数据集缓存
        self.dataset_loaders: Dict = {}

        # 实验结果
        self.all_metrics: List[Dict] = []
        self.per_sample_results: Dict[str, List[Dict]] = {}

        # TES 最优 τ（从验证集调优得到）
        self.best_tau: Dict[str, float] = {}

    def run(self):
        """主运行流程"""
        logger.info("=" * 60)
        logger.info("AdaThink Experiment Runner")
        logger.info(f"Models: {self.models_to_run}")
        logger.info(f"Datasets: {self.datasets_to_run}")
        logger.info(f"Methods: {self.methods_to_run}")
        logger.info("=" * 60)

        # Step 1: 加载数据集
        self._load_datasets()

        # Step 2: 对每个模型-数据集组合运行实验
        for model_name in self.models_to_run:
            self._load_model(model_name)

            for dataset_name in self.datasets_to_run:
                self._run_dataset_experiments(model_name, dataset_name)

        # Step 3: 汇总分析
        self._finalize_results()

        logger.info("All experiments completed!")

    def _load_datasets(self):
        """加载所有数据集"""
        for ds_name in self.datasets_to_run:
            logger.info(f"Loading dataset: {ds_name}")

            if ds_name == "CMMLU":
                loader = load_cmmlu(
                    cache_dir=self.config.cache_dir,
                    val_ratio=self.config.validation_split_ratio,
                    seed=self.config.random_seed,
                )
                self.dataset_loaders[ds_name] = {
                    "loader": loader,
                    "train_prompts": loader.get_prompts(loader.train_data),
                    "val_prompts": loader.get_prompts(loader.val_data),
                    "task_type": "multiple_choice",
                    "has_val": True,
                }
            elif ds_name == "CEval":
                loader = load_ceval(cache_dir=self.config.cache_dir)
                prompts = loader.get_prompts()
                if self.max_samples and len(prompts) > self.max_samples:
                    prompts = prompts[:self.max_samples]
                self.dataset_loaders[ds_name] = {
                    "loader": loader,
                    "test_prompts": prompts,
                    "task_type": "multiple_choice",
                    "has_val": False,
                }
            elif ds_name == "GSM8K-Zh":
                loader = load_gsm8k_zh(cache_dir=self.config.cache_dir)
                prompts = loader.get_prompts()
                if self.max_samples and len(prompts) > self.max_samples:
                    prompts = prompts[:self.max_samples]
                self.dataset_loaders[ds_name] = {
                    "loader": loader,
                    "test_prompts": prompts,
                    "task_type": "generation",
                    "has_val": False,
                }
            else:
                logger.warning(f"Unknown dataset: {ds_name}")

    def _load_model(self, model_name: str):
        """加载模型（如果尚未加载）"""
        if model_name in self.engines:
            return

        model_cfg = self.config.get_model_by_name(model_name)
        logger.info(f"Loading model: {model_name} ({model_cfg.hf_path})")

        engine = VLLMEngine(
            model_path=model_cfg.hf_path,
            gpu_memory_utilization=self.config.vllm_gpu_memory_utilization,
            tensor_parallel_size=self.config.vllm_tensor_parallel_size,
            max_model_len=model_cfg.max_model_len,
            dtype=model_cfg.dtype,
            max_num_seqs=self.config.vllm_max_num_seqs,
        )
        engine.load()
        self.engines[model_name] = engine
        self.apis[model_name] = VLLMInferenceAPI(engine)

        logger.info(f"Model loaded: {model_name}")

    def _run_dataset_experiments(
        self, model_name: str, dataset_name: str
    ):
        """对一个模型-数据集组合运行所有方法"""
        ds_info = self.dataset_loaders[dataset_name]
        api = self.apis[model_name]
        task_type = ds_info["task_type"]

        logger.info(f"\n{'='*40}")
        logger.info(f"Experiments: {model_name} × {dataset_name}")
        logger.info(f"{'='*40}")

        # ----- CMMLU: 先调优阈值 -----
        if ds_info.get("has_val") and "TES" in self.methods_to_run:
            val_prompts = ds_info["val_prompts"]
            if self.max_samples and len(val_prompts) > self.max_samples // 2:
                val_prompts = val_prompts[:self.max_samples // 2]

            best_tau, grid_results = tes_grid_search(
                api=api,
                val_data=val_prompts,
                tau_candidates=self.config.tes.tau_candidates,
                window_size=self.config.tes.window_size,
                min_tokens=self.config.tes.min_tokens,
                max_tokens=self.config.greedy_max_tokens,
                task_type=task_type,
            )
            self.best_tau[f"{model_name}_{dataset_name}"] = best_tau

            # 保存 grid search 结果
            self._save_grid_results(
                model_name, dataset_name, grid_results
            )

        # ----- 测试集实验 -----
        if ds_info.get("has_val"):
            test_prompts = ds_info["train_prompts"]
        else:
            test_prompts = ds_info["test_prompts"]

        if self.max_samples and len(test_prompts) > self.max_samples:
            test_prompts = test_prompts[:self.max_samples]

        logger.info(f"Test samples: {len(test_prompts)}")

        # 先跑 Greedy baseline（需要它的 avg_tokens 计算 reduction）
        greedy_results = None
        baseline_avg_tokens = 0.0

        if "Greedy" in self.methods_to_run:
            greedy_results = self._run_method(
                api=api,
                method_name="Greedy",
                prompts=test_prompts,
                model_name=model_name,
                dataset_name=dataset_name,
                task_type=task_type,
            )
            if greedy_results:
                metrics = aggregate_metrics(
                    greedy_results, model_name, dataset_name, "Greedy"
                )
                baseline_avg_tokens = metrics.avg_output_tokens
                self.all_metrics.append(metrics.to_dict())
                self.per_sample_results[
                    f"{model_name}_{dataset_name}_Greedy"
                ] = greedy_results

        # 遍历所有方法
        for method_name in self.methods_to_run:
            if method_name == "Greedy":
                continue  # 已处理

            if method_name.startswith("FixedBudget"):
                budget = int(method_name.split("-")[1])
                results = self._run_fixed_budget(
                    api, test_prompts, budget,
                    model_name, dataset_name, task_type, baseline_avg_tokens,
                )
            elif method_name == "CoT":
                results = self._run_cot(
                    api, test_prompts,
                    model_name, dataset_name, baseline_avg_tokens,
                )
            elif method_name == "FrugalGPT":
                results = self._run_frugal(
                    api, test_prompts,
                    model_name, dataset_name, task_type, baseline_avg_tokens,
                )
            elif method_name == "TES":
                tau = self.best_tau.get(
                    f"{model_name}_{dataset_name}", 0.5
                )
                results = self._run_tes(
                    api, test_prompts, tau,
                    model_name, dataset_name, task_type, baseline_avg_tokens,
                )
            elif method_name == "ACS":
                results = self._run_acs(
                    api, test_prompts,
                    model_name, dataset_name, task_type, baseline_avg_tokens,
                )
            elif method_name == "SCES":
                results = self._run_sces(
                    api, test_prompts,
                    model_name, dataset_name, task_type, baseline_avg_tokens,
                )
            else:
                logger.warning(f"Unknown method: {method_name}, skipping")
                continue

            if results:
                self.per_sample_results[
                    f"{model_name}_{dataset_name}_{method_name}"
                ] = results

    # ============== 各方法运行封装 ==============

    def _run_method(
        self, api, method_name, prompts, model_name, dataset_name,
        task_type, **kwargs
    ) -> List[Dict]:
        """运行单个方法的通用流程"""
        logger.info(
            f"  [{method_name}] {len(prompts)} samples..."
        )

        results = []
        t_start = time.time()

        for i, item in enumerate(prompts):
            try:
                r = self._execute_single_method(
                    api=api,
                    method_name=method_name,
                    item=item,
                    task_type=task_type,
                    **kwargs,
                )
                r["index"] = i
                r["model"] = model_name
                r["dataset"] = dataset_name
                results.append(r)

                if (i + 1) % 50 == 0:
                    elapsed = time.time() - t_start
                    logger.info(
                        f"    [{method_name}] {i+1}/{len(prompts)} "
                        f"({elapsed:.0f}s elapsed)"
                    )
            except Exception as e:
                logger.error(
                    f"    [{method_name}] sample {i} failed: {e}"
                )
                results.append({
                    "index": i,
                    "answer": None,
                    "is_correct": False,
                    "num_tokens": 0,
                    "latency_ms": 0,
                    "confidence": 0,
                    "method_name": method_name,
                    "error": str(e),
                })

        total_time = time.time() - t_start
        # 计算准确率统计
        correct = sum(1 for r in results if r.get("is_correct"))
        logger.info(
            f"    [{method_name}] completed in {total_time:.0f}s, "
            f"acc={correct}/{len(results)}={correct/len(results):.3f}"
        )

        return results

    def _execute_single_method(
        self, api, method_name, item, task_type, **kwargs
    ):
        """执行单个方法的单条推理"""
        valid_options = list(item.get("options", {}).keys()) or ["A","B","C","D"]

        if method_name == "Greedy":
            r = greedy_decode(
                api=api,
                prompt=item["prompt"],
                correct_answer=item["answer"],
                max_tokens=self.config.greedy_max_tokens,
                task_type=task_type,
                valid_options=valid_options,
            )
            return {
                "answer": r.extracted_answer,
                "is_correct": r.is_correct,
                "num_tokens": r.num_tokens,
                "latency_ms": r.latency_ms,
                "confidence": 0.0,
                "generated_text": r.generated_text,
                "method_name": "Greedy",
                "correct_answer": item["answer"],
            }

        elif method_name.startswith("FixedBudget"):
            budget = kwargs.get("budget", 512)
            r = fixed_budget_decode(
                api=api,
                prompt=item["prompt"],
                correct_answer=item["answer"],
                budget=budget,
                task_type=task_type,
                valid_options=valid_options,
            )
            return {
                "answer": r.extracted_answer,
                "is_correct": r.is_correct,
                "num_tokens": r.num_tokens,
                "latency_ms": r.latency_ms,
                "confidence": 0.0,
                "generated_text": r.generated_text,
                "method_name": f"FixedBudget-{budget}",
                "correct_answer": item["answer"],
            }

        elif method_name == "CoT":
            options_str = item.get("prompt", "").split("选项：")[-1].split("\n")[0] if "选项：" in item.get("prompt", "") else ""
            r = standard_cot_decode(
                api=api,
                prompt=item["prompt"],
                correct_answer=item["answer"],
                question=item.get("question", ""),
                options_str=options_str,
                max_tokens=self.config.greedy_max_tokens,
                valid_options=valid_options,
            )
            return {
                "answer": r.extracted_answer,
                "is_correct": r.is_correct,
                "num_tokens": r.num_tokens,
                "latency_ms": r.latency_ms,
                "confidence": 0.0,
                "generated_text": r.generated_text,
                "method_name": "StandardCoT",
                "correct_answer": item["answer"],
            }

        elif method_name == "FrugalGPT":
            return {
                "answer": None,
                "is_correct": False,
                "num_tokens": 0,
                "latency_ms": 0,
                "confidence": 0.0,
                "method_name": "FrugalGPT",
                "note": "Requires simple_model loaded separately",
                "correct_answer": item["answer"],
            }

        elif method_name == "TES":
            tau = kwargs.get("tau", 0.5)
            return tes_decode(
                api=api,
                prompt=item["prompt"],
                correct_answer=item["answer"],
                tau=tau,
                window_size=self.config.tes.window_size,
                min_tokens=self.config.tes.min_tokens,
                max_tokens=self.config.greedy_max_tokens,
                task_type=task_type,
                valid_options=valid_options,
            )

        elif method_name == "ACS":
            options = item.get("options", {})
            options_str = " ".join(
                f"{k}. {v}" for k, v in sorted(options.items())
            ) if options else item.get("prompt", "")
            return acs_decode(
                api=api,
                prompt=item["prompt"],
                correct_answer=item["answer"],
                question=item.get("question", ""),
                options_str=options_str,
                tau_high=self.config.acs.tau_high,
                tau_low=self.config.acs.tau_low,
                max_tokens=self.config.acs.max_tokens_think,
                task_type=task_type,
                valid_options=valid_options,
            )

        elif method_name == "SCES":
            return sces_decode(
                api=api,
                prompt=item["prompt"],
                correct_answer=item["answer"],
                n_initial=self.config.sces.n_candidates,
                n_max=self.config.sces.max_samples,
                temperature=self.config.sces.temperature,
                max_tokens=self.config.greedy_max_tokens,
                task_type=task_type,
                valid_options=valid_options,
            )

        else:
            raise ValueError(f"Unknown method: {method_name}")

    # ============== 批量运行辅助 ==============

    def _run_fixed_budget(
        self, api, prompts, budget, model_name, dataset_name,
        task_type, baseline_tokens
    ):
        return self._run_method(
            api=api,
            method_name=f"FixedBudget-{budget}",
            prompts=prompts,
            model_name=model_name,
            dataset_name=dataset_name,
            task_type=task_type,
            budget=budget,
        )

    def _run_cot(
        self, api, prompts, model_name, dataset_name, baseline_tokens
    ):
        return self._run_method(
            api=api,
            method_name="CoT",
            prompts=prompts,
            model_name=model_name,
            dataset_name=dataset_name,
            task_type="multiple_choice",
        )

    def _run_frugal(
        self, api, prompts, model_name, dataset_name,
        task_type, baseline_tokens
    ):
        logger.warning(
            "FrugalGPT requires loading a second (simple) model. "
            "Skipping. To enable, load simple model and modify _execute_single_method."
        )
        return None

    def _run_tes(
        self, api, prompts, tau, model_name, dataset_name,
        task_type, baseline_tokens
    ):
        return self._run_method(
            api=api,
            method_name="TES",
            prompts=prompts,
            model_name=model_name,
            dataset_name=dataset_name,
            task_type=task_type,
            tau=tau,
        )

    def _run_acs(
        self, api, prompts, model_name, dataset_name,
        task_type, baseline_tokens
    ):
        return self._run_method(
            api=api,
            method_name="ACS",
            prompts=prompts,
            model_name=model_name,
            dataset_name=dataset_name,
            task_type=task_type,
        )

    def _run_sces(
        self, api, prompts, model_name, dataset_name,
        task_type, baseline_tokens
    ):
        return self._run_method(
            api=api,
            method_name="SCES",
            prompts=prompts,
            model_name=model_name,
            dataset_name=dataset_name,
            task_type=task_type,
        )

    # ============== 结果处理 ==============

    def _save_grid_results(
        self, model_name, dataset_name, grid_results
    ):
        """保存 TES grid search 结果"""
        output_path = os.path.join(
            self.output_dir,
            f"grid_search_{model_name}_{dataset_name}_{self.timestamp}.json",
        )
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(
                {"model": model_name, "dataset": dataset_name,
                 "results": {str(k): v for k, v in grid_results.items()}},
                f, ensure_ascii=False, indent=2,
            )
        logger.info(f"Grid search results saved: {output_path}")

    def _finalize_results(self):
        """汇总所有结果，生成分析和图表"""
        output_dir = os.path.join(
            self.output_dir, f"run_{self.timestamp}"
        )
        os.makedirs(output_dir, exist_ok=True)

        # 1. 聚合所有方法的指标
        all_metrics = []

        for key, results in self.per_sample_results.items():
            parts = key.split("_", 2)
            model = parts[0]
            dataset = parts[1]
            method = "_".join(parts[2:]) if len(parts) > 2 else parts[2]

            # 找对应的 baseline tokens
            greedy_key = f"{model}_{dataset}_Greedy"
            baseline_tokens = 0.0
            if greedy_key in self.per_sample_results:
                greedy_metrics = aggregate_metrics(
                    self.per_sample_results[greedy_key],
                    model, dataset, "Greedy",
                )
                baseline_tokens = greedy_metrics.avg_output_tokens

            metrics = aggregate_metrics(
                results, model, dataset, method,
                baseline_avg_tokens=baseline_tokens,
            )
            all_metrics.append(metrics.to_dict())

        # 保存所有指标
        metrics_path = os.path.join(output_dir, "all_metrics.json")
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(all_metrics, f, ensure_ascii=False, indent=2)

        # 保存逐样本结果
        samples_path = os.path.join(output_dir, "per_sample_results.json")
        with open(samples_path, "w", encoding="utf-8") as f:
            # 只保存关键字段以节省空间
            slim_results = {}
            for key, results in self.per_sample_results.items():
                slim_results[key] = [
                    {
                        "answer": r.get("answer"),
                        "is_correct": r.get("is_correct"),
                        "num_tokens": r.get("num_tokens"),
                        "method": r.get("method_name"),
                    }
                    for r in results
                ]
            json.dump(slim_results, f, ensure_ascii=False, indent=2)

        # 2. 生成图表
        chart_dir = os.path.join(output_dir, "charts")
        os.makedirs(chart_dir, exist_ok=True)

        # 按数据集分组生成综合对比图
        for dataset in self.datasets_to_run:
            dataset_metrics = [
                m for m in all_metrics
                if m.get("dataset") == dataset
            ]
            if dataset_metrics:
                plot_metrics_summary(
                    dataset_metrics,
                    os.path.join(
                        chart_dir,
                        f"summary_{dataset}.png"
                    ),
                    title=f"AdaThink Results - {dataset}",
                )

                plot_cross_model_comparison(
                    dataset_metrics,
                    os.path.join(
                        chart_dir,
                        f"cross_model_{dataset}.png"
                    ),
                    metric_key="accuracy",
                    title=f"Accuracy Comparison - {dataset}",
                )

                # 难度分层分析
                plot_difficulty_analysis(
                    dataset_metrics,
                    os.path.join(
                        chart_dir,
                        f"difficulty_{dataset}.png"
                    ),
                    title=f"Difficulty Analysis - {dataset}",
                )

        # 3. 生成 LaTeX 表格
        generate_latex_table(
            all_metrics,
            os.path.join(output_dir, "results_table.tex"),
        )

        # 4. 错误案例分析（Greedy vs TES/ACS/SCES）
        for key, results in self.per_sample_results.items():
            if "Greedy" in key:
                model_dataset = "_".join(key.split("_")[:2])
                for adaptive_method in ["TES", "ACS", "SCES"]:
                    adaptive_key = f"{model_dataset}_{adaptive_method}"
                    if adaptive_key in self.per_sample_results:
                        error_cases = analyze_error_cases(
                            self.per_sample_results[key],
                            self.per_sample_results[adaptive_key],
                            top_k=self.config.error_case_count,
                            output_path=os.path.join(
                                output_dir,
                                f"error_cases_{model_dataset}_{adaptive_method}.json",
                            ),
                        )

        # 5. 打印最终汇总
        logger.info("\n" + "=" * 60)
        logger.info("Experiment Results Summary")
        logger.info("=" * 60)
        logger.info(f"Output directory: {output_dir}")

        # 打印主要指标对比表
        header = f"{'Model':<25} {'Dataset':<12} {'Method':<20} {'Acc':<8} {'Tokens':<10} {'Reduction':<10} {'ECE':<8}"
        logger.info("\n" + header)
        logger.info("-" * len(header))

        for m in sorted(all_metrics, key=lambda x: (x.get("model",""), x.get("dataset",""), x.get("accuracy",0)), reverse=True):
            logger.info(
                f"{m.get('model',''):<25} "
                f"{m.get('dataset',''):<12} "
                f"{m.get('method',''):<20} "
                f"{m.get('accuracy',0):<8.4f} "
                f"{m.get('avg_output_tokens',0):<10.1f} "
                f"{m.get('token_reduction_ratio',0):<10.1%} "
                f"{m.get('ece',0):<8.4f}"
            )


# ============== CLI ==============

def parse_args():
    parser = argparse.ArgumentParser(
        description="AdaThink: Confidence-Based Dynamic Computation Allocation"
    )

    # 模型选择
    parser.add_argument(
        "--model", type=str, default=None,
        choices=["Qwen2.5-7B-Instruct", "Llama-3.1-8B-Instruct", "GLM-4-9B-Chat"],
        help="Specify a single model to run",
    )
    parser.add_argument(
        "--all-models", action="store_true",
        help="Run all 3 models",
    )

    # 数据集选择
    parser.add_argument(
        "--dataset", type=str, default=None,
        choices=["CMMLU", "CEval", "GSM8K-Zh"],
        help="Specify a single dataset",
    )
    parser.add_argument(
        "--all-datasets", action="store_true",
        help="Run all 3 datasets",
    )

    # 方法选择
    parser.add_argument(
        "--method", type=str, default=None,
        choices=["Greedy", "FixedBudget-256", "FixedBudget-512",
                 "FixedBudget-1024", "CoT", "FrugalGPT",
                 "TES", "ACS", "SCES", "all"],
        help="Specify a single method or 'all'",
    )

    # 快速调试
    parser.add_argument(
        "--max-samples", type=int, default=None,
        help="Max samples per dataset (for quick debugging)",
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Override output directory",
    )

    # 一键全跑
    parser.add_argument(
        "--all", action="store_true",
        help="Run all models × all datasets × all methods",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    config = Config()

    # 确定运行范围
    if args.all:
        models = None  # 全部
        datasets = None
        methods = None  # 全部
    else:
        models = [args.model] if args.model else None
        if args.all_models:
            models = None
        datasets = [args.dataset] if args.dataset else None
        if args.all_datasets:
            datasets = None
        methods = [args.method] if args.method and args.method != "all" else None

    runner = ExperimentRunner(
        config=config,
        models=models,
        datasets=datasets,
        methods=methods,
        max_samples=args.max_samples,
        output_dir=args.output_dir,
    )

    runner.run()


if __name__ == "__main__":
    main()
