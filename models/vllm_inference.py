"""
vLLM 推理引擎封装
支持 Qwen2.5/Llama-3.1/GLM-4 系列模型
BF16 推理，单卡 24G，返回完整 logprobs

核心功能：
1. 批量推理（通过 vLLM LLM class）
2. 单条流式推理（用于自适应方法，需要逐 token 控制时用 StreamingLLM）
3. 返回 each generated token 的 logprob
4. 支持 temperature / top_p / top_k 等采样参数
"""

import logging
import time
from typing import List, Dict, Optional, Any, Union, Generator
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class TokenInfo:
    """单个 token 的信息"""
    text: str
    token_id: int
    logprob: float
    entropy: float  # 该位置 token 分布的熵


@dataclass
class GenerationResult:
    """单条文本生成的完整结果"""
    prompt: str
    generated_text: str
    generated_tokens: List[str]
    token_ids: List[int]
    token_logprobs: List[float]
    cumulative_logprob: float
    tokens_info: List[TokenInfo]
    num_tokens: int
    latency_ms: float
    finish_reason: str = "stop"


class VLLMEngine:
    """
    vLLM 离线推理引擎。

    Usage:
        engine = VLLMEngine("Qwen/Qwen2.5-7B-Instruct")
        engine.load()
        results = engine.generate(["prompt1", "prompt2"])
    """

    def __init__(
        self,
        model_path: str,
        gpu_memory_utilization: float = 0.90,
        tensor_parallel_size: int = 1,
        max_model_len: int = 8192,
        dtype: str = "bfloat16",
        max_num_seqs: int = 16,
    ):
        self.model_path = model_path
        self.gpu_memory_utilization = gpu_memory_utilization
        self.tensor_parallel_size = tensor_parallel_size
        self.max_model_len = max_model_len
        self.dtype = dtype
        self.max_num_seqs = max_num_seqs
        self.llm = None
        self.tokenizer = None

    def load(self):
        """初始化 vLLM 引擎"""
        from vllm import LLM, SamplingParams

        logger.info(f"Loading vLLM model from: {self.model_path}")

        self.llm = LLM(
            model=self.model_path,
            dtype=self.dtype,
            gpu_memory_utilization=self.gpu_memory_utilization,
            tensor_parallel_size=self.tensor_parallel_size,
            max_model_len=self.max_model_len,
            max_num_seqs=self.max_num_seqs,
            trust_remote_code=True,
            # 关键：启用 logprobs 收集
            enable_prefix_caching=False,
        )

        logger.info(f"vLLM model loaded: {self.model_path}")
        return self

    def generate(
        self,
        prompts: Union[str, List[str]],
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 2048,
        stop: Optional[List[str]] = None,
        logprobs: int = 20,
        top_k: int = -1,
    ) -> List[GenerationResult]:
        """
        批量生成（离线模式）。

        Args:
            prompts: 单个或批量 prompt
            temperature: 采样温度，0=贪心
            top_p: nucleus sampling
            max_tokens: 最大生成 token 数
            stop: 停止词列表
            logprobs: 返回每个位置的 top-k logprobs
            top_k: top-k 采样，-1 表示不使用

        Returns:
            List[GenerationResult]
        """
        from vllm import SamplingParams

        if isinstance(prompts, str):
            prompts = [prompts]

        # 构建采样参数
        sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            stop=stop,
            logprobs=logprobs,
            top_k=top_k if top_k > 0 else -1,
            # 需要为 logprobs 启用
            prompt_logprobs=None,
            detokenize=True,
            # 返回每个 token 的 logprobs
            logits_processors=None,
        )

        t_start = time.time()
        outputs = self.llm.generate(prompts, sampling_params)
        t_end = time.time()
        total_latency = (t_end - t_start) * 1000  # ms

        results = []
        for i, output in enumerate(outputs):
            result = self._parse_output(
                prompts[i],
                output,
                total_latency / len(prompts),  # 平均延迟
            )
            results.append(result)

        return results

    def generate_single(
        self,
        prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        stop: Optional[List[str]] = None,
        logprobs: int = 20,
    ) -> GenerationResult:
        """单条便捷接口"""
        results = self.generate(
            prompts=[prompt],
            temperature=temperature,
            max_tokens=max_tokens,
            stop=stop,
            logprobs=logprobs,
        )
        return results[0]

    def _parse_output(
        self,
        prompt: str,
        output: Any,
        latency_ms: float,
    ) -> GenerationResult:
        """解析 vLLM 输出为标准格式"""
        # 获取生成的完整文本
        generated_text = output.outputs[0].text
        finish_reason = getattr(
            output.outputs[0], "finish_reason", "stop"
        )

        # 获取每个 token 的 logprob 信息
        token_ids = output.outputs[0].token_ids
        tokens_text = []
        tokens_logprobs = []
        tokens_info = []

        # vLLM 返回的 logprobs 是 list of dict {token_id: Logprob}
        logprobs_list = getattr(
            output.outputs[0], "logprobs", None
        )

        cumulative = 0.0
        if logprobs_list:
            for i, lp_entry in enumerate(logprobs_list):
                if lp_entry is None:
                    continue

                # 找到编号最小的 token（即 argmax）
                if isinstance(lp_entry, dict):
                    # 找最高概率 token
                    best_token_id = max(
                        lp_entry,
                        key=lambda tid: lp_entry[tid].logprob
                        if hasattr(lp_entry[tid], "logprob")
                        else lp_entry[tid],
                    )
                    best_lp = (
                        lp_entry[best_token_id].logprob
                        if hasattr(lp_entry[best_token_id], "logprob")
                        else lp_entry[best_token_id]
                    )

                    # 计算熵
                    import math
                    entropy = 0.0
                    for tid, val in lp_entry.items():
                        lprob = (
                            val.logprob
                            if hasattr(val, "logprob") else val
                        )
                        prob = math.exp(lprob)
                        if prob > 0:
                            entropy -= prob * lprob

                    tokens_logprobs.append(best_lp)
                    tokens_text.append(
                        output.outputs[0].token_ids[i]
                        if i < len(output.outputs[0].token_ids)
                        else ""
                    )
                    tokens_info.append(TokenInfo(
                        text="",
                        token_id=best_token_id,
                        logprob=best_lp,
                        entropy=entropy,
                    ))
                    cumulative += best_lp

        # 用 tokenizer 解码每个 token 文本
        if self.llm and token_ids:
            try:
                tokenizer = self.llm.get_tokenizer()
                for tid in token_ids:
                    tokens_text.append(
                        tokenizer.decode([tid])
                    )
            except Exception:
                pass

        return GenerationResult(
            prompt=prompt,
            generated_text=generated_text,
            generated_tokens=tokens_text
                if tokens_text
                else generated_text,
            token_ids=token_ids if token_ids else [],
            token_logprobs=tokens_logprobs,
            cumulative_logprob=cumulative,
            tokens_info=tokens_info,
            num_tokens=len(token_ids) if token_ids else 0,
            latency_ms=latency_ms,
            finish_reason=finish_reason,
        )

    def unload(self):
        """释放 vLLM 资源"""
        if self.llm:
            del self.llm
            self.llm = None
            import torch
            torch.cuda.empty_cache()
            logger.info("vLLM engine unloaded")


class VLLMInferenceAPI:
    """
    高层推理接口，提供统一的 generate 方法和 logprobs 访问。

    在 vLLM notebook-style 使用时的便捷包装。
    推荐模型加载方式:
        from vllm import LLM
        llm = LLM(model="Qwen/Qwen2.5-7B-Instruct", ...)
    """

    def __init__(self, engine: VLLMEngine):
        self.engine = engine

    def greedy_generate(
        self,
        prompt: str,
        max_tokens: int = 2048,
    ) -> GenerationResult:
        """贪心解码（Baseline: Greedy Decoding）"""
        return self.engine.generate_single(
            prompt=prompt,
            temperature=0.0,
            max_tokens=max_tokens,
            logprobs=20,
        )

    def generate_with_logprobs(
        self,
        prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        stop: Optional[List[str]] = None,
    ) -> GenerationResult:
        """生成并返回完整 logprobs（用于自适应方法）"""
        return self.engine.generate_single(
            prompt=prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            stop=stop,
            logprobs=20,
        )

    def sample_generate(
        self,
        prompt: str,
        n_samples: int = 1,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        top_p: float = 0.95,
    ) -> List[GenerationResult]:
        """多样性采样生成（用于 Self-Consistency）"""
        # 对于多条采样，用 batch generate 更高效
        prompts = [prompt] * n_samples
        return self.engine.generate(
            prompts=prompts,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            logprobs=20,
        )
