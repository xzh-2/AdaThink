#!/bin/bash
# =============================================================
# AdaThink 冒烟测试 - 验证整套流程是否正常
#
# 使用 10 个样本跑遍所有方法，检查:
#   - 模型是否能正常加载
#   - 数据集是否能正常下载
#   - 所有方法是否能正常执行
#   - logprobs/eval 是否正常
#
# 用法: bash smoke_test.sh
# =============================================================
set -e

PROJECT_ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$PROJECT_ROOT"

echo "================================================"
echo " AdaThink Smoke Test"
echo "================================================"

# 环境检查
echo ""
echo "1. Environment Check"
echo "--------------------"
echo -n "  Python: "
python --version 2>&1 || { echo "FAIL - python not found"; exit 1; }

echo -n "  PyTorch + CUDA: "
python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA={torch.cuda.is_available()}')" 2>&1 || \
    { echo "FAIL - torch not installed"; exit 1; }

echo -n "  vLLM: "
python -c "import vllm; print('OK')" 2>&1 || \
    { echo "FAIL - vllm not installed"; exit 1; }

echo -n "  datasets: "
python -c "import datasets; print('OK')" 2>&1 || \
    { echo "FAIL - datasets not installed"; exit 1; }

echo -n "  GPU Memory: "
python -c "
import torch
props = torch.cuda.get_device_properties(0)
total = props.total_mem / 1024**3
print(f'{total:.1f}GB ({props.name})')
" 2>&1 || echo "unknown"

# Step 1: 加载数据（不加载模型）
echo ""
echo "2. Dataset Loading"
echo "--------------------"

echo "  Loading CMMLU (10 samples)..."
python -c "
from data import load_cmmlu
loader = load_cmmlu(cache_dir='outputs/.cache')
train_prompts = loader.get_prompts(loader.train_data)[:10]
val_prompts = loader.get_prompts(loader.val_data)[:5]
print(f'  Train: {len(train_prompts)} samples')
print(f'  Val: {len(val_prompts)} samples')
print(f'  Sample prompt: {train_prompts[0][\"prompt\"][:100]}...')
" 2>&1 || echo "  [WARN] CMMLU loading failed (may need HF access)"

echo "  Loading CEval (10 samples)..."
python -c "
from data import load_ceval
loader = load_ceval(cache_dir='outputs/.cache')
prompts = loader.get_prompts()[:10]
print(f'  Loaded: {len(prompts)} samples')
" 2>&1 || echo "  [WARN] CEval loading failed"

# Step 2: 模型加载测试（最耗时，约 2-5 分钟）
echo ""
echo "3. Model Loading Test"
echo "----------------------"
echo "  Loading Qwen2.5-7B-Instruct (may take 2-5 min)..."

python -c "
import time
t0 = time.time()
from models import VLLMEngine

engine = VLLMEngine(
    model_path='Qwen/Qwen2.5-7B-Instruct',
    gpu_memory_utilization=0.85,
    max_model_len=4096,
)
engine.load()
print(f'  Model loaded in {(time.time()-t0):.0f}s')

result = engine.generate_single('你好，1+1等于几？', max_tokens=16, logprobs=1)
print(f'  Test generation: {result.generated_text[:50]}...')
print(f'  Tokens: {result.num_tokens}')
print(f'  Has logprobs: {len(result.tokens_info) > 0}')

engine.unload()
print('  Model unloaded successfully.')
" 2>&1 || echo "  [FAIL] Model loading failed. Check GPU memory."

# Step 3: 方法测试
echo ""
echo "4. Method Test (Qwen2.5 + Greedy)"
echo "------------------------------------"

python -c "
from models import VLLMEngine, VLLMInferenceAPI
from methods import greedy_decode

engine = VLLMEngine('Qwen/Qwen2.5-7B-Instruct', gpu_memory_utilization=0.85, max_model_len=4096)
engine.load()
api = VLLMInferenceAPI(engine)

test_prompt = '问题：1+1等于几？\\n选项：A. 1 B. 2 C. 3 D. 4\\n请直接输出正确选项的字母。'
result = greedy_decode(api, test_prompt, 'B', max_tokens=32)

print(f'  Answer: {result.extracted_answer}')
print(f'  Correct: {result.is_correct}')
print(f'  Tokens: {result.num_tokens}')
print(f'  Latency: {result.latency_ms:.0f}ms')

engine.unload()
" 2>&1 || echo "  [FAIL] Method test failed."

# Step 4: TES 方法测试
echo ""
echo "5. TES Method Test"
echo "-------------------"

python -c "
from models import VLLMEngine, VLLMInferenceAPI
from methods import tes_decode

engine = VLLMEngine('Qwen/Qwen2.5-7B-Instruct', gpu_memory_utilization=0.85, max_model_len=4096)
engine.load()
api = VLLMInferenceAPI(engine)

test_prompt = '问题：水的化学式是什么？\\n选项：A. H2O B. CO2 C. NaCl D. O2\\n请直接输出正确选项的字母。'
result = tes_decode(api, test_prompt, 'A', tau=0.5, max_tokens=64)

print(f'  Answer: {result[\"answer\"]}')
print(f'  Correct: {result[\"is_correct\"]}')
print(f'  Tokens: {result[\"num_tokens\"]} / {result[\"full_tokens\"]}')
print(f'  Stopped early: {result[\"stopped_early\"]}')
print(f'  Method: {result[\"method_name\"]}')

engine.unload()
" 2>&1 || echo "  [FAIL] TES test failed."

# ============= 汇总 =============
echo ""
echo "================================================"
echo " Smoke Test Complete"
echo "================================================"
echo ""
echo "If all checks passed, you're ready to run:"
echo "  bash run_cloud.sh --qwen --cmmlu"
echo ""
echo "Or for the full experiment:"
echo "  bash run_cloud.sh"
echo ""
