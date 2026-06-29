#!/bin/bash
# =============================================================
# AdaThink: Confidence-Based Dynamic Computation Allocation
# 一键运行所有实验
#
# 用法:
#   bash run_all.sh              # 运行全部 63 组实验
#   bash run_all.sh --debug      # 快速调试模式（每组 50 样本）
#   bash run_all.sh --qwen-only  # 仅运行 Qwen2.5-7B
#   bash run_all.sh --cmmlu-only # 仅运行 CMMLU 数据集
# =============================================================

set -e

# 项目根目录
PROJECT_ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$PROJECT_ROOT"

# Python 环境（使用 vLLM 兼容的 conda/env）
PYTHON=${PYTHON:-python}

# 时间戳
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="${PROJECT_ROOT}/outputs/logs"
mkdir -p "$LOG_DIR"

echo "================================================"
echo " AdaThink Experiment Pipeline"
echo " Started at: $(date)"
echo " Project:    ${PROJECT_ROOT}"
echo " Python:     $(${PYTHON} --version)"
echo "================================================"

# ============== 参数解析 ==============
DEBUG_MODE=false
QWEN_ONLY=false
CMMLU_ONLY=false

for arg in "$@"; do
    case $arg in
        --debug)
            DEBUG_MODE=true
            ;;
        --qwen-only)
            QWEN_ONLY=true
            ;;
        --cmmlu-only)
            CMMLU_ONLY=true
            ;;
        --help|-h)
            echo "Usage: bash run_all.sh [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --debug        Quick debug mode (50 samples per group)"
            echo "  --qwen-only    Only run Qwen2.5-7B-Instruct"
            echo "  --cmmlu-only   Only run CMMLU dataset"
            echo "  --help, -h     Show this help"
            exit 0
            ;;
    esac
done

# ============== 构建实验命令 ==============
CMD="${PYTHON} main.py"

# 快速调试
if [ "$DEBUG_MODE" = true ]; then
    CMD="$CMD --max-samples 50"
    echo "[DEBUG MODE] Only 50 samples per group"
fi

# 指定模型/数据集
if [ "$QWEN_ONLY" = true ]; then
    CMD="$CMD --model Qwen2.5-7B-Instruct"
    echo "[SINGLE MODEL] Qwen2.5-7B-Instruct only"
fi

if [ "$CMMLU_ONLY" = true ]; then
    CMD="$CMD --dataset CMMLU"
    echo "[SINGLE DATASET] CMMLU only"
fi

# 全量实验
if [ "$DEBUG_MODE" = false ] && [ "$QWEN_ONLY" = false ] && [ "$CMMLU_ONLY" = false ]; then
    CMD="$CMD --all"
    echo "[FULL MODE] All 3 models × 3 datasets × 7 methods"
fi

# ============== 检查依赖 ==============
echo ""
echo "Checking dependencies..."
${PYTHON} -c "import vllm" 2>/dev/null && echo "  [OK] vLLM" || echo "  [WARN] vLLM not found, install: pip install vllm"
${PYTHON} -c "import datasets" 2>/dev/null && echo "  [OK] datasets" || echo "  [WARN] datasets not found, install: pip install datasets"
${PYTHON} -c "import torch" 2>/dev/null && echo "  [OK] torch" || echo "  [WARN] torch not found"
${PYTHON} -c "import matplotlib" 2>/dev/null && echo "  [OK] matplotlib" || echo "  [WARN] matplotlib not found (plots disabled)"

# ============== 运行实验 ==============
echo ""
echo "================================================"
echo " Running: $CMD"
echo "================================================"
echo ""

LOG_FILE="${LOG_DIR}/experiment_${TIMESTAMP}.log"

# 同步运行并记录日志
$CMD 2>&1 | tee "$LOG_FILE"

EXIT_CODE=${PIPESTATUS[0]}

# ============== 完成 ==============
echo ""
echo "================================================"
echo " Experiment pipeline finished at: $(date)"
echo " Exit code: ${EXIT_CODE}"
echo " Log:       ${LOG_FILE}"
echo " Results:   ${PROJECT_ROOT}/outputs/run_${TIMESTAMP}/"
echo "================================================"

exit $EXIT_CODE
