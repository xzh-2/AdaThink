#!/bin/bash
# =============================================================
# AdaThink 云服务器运行脚本
# 
# 功能：
#   1. 自动激活 Python 环境
#   2. 在 tmux 会话中运行，支持 SSH 断开后继续
#   3. 使用 nohup + log 记录所有输出
#   4. 支持 HF_TOKEN 配置（Llama 模型需要）
#
# 用法：
#   bash run_cloud.sh                         # 全量实验
#   bash run_cloud.sh --debug                 # 快速验证（50样本）
#   bash run_cloud.sh --qwen --cmmlu          # 仅 Qwen + CMMLU
#   bash run_cloud.sh --model Qwen2.5-7B-Instruct --dataset CMMLU  # 手动组合
# =============================================================
set -e

PROJECT_ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$PROJECT_ROOT"

# ============= 环境激活 =============
# 自动寻找云环境的激活脚本
if [ -f "/data/adathink_env.sh" ]; then
    source /data/adathink_env.sh
elif [ -f "/root/autodl-tmp/adathink_env.sh" ]; then
    source /root/autodl-tmp/adathink_env.sh
elif [ -f "$HOME/adathink_env.sh" ]; then
    source "$HOME/adathink_env.sh"
elif command -v conda &>/dev/null; then
    CONDA_BASE=$(conda info --base)
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    conda activate adathink 2>/dev/null || true
fi

# ============= HuggingFace Token（Llama 需要）=============
if [ -n "$HF_TOKEN" ]; then
    echo "HF_TOKEN detected from environment."
elif [ -f "$PROJECT_ROOT/.hf_token" ]; then
    export HF_TOKEN=$(cat "$PROJECT_ROOT/.hf_token")
    echo "HF_TOKEN loaded from .hf_token file."
else
    echo "[NOTE] No HF_TOKEN found. Llama-3.1-8B may fail to download."
    echo "       Set with: export HF_TOKEN=hf_xxxx"
    echo "       Or: echo 'hf_xxxx' > .hf_token"
fi

# ============= 输出目录 =============
RUN_TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="${PROJECT_ROOT}/outputs/logs"
RESULT_DIR="${PROJECT_ROOT}/outputs/run_${RUN_TIMESTAMP}"
mkdir -p "$LOG_DIR" "$RESULT_DIR"

# ============= 构建命令 =============
MAIN_CMD="python main.py --output-dir $RESULT_DIR"

# 解析参数
for arg in "$@"; do
    case $arg in
        --debug)
            MAIN_CMD="$MAIN_CMD --max-samples 50"
            RUN_MODE="debug"
            ;;
        --qwen)
            MAIN_CMD="$MAIN_CMD --model Qwen2.5-7B-Instruct"
            ;;
        --cmmlu)
            MAIN_CMD="$MAIN_CMD --dataset CMMLU"
            ;;
        --model|-m)
            shift
            MAIN_CMD="$MAIN_CMD --model $1"
            ;;
        --dataset|-d)
            shift
            MAIN_CMD="$MAIN_CMD --dataset $1"
            ;;
        *)
            MAIN_CMD="$MAIN_CMD $arg"
            ;;
    esac
    shift 2>/dev/null || true
done

# 如果没有指定任何模型/数据集/方法，默认全跑
if [[ "$MAIN_CMD" != *"--model"* ]] && [[ "$MAIN_CMD" != *"--dataset"* ]] && \
   [[ "$MAIN_CMD" != *"--method"* ]] && [[ "$MAIN_CMD" != *"--max-samples"* ]]; then
    MAIN_CMD="$MAIN_CMD --all"
    RUN_MODE="full"
fi

RUN_MODE="${RUN_MODE:-full}"

# ============= 显示运行信息 =============
echo "================================================"
echo " AdaThink Cloud Runner"
echo "================================================"
echo " Mode:       $RUN_MODE"
echo " Command:    $MAIN_CMD"
echo " Log:        ${LOG_DIR}/adathink_${RUN_TIMESTAMP}.log"
echo " Results:    $RESULT_DIR"
echo "================================================"

# ============= 检查 tmux =============
if command -v tmux &>/dev/null; then
    SESSION_NAME="adathink_${RUN_TIMESTAMP}"
    
    echo ""
    echo "Starting in tmux session: $SESSION_NAME"
    echo ""
    echo "  Attach:   tmux attach -t $SESSION_NAME"
    echo "  Detach:   Ctrl+B then D"
    echo "  Kill:     tmux kill-session -t $SESSION_NAME"
    echo "  Status:   tmux ls"
    echo ""
    
    # 创建 tmux 会话并在其中运行
    tmux new-session -d -s "$SESSION_NAME" \
        "echo 'AdaThink Experiment Started at $(date)'; \
         echo 'Command: $MAIN_CMD'; \
         echo '========================================='; \
         cd $PROJECT_ROOT; \
         $MAIN_CMD 2>&1 | tee ${LOG_DIR}/adathink_${RUN_TIMESTAMP}.log; \
         echo ''; \
         echo '========================================='; \
         echo 'Experiment finished at $(date)'; \
         echo 'Log: ${LOG_DIR}/adathink_${RUN_TIMESTAMP}.log'; \
         echo 'Results: $RESULT_DIR'; \
         echo '========================================='; \
         echo 'Press Enter to close this session...'; \
         read"
    
    echo "[OK] Experiment started in tmux. Run 'tmux attach -t $SESSION_NAME' to view progress."
else
    # 备选：nohup 模式
    echo ""
    echo "[NOTE] tmux not found, using nohup mode."
    
    nohup $MAIN_CMD > "${LOG_DIR}/adathink_${RUN_TIMESTAMP}.log" 2>&1 &
    PID=$!
    
    echo "[OK] Experiment started (PID: $PID)"
    echo "  Monitor: tail -f ${LOG_DIR}/adathink_${RUN_TIMESTAMP}.log"
    echo "  Stop:    kill $PID"
fi

# ============= 保存运行信息 =============
echo "$MAIN_CMD" > "${RESULT_DIR}/command.txt"
echo "$RUN_TIMESTAMP" > "${RESULT_DIR}/timestamp.txt"

echo ""
echo "The experiment is now running. You can safely disconnect SSH."
echo ""
