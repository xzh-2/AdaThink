#!/bin/bash
# =============================================================
# AdaThink 云服务器一键环境配置 (Ubuntu 22.04 + GPU)
# 
# 适配：优云智算 / AutoDL / 矩池云 / 恒源云 等 GPU 云平台
# 
# 用法：
#   1. 上传代码后，SSH 登录服务器
#   2. bash setup_cloud.sh
#   3. 等待安装完成（约 10-15 分钟）
# =============================================================
set -e

echo "================================================"
echo " AdaThink Cloud GPU Setup"
echo " Started at: $(date)"
echo " Hostname:   $(hostname)"
echo "================================================"

# ============= 0. 检测 GPU 环境 =============
echo ""
echo "[Step 0] Checking GPU environment..."

if command -v nvidia-smi &>/dev/null; then
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    GPU_COUNT=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
    echo "  GPU count: $GPU_COUNT"
else
    echo "  [WARN] nvidia-smi not found. Is GPU available?"
fi

# CUDA 版本检测
if [ -d "/usr/local/cuda" ]; then
    CUDA_VERSION=$(/usr/local/cuda/bin/nvcc --version 2>/dev/null | grep "release" | awk '{print $6}' | cut -c2-)
    echo "  CUDA version: $CUDA_VERSION"
else
    echo "  [WARN] CUDA not found in /usr/local/cuda"
    # 尝试从 nvidia-smi 获取
    CUDA_VERSION=$(nvidia-smi 2>/dev/null | grep "CUDA Version" | awk '{print $9}')
    echo "  CUDA (from nvidia-smi): $CUDA_VERSION"
fi

# ============= 1. 系统依赖 =============
echo ""
echo "[Step 1] Installing system dependencies..."

sudo apt-get update -qq
sudo apt-get install -y -qq \
    build-essential \
    git \
    curl \
    wget \
    tmux \
    screen \
    htop \
    nvtop \
    libgl1-mesa-glx \
    libglib2.0-0 \
    2>&1 | tail -1

echo "  System packages installed."

# ============= 2. 存储空间检查 =============
echo ""
echo "[Step 2] Checking storage..."

# 优先使用 /data 或 /root/autodl-tmp（AutoDL 惯例），否则用 home
if [ -d "/data" ]; then
    DATA_ROOT="/data"
elif [ -d "/root/autodl-tmp" ]; then
    DATA_ROOT="/root/autodl-tmp"
else
    DATA_ROOT="$HOME"
fi

echo "  Data root: $DATA_ROOT"

DISK_AVAIL=$(df -BG "$DATA_ROOT" --output=avail | tail -1 | tr -d ' G')
echo "  Available: ${DISK_AVAIL}GB"

if [ "$DISK_AVAIL" -lt 50 ]; then
    echo "  [WARN] Less than 50GB available. Models may not fit."
    echo "  Model sizes: Qwen2.5-7B (~15GB), Llama-3.1-8B (~16GB), GLM-4-9B (~18GB)"
fi

# HuggingFace 缓存目录
HF_CACHE="$DATA_ROOT/huggingface_cache"
MODEL_CACHE="$DATA_ROOT/model_cache"

mkdir -p "$HF_CACHE" "$MODEL_CACHE"

export HF_HOME="$HF_CACHE"
export TRANSFORMERS_CACHE="$HF_CACHE"
export HUGGINGFACE_HUB_CACHE="$HF_CACHE"

echo "  HF cache: $HF_CACHE"
echo "  Model cache: $MODEL_CACHE"

# ============= 3. Python 环境 =============
echo ""
echo "[Step 3] Setting up Python environment..."

# 检查 miniconda
if command -v conda &>/dev/null; then
    echo "  Using conda"
    CONDA_BASE=$(conda info --base)
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    
    # 创建独立环境
    conda create -n adathink python=3.10 -y -q 2>&1 | tail -1
    conda activate adathink
    PYTHON=$(which python)
else
    echo "  Using system Python"
    # 确保有 Python 3.10+
    sudo apt-get install -y -qq python3.10 python3.10-venv python3.10-dev 2>&1 | tail -1
    
    # 创建 venv
    python3.10 -m venv "$DATA_ROOT/adathink_venv"
    source "$DATA_ROOT/adathink_venv/bin/activate"
    PYTHON="$DATA_ROOT/adathink_venv/bin/python"
fi

echo "  Python: $($PYTHON --version)"
echo "  Pip: $($PYTHON -m pip --version)"

# ============= 4. PyTorch (CUDA 版本) =============
echo ""
echo "[Step 4] Installing PyTorch with CUDA..."

# 根据 CUDA 版本选择 PyTorch 安装命令
CUDA_MAJOR=$(echo "$CUDA_VERSION" | cut -d. -f1)
CUDA_MINOR=$(echo "$CUDA_VERSION" | cut -d. -f2)

if [ "$CUDA_MAJOR" -ge 12 ]; then
    echo "  Installing PyTorch for CUDA 12.x"
    $PYTHON -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121 -q
elif [ "$CUDA_MAJOR" -eq 11 ] && [ "$CUDA_MINOR" -ge 8 ]; then
    echo "  Installing PyTorch for CUDA 11.8"
    $PYTHON -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118 -q
else
    echo "  Installing PyTorch (latest stable)"
    $PYTHON -m pip install torch torchvision torchaudio -q
fi

echo "  PyTorch installed. Checking CUDA availability..."
$PYTHON -c "import torch; print(f'  PyTorch {torch.__version__}, CUDA available: {torch.cuda.is_available()}, Device count: {torch.cuda.device_count()}')"

# ============= 5. vLLM =============
echo ""
echo "[Step 5] Installing vLLM..."

# vLLM 各种依赖较多，安装时间长
$PYTHON -m pip install vllm -q 2>&1 | tail -3

echo "  vLLM installed."
$PYTHON -c "import vllm; print(f'  vLLM version: {vllm.__version__}')" 2>/dev/null || \
    echo "  vLLM imported (version check skipped)"

# ============= 6. 其他 Python 依赖 =============
echo ""
echo "[Step 6] Installing other Python dependencies..."

$PYTHON -m pip install \
    datasets \
    transformers \
    numpy \
    matplotlib \
    scipy \
    tqdm \
    -q 2>&1 | tail -1

echo "  Dependencies installed."

# ============= 7. 写入环境变量 =============
echo ""
echo "[Step 7] Writing environment config..."

ENV_FILE="$DATA_ROOT/adathink_env.sh"
cat > "$ENV_FILE" << 'ENVEOF'
#!/bin/bash
# AdaThink 环境变量 - source 此文件激活环境

export HF_HOME="DATA_ROOT_PLACEHOLDER/huggingface_cache"
export TRANSFORMERS_CACHE="DATA_ROOT_PLACEHOLDER/huggingface_cache"
export HUGGINGFACE_HUB_CACHE="DATA_ROOT_PLACEHOLDER/huggingface_cache"

# 如果使用 conda
if command -v conda &>/dev/null; then
    CONDA_BASE=$(conda info --base)
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    conda activate adathink
else
    source "DATA_ROOT_PLACEHOLDER/adathink_venv/bin/activate"
fi

echo "AdaThink environment activated."
echo "HF_HOME=$HF_HOME"
ENVEOF

# 替换占位符
sed -i "s|DATA_ROOT_PLACEHOLDER|$DATA_ROOT|g" "$ENV_FILE"
chmod +x "$ENV_FILE"

echo "  Environment file: $ENV_FILE"
echo "  Activate with: source $ENV_FILE"

# ============= 8. 验证安装 =============
echo ""
echo "[Step 8] Verifying installation..."

$PYTHON -c "
import torch
import vllm
import datasets
import transformers
import numpy
import matplotlib

print('==========================================')
print(' Installation Verification')
print('==========================================')
print(f'  PyTorch:      {torch.__version__}')
print(f'  CUDA:          {torch.version.cuda}')
print(f'  GPU count:     {torch.cuda.device_count()}')
print(f'  vLLM:          installed')
print(f'  datasets:      {datasets.__version__}')
print(f'  transformers:  {transformers.__version__}')
print(f'  numpy:         {numpy.__version__}')
print(f'  matplotlib:    {matplotlib.__version__}')
print('==========================================')
print(' All good! Ready to run AdaThink.')
print('==========================================')
"

# ============= 完成 =============
echo ""
echo "================================================"
echo " Setup Complete!"
echo " Time: $(date)"
echo ""
echo " Quick Start:"
echo "   source $ENV_FILE"
echo "   cd $(pwd)"
echo "   python main.py --model Qwen2.5-7B-Instruct --dataset CMMLU --max-samples 10"
echo ""
echo " Full Experiment (in tmux):"
echo "   tmux new -s adathink"
echo "   source $ENV_FILE"
echo "   bash run_all.sh"
echo "   # Ctrl+B then D to detach"
echo "================================================"
