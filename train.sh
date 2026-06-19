#!/bin/bash
# ============================================================
# YOLO-World 室内物品检测 - 训练启动脚本
# 使用: bash train.sh
# ============================================================

# 激活环境
eval "$(conda shell.bash hook)"
conda activate yoloworld

# 设置 HuggingFace 离线模式（使用本地缓存，不联网）
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
# 清除可能干扰的代理设置
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

# 项目根目录
cd "$(dirname "$0")"

# 配置文件路径
CONFIG="configs/finetune_coco/yolo_world_v2_l_vlpan_bn_2e-4_80e_1gpu_finetune_coco.py"

echo "============================================"
echo "  YOLO-World COCO Fine-tuning"
echo "  Config: ${CONFIG}"
echo "  GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "============================================"

# 检查数据集是否存在
if [ ! -f "data/coco/annotations/instances_train2017.json" ]; then
    echo "错误: COCO 数据集未找到!"
    echo "请先下载 COCO 2017 数据集到 data/coco/ 目录"
    echo ""
    echo "下载命令:"
    echo "  cd data && mkdir -p coco/annotations"
    echo "  wget http://images.cocodataset.org/zips/train2017.zip -O coco/train2017.zip"
    echo "  wget http://images.cocodataset.org/zips/val2017.zip -O coco/val2017.zip"
    echo "  wget http://images.cocodataset.org/annotations/annotations_trainval2017.zip -O coco/annotations_trainval2017.zip"
    echo "  cd coco && unzip train2017.zip && unzip val2017.zip && unzip annotations_trainval2017.zip"
    exit 1
fi

echo "数据集检查通过 ✓"
echo "开始训练..."

# 单 GPU 训练 (使用 AMP 混合精度加速)
python tools/train.py ${CONFIG} --amp

echo "训练完成!"
echo "模型保存在: work_dirs/"
