#!/bin/bash
set -e
# ================= 配置区 =================
MODEL="AR"    #在此处修改模型名称
MEM_VERSION="1"         # 在此处修改版本号
MODEL_VERSION="v2"
RATIO=0.1           # 采样率
DATASET="Ped2"



echo "--------------------------------------------------"
echo "🚀 开始执行流水线..."
echo "📍 模型: $MODEL"
echo "📍 mem版本: $MEM_VERSION"
echo "📍 model版本: $MODEL_VERSION"
echo "📍 Dataset: $DATASET"


echo "--------------------------------------------------"

# --- 第一步：生成 Memory ---
cd /data0/data/yhc/new_folder/selfmodify/resource


echo "[Step 1] Running generate_ar_based_mem.py..."
python generate_ar_based_mem.py \
    --model "$MODEL" \
    --mem_version "$MEM_VERSION" \
    --ratio "$RATIO" \
    --dataset "$DATASET"

echo "✅ Step 1 完成。"



# --- 第二步：运行 Benchmark ---
# 注意：这里会自动使用上面定义的 VERSION 作为 mem_version
echo "[Step 2] Running run.py ..."
python run.py \
    --benchmark "$MODEL" \
    --version "$MODEL_VERSION" \
    --clean_mode emr_new_2 \
    --mem_version "$MEM_VERSION" \
    --dataset "$DATASET"

echo "--------------------------------------------------"
echo "🎉 所有任务执行完毕！"