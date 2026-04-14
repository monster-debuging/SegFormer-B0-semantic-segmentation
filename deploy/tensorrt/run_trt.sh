#!/bin/bash
# run_trt.sh — Build TensorRT FP16 engine from ONNX model.
#
# Usage:
#   bash deploy/tensorrt/run_trt.sh [ONNX_PATH] [ENGINE_OUTPUT]
#
# Requires:
#   - trtexec (TensorRT bin) in PATH
#   - CUDA 12.x
#   - ONNX model at ONNX_PATH (default: checkpoints/model.onnx)

set -e

ONNX_PATH="${1:-checkpoints/model.onnx}"
ENGINE_PATH="${2:-checkpoints/model_fp16.engine}"
WORKSPACE_GB="${WORKSPACE_GB:-8}"

if [ ! -f "$ONNX_PATH" ]; then
    echo "[ERROR] ONNX model not found: $ONNX_PATH"
    echo "  Run: python src/export_onnx.py --checkpoint checkpoints/checkpoint_best.pt"
    exit 1
fi

echo "=========================================="
echo "  Building TensorRT FP16 engine"
echo "=========================================="
echo "  ONNX model   : $ONNX_PATH"
echo "  Engine out   : $ENGINE_PATH"
echo "  Workspace    : ${WORKSPACE_GB} GB"
echo "=========================================="

# Build FP16 engine (use --bf16 only if GPU supports BF16 natively, e.g., Blackwell/Ada)
# 尺寸与 dataset.py 对齐：向上取整到 32 的倍数
trtexec \
    --onnx="$ONNX_PATH" \
    --saveEngine="$ENGINE_PATH" \
    --fp16 \
    --minShapes=input:1x3x736x1280 \
    --optShapes=input:4x3x736x1280 \
    --maxShapes=input:8x3x736x1280 \
    --workspace="${WORKSPACE_GB}" \
    2>&1 | tee "deploy/tensorrt/build.log"

# Check for architecture warnings
if grep -qi "allowGPUFallback\|not supported on this" "deploy/tensorrt/build.log"; then
    echo ""
    echo "[WARNING] Architecture compatibility issue detected."
    echo "  Try with --allowGPUFallback for mixed precision support."
fi

if [ -f "$ENGINE_PATH" ]; then
    ENGINE_SIZE=$(du -h "$ENGINE_PATH" | cut -f1)
    echo ""
    echo "[OK] Engine built successfully: $ENGINE_PATH (${ENGINE_SIZE})"
else
    echo ""
    echo "[ERROR] Engine build failed — check deploy/tensorrt/build.log"
    exit 1
fi
