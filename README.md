# SegFormer-B0 语义分割项目

基于 **SegFormer-B0** 的端到端语义分割训练与部署 pipeline，用于 BDD100K 自动驾驶数据集。

---

## 项目结构

```
seg/
├── configs/
│   └── train.yaml              # 训练配置文件
├── datasets/
│   ├── bdd110k_10k/           # BDD100K 原始图片
│   ├── labels_7class/         # 7 类语义分割标签
│   └── split_manifest.json    # 数据集划分清单
├── src/
│   ├── train.py               # 训练主脚本
│   ├── evaluate.py             # 模型评估脚本
│   ├── inference.py           # 推理脚本（支持 PyTorch/ONNX/TensorRT）
│   ├── export_onnx.py         # ONNX 导出脚本（支持动态 batch）
│   ├── dataset.py             # 数据集加载
│   ├── split_dataset.py       # 数据集划分
│   ├── convert_labels.py      # 标签格式转换
│   └── utils/
│       ├── losses.py          # 损失函数（Dice + Focal Loss）
│       ├── metrics.py         # 评测指标（mIoU）
│       └── augmentations.py   # 数据增强
├── deploy/
│   ├── fastapi_app/
│   │   └── main.py            # FastAPI 推理服务
│   ├── tensorrt/
│   │   ├── build_and_benchmark.py  # TensorRT 构建与基准测试
│   │   └── run_trt.sh         # TensorRT 构建脚本
│   ├── Dockerfile
│   └── docker-compose.yml
├── checkpoints/                # 模型权重目录
├── logs/                      # TensorBoard 日志
├── requirements.txt
└── README.md
```

---

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 准备数据集

确保 BDD100K 数据集图片放在 `datasets/bdd110k_10k/`，标签放在 `datasets/labels_7class/`。

### 3. 训练模型

```bash
# 使用本地预训练权重（推荐）
python src/train.py --config configs/train.yaml --epochs 50

# 不使用预训练权重
python src/train.py --config configs/train.yaml --encoder_weights_path null

# 断点续训
python src/train.py --resume checkpoints/checkpoint_best.pt
```

### 4. 评估模型

```bash
python src/evaluate.py --checkpoint checkpoints/checkpoint_best.pt --num_vis 10
```

### 5. 推理预测

```bash
# 单张图片推理
python src/inference.py --checkpoint checkpoints/checkpoint_best.pt \
    --input test.jpg --output pred.png --output_type overlay

# 批量推理
python src/inference.py --checkpoint checkpoints/checkpoint_best.pt \
    --input_dir test_images/ --output_dir predictions/
```

### 6. 导出 ONNX 模型

```bash
python src/export_onnx.py --checkpoint checkpoints/checkpoint_best.pt \
    --out checkpoints/model.onnx --img-size 720 1280
```

### 7. 部署 FastAPI 服务

```bash
# 方式一：使用 PyTorch 模型
uvicorn deploy.fastapi_app.main:app --host 0.0.0.0 --port 8000

# 方式二：使用 ONNX 模型
MODEL_TYPE=onnx uvicorn deploy.fastapi_app.main:app --host 0.0.0.0 --port 8000
```

API 接口：
- `GET /health` - 健康检查
- `GET /info` - 模型信息
- `POST /predict` - 单张图片分割
- `POST /overlay` - 返回叠加效果图
- `POST /batch` - 批量推理

---

## TensorRT 部署

### 构建 TensorRT 引擎

```bash
# 方式一：使用 Python API（推荐，已内置于 pip install tensorrt）
python deploy/tensorrt/build_and_benchmark.py \
    --onnx checkpoints/model.onnx \
    --engine checkpoints/model_fp16.engine \
    --workspace-gb 4 \
    --verify

# 方式二：使用 trtexec（需要完整版 TensorRT SDK）
bash deploy/tensorrt/run_trt.sh checkpoints/model.onnx checkpoints/model_fp16.engine
```

### TensorRT 推理

```bash
# 使用 TensorRT 引擎推理
python src/inference.py --engine checkpoints/model_fp16.engine \
    --input test.jpg --output pred.png
```

### 注意事项

- **动态 Batch**：TensorRT Python API 构建的引擎推荐使用 batch=1
- **完整版 TensorRT SDK**：如需完整动态 batch 支持，请安装 NVIDIA TensorRT SDK
- **精度验证**：构建后会自动验证 TensorRT 与 PyTorch 的输出一致性

---

## 训练结果对比

| 配置 | mIoU | Pixel Accuracy | 备注 |
|------|------|----------------|------|
| 无预训练权重 | 0.5672 | - | 从头训练 50 epochs |
| **有预训练权重** | **0.6040** | **~92.3%** | ImageNet 预训练 |

**结论**：使用预训练权重后，mIoU 提升约 **+6.5%**。

---

## 模型配置

- **骨干网络**: SegFormer-B0 (MIT-B0)
- **预训练权重**: ImageNet (本地缓存)
- **输入尺寸**: 720×1280 → 736×1280（对齐到 32 的倍数）
- **类别数**: 7 (road, sidewalk, building, wall, fence, vegetation, background)
- **优化器**: AdamW (lr=0.002, weight_decay=1e-4)
- **学习率调度**: CosineAnnealingLR + Warmup
- **损失函数**: Dice Loss + Focal Loss
- **训练策略**: BF16 AMP + Gradient Accumulation
- **数据增强**: RandomResizedCrop, HorizontalFlip, ColorJitter, GaussianBlur, Fog

---

## 推理性能

| 后端 | 精度 | 延迟 (batch=1) | 吞吐量 | 备注 |
|------|------|----------------|--------|------|
| PyTorch | FP32 | ~50ms | ~20 FPS | 基础推理 |
| ONNX (GPU) | FP32 | ~15ms | ~65 FPS | onnxruntime-gpu |
| TensorRT | FP16 | ~4ms | ~250 FPS | **推荐** |

**说明**：
- TensorRT 延迟和吞吐量基于 batch=1 测试
- TensorRT 精度验证通过（与 PyTorch diff < 0.003）

---

## 全链路验证

```bash
python verify_pipeline.py                # 全部测试
python verify_pipeline.py --step 1     # 仅测试环境
python verify_pipeline.py --step 2     # 仅测试训练
python verify_pipeline.py --step 3     # 仅测试 ONNX 导出
python verify_pipeline.py --step 4     # 仅测试 TensorRT
python verify_pipeline.py --step 5     # 仅测试 FastAPI
python verify_pipeline.py --step 6     # 仅测试 Docker
```

---

## 环境变量

| 变量 | 说明 | 默认值 |
|------|------|--------|
| `MODEL_TYPE` | 模型类型 (`pytorch` / `onnx`) | 自动选择 |
| `MODEL_PATH` | 模型路径 | `checkpoints/` |
| `OMP_NUM_THREADS` | OpenMP 线程数 | - |
| `TENSORRT_ROOT` | TensorRT SDK 路径 | - |

---


