#!/usr/bin/env python3
"""
test_all.py — 项目完整性测试脚本。

测试内容：
  1. 模块导入测试
  2. 数据集加载测试
  3. 模型构建测试
  4. 推理流程测试
  5. ONNX 导出测试（如果模型已训练）

Usage:
  python src/test_all.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import torch
import yaml


def test_imports():
    """测试所有模块导入。"""
    print("\n[1/5] 测试模块导入...")
    try:
        from dataset import BDD100KSplitDataset, build_train_transform, build_val_transform
        from utils.losses import DiceFocalLoss
        from utils.metrics import compute_miou
        from train import build_model
        print("  ✓ 所有模块导入成功")
        return True
    except Exception as e:
        print(f"  ✗ 模块导入失败: {e}")
        return False


def test_dataset():
    """测试数据集加载。"""
    print("\n[2/5] 测试数据集加载...")
    try:
        from dataset import BDD100KSplitDataset, build_val_transform

        transform = build_val_transform((720, 1280))
        dataset = BDD100KSplitDataset(
            img_size=(720, 1280),
            split="val",
            transform=transform,
        )

        if len(dataset) == 0:
            print("  ✗ 验证集为空")
            return False

        sample = dataset[0]
        assert "image" in sample and "mask" in sample
        assert sample["image"].shape[0] == 3  # 3 channels

        print(f"  ✓ 数据集加载成功: {len(dataset)} 样本")
        print(f"    图片尺寸: {sample['image'].shape}")
        print(f"    掩码尺寸: {sample['mask'].shape}")
        return True
    except Exception as e:
        print(f"  ✗ 数据集加载失败: {e}")
        return False


def test_model():
    """测试模型构建。"""
    print("\n[3/5] 测试模型构建...")
    try:
        from train import build_model

        # 测试模型构建（使用能被 32 整除的尺寸）
        test_h, test_w = 736, 1280  # 736 = 23 * 32, 1280 = 40 * 32
        model = build_model(
            num_classes=7,
            compile_model=False,
            encoder_weights=None,
            encoder_weights_path=None,
        )

        total_params = sum(p.numel() for p in model.parameters())
        print(f"  ✓ 模型构建成功: {total_params / 1e6:.2f}M 参数")

        # 测试前向传播
        dummy_input = torch.randn(1, 3, test_h, test_w)
        with torch.no_grad():
            output = model(dummy_input)

        if isinstance(output, (tuple, list)):
            output = output[-1]

        assert output.shape[1] == 7  # 7 classes
        print(f"  ✓ 前向传播成功: 输入={test_h}x{test_w}, 输出={output.shape[2]}x{output.shape[3]}")
        return True
    except Exception as e:
        print(f"  ✗ 模型测试失败: {e}")
        return False


def test_inference():
    """测试推理流程。"""
    print("\n[4/5] 测试推理流程...")
    try:
        from train import build_model
        import numpy as np

        # 构建模型（使用能被 32 整除的尺寸）
        test_h, test_w = 736, 1280
        model = build_model(
            num_classes=7,
            compile_model=False,
            encoder_weights=None,
        )
        model.eval()

        # 测试推理
        dummy_input = torch.randn(1, 3, test_h, test_w)
        with torch.no_grad():
            output = model(dummy_input)
            if isinstance(output, (tuple, list)):
                output = output[-1]
            pred = torch.argmax(output, dim=1)

        assert pred.shape == (1, test_h, test_w)  # SegFormer 输出与输入尺寸相同
        unique_classes = len(np.unique(pred.numpy()))
        print(f"  ✓ 推理流程成功: 输入={test_h}x{test_w}, 预测了 {unique_classes} 个类别")
        return True
    except Exception as e:
        import traceback
        print(f"  ✗ 推理测试失败: {e}")
        traceback.print_exc()
        return False


def test_checkpoint():
    """测试检查点加载（如果存在）。"""
    print("\n[5/5] 测试检查点加载...")
    try:
        checkpoint_path = ROOT / "checkpoints" / "checkpoint_best.pt"

        if not checkpoint_path.exists():
            print("  ⚠ 未找到检查点，跳过测试")
            return True

        from train import build_model

        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        cfg = ckpt.get("config", {})
        num_classes = cfg.get("num_classes", 7)

        model = build_model(
            num_classes=num_classes,
            compile_model=False,
            encoder_weights=cfg.get("encoder_weights"),
            encoder_weights_path=Path(cfg["encoder_weights_path"]) if cfg.get("encoder_weights_path") else None,
        )
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        print(f"  ✓ 检查点加载成功")
        print(f"    Epoch: {ckpt.get('epoch')}")
        print(f"    Best mIoU: {ckpt.get('best_miou', 'N/A'):.4f}")
        return True
    except Exception as e:
        print(f"  ✗ 检查点加载失败: {e}")
        return False


def main():
    print("=" * 60)
    print("  SegFormer 项目完整性测试")
    print("=" * 60)

    results = []
    results.append(("模块导入", test_imports()))
    results.append(("数据集加载", test_dataset()))
    results.append(("模型构建", test_model()))
    results.append(("推理流程", test_inference()))
    results.append(("检查点加载", test_checkpoint()))

    print("\n" + "=" * 60)
    print("  测试结果汇总")
    print("=" * 60)

    all_passed = True
    for name, passed in results:
        status = "✓ 通过" if passed else "✗ 失败"
        print(f"  {name:<15}: {status}")
        if not passed:
            all_passed = False

    print("=" * 60)
    if all_passed:
        print("  ✓ 所有测试通过！")
    else:
        print("  ✗ 部分测试失败，请检查错误信息。")

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
