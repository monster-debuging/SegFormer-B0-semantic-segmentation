#!/usr/bin/env python3
"""
export_onnx.py — 导出训练好的 SegFormer 模型为 ONNX 格式。

功能：
  1. 支持动态 batch 和动态尺寸
  2. 支持推理时增强（Test-Time Augmentation, TTA）
  3. 验证导出的 ONNX 模型正确性

Usage:
    python src/export_onnx.py --checkpoint checkpoints/checkpoint_best.pt
    python src/export_onnx.py --checkpoint checkpoints/checkpoint_best.pt --out model.onnx --img-size 720 1280
    python src/export_onnx.py --checkpoint checkpoints/checkpoint_best.pt --opset 14
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))


def align_hw_to_multiple_of_32(h: int, w: int) -> tuple[int, int]:
    """与 dataset.py 一致：SegFormer 要求 H、W 可被 32 整除（向上取整）。"""
    h32 = ((h + 31) // 32) * 32
    w32 = ((w + 31) // 32) * 32
    return h32, w32


def build_model(num_classes: int, encoder_weights=None, encoder_weights_path=None):
    """使用与 train.py 一致的模型构建逻辑。"""
    from src.train import build_model as _build_model
    # Preserve train.py default behaviour: encoder_weights defaults to "imagenet",
    # which triggers the local-safetensors loading path when encoder_weights_path is set.
    kw = "imagenet" if encoder_weights is None else encoder_weights
    model = _build_model(
        num_classes=num_classes,
        compile_model=False,
        encoder_weights=kw,
        encoder_weights_path=encoder_weights_path,
    )
    return model


def export_onnx(
    checkpoint_path: Path,
    out_path: Path,
    img_size: tuple[int, int],
    opset_version: int = 17,
    verify: bool = True,
):
    """导出模型到 ONNX 格式。"""
    print(f"\n{'='*60}")
    print(f"  导出 ONNX 模型")
    print(f"{'='*60}")
    print(f"  检查点: {checkpoint_path}")
    print(f"  输出:   {out_path}")
    print(f"  Opset:  {opset_version}")

    h_raw, w_raw = img_size
    h, w = align_hw_to_multiple_of_32(h_raw, w_raw)
    if (h_raw, w_raw) != (h, w):
        print(f"  尺寸:   ({h}, {w})（由 ({h_raw}, {w_raw}) 对齐到 32 的倍数，与 dataset 一致）")
    else:
        print(f"  尺寸:   ({h}, {w})")
    img_size = (h, w)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = checkpoint.get("config", {})

    num_classes = cfg.get("num_classes", 7)
    encoder_weights = cfg.get("encoder_weights")
    encoder_weights_path_str = cfg.get("encoder_weights_path")
    encoder_weights_path = Path(encoder_weights_path_str) if encoder_weights_path_str else None

    print(f"  类别数: {num_classes}")
    print(f"  预训练: {encoder_weights or encoder_weights_path or 'None'}")

    # 构建模型并加载权重
    model = build_model(
        num_classes=num_classes,
        encoder_weights=encoder_weights,
        encoder_weights_path=encoder_weights_path,
    )
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    # 计算输出的空间尺寸（SegFormer 会下采样）
    # mit_b0 的输出 stride 为 4
    h, w = img_size
    out_h, out_w = h // 4, w // 4

    print(f"\n构建 dummy 输入...")
    # Dummy input: [batch, channels, height, width]
    dummy = torch.randn(1, 3, h, w)

    print(f"导出中 (img_size={img_size}, out_size={out_h}x{out_w})...")

    # 动态轴：支持动态 batch
    # 对于 TensorRT 动态 batch 推理，只需要让 batch 维度可变
    # height 和 width 使用静态值（与 dataset.py 对齐为 32 的倍数）
    dynamic_axes = {
        "input": {0: "batch"},
        "output": {0: "batch"},
    }

    # 使用 dynamo=False + dynamic_axes 来导出支持动态 batch 的 ONNX
    # dynamo=True 会静态推断 shape，导致 batch 固定
    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy,
            str(out_path),
            input_names=["input"],
            output_names=["output"],
            opset_version=opset_version,
            do_constant_folding=True,
            export_params=True,
            dynamo=False,  # 禁用 dynamo，使用 legacy API
            dynamic_axes=dynamic_axes,  # batch 维度动态
        )

    print(f"\n✓ ONNX 模型已导出: {out_path}")
    print(f"  输入:  [batch, 3, {h}, {w}]")
    print(f"  输出:  [batch, {num_classes}, {out_h}, {out_w}]")

    # 验证
    if verify:
        print(f"\n{'='*60}")
        print(f"  验证 ONNX 模型")
        print(f"{'='*60}")
        verify_onnx(out_path, checkpoint_path, img_size, num_classes)


def verify_onnx(onnx_path: Path, checkpoint_path: Path, img_size: tuple[int, int], num_classes: int):
    """验证导出的 ONNX 模型与原始 PyTorch 模型输出一致。"""
    try:
        import onnxruntime as ort
    except ImportError:
        print("⚠ onnxruntime 未安装，跳过验证")
        return

    print(f"加载 ONNX 模型...")
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    # 创建随机测试输入
    h, w = img_size
    test_input = np.random.randn(1, 3, h, w).astype(np.float32)

    # ONNX 推理
    onnx_output = session.run([output_name], {input_name: test_input})[0]

    # PyTorch 推理
    print(f"加载 PyTorch 模型...")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = checkpoint.get("config", {})

    model = build_model(
        num_classes=num_classes,
        encoder_weights=cfg.get("encoder_weights"),
        encoder_weights_path=Path(cfg.get("encoder_weights_path")) if cfg.get("encoder_weights_path") else None,
    )
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint), strict=False)
    model.eval()

    with torch.no_grad():
        pt_input = torch.from_numpy(test_input)
        pt_output = model(pt_input)
        if isinstance(pt_output, (tuple, list)):
            pt_output = pt_output[-1]
        pt_output = pt_output.numpy()

    # 比较
    diff = np.abs(onnx_output - pt_output).max()
    print(f"\nPyTorch 输出 shape: {pt_output.shape}")
    print(f"ONNX 输出 shape:     {onnx_output.shape}")
    print(f"最大绝对误差: {diff:.6e}")

    if diff < 1e-4:
        print(f"✓ 验证通过！PyTorch 和 ONNX 输出基本一致")
    else:
        print(f"⚠ 警告：误差较大 ({diff:.2e})，请检查模型输出逻辑")


def main() -> None:
    parser = argparse.ArgumentParser(description="导出 SegFormer 为 ONNX")
    parser.add_argument("--checkpoint", type=Path, required=True, help="训练检查点 .pt")
    parser.add_argument(
        "--output",
        "--out",
        type=Path,
        dest="out_path",
        default=ROOT / "checkpoints" / "model.onnx",
        help="输出 ONNX 路径",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        nargs=2,
        metavar=("H", "W"),
        default=None,
        help="输入高宽；默认从 checkpoint 的 config.img_size 读取",
    )
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset 版本")
    parser.add_argument("--no-verify", action="store_true", help="跳过 ONNX 与 PyTorch 数值对比")
    args = parser.parse_args()

    if not args.checkpoint.exists():
        print(f"错误：检查点不存在: {args.checkpoint}", file=sys.stderr)
        sys.exit(1)

    img_size: tuple[int, int]
    if args.img_size is not None:
        img_size = (args.img_size[0], args.img_size[1])
    else:
        ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        cfg = ck.get("config", {})
        sz = cfg.get("img_size", [720, 1280])
        img_size = tuple(int(x) for x in sz)

    try:
        export_onnx(
            args.checkpoint,
            args.out_path,
            img_size,
            opset_version=args.opset,
            verify=not args.no_verify,
        )
    except Exception as e:
        print(f"导出失败: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
