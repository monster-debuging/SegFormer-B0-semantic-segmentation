#!/usr/bin/env python3
"""
inference.py — 推理脚本：对单张图片或批量图片进行语义分割预测。

功能：
  1. 加载训练好的模型（或 ONNX 模型）
  2. 支持 CPU/GPU 推理
  3. 输出语义分割掩码图（彩色/灰度）
  4. 支持批量处理目录
  5. 支持调节推理时的缩放比例

Usage:
  # 单张图片推理
  python src/inference.py --checkpoint checkpoints/checkpoint_best.pt --input image.jpg --output pred.png

  # 批量处理目录
  python src/inference.py --checkpoint checkpoints/checkpoint_best.pt --input_dir images/ --output_dir predictions/

  # ONNX 模型推理（更快的推理速度）
  python src/inference.py --onnx_model model.onnx --input image.jpg --output pred.png
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(ROOT / "src"))


BDD_PALETTE = {
    0: (128, 64, 128),   # road     - 紫色
    1: (244, 35, 232),   # sidewalk - 品红
    2: (102, 102, 156),   # building - 灰紫
    3: (190, 153, 153),   # wall     - 浅灰
    4: (153, 153, 153),   # fence    - 灰色
    5: (107, 142, 35),    # vegetation - 绿色
    6: (0, 0, 0),          # background - 黑色
}

CLASS_NAMES = [
    "road", "sidewalk", "building", "wall", "fence",
    "vegetation", "background"
]


def create_color_map(num_classes: int) -> np.ndarray:
    """创建类别到颜色的调色板。"""
    palette = np.zeros((num_classes, 3), dtype=np.uint8)
    for i in range(num_classes):
        if i in BDD_PALETTE:
            palette[i] = BDD_PALETTE[i]
        else:
            np.random.seed(i)
            palette[i] = np.random.randint(0, 256, 3)
    return palette


def load_pytorch_model(checkpoint_path: Path, num_classes: int, device: torch.device):
    """加载 PyTorch 模型。"""
    from train import build_model

    print(f"加载 PyTorch 模型: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})

    encoder_weights = cfg.get("encoder_weights")
    encoder_weights_path_str = cfg.get("encoder_weights_path")
    encoder_weights_path = Path(encoder_weights_path_str) if encoder_weights_path_str else None

    model = build_model(
        num_classes=num_classes,
        compile_model=False,
        encoder_weights=encoder_weights,
        encoder_weights_path=encoder_weights_path,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    model.eval()
    return model


def load_onnx_model(onnx_path: Path, device: torch.device):
    """加载 ONNX 模型。"""
    print(f"加载 ONNX 模型: {onnx_path}")
    import onnxruntime as ort

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "cuda" in str(device) else ["CPUExecutionProvider"]
    session = ort.InferenceSession(str(onnx_path), providers=providers)
    return session


def preprocess_image(image: np.ndarray, target_size: tuple[int, int]) -> tuple[np.ndarray, tuple]:
    """
    预处理图片：缩放到目标尺寸，转换为张量。
    返回预处理后的张量和原始尺寸信息。
    """
    h, w = image.shape[:2]
    new_h = ((target_size[0] + 31) // 32) * 32
    new_w = ((target_size[1] + 31) // 32) * 32

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    img_tensor = resized.astype(np.float32) / 255.0
    img_tensor = img_tensor.transpose(2, 0, 1)
    img_tensor = np.ascontiguousarray(img_tensor)

    return img_tensor, (h, w, new_h, new_w)


def infer_pytorch(model: torch.nn.Module, image_tensor: np.ndarray, device: torch.device) -> np.ndarray:
    """PyTorch 模型推理。"""
    with torch.no_grad():
        img_batch = torch.from_numpy(image_tensor).unsqueeze(0).to(device)
        output = model(img_batch)

        if isinstance(output, (tuple, list)):
            output = output[-1]

        pred = torch.argmax(output, dim=1).squeeze(0).cpu().numpy()
    return pred


def infer_onnx(session, image_tensor: np.ndarray) -> np.ndarray:
    """ONNX 模型推理。"""
    input_name = session.get_inputs()[0].name
    img_batch = np.expand_dims(image_tensor, axis=0).astype(np.float32)
    output = session.run(None, {input_name: img_batch})[0]
    pred = np.argmax(output, axis=1).squeeze(0)
    return pred


def load_trt_engine(engine_path: Path):
    """加载 TensorRT 引擎（无 trtexec 环境使用 TensorRT Python API）。"""
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.ERROR)
    with open(engine_path, "rb") as f:
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(f.read())
    if engine is None:
        raise RuntimeError(f"Failed to deserialize engine: {engine_path}")
    return engine, runtime


def infer_tensorrt(engine, image_tensor: np.ndarray) -> np.ndarray:
    """TensorRT Python API 推理。"""
    import tensorrt as trt
    import torch

    ctx = engine.create_execution_context()
    in_name = out_name = None
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            in_name = name
        else:
            out_name = name

    h, w = image_tensor.shape[-2:]
    batch_size = 1  # inference.py 默认处理单张图片

    # 必须先设置 optimization profile，然后再设置 input shape
    stream = torch.cuda.Stream()
    ctx.set_optimization_profile_async(0, stream.cuda_stream)
    ctx.set_input_shape(in_name, (batch_size, 3, h, w))

    d_in = torch.from_numpy(image_tensor).unsqueeze(0).cuda().contiguous()
    out_shape = tuple(ctx.get_tensor_shape(out_name))
    d_out = torch.empty(out_shape, dtype=torch.float32, device="cuda")

    ctx.set_tensor_address(in_name, d_in.data_ptr())
    ctx.set_tensor_address(out_name, d_out.data_ptr())
    ctx.execute_async_v3(stream.cuda_stream)
    stream.synchronize()

    result = d_out.squeeze(0).cpu().numpy()
    pred = np.argmax(result, axis=0)
    return pred


def postprocess_mask(mask: np.ndarray, orig_size: tuple) -> np.ndarray:
    """后处理：将预测掩码缩放回原始尺寸。"""
    orig_h, orig_w, _, _ = orig_size
    resized = cv2.resize(mask.astype(np.uint8), (orig_w, orig_h),
                       interpolation=cv2.INTER_NEAREST)
    return resized


def mask_to_color(mask: np.ndarray, palette: np.ndarray) -> np.ndarray:
    """将灰度掩码转换为彩色掩码。"""
    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    for i in range(len(palette)):
        color_mask[mask == i] = palette[i]
    return color_mask


def overlay_mask(image: np.ndarray, mask: np.ndarray, palette: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """将彩色掩码叠加到原图上。"""
    color_mask = mask_to_color(mask, palette)
    overlay = cv2.addWeighted(image, 1 - alpha, color_mask, alpha, 0)
    return overlay


def parse_args():
    parser = argparse.ArgumentParser(description="SegFormer 推理脚本")
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="PyTorch 检查点路径")
    parser.add_argument("--onnx_model", type=Path, default=None,
                        help="ONNX 模型路径（与 --checkpoint 二选一）")
    parser.add_argument("--engine", type=Path, default=None,
                        help="TensorRT 引擎路径（与 --checkpoint / --onnx_model 三选一）")
    parser.add_argument("--input", type=Path, default=None,
                        help="单张输入图片路径")
    parser.add_argument("--input_dir", type=Path, default=None,
                        help="批量处理输入目录")
    parser.add_argument("--output", type=Path, default=None,
                        help="单张输出图片路径")
    parser.add_argument("--output_dir", type=Path, default=None,
                        help="批量处理输出目录")
    parser.add_argument("--output_type", choices=["mask", "color", "overlay"], default="overlay",
                        help="输出类型：mask(灰度) / color(彩色) / overlay(叠加)")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "train.yaml")
    parser.add_argument("--img_size", type=int, nargs=2, default=[720, 1280],
                        help="推理时的图片尺寸 [H W]")
    parser.add_argument("--gpus", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()

    if args.checkpoint is None and args.onnx_model is None and args.engine is None:
        print("错误: 必须指定 --checkpoint / --onnx_model / --engine 之一")
        sys.exit(1)

    if args.input is None and args.input_dir is None:
        print("错误: 必须指定 --input 或 --input_dir")
        sys.exit(1)

    device = torch.device(f"cuda:{args.gpus}" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    num_classes = cfg.get("num_classes", 7)

    palette = create_color_map(num_classes)

    if args.engine:
        engine, _ = load_trt_engine(args.engine)
        backend = "tensorrt"
        print(f"加载 TensorRT 引擎: {args.engine}")
        model = None
        session = None
    elif args.onnx_model:
        model = load_onnx_model(args.onnx_model, device)
        backend = "onnx"
        session = model
        model = None
    else:
        model = load_pytorch_model(args.checkpoint, num_classes, device)
        backend = "pytorch"
        session = None

    target_size = tuple(args.img_size)

    if args.input:
        image_path = Path(args.input)
        output_path = Path(args.output) if args.output else image_path.with_name("pred.png")

        print(f"\n处理: {image_path}")
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"错误: 无法读取图片 {image_path}")
            sys.exit(1)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        img_tensor, orig_size = preprocess_image(image, target_size)

        if backend == "tensorrt":
            pred = infer_tensorrt(engine, img_tensor)
        elif backend == "onnx":
            pred = infer_onnx(session, img_tensor)
        else:
            pred = infer_pytorch(model, img_tensor, device)

        pred = postprocess_mask(pred, orig_size)

        if args.output_type == "mask":
            cv2.imwrite(str(output_path), pred)
        elif args.output_type == "color":
            color_mask = mask_to_color(pred, palette)
            cv2.imwrite(str(output_path), cv2.cvtColor(color_mask, cv2.COLOR_RGB2BGR))
        else:
            overlay_img = overlay_mask(image, pred, palette, alpha=0.5)
            cv2.imwrite(str(output_path), cv2.cvtColor(overlay_img, cv2.COLOR_RGB2BGR))

        print(f"✓ 已保存: {output_path}")

        unique, counts = np.unique(pred, return_counts=True)
        print("\n预测类别分布:")
        for u, c in zip(unique, counts):
            pct = c / pred.size * 100
            name = CLASS_NAMES[u] if u < len(CLASS_NAMES) else f"class_{u}"
            print(f"  {name:<12}: {pct:>6.2f}%")

    if args.input_dir:
        input_dir = Path(args.input_dir)
        output_dir = Path(args.output_dir) if args.output_dir else input_dir.parent / "predictions"
        output_dir.mkdir(parents=True, exist_ok=True)

        image_paths = list(input_dir.glob("*.jpg")) + list(input_dir.glob("*.png"))
        print(f"\n批量处理: {len(image_paths)} 张图片 -> {output_dir}")

        for img_path in image_paths:
            image = cv2.imread(str(img_path))
            if image is None:
                print(f"⚠ 跳过无法读取的文件: {img_path}")
                continue
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            img_tensor, orig_size = preprocess_image(image, target_size)

            if backend == "tensorrt":
                pred = infer_tensorrt(engine, img_tensor)
            elif backend == "onnx":
                pred = infer_onnx(session, img_tensor)
            else:
                pred = infer_pytorch(model, img_tensor, device)

            pred = postprocess_mask(pred, orig_size)

            output_path = output_dir / img_path.name
            if args.output_type == "mask":
                cv2.imwrite(str(output_path), pred)
            elif args.output_type == "color":
                color_mask = mask_to_color(pred, palette)
                cv2.imwrite(str(output_path), cv2.cvtColor(color_mask, cv2.COLOR_RGB2BGR))
            else:
                overlay_img = overlay_mask(image, pred, palette, alpha=0.5)
                cv2.imwrite(str(output_path), cv2.cvtColor(overlay_img, cv2.COLOR_RGB2BGR))

        print(f"\n✓ 批量处理完成: {len(image_paths)} 张图片")


if __name__ == "__main__":
    main()
