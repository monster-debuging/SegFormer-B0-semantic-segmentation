#!/usr/bin/env python3
"""
evaluate.py — 在验证集上对训练好的模型进行完整评测。

输出内容：
  1. 各类别的 IoU（Intersection over Union）
  2. mIoU（mean IoU，所有类别 IoU 的均值）
  3. Pixel Accuracy（像素精度）
  4. 每个类别的 Precision、Recall、F1
  5. 混淆矩阵（可视化热力图）
  6. 保存预测掩码示例图

Usage:
  python src/evaluate.py --checkpoint checkpoints/checkpoint_best.pt
  python src/evaluate.py --checkpoint checkpoints/checkpoint_best.pt --num_vis 10
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from dataset import BDD100KSplitDataset, build_val_transform
from utils.metrics import compute_miou


CLASS_NAMES = [
    "road", "sidewalk", "building", "wall", "fence",
    "vegetation", "background"
]
NUM_CLASSES = 7


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate SegFormer on BDD100K validation set")
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Path to model checkpoint (.pt)")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "train.yaml")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_vis", type=int, default=0,
                        help="Number of prediction visualizations to save (0=disable)")
    parser.add_argument("--output_dir", type=Path, default=ROOT / "eval_results")
    parser.add_argument("--gpus", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    return parser.parse_args()


def _cfg_int(value, default: int) -> int:
    if value is None:
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    return int(float(str(value).strip()))


def load_model(checkpoint_path: Path, num_classes: int, device: torch.device):
    from train import build_model

    print(f"\n加载检查点: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})

    # 优先使用 checkpoint 中保存的配置
    encoder_weights = cfg.get("encoder_weights")
    encoder_weights_path_str = cfg.get("encoder_weights_path")
    if encoder_weights_path_str:
        encoder_weights_path = Path(encoder_weights_path_str)
    else:
        encoder_weights_path = None

    print(f"  训练 epochs: {ckpt.get('epoch', 'N/A')}")
    print(f"  最佳 mIoU: {ckpt.get('best_miou', 'N/A'):.4f}")
    print(f"  encoder_weights: {encoder_weights}")
    print(f"  encoder_weights_path: {encoder_weights_path}")

    # 构建模型（不编译，方便推理）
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


@torch.no_grad()
def evaluate_model(model: torch.nn.Module, val_loader: DataLoader, device: torch.device):
    """在验证集上运行推理，收集所有预测结果。"""
    all_preds = []
    all_masks = []

    print("\n开始推理...")
    for batch in tqdm(val_loader, desc="Evaluating"):
        images = batch["image"].to(device)
        masks = batch["mask"]

        outputs = model(images)
        # SegFormer 输出是 (logits,)，取第一个
        if isinstance(outputs, (tuple, list)):
            logits = outputs[0]
        else:
            logits = outputs

        # 上采样到原始尺寸（如果有多尺度输出，取最后一层）
        if isinstance(logits, (tuple, list)):
            logits = logits[-1]

        preds = torch.argmax(logits, dim=1)  # [B, H, W]

        all_preds.append(preds.cpu())
        all_masks.append(masks)

    all_preds = torch.cat(all_preds, dim=0)
    all_masks = torch.cat(all_masks, dim=0)

    return all_preds.numpy(), all_masks.numpy()


def compute_metrics(preds: np.ndarray, masks: np.ndarray, num_classes: int):
    """计算各类别指标和混淆矩阵。"""
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)

    for pred, mask in zip(preds.flatten(), masks.flatten()):
        if 0 <= pred < num_classes and 0 <= mask < num_classes:
            confusion[mask, pred] += 1

    # 计算各类别指标
    results = {"class_iou": {}, "class_precision": {}, "class_recall": {}, "class_f1": {}}

    for c in range(num_classes):
        tp = confusion[c, c]
        fp = confusion[:, c].sum() - tp
        fn = confusion[c, :].sum() - tp
        tn = confusion.sum() - tp - fp - fn

        iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        results["class_iou"][c] = float(iou)
        results["class_precision"][c] = float(precision)
        results["class_recall"][c] = float(recall)
        results["class_f1"][c] = float(f1)

    # 全局指标
    results["miou"] = float(np.mean(list(results["class_iou"].values())))
    results["pixel_accuracy"] = float(np.diag(confusion).sum() / confusion.sum())
    results["confusion_matrix"] = confusion.tolist()

    return results


def save_confusion_matrix(confusion: np.ndarray, class_names: list, output_path: Path):
    """保存混淆矩阵热力图。"""
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns

        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(confusion, annot=True, fmt="d", cmap="Blues",
                    xticklabels=class_names, yticklabels=class_names, ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Ground Truth")
        ax.set_title("Confusion Matrix")
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()
        print(f"  ✓ 混淆矩阵已保存: {output_path}")
    except ImportError:
        print(f"  ⚠ matplotlib/seaborn 未安装，跳过混淆矩阵可视化")


def save_visualizations(model: torch.nn.Module, val_loader: DataLoader,
                         device: torch.device, num_vis: int, output_dir: Path):
    """保存预测结果对比图。"""
    output_dir = output_dir / "visualizations"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n保存 {num_vis} 张可视化结果到 {output_dir}")
    model.eval()

    dataset = val_loader.dataset
    colormap = np.array([
        [128, 64, 128],   # road - 紫色
        [244, 35, 232],   # sidewalk - 品红
        [102, 102, 156],  # building - 灰紫
        [190, 153, 153],  # wall - 浅灰
        [153, 153, 153],  # fence - 灰色
        [107, 142, 35],   # vegetation - 绿色
        [0, 0, 0],         # background - 黑色
    ], dtype=np.uint8)

    count = 0
    indices = np.linspace(0, len(dataset) - 1, min(num_vis, len(dataset)), dtype=int)

    with torch.no_grad():
        for idx in indices:
            sample = dataset[idx]
            image = sample["image"].unsqueeze(0).to(device)
            mask = sample["mask"].numpy()

            output = model(image)
            if isinstance(output, (tuple, list)):
                output = output[-1]
            pred = torch.argmax(output, dim=1).squeeze(0).cpu().numpy()

            # 创建对比图
            orig_img = (sample["image"].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            gt_color = colormap[mask]
            pred_color = colormap[pred]

            # 拼接：原图 | GT掩码 | 预测掩码 | GT与预测叠加
            gt_overlay = (orig_img * 0.4 + gt_color * 0.6).astype(np.uint8)
            pred_overlay = (orig_img * 0.4 + pred_color * 0.6).astype(np.uint8)

            result = np.hstack([orig_img, gt_overlay, pred_overlay])

            save_path = output_dir / f"vis_{idx:05d}.png"
            cv2.imwrite(str(save_path), cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
            count += 1

    print(f"  ✓ 已保存 {count} 张可视化图")


def print_results(results: dict, class_names: list):
    """打印评测结果表格。"""
    print("\n" + "=" * 70)
    print("评测结果汇总")
    print("=" * 70)

    # 类别详细指标
    print(f"\n{'类别':<15} {'IoU':>10} {'Precision':>12} {'Recall':>10} {'F1':>10}")
    print("-" * 60)
    for i, name in enumerate(class_names):
        iou = results["class_iou"].get(i, 0.0)
        prec = results["class_precision"].get(i, 0.0)
        rec = results["class_recall"].get(i, 0.0)
        f1 = results["class_f1"].get(i, 0.0)
        print(f"{name:<15} {iou:>10.4f} {prec:>12.4f} {rec:>10.4f} {f1:>10.4f}")

    print("-" * 60)
    print(f"{'mIoU':<15} {results['miou']:>10.4f}")
    print(f"{'Pixel Acc':<15} {results['pixel_accuracy']:>10.4f}")
    print("=" * 70)


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # 加载配置
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    img_size = tuple(int(x) for x in cfg.get("img_size", [720, 1280]))
    num_classes = _cfg_int(cfg.get("num_classes"), NUM_CLASSES)

    device = torch.device(f"cuda:{args.gpus}" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")

    # 加载模型
    model = load_model(args.checkpoint, num_classes, device)

    # 构建验证集
    val_transform = build_val_transform(img_size)
    val_ds = BDD100KSplitDataset(
        img_size=img_size, split="val",
        mask_dir=ROOT / "datasets" / "labels_7class",
        transform=val_transform,
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=True)
    print(f"\n验证集样本数: {len(val_ds)}")

    # 推理
    preds, masks = evaluate_model(model, val_loader, device)

    # 计算指标
    results = compute_metrics(preds, masks, num_classes)

    # 打印结果
    print_results(results, CLASS_NAMES)

    # 保存结果到 JSON
    results_path = args.output_dir / "metrics.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n✓ 指标已保存: {results_path}")

    # 保存混淆矩阵
    if "confusion_matrix" in results:
        conf = np.array(results["confusion_matrix"])
        save_confusion_matrix(conf, CLASS_NAMES, args.output_dir / "confusion_matrix.png")

    # 可视化
    if args.num_vis > 0:
        save_visualizations(model, val_loader, device, args.num_vis, args.output_dir)

    print("\n评测完成！")


if __name__ == "__main__":
    main()
