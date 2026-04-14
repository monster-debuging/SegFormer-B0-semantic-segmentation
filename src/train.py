#!/usr/bin/env python3
"""
train.py — High-performance training pipeline for SegFormer-B0 on BDD100K.

Key features (5090 / Blackwell optimized):
  BF16 AMP           Blackwell TensorCores natively accelerate BF16, more stable than FP16
  torch.compile()    fuses operators, eliminates Python overhead
  Gradient accumulation  effective batch size = BS * grad_accum_steps
  CosineAnnealingLR with warmup  smooth LR decay
  DiceFocalLoss      handles class imbalance and hard examples
  TensorBoard logging

Usage:
  python src/train.py --config configs/train.yaml --epochs 50
  python src/train.py --config configs/train.yaml --epochs 2 --batch_size 4   # smoke test
  python src/train.py --resume checkpoints/checkpoint_best.pt
"""

import argparse
import math
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import yaml

ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from dataset import BDD100KSplitDataset
from utils.losses import DiceFocalLoss
from utils.metrics import compute_miou


def _cfg_float(value, default: float) -> float:
    """Coerce YAML/scientific-notation values to float (AdamW requires float)."""
    if value is None:
        return float(default)
    if isinstance(value, (int, float)):
        return float(value)
    return float(str(value).strip())


def _cfg_int(value, default: int) -> int:
    if value is None:
        return int(default)
    if isinstance(value, bool):
        return int(default)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    return int(float(str(value).strip()))


def _cfg_bool(value, default: bool = True) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if s in ("false", "0", "no", "off", "null", "none"):
        return False
    if s in ("true", "1", "yes", "on"):
        return True
    return default


# ─────────────────────────────────────────────────────────────────
#  Model builder
# ─────────────────────────────────────────────────────────────────
def _load_encoder_weights_from_local(model, local_weights_path: Path) -> None:
    """Load encoder weights from a local safetensors/pytorch file."""
    if not local_weights_path.exists():
        raise FileNotFoundError(
            f"Local weights file not found: {local_weights_path}\n"
            f"Please download the weights first or check the path."
        )

    weights_path_str = str(local_weights_path)
    if weights_path_str.endswith(".safetensors"):
        from safetensors.torch import load_file
        state_dict = load_file(weights_path_str)
    else:
        checkpoint = torch.load(weights_path_str, map_location="cpu", weights_only=False)
        state_dict = checkpoint.get("state_dict", checkpoint.get("model", checkpoint))

    missing_keys = model.encoder.load_state_dict(state_dict)
    print(f"  ✓ Loaded encoder weights from: {local_weights_path}")


def build_model(
    num_classes: int,
    compile_model: bool = False,
    encoder_weights: str | None = "imagenet",
    encoder_weights_path: Path | None = None,
):
    try:
        import segmentation_models_pytorch as smp
    except ImportError:
        raise ImportError("segmentation-models-pytorch not installed; run: pip install segmentation-models-pytorch")

    model = smp.Segformer(
        encoder_name="mit_b0",
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=num_classes,
    )

    # 优先从本地路径加载预训练权重（方案一）
    if encoder_weights_path is not None and encoder_weights_path.exists():
        print(f"\n[INFO] Loading encoder weights from local path: {encoder_weights_path}")
        _load_encoder_weights_from_local(model, encoder_weights_path)
    elif encoder_weights is None or encoder_weights.lower() in ("none", "null", ""):
        print("\n[INFO] No pretrained encoder weights (training from scratch)")
    else:
        print(f"\n[INFO] Using pretrained encoder weights: {encoder_weights}")

    if compile_model and hasattr(torch, "compile"):
        model = torch.compile(model, mode="max-autotune")

    return model


# ─────────────────────────────────────────────────────────────────
#  Validation
# ─────────────────────────────────────────────────────────────────
@torch.no_grad()
def validate(model, val_loader, device, num_classes, ignore_index=255):
    model.eval()
    total_loss = 0.0
    criterion = DiceFocalLoss(num_classes=num_classes)

    all_preds, all_masks = [], []
    for batch in val_loader:
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            outputs = model(images)
            loss = criterion(outputs, masks)

        total_loss += loss.item()
        preds = outputs.argmax(dim=1)
        all_preds.append(preds.cpu())
        all_masks.append(masks.cpu())

    all_preds = torch.cat(all_preds, dim=0)
    all_masks = torch.cat(all_masks, dim=0)
    metrics = compute_miou(all_preds, all_masks, num_classes, ignore_index)

    avg_loss = total_loss / len(val_loader)
    metrics["val_loss"] = avg_loss
    return metrics


# ─────────────────────────────────────────────────────────────────
#  Training loop
# ─────────────────────────────────────────────────────────────────
def train_one_epoch(model, train_loader, criterion, optimizer, scheduler,
                    device, epoch, grad_accum_steps, max_grad_norm,
                    scaler, global_step):
    model.train()
    running_loss = 0.0
    optimizer.zero_grad()

    pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
    for step, batch in enumerate(pbar):
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss = loss / grad_accum_steps

        scaler.scale(loss).backward()

        if (step + 1) % grad_accum_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            scheduler.step()

        running_loss += loss.item() * grad_accum_steps
        pbar.set_postfix(loss=f"{running_loss / (step + 1):.4f}")
        global_step += 1

    # 若 steps 不能整除 grad_accum_steps，避免本 epoch 末尾梯度被丢弃
    n_steps = len(train_loader)
    if n_steps > 0 and (n_steps % grad_accum_steps) != 0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
        scheduler.step()

    return running_loss / len(train_loader), global_step


# ─────────────────────────────────────────────────────────────────
#  Checkpointing
# ─────────────────────────────────────────────────────────────────
def save_checkpoint(model, optimizer, scheduler, epoch, best_miou,
                    config, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "epoch": epoch,
        "best_miou": best_miou,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "config": config,
    }
    torch.save(checkpoint, out_path)
    print(f"  ✓ Checkpoint saved: {out_path}")


# ─────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(description="Train SegFormer on BDD100K")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "train.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--gpus", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--encoder_weights_path", type=Path, default=None,
                        help="Local path to encoder pretrained weights (safetensors or pytorch .pt file)")
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    epochs = args.epochs if args.epochs is not None else _cfg_int(cfg.get("epochs"), 50)
    batch_size = args.batch_size if args.batch_size is not None else _cfg_int(cfg.get("batch_size"), 24)
    lr = args.lr if args.lr is not None else _cfg_float(cfg.get("lr"), 0.002)
    weight_decay = _cfg_float(cfg.get("weight_decay"), 1e-4)
    max_grad_norm = _cfg_float(cfg.get("max_grad_norm"), 1.0)
    grad_accum_steps = _cfg_int(cfg.get("grad_accumulation_steps"), 2)
    warmup_epochs = _cfg_int(cfg.get("warmup_epochs"), 5)
    enc_w = cfg.get("encoder_weights", "imagenet")
    if enc_w in (None, "none", "None", "null", False, ""):
        encoder_weights = None
    else:
        encoder_weights = enc_w
    # 方案一：支持从本地路径加载预训练权重
    # 命令行参数优先，其次配置文件
    if args.encoder_weights_path is not None:
        encoder_weights_path = args.encoder_weights_path
    else:
        enc_path = cfg.get("encoder_weights_path", None)
        encoder_weights_path = Path(enc_path) if enc_path else None
    num_classes = _cfg_int(cfg.get("num_classes"), 7)
    img_size = tuple(int(x) for x in cfg.get("img_size", [720, 1280]))
    compile_model = _cfg_bool(cfg.get("compile"), True)
    checkpoint_dir = Path(cfg.get("checkpoint_dir", "./checkpoints"))
    log_dir = Path(cfg.get("log_dir", "./logs"))
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(f"cuda:{args.gpus}" if torch.cuda.is_available() else "cpu")
    print("=" * 60)
    print("  SegFormer-B0 Training  (BF16 AMP + torch.compile)")
    print("=" * 60)
    print(f"  Device       : {device}")
    print(f"  Batch size   : {batch_size}  (effective × {grad_accum_steps} = {batch_size * grad_accum_steps})")
    print(f"  Image size   : {img_size}")
    print(f"  Epochs       : {epochs}")
    print(f"  LR           : {lr}")
    print(f"  Compile      : {compile_model}")
    print(f"  Workers      : {args.workers}")
    if encoder_weights_path:
        print(f"  Encoder Weights: {encoder_weights_path} (local)")
    else:
        print(f"  Encoder Weights: {encoder_weights or 'None (scratch)'}")
    print("=" * 60)

    # Model
    model = build_model(num_classes, compile_model,
                        encoder_weights=encoder_weights,
                        encoder_weights_path=encoder_weights_path).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Model params : {total_params / 1e6:.2f}M")

    # Data
    train_ds = BDD100KSplitDataset(
        img_size=img_size, split="train",
        mask_dir=ROOT / "datasets" / "labels_7class",
    )
    val_ds = BDD100KSplitDataset(
        img_size=img_size, split="val",
        mask_dir=ROOT / "datasets" / "labels_7class",
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=True)

    # Loss, optimizer, scheduler
    criterion = DiceFocalLoss(num_classes=num_classes)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = epochs * len(train_loader) // grad_accum_steps
    warmup_steps = warmup_epochs * len(train_loader) // grad_accum_steps

    def warmup_lambda(step):
        # Warmup: 0 → 1 (step 0 ~ warmup_steps)
        if step <= warmup_steps:
            return float(step) / warmup_steps
        # Cosine decay: 1 → 0, 衔接 warmup 末尾的 factor=1.0
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return (1.0 + math.cos(math.pi * progress)) / 2.0

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=warmup_lambda)
    scaler = torch.amp.GradScaler("cuda")

    # Resume
    start_epoch = 0
    best_miou = 0.0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=False)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_miou = ckpt.get("best_miou", 0.0)
        print(f"Resumed from epoch {start_epoch}, best mIoU={best_miou:.4f}")

    writer = SummaryWriter(log_dir=str(log_dir))
    global_step = 0

    # Training
    for epoch in range(start_epoch, epochs):
        epoch_start = time.time()

        train_loss, global_step = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler,
            device, epoch + 1, grad_accum_steps, max_grad_norm,
            scaler, global_step,
        )

        val_metrics = validate(model, val_loader, device, num_classes)

        elapsed = time.time() - epoch_start
        current_lr = optimizer.param_groups[0]["lr"]

        print(f"\nEpoch {epoch+1}/{epochs}  ({elapsed:.1f}s)  LR={current_lr:.2e}")
        print(f"  Train loss : {train_loss:.4f}")
        print(f"  Val loss   : {val_metrics['val_loss']:.4f}")
        print(f"  Pixel Acc  : {val_metrics['pixel_accuracy']:.4f}")
        print(f"  mIoU       : {val_metrics['miou']:.4f}")

        writer.add_scalar("Loss/train", train_loss, epoch + 1)
        writer.add_scalar("Loss/val", val_metrics["val_loss"], epoch + 1)
        writer.add_scalar("Metrics/pixel_accuracy", val_metrics["pixel_accuracy"], epoch + 1)
        writer.add_scalar("Metrics/miou", val_metrics["miou"], epoch + 1)
        writer.add_scalar("LR", current_lr, epoch + 1)

        # Save best
        if val_metrics["miou"] > best_miou:
            best_miou = val_metrics["miou"]
            save_checkpoint(
                model, optimizer, scheduler, epoch, best_miou,
                cfg, checkpoint_dir / "checkpoint_best.pt",
            )

        # Periodic save
        if (epoch + 1) % 10 == 0:
            save_checkpoint(
                model, optimizer, scheduler, epoch, best_miou,
                cfg, checkpoint_dir / f"checkpoint_epoch_{epoch+1}.pt",
            )

        torch.cuda.empty_cache()

    writer.close()
    print(f"\nTraining complete. Best mIoU: {best_miou:.4f}")


if __name__ == "__main__":
    main()
