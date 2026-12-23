"""
Step 3: Controlled training script for Baseline YOLO26 vs. YOLO26 + CBAM.

All runs share IDENTICAL data split, seed, image size, optimizer, LR schedule,
batch size, and augmentations so the architecture comparison is fair.

Examples:
    # Train Baseline YOLO26n (100 epochs)
    python scripts/03_train.py --variant baseline --scale n --epochs 100

    # Train YOLO26n + CBAM (Neck)
    python scripts/03_train.py --variant neck --scale n --epochs 100

    # Train YOLO26n + CBAM (Full: Backbone + Neck)
    python scripts/03_train.py --variant full --scale n --epochs 100
"""

import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics import YOLO
from src.yolo26_cbam import build_yolo26_cbam, register_cbam


DATA_YAML = ROOT / "data/aquarium/data.yaml"
RUNS_DIR = ROOT / "results/runs"


def get_run_name(variant: str, scale: str, custom_name: str | None) -> str:
    if custom_name:
        return custom_name
    if variant == "baseline":
        return f"baseline_yolo26{scale}"
    if variant == "resneck":
        return f"yolo26{scale}_rescbam_neck"
    return f"yolo26{scale}_cbam_{variant}"


def main():
    parser = argparse.ArgumentParser(description="Train Baseline YOLO26 or YOLO26+CBAM on Aquarium dataset.")
    parser.add_argument("--variant", choices=["baseline", "neck", "resneck", "full"], required=True,
                        help="Model variant: 'baseline', 'neck' (3 CBAM), 'resneck' (3 Residual CBAM), or 'full' (6 CBAM).")
    parser.add_argument("--scale", choices=["n", "s", "m", "l", "x"], default="n",
                        help="YOLO26 compound scale (default: 'n').")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (fits comfortably in 8GB VRAM).")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image resolution.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--patience", type=int, default=30, help="Early stopping patience (epochs).")
    parser.add_argument("--workers", type=int, default=2, help="DataLoader worker processes (safe on Windows).")
    parser.add_argument("--device", type=str, default="0", help="GPU index ('0') or 'cpu'.")
    parser.add_argument("--name", type=str, default=None, help="Optional custom run folder name.")
    parser.add_argument("--no-pretrained", action="store_true", help="Train from scratch (NOT recommended for 638 images).")
    args = parser.parse_args()

    register_cbam()
    run_name = get_run_name(args.variant, args.scale, args.name)
    pretrained = not args.no_pretrained

    print(f"\n====================================================")
    print(f"Starting Run: {run_name}")
    print(f"Variant={args.variant} | Scale={args.scale} | Pretrained={pretrained}")
    print(f"Epochs={args.epochs} | Batch={args.batch} | ImgSz={args.imgsz} | Seed={args.seed}")
    print(f"====================================================\n")

    if args.variant == "baseline":
        model = YOLO(f"yolo26{args.scale}.pt" if pretrained else f"yolo26{args.scale}.yaml")
    else:
        model = build_yolo26_cbam(variant=args.variant, scale=args.scale, pretrained=pretrained, verbose=True)

    t0 = time.time()
    model.train(
        data=str(DATA_YAML),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        seed=args.seed,
        deterministic=True,
        patience=args.patience,
        workers=args.workers,
        device=args.device,
        project=str(RUNS_DIR),
        name=run_name,
        exist_ok=True,
        plots=True,
        save=True,
        amp=True,         # Mixed precision (fast & low VRAM on RTX 5060)
        cos_lr=True,      # Smooth cosine learning rate decay
        pretrained=pretrained, # Loads checkpoint weights cleanly (both baseline and CBAM init.pt)
        # Keep augmentations identical across all variants
        mosaic=1.0,
        close_mosaic=10,
    )
    elapsed_min = (time.time() - t0) / 60.0
    print(f"\nFinished '{run_name}' in {elapsed_min:.2f} minutes.")
    print(f"Best weights saved at: {RUNS_DIR / run_name / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
