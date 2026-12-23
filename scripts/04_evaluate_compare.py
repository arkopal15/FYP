"""
Step 4: Comprehensive evaluation, latency benchmarking, and side-by-side comparison.

Evaluates all trained models in `results/runs/` on BOTH:
  - Validation set (`val`)
  - Held-out Test set (`test`)  <-- unbiased final FYP numbers

Saves to `results/comparison/`:
  - metrics_summary.csv / metrics_summary.json
  - per_class_ap50_test.csv
  - metrics_bar_comparison.png
  - per_class_ap50_comparison.png
  - training_curves_comparison.png
  - predictions_side_by_side.jpg
"""

import argparse
import json
from pathlib import Path
import random
import sys
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.yolo26_cbam import load_yolo_model


DATA_YAML = ROOT / "data/aquarium/data.yaml"
RUNS_DIR = ROOT / "results/runs"
OUT_DIR = ROOT / "results/comparison"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_EXPERIMENTS = [
    ("Baseline YOLO26n", "baseline_yolo26n"),
    ("YOLO26n + CBAM (Neck)", "yolo26n_cbam_neck"),
    ("YOLO26n + CBAM (Full)", "yolo26n_cbam_full"),
    ("YOLO26n + ResCBAM (Neck)", "yolo26n_rescbam_neck"),
]

PALETTE_BGR = [
    (255, 165, 0),
    (255, 105, 180),
    (80, 200, 120),
    (0, 140, 255),
    (0, 0, 230),
    (0, 215, 255),
    (180, 80, 200),
]


def load_class_names(yaml_path: Path) -> list[str]:
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    names = cfg["names"]
    if isinstance(names, list):
        return names
    return [names[i] for i in sorted(names.keys())]


def get_model_complexity(weights_path: Path, imgsz: int = 640):
    model = load_yolo_model(str(weights_path))
    params = sum(p.numel() for p in model.model.parameters())
    size_mb = weights_path.stat().st_size / (1024 * 1024)
    gflops = None
    try:
        # Ultralytics info() returns (layers, params, gradients, gflops)
        info = model.model.info(detailed=False, verbose=False)
        if isinstance(info, (tuple, list)) and len(info) >= 4:
            gflops = float(info[3])
    except Exception:
        pass
    return model, params, gflops, size_mb


def benchmark_latency(model, image_paths: list[Path], imgsz: int = 640, device: str = "0"):
    """Measures pure forward inference latency (ms/image) with GPU warmup."""
    if not image_paths:
        return 0.0, 0.0
    sample = image_paths[: min(len(image_paths), 30)]
    imgs = [cv2.imread(str(p)) for p in sample]

    # Warmup (first few CUDA runs are slower due to kernel initialization)
    for img in imgs[:5]:
        model.predict(source=img, imgsz=imgsz, device=device, verbose=False)
    if torch.cuda.is_available() and device != "cpu":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for img in imgs:
        model.predict(source=img, imgsz=imgsz, device=device, verbose=False)
    if torch.cuda.is_available() and device != "cpu":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    avg_ms = elapsed_ms / len(imgs)
    fps = 1000.0 / max(avg_ms, 1e-6)
    return avg_ms, fps


def evaluate_split(model, split: str, imgsz: int = 640, device: str = "0", save_name: str = "eval"):
    metrics = model.val(
        data=str(DATA_YAML),
        split=split,
        imgsz=imgsz,
        device=device,
        batch=16,
        plots=True,
        verbose=False,
        project=str(OUT_DIR / "val_artifacts"),
        name=f"{save_name}_{split}",
        exist_ok=True,
    )
    p = float(metrics.box.mp)
    r = float(metrics.box.mr)
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    map50 = float(metrics.box.map50)
    map50_95 = float(metrics.box.map)
    ap50_per_class = metrics.box.ap50.tolist() if metrics.box.ap50 is not None else []
    ap_per_class = metrics.box.ap.tolist() if metrics.box.ap is not None else []
    ap_class_indices = metrics.box.ap_class_index.tolist() if metrics.box.ap_class_index is not None else []
    return {
        "precision": p,
        "recall": r,
        "f1": f1,
        "mAP50": map50,
        "mAP50_95": map50_95,
        "ap_class_indices": ap_class_indices,
        "ap50_per_class": ap50_per_class,
        "ap_per_class": ap_per_class,
    }


def plot_training_curves(experiments: list[tuple[str, str]]):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    colors = ["#2563EB", "#10B981", "#F59E0B", "#EF4444"]
    panels = [
        ("metrics/mAP50(B)", "Validation mAP@0.5", axes[0, 0]),
        ("metrics/mAP50-95(B)", "Validation mAP@0.5:0.95", axes[0, 1]),
        ("train/box_loss", "Training Box Loss", axes[1, 0]),
        ("train/cls_loss", "Training Classification Loss", axes[1, 1]),
    ]

    found_any = False
    for idx, (label, folder) in enumerate(experiments):
        csv_path = RUNS_DIR / folder / "results.csv"
        if not csv_path.exists():
            continue
        found_any = True
        df = pd.read_csv(csv_path)
        df.columns = [c.strip() for c in df.columns]
        epochs = df["epoch"]
        c = colors[idx % len(colors)]
        for col_name, title, ax in panels:
            if col_name in df.columns:
                ax.plot(epochs, df[col_name], label=label, color=c, linewidth=2.0)

    if not found_any:
        plt.close()
        return

    for _, title, ax in panels:
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.35, linestyle="--")
        ax.legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "training_curves_comparison.png", dpi=180)
    plt.close()


def plot_metrics_bars(summary_df: pd.DataFrame):
    metric_cols = ["precision", "recall", "f1", "mAP50", "mAP50_95"]
    pretty = ["Precision", "Recall", "F1", "mAP@0.5", "mAP@0.5:0.95"]
    colors = ["#2563EB", "#10B981", "#F59E0B", "#EF4444"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    for ax, split in zip(axes, ["val", "test"]):
        sub = summary_df[summary_df["split"] == split].reset_index(drop=True)
        if sub.empty:
            continue
        x = np.arange(len(metric_cols))
        width = 0.78 / len(sub)
        for i, row in sub.iterrows():
            vals = [row[c] for c in metric_cols]
            offset = (i - (len(sub) - 1) / 2) * width
            bars = ax.bar(x + offset, vals, width, label=row["model"], color=colors[i % len(colors)])
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}",
                        ha="center", va="bottom", fontsize=7.5, rotation=90)
        ax.set_title(f"{split.upper()} Set Metrics Comparison", fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(pretty)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(fontsize=8.5)

    axes[0].set_ylabel("Score (0 to 1)")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "metrics_bar_comparison.png", dpi=180)
    plt.close()


def plot_per_class_ap50(per_class_df: pd.DataFrame):
    colors = ["#2563EB", "#10B981", "#F59E0B", "#EF4444"]
    classes = per_class_df["class"].tolist()
    models = [c for c in per_class_df.columns if c != "class"]

    fig, ax = plt.subplots(figsize=(12, 5.5))
    x = np.arange(len(classes))
    width = 0.78 / len(models)
    for i, m in enumerate(models):
        vals = per_class_df[m].values
        offset = (i - (len(models) - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width, label=m, color=colors[i % len(colors)])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=7.5, rotation=90)

    ax.set_title("Per-Class AP@0.5 on Held-Out TEST Set", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=20, ha="right")
    ax.set_ylabel("AP@0.5")
    ax.set_ylim(0, 1.08)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "per_class_ap50_comparison.png", dpi=180)
    plt.close()


def draw_ground_truth(img_bgr: np.ndarray, lbl_path: Path, class_names: list[str]) -> np.ndarray:
    canvas = img_bgr.copy()
    h, w = canvas.shape[:2]
    if lbl_path.exists():
        for ln in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split()
            if len(parts) != 5:
                continue
            cls_id = int(parts[0])
            cx, cy, bw, bh = map(float, parts[1:])
            x1 = int((cx - bw / 2) * w)
            y1 = int((cy - bh / 2) * h)
            x2 = int((cx + bw / 2) * w)
            y2 = int((cy + bh / 2) * h)
            c = PALETTE_BGR[cls_id % len(PALETTE_BGR)]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), c, max(2, w // 350))
            cv2.putText(canvas, class_names[cls_id], (x1, max(20, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, max(0.5, w / 1400), c, 2, cv2.LINE_AA)
    return canvas


def save_side_by_side_predictions(
    loaded_models: list[tuple[str, object]],
    test_images: list[Path],
    class_names: list[str],
    imgsz: int = 640,
    conf: float = 0.25,
    num_samples: int = 4,
):
    if not test_images or not loaded_models:
        return
    # Pick diverse images containing multiple boxes
    lbl_dir = ROOT / "data/aquarium/test/labels"
    scored = []
    for p in test_images:
        lp = lbl_dir / f"{p.stem}.txt"
        lines = [ln for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()] if lp.exists() else []
        classes = {ln.split()[0] for ln in lines}
        scored.append((len(classes), len(lines), p))
    scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
    # Grab a mix of multi-class crowded and varied scenes
    chosen = [t[2] for t in scored[:num_samples]]

    col_titles = ["Ground Truth"] + [label for label, _ in loaded_models]
    cell_w, cell_h = 440, 330
    header_h = 38
    cols = len(col_titles)
    rows = len(chosen)
    grid = np.full((header_h + rows * cell_h, cols * cell_w, 3), 255, dtype=np.uint8)

    for ci, title in enumerate(col_titles):
        cv2.putText(grid, title, (ci * cell_w + 12, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72, (20, 20, 20), 2, cv2.LINE_AA)

    def fit_cell(img_bgr):
        h, w = img_bgr.shape[:2]
        scale = min(cell_w / w, cell_h / h)
        nw, nh = int(w * scale), int(h * scale)
        res = cv2.resize(img_bgr, (nw, nh))
        cell = np.full((cell_h, cell_w, 3), 240, dtype=np.uint8)
        y0 = (cell_h - nh) // 2
        x0 = (cell_w - nw) // 2
        cell[y0:y0 + nh, x0:x0 + nw] = res
        return cell

    for ri, img_path in enumerate(chosen):
        raw = cv2.imread(str(img_path))
        gt = draw_ground_truth(raw, lbl_dir / f"{img_path.stem}.txt", class_names)
        y_start = header_h + ri * cell_h
        grid[y_start:y_start + cell_h, 0:cell_w] = fit_cell(gt)

        for mi, (_, model) in enumerate(loaded_models, start=1):
            pred = model.predict(source=raw, imgsz=imgsz, conf=conf, verbose=False)[0]
            plotted = pred.plot()
            x_start = mi * cell_w
            grid[y_start:y_start + cell_h, x_start:x_start + cell_w] = fit_cell(plotted)

    cv2.imwrite(str(OUT_DIR / "predictions_side_by_side.jpg"), grid)


def main():
    parser = argparse.ArgumentParser(description="Evaluate and compare YOLO26 vs YOLO26+CBAM models.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold for visual comparisons.")
    args = parser.parse_args()

    class_names = load_class_names(DATA_YAML)
    test_images = sorted((ROOT / "data/aquarium/test/images").glob("*.jpg")) + sorted(
        (ROOT / "data/aquarium/test/images").glob("*.png")
    )

    available = []
    for label, folder in DEFAULT_EXPERIMENTS:
        w = RUNS_DIR / folder / "weights" / "best.pt"
        if w.exists():
            available.append((label, folder, w))

    if not available:
        raise FileNotFoundError(f"No trained best.pt weights found under {RUNS_DIR}")

    # One-time global CUDA warmup so the first evaluated model is not penalized by driver JIT init
    if torch.cuda.is_available() and args.device != "cpu" and test_images:
        _wm = load_yolo_model(str(available[0][2]))
        _wimg = cv2.imread(str(test_images[0]))
        for _ in range(10):
            _wm.predict(source=_wimg, imgsz=args.imgsz, device=args.device, verbose=False)
        torch.cuda.synchronize()
        del _wm

    rows = []
    per_class_test = {"class": class_names}
    loaded_for_vis = []

    for label, folder, w_path in available:
        print(f"\n=== Evaluating: {label} ({w_path}) ===")
        model, params, gflops, size_mb = get_model_complexity(w_path, imgsz=args.imgsz)
        loaded_for_vis.append((label, model))

        avg_ms, fps = benchmark_latency(model, test_images, imgsz=args.imgsz, device=args.device)
        print(f"Params: {params:,} | GFLOPs: {gflops} | Size: {size_mb:.2f} MB | Latency: {avg_ms:.2f} ms ({fps:.1f} FPS)")

        for split in ["val", "test"]:
            m = evaluate_split(model, split=split, imgsz=args.imgsz, device=args.device, save_name=folder)
            print(
                f"  [{split:4s}] P={m['precision']:.4f}  R={m['recall']:.4f}  "
                f"F1={m['f1']:.4f}  mAP@50={m['mAP50']:.4f}  mAP@50-95={m['mAP50_95']:.4f}"
            )
            rows.append({
                "model": label,
                "run_folder": folder,
                "split": split,
                "precision": round(m["precision"], 4),
                "recall": round(m["recall"], 4),
                "f1": round(m["f1"], 4),
                "mAP50": round(m["mAP50"], 4),
                "mAP50_95": round(m["mAP50_95"], 4),
                "params": int(params),
                "gflops": round(gflops, 2) if gflops is not None else None,
                "size_mb": round(size_mb, 2),
                "latency_ms": round(avg_ms, 2),
                "fps": round(fps, 1),
            })
            if split == "test":
                class_ap_map = {class_names[int(ci)]: round(ap, 4) for ci, ap in zip(m["ap_class_indices"], m["ap50_per_class"])}
                per_class_test[label] = [class_ap_map.get(c, 0.0) for c in class_names]

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(OUT_DIR / "metrics_summary.csv", index=False)
    (OUT_DIR / "metrics_summary.json").write_text(summary_df.to_json(orient="records", indent=2), encoding="utf-8")

    per_class_df = pd.DataFrame(per_class_test)
    per_class_df.to_csv(OUT_DIR / "per_class_ap50_test.csv", index=False)

    plot_training_curves([(l, f) for l, f, _ in available])
    plot_metrics_bars(summary_df)
    plot_per_class_ap50(per_class_df)
    save_side_by_side_predictions(loaded_for_vis, test_images, class_names, imgsz=args.imgsz, conf=args.conf)

    print("\n=== Final Test Set Summary ===")
    print(summary_df[summary_df["split"] == "test"].to_string(index=False))
    print("\n=== Per-Class AP@0.5 (TEST Set) ===")
    print(per_class_df.to_string(index=False))
    print(f"\nAll comparison artifacts saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
