"""
Step 1: Exploratory Data Analysis (EDA) for the Aquarium Combined v6 dataset.

What this script checks and generates:
1. Image & label counts per split (train / valid / test)
2. Data integrity checks (missing labels, empty labels, corrupt images, invalid boxes)
3. Class distribution (instance counts & image counts per class across splits)
4. Bounding box statistics (width, height, area, COCO small/medium/large breakdown)
5. Annotated sample grid image showing ground-truth bounding boxes

Outputs are saved in D:/FYP/results/eda/
"""

from pathlib import Path
from collections import Counter, defaultdict
import json
import random

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml


DATASET_ROOT = Path("D:/FYP/data/aquarium")
DATA_YAML = DATASET_ROOT / "data.yaml"
OUT_DIR = Path("D:/FYP/results/eda")
OUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Fixed distinct colors (BGR for OpenCV) for the 7 aquarium classes
PALETTE_BGR = [
    (255, 165, 0),   # 0: fish      (blue-orange / sky-ish)
    (255, 105, 180), # 1: jellyfish (pink)
    (80, 200, 120),  # 2: penguin   (green)
    (0, 140, 255),   # 3: puffin    (orange)
    (0, 0, 230),     # 4: shark     (red)
    (0, 215, 255),   # 5: starfish  (gold)
    (180, 80, 200),  # 6: stingray  (purple)
]


def load_class_names(yaml_path: Path) -> dict[int, str]:
    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    names = cfg["names"]
    if isinstance(names, list):
        return {i: n for i, n in enumerate(names)}
    return {int(k): v for k, v in names.items()}


def analyze_split(split: str, class_names: dict[int, str]):
    img_dir = DATASET_ROOT / split / "images"
    lbl_dir = DATASET_ROOT / split / "labels"

    images = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS])
    stats = {
        "split": split,
        "num_images": len(images),
        "missing_labels": 0,
        "empty_labels": 0,
        "corrupt_images": 0,
        "invalid_boxes": 0,
        "num_boxes": 0,
        "boxes_per_image": [],
        "class_instances": Counter(),
        "class_images": Counter(),
        "image_sizes": [],
    }
    box_rows = []
    valid_image_paths = []

    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            stats["corrupt_images"] += 1
            continue
        h, w = img.shape[:2]
        stats["image_sizes"].append((w, h))
        valid_image_paths.append(img_path)

        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            stats["missing_labels"] += 1
            stats["boxes_per_image"].append(0)
            continue

        lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            stats["empty_labels"] += 1
            stats["boxes_per_image"].append(0)
            continue

        seen_classes = set()
        img_box_count = 0
        for ln in lines:
            parts = ln.split()
            if len(parts) != 5:
                stats["invalid_boxes"] += 1
                continue
            cls_id = int(parts[0])
            cx, cy, bw, bh = map(float, parts[1:])
            if cls_id not in class_names or not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
                stats["invalid_boxes"] += 1
                continue

            img_box_count += 1
            stats["num_boxes"] += 1
            stats["class_instances"][cls_id] += 1
            seen_classes.add(cls_id)

            # Scale box area to 640x640 equivalent for standard COCO size buckets
            area_640 = (bw * 640) * (bh * 640)
            if area_640 < 32 ** 2:
                size_bucket = "small"
            elif area_640 < 96 ** 2:
                size_bucket = "medium"
            else:
                size_bucket = "large"

            box_rows.append({
                "split": split,
                "class_id": cls_id,
                "class_name": class_names[cls_id],
                "cx": cx,
                "cy": cy,
                "bw": bw,
                "bh": bh,
                "area_norm": bw * bh,
                "aspect_ratio": bw / max(bh, 1e-6),
                "area_640": area_640,
                "size_bucket": size_bucket,
                "img_w": w,
                "img_h": h,
            })

        for c in seen_classes:
            stats["class_images"][c] += 1
        stats["boxes_per_image"].append(img_box_count)

    return stats, box_rows, valid_image_paths


def plot_class_distribution(all_stats: list[dict], class_names: dict[int, str]):
    classes = [class_names[i] for i in range(len(class_names))]
    splits = [s["split"] for s in all_stats]
    colors = ["#2563EB", "#10B981", "#F59E0B"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Left: grouped bars by split
    x = np.arange(len(classes))
    width = 0.25
    for idx, (st, color) in enumerate(zip(all_stats, colors)):
        vals = [st["class_instances"].get(i, 0) for i in range(len(classes))]
        bars = axes[0].bar(x + (idx - 1) * width, vals, width, label=st["split"], color=color)
        for b in bars:
            h = b.get_height()
            if h > 0:
                axes[0].text(b.get_x() + b.get_width() / 2, h + 15, f"{int(h)}",
                             ha="center", va="bottom", fontsize=7, rotation=90)

    axes[0].set_title("Bounding Box Instances per Class & Split", fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(classes, rotation=25, ha="right")
    axes[0].set_ylabel("Number of Bounding Boxes")
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    # Right: total class share (horizontal bar)
    totals = [sum(st["class_instances"].get(i, 0) for st in all_stats) for i in range(len(classes))]
    grand_total = sum(totals)
    y = np.arange(len(classes))
    axes[1].barh(y, totals, color="#3B82F6")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(classes)
    axes[1].invert_yaxis()
    axes[1].set_title("Total Class Imbalance (All Splits)", fontweight="bold")
    axes[1].set_xlabel("Total Instances")
    axes[1].grid(axis="x", linestyle="--", alpha=0.4)
    for i, t in enumerate(totals):
        axes[1].text(t + max(totals) * 0.015, i, f"{t} ({t / grand_total * 100:.1f}%)",
                     va="center", fontsize=9)
    axes[1].set_xlim(0, max(totals) * 1.25)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "class_distribution.png", dpi=180)
    plt.close()


def plot_bbox_analysis(df: pd.DataFrame, class_names: dict[int, str]):
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    # 1. Normalized width vs height scatter (sampled for readability)
    sample = df.sample(min(len(df), 2500), random_state=42)
    axes[0, 0].scatter(sample["bw"], sample["bh"], alpha=0.3, s=10, c="#2563EB")
    axes[0, 0].set_title("Bounding Box Width vs Height (Normalized)", fontweight="bold")
    axes[0, 0].set_xlabel("Width (fraction of image)")
    axes[0, 0].set_ylabel("Height (fraction of image)")
    axes[0, 0].grid(alpha=0.3)

    # 2. COCO size buckets overall (at 640x640)
    order = ["small", "medium", "large"]
    counts = df["size_bucket"].value_counts().reindex(order, fill_value=0)
    bars = axes[0, 1].bar(order, counts.values, color=["#EF4444", "#F59E0B", "#10B981"])
    axes[0, 1].set_title("Object Size Distribution (at 640×640)", fontweight="bold")
    axes[0, 1].set_ylabel("Number of Boxes")
    axes[0, 1].set_xlabel("Small (<32²), Medium (32²–96²), Large (≥96²)")
    for b, c in zip(bars, counts.values):
        axes[0, 1].text(b.get_x() + b.get_width() / 2, c + 30,
                        f"{c}\n({c / len(df) * 100:.1f}%)", ha="center", va="bottom", fontsize=9)
    axes[0, 1].set_ylim(0, max(counts.values) * 1.18)
    axes[0, 1].grid(axis="y", linestyle="--", alpha=0.4)

    # 3. Object centers heatmap (where objects appear)
    hmap, _, _ = np.histogram2d(df["cx"], df["cy"], bins=25, range=[[0, 1], [0, 1]])
    im = axes[1, 0].imshow(hmap.T, origin="upper", extent=[0, 1, 1, 0], cmap="magma")
    axes[1, 0].set_title("Heatmap of Object Centers (All Splits)", fontweight="bold")
    axes[1, 0].set_xlabel("x_center")
    axes[1, 0].set_ylabel("y_center")
    plt.colorbar(im, ax=axes[1, 0], fraction=0.046, pad=0.04)

    # 4. Size bucket breakdown per class (percentage stacked)
    ct = pd.crosstab(df["class_name"], df["size_bucket"], normalize="index") * 100
    ct = ct.reindex(columns=order, fill_value=0)
    ct = ct.reindex([class_names[i] for i in range(len(class_names))])
    ct.plot(kind="barh", stacked=True, ax=axes[1, 1],
            color=["#EF4444", "#F59E0B", "#10B981"], edgecolor="white")
    axes[1, 1].invert_yaxis()
    axes[1, 1].set_title("Object Size Mix per Class (%)", fontweight="bold")
    axes[1, 1].set_xlabel("Percentage of Boxes")
    axes[1, 1].set_ylabel("")
    axes[1, 1].legend(title="Size", loc="lower right")

    plt.tight_layout()
    plt.savefig(OUT_DIR / "bbox_analysis.png", dpi=180)
    plt.close()


def save_sample_grid(image_paths: list[Path], split: str, class_names: dict[int, str], count: int = 9):
    rng = random.Random(42)
    chosen = rng.sample(image_paths, min(count, len(image_paths)))
    lbl_dir = DATASET_ROOT / split / "labels"

    cols = 3
    rows = (len(chosen) + cols - 1) // cols
    cell_w, cell_h = 480, 360
    canvas = np.full((rows * cell_h, cols * cell_w, 3), 245, dtype=np.uint8)

    for idx, img_path in enumerate(chosen):
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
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
                color = PALETTE_BGR[cls_id % len(PALETTE_BGR)]
                cv2.rectangle(img, (x1, y1), (x2, y2), color, max(2, w // 400))
                label = class_names[cls_id]
                cv2.putText(img, label, (x1, max(18, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, max(0.5, w / 1600), color, 2, cv2.LINE_AA)

        # Letterbox resize into cell
        scale = min(cell_w / w, cell_h / h)
        nw, nh = int(w * scale), int(h * scale)
        resized = cv2.resize(img, (nw, nh))
        r, c = divmod(idx, cols)
        y_off = r * cell_h + (cell_h - nh) // 2
        x_off = c * cell_w + (cell_w - nw) // 2
        canvas[y_off:y_off + nh, x_off:x_off + nw] = resized

    cv2.imwrite(str(OUT_DIR / f"sample_grid_{split}.jpg"), canvas)


def main():
    class_names = load_class_names(DATA_YAML)
    all_stats = []
    all_boxes = []
    train_images = []

    print("=== Aquarium Combined v6 EDA ===")
    for split in ["train", "valid", "test"]:
        st, rows, img_paths = analyze_split(split, class_names)
        all_stats.append(st)
        all_boxes.extend(rows)
        if split == "train":
            train_images = img_paths
        sizes_arr = np.array(st["image_sizes"])
        w_min, h_min = sizes_arr.min(axis=0)
        w_max, h_max = sizes_arr.max(axis=0)
        avg_boxes = np.mean(st["boxes_per_image"])
        print(
            f"[{split:5s}] images={st['num_images']:3d} | boxes={st['num_boxes']:4d} "
            f"| avg_boxes/img={avg_boxes:.2f} | missing_lbl={st['missing_labels']} "
            f"| empty_lbl={st['empty_labels']} | corrupt={st['corrupt_images']} "
            f"| invalid_box={st['invalid_boxes']} | size_range=({w_min}x{h_min}..{w_max}x{h_max})"
        )

    df = pd.DataFrame(all_boxes)
    plot_class_distribution(all_stats, class_names)
    plot_bbox_analysis(df, class_names)
    save_sample_grid(train_images, "train", class_names, count=9)

    # Save JSON summary for report/docs
    summary = {
        "classes": class_names,
        "total_images": sum(s["num_images"] for s in all_stats),
        "total_boxes": int(len(df)),
        "size_buckets_640": df["size_bucket"].value_counts().to_dict(),
        "splits": [
            {
                "split": s["split"],
                "num_images": s["num_images"],
                "num_boxes": s["num_boxes"],
                "missing_labels": s["missing_labels"],
                "empty_labels": s["empty_labels"],
                "corrupt_images": s["corrupt_images"],
                "invalid_boxes": s["invalid_boxes"],
                "avg_boxes_per_image": round(float(np.mean(s["boxes_per_image"])), 2),
                "class_instances": {class_names[k]: int(v) for k, v in sorted(s["class_instances"].items())},
            }
            for s in all_stats
        ],
    }
    (OUT_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nTotal boxes per class:")
    print(df["class_name"].value_counts().to_string())
    print("\nCOCO size buckets at 640x640:")
    print(df["size_bucket"].value_counts().to_string())
    print(f"\nSaved EDA outputs to: {OUT_DIR}")


if __name__ == "__main__":
    main()
