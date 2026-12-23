"""
Step 5: Easy CLI inference script for Baseline YOLO26 or YOLO26 + CBAM.

Examples:
    # Run baseline on a single image
    python scripts/05_predict.py --weights results/runs/baseline_yolo26n/weights/best.pt --source path/to/image.jpg

    # Run CBAM model on the test images folder with confidence threshold 0.35
    python scripts/05_predict.py --weights results/runs/yolo26n_cbam_neck/weights/best.pt --source data/aquarium/test/images --conf 0.35

    # Run on a video
    python scripts/05_predict.py --weights results/runs/baseline_yolo26n/weights/best.pt --source fish_tank.mp4
"""

import argparse
from pathlib import Path
import sys

# Ensure project root is importable so `src.yolo26_cbam` can be found from anywhere
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.yolo26_cbam import load_yolo_model


def main():
    parser = argparse.ArgumentParser(description="Run Aquarium Object Detection inference.")
    parser.add_argument("--weights", type=str, required=True, help="Path to trained .pt weights.")
    parser.add_argument("--source", type=str, required=True, help="Image, folder, video path, or webcam index (0).")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (0.0 to 1.0).")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument("--project", type=str, default="results/predictions", help="Output root directory.")
    parser.add_argument("--name", type=str, default="predict", help="Subfolder name inside --project.")
    parser.add_argument("--device", type=str, default="0", help="Device: '0' for GPU, 'cpu' for CPU.")
    args = parser.parse_args()

    # Register CBAM before loading any .pt file that contains CBAM layers
    model = load_yolo_model(args.weights)
    source = int(args.source) if args.source.isdigit() else args.source

    results = model.predict(
        source=source,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        save=True,
        project=args.project,
        name=args.name,
        exist_ok=True,
    )

    total_dets = sum(len(r.boxes) for r in results if r.boxes is not None)
    print(f"\nDone! Processed {len(results)} item(s), detected {total_dets} object(s).")
    print(f"Annotated outputs saved to: {Path(args.project) / args.name}")


if __name__ == "__main__":
    main()
