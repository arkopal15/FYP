"""
Step 2: Sanity-check all 3 model architectures before training.

Verifies:
1. Baseline YOLO26n, YOLO26n+CBAM (Neck), and YOLO26n+CBAM (Full) build cleanly
2. Forward pass succeeds on a dummy (1, 3, 640, 640) tensor
3. Exact parameter count, GFLOPs, and CBAM overhead (%)
4. Pretrained COCO weight transfer ratio (%)
5. Checkpoint save -> reload roundtrip works for CBAM models
"""

from pathlib import Path
import sys
import tempfile

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics import YOLO
from src.yolo26_cbam import build_yolo26_cbam, load_yolo_model, register_cbam


def inspect_model(name: str, model: YOLO):
    params = sum(p.numel() for p in model.model.parameters())
    gflops = None
    try:
        info = model.model.info(detailed=False, verbose=False)
        if isinstance(info, (tuple, list)) and len(info) >= 4:
            gflops = float(info[3])
    except Exception:
        pass

    model.model.eval()
    x = torch.zeros(1, 3, 640, 640)
    with torch.no_grad():
        y = model.model(x)
    out_desc = type(y).__name__
    if isinstance(y, (tuple, list)) and len(y) > 0 and torch.is_tensor(y[0]):
        out_desc = f"{type(y).__name__} len={len(y)}, y[0]={tuple(y[0].shape)}"
    elif torch.is_tensor(y):
        out_desc = f"Tensor {tuple(y.shape)}"

    print(f"  {name:<26s} | params={params:>10,} | GFLOPs={str(round(gflops, 2) if gflops else 'n/a'):>6s} | out={out_desc}")
    return params, gflops


def main():
    register_cbam()
    print("=== Verifying YOLO26 & YOLO26+CBAM Architectures (scale=n) ===")

    baseline = YOLO("yolo26n.pt")
    p_base, _ = inspect_model("Baseline YOLO26n", baseline)

    cbam_neck = build_yolo26_cbam(variant="neck", scale="n", pretrained=True, verbose=True)
    p_neck, _ = inspect_model("YOLO26n + CBAM (Neck)", cbam_neck)

    cbam_full = build_yolo26_cbam(variant="full", scale="n", pretrained=True, verbose=True)
    p_full, _ = inspect_model("YOLO26n + CBAM (Full)", cbam_full)

    print("\n=== CBAM Overhead Summary ===")
    print(f"  Neck CBAM adds: +{p_neck - p_base:,} params ({(p_neck - p_base) / p_base * 100:.2f}%) relative to COCO 80-cls base")
    print(f"  Full CBAM adds: +{p_full - p_base:,} params ({(p_full - p_base) / p_base * 100:.2f}%) relative to COCO 80-cls base")

    # Verify save + reload roundtrip works cleanly for custom CBAM checkpoint
    print("\n=== Verifying Save/Reload Roundtrip ===")
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "test_cbam.pt"
        torch.save({"model": cbam_neck.model}, ckpt)
        reloaded = load_yolo_model(ckpt)
        reloaded.model.eval()
        with torch.no_grad():
            _ = reloaded.model(torch.zeros(1, 3, 640, 640))
        print(f"  Save & reload roundtrip PASSED: {ckpt.name}")

    print("\nAll architecture checks PASSED!")


if __name__ == "__main__":
    main()
