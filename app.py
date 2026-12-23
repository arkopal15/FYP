"""
Interactive Streamlit Demo: Compare Baseline YOLO26 vs. YOLO26 + CBAM.

Launch command:
    D:\FYP\.venv\Scripts\streamlit.exe run D:\FYP\app.py
"""

from collections import Counter
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.yolo26_cbam import load_yolo_model

st.set_page_config(page_title="Aquarium Object Detection — YOLO26 vs CBAM", layout="wide")
st.title("Aquarium Object Detection: YOLO26 vs. YOLO26 + CBAM")
st.caption("Final Year Project interactive comparison demo — upload an aquarium image or pick a test sample.")

AVAILABLE_MODELS = {
    "Baseline YOLO26n": ROOT / "results/runs/baseline_yolo26n/weights/best.pt",
    "YOLO26n + CBAM (Neck)": ROOT / "results/runs/yolo26n_cbam_neck/weights/best.pt",
    "YOLO26n + CBAM (Backbone+Neck)": ROOT / "results/runs/yolo26n_cbam_full/weights/best.pt",
    "YOLO26n + ResCBAM (Neck)": ROOT / "results/runs/yolo26n_rescbam_neck/weights/best.pt",
}


@st.cache_resource
def get_model(path_str: str):
    return load_yolo_model(path_str)


def run_detection(model_path: Path, img_bgr: np.ndarray, conf: float, imgsz: int):
    model = get_model(str(model_path))
    result = model.predict(source=img_bgr, conf=conf, imgsz=imgsz, verbose=False)[0]
    annotated_bgr = result.plot()
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    counts = Counter()
    if result.boxes is not None and len(result.boxes) > 0:
        for cls_id in result.boxes.cls.cpu().numpy().astype(int):
            counts[result.names[cls_id]] += 1
    latency_ms = sum(result.speed.values()) if result.speed else 0.0
    return annotated_rgb, dict(sorted(counts.items())), latency_ms


existing = {k: v for k, v in AVAILABLE_MODELS.items() if v.exists()}
if not existing:
    st.error("No trained model weights found in `results/runs/`. Run `scripts/03_train.py` first.")
    st.stop()

with st.sidebar:
    st.header("Settings")
    conf = st.slider("Confidence Threshold", 0.05, 0.95, 0.25, 0.05)
    imgsz = st.select_slider("Image Size", options=[416, 512, 640, 800], value=640)
    selected_names = st.multiselect(
        "Models to Compare",
        options=list(existing.keys()),
        default=list(existing.keys())[:2],
    )
    st.markdown("---")
    st.markdown("**Tip:** Lower confidence reveals more uncertain objects (higher recall, lower precision). Raise it for cleaner detections.")

source_mode = st.radio("Image Source", ["Pick a held-out test image", "Upload your own image"], horizontal=True)
img_bgr = None
img_label = ""

if source_mode == "Pick a held-out test image":
    test_dir = ROOT / "data/aquarium/test/images"
    test_imgs = sorted(test_dir.glob("*.jpg")) + sorted(test_dir.glob("*.png"))
    if test_imgs:
        choice = st.selectbox("Select test image", options=test_imgs, format_func=lambda p: p.name)
        img_bgr = cv2.imread(str(choice))
        img_label = choice.name
else:
    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])
    if uploaded is not None:
        pil_img = Image.open(uploaded).convert("RGB")
        img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        img_label = uploaded.name

if img_bgr is not None and selected_names:
    st.subheader(f"Results for: `{img_label}`")
    cols = st.columns(len(selected_names))
    summary_rows = []

    for col, name in zip(cols, selected_names):
        with col:
            annotated_rgb, counts, latency_ms = run_detection(existing[name], img_bgr, conf, imgsz)
            st.markdown(f"**{name}**")
            st.image(annotated_rgb, use_container_width=True)
            total = sum(counts.values())
            st.caption(f"Total detections: **{total}** | Time: **{latency_ms:.1f} ms**")
            if counts:
                st.json(counts)
            else:
                st.info("No detections above threshold.")
            row = {"Model": name, "Total": total, "Time (ms)": round(latency_ms, 1)}
            row.update(counts)
            summary_rows.append(row)

    st.subheader("Detection Count Comparison")
    st.dataframe(pd.DataFrame(summary_rows).fillna(0), use_container_width=True)
elif not selected_names:
    st.warning("Please select at least one model from the sidebar.")
