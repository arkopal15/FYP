# Aquarium Object Detection — Final Year Project (`YOLO26` vs. `YOLO26 + CBAM`)

End-to-end object detection project built on the **Aquarium Combined v6** dataset (`638` images, `4,819` bounding boxes, `7` marine classes: `fish`, `jellyfish`, `penguin`, `puffin`, `shark`, `starfish`, `stingray`).

Includes a clean, reproducible **CBAM** (and identity-initialized **ResCBAM**) integration into **Ultralytics YOLO26** with smart layer-remapped pretrained weight transfer — **without modifying any files in `site-packages`**.

> **Want everything in one file?** Open **[Aquarium_YOLO26_CBAM_FYP.ipynb](Aquarium_YOLO26_CBAM_FYP.ipynb)** — a single, pre-executed Jupyter notebook containing all code, tables, and 11 comparison graphs.
>
> **New to object detection?** Start with **[docs/LEARNING_GUIDE.md](docs/LEARNING_GUIDE.md)** — it explains object detection, YOLO26, CBAM, metrics, code structure, modification recipes, and viva Q&A from scratch.

---

## Final Results — Held-Out TEST Set (63 unseen images, 584 boxes)

| Model | Params (fused) | Size | Speed (RTX 5060) | Precision | Recall | **F1** | **mAP@0.5** | **mAP@0.5:0.95** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline `YOLO26n`** | 2,391,193 | 5.20 MB | 11.59 ms (**86.3 FPS**) | **0.8905** | 0.7371 | 0.8066 | **0.8145** | **0.5058** |
| **`YOLO26n + CBAM (Neck)`** | 2,387,247 | 5.16 MB | 12.36 ms (80.9 FPS) | 0.8435 | 0.7571 | 0.7980 | 0.8079 | 0.4869 |
| **`YOLO26n + CBAM (Full)`** | 2,399,829 | 5.20 MB | 13.80 ms (72.4 FPS) | 0.8694 | **0.7617** | **0.8120** | 0.8085 | 0.4942 |
| **`YOLO26n + ResCBAM (Neck)`** | 2,387,250 | 5.17 MB | 12.46 ms (80.3 FPS) | 0.8037 | 0.7343 | 0.7674 | 0.7955 | 0.5020 |

### Key Takeaways
- **`CBAM (Full)`** achieved the **highest Recall (`0.7617`, +2.46%)** and **highest F1-score (`0.8120`, +0.54%)** on the unseen test set, and boosted the 3 largest classes significantly:
  - `fish` (249 boxes): **+4.07%** AP@0.5 (`0.7453 → 0.7860`)
  - `jellyfish` (154 boxes): **+4.15%** AP@0.5 with `CBAM (Neck)` (`0.8629 → 0.9044`)
  - `penguin` (82 boxes): **+5.27%** AP@0.5 with `CBAM (Neck)` (`0.7593 → 0.8120`)
- **Baseline `YOLO26n`** kept a slight edge on macro `mAP@0.5` (`0.8145` vs. `0.8085`) and `mAP@0.5:0.95` (`0.5058` vs. `0.5020`) — largely because YOLO26 already contains `C2PSA` self-attention, and macro-mAP weights the tiny `starfish` test class (only 11 boxes) equally with `fish` (249 boxes).
- **`ResCBAM (Neck)`** (identity-initialized with learnable `α=0`) fixed standard CBAM's initialization shock (Epoch 1 `mAP@0.5` rose `0.0143 → 0.0528`) and reached the **highest Validation `mAP@0.5` (`0.7943`)**.

---

## Project Structure

```text
D:\FYP\
├── data\aquarium\              # Extracted dataset (train/valid/test + fixed data.yaml)
├── src\
│   ├── cbam.py                 # CBAM & ResCBAM PyTorch modules
│   └── yolo26_cbam.py          # Runtime Ultralytics registration + weight transfer
├── configs\
│   ├── yolo26_cbam_neck.yaml   # 3 CBAM blocks on Neck P3/P4/P5 before Detect
│   ├── yolo26_cbam_full.yaml   # 6 CBAM blocks (Backbone + Neck)
│   └── yolo26_rescbam_neck.yaml# 3 identity-initialized ResCBAM blocks on Neck
├── scripts\
│   ├── 01_eda.py               # Exploratory data analysis & charts
│   ├── 02_verify_models.py     # Architecture, param, weight-transfer & reload checks
│   ├── 03_train.py             # Controlled trainer (baseline / neck / full / resneck)
│   ├── 04_evaluate_compare.py  # Val/test evaluation, latency benchmark & plots
│   └── 05_predict.py           # CLI inference on images, folders, video, or webcam
├── app.py                      # Interactive Streamlit side-by-side comparison demo
├── docs\LEARNING_GUIDE.md      # Complete beginner-to-viva guide
└── results\
    ├── eda\                    # Class distribution, bbox size analysis, sample grid
    ├── runs\                   # Best weights (best.pt), logs & confusion matrices
    └── comparison\             # CSV/JSON summaries, curves, bars & side-by-side visuals
```

---

## Quick Start Commands

```powershell
# 1. Run EDA
D:\FYP\.venv\Scripts\python.exe D:\FYP\scripts\01_eda.py

# 2. Verify architectures & pretrained weight transfer
D:\FYP\.venv\Scripts\python.exe D:\FYP\scripts\02_verify_models.py

# 3. Train any variant (baseline | neck | full | resneck)
D:\FYP\.venv\Scripts\python.exe D:\FYP\scripts\03_train.py --variant baseline --scale n --epochs 100
D:\FYP\.venv\Scripts\python.exe D:\FYP\scripts\03_train.py --variant neck --scale n --epochs 100
D:\FYP\.venv\Scripts\python.exe D:\FYP\scripts\03_train.py --variant full --scale n --epochs 100
D:\FYP\.venv\Scripts\python.exe D:\FYP\scripts\03_train.py --variant resneck --scale n --epochs 100

# 4. Evaluate all trained models & regenerate comparison charts
D:\FYP\.venv\Scripts\python.exe D:\FYP\scripts\04_evaluate_compare.py

# 5. Predict on any new image / folder / video
D:\FYP\.venv\Scripts\python.exe D:\FYP\scripts\05_predict.py --weights D:\FYP\results\runs\yolo26n_cbam_full\weights\best.pt --source path\to\image.jpg --conf 0.25

# 6. Launch the interactive side-by-side web demo
D:\FYP\.venv\Scripts\streamlit.exe run D:\FYP\app.py
```

---

## Key Visual Outputs
- EDA: [class_distribution.png](results/eda/class_distribution.png), [bbox_analysis.png](results/eda/bbox_analysis.png), [sample_grid_train.jpg](results/eda/sample_grid_train.jpg)
- Comparison: [metrics_bar_comparison.png](results/comparison/metrics_bar_comparison.png), [per_class_ap50_comparison.png](results/comparison/per_class_ap50_comparison.png), [training_curves_comparison.png](results/comparison/training_curves_comparison.png), [predictions_side_by_side.jpg](results/comparison/predictions_side_by_side.jpg)

Dataset license: **CC BY 4.0** (Roboflow — `brad-dwyer/aquarium-combined` v6).
