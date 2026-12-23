"""
Integration utilities for attaching CBAM to Ultralytics YOLO26 cleanly.

Key design goals (important for FYP reproducibility!):
1. We do NOT modify any files inside `site-packages/ultralytics/`.
   Instead, `register_cbam()` injects `CBAM` into `ultralytics.nn.tasks`
   and wraps `parse_model` at runtime so Ultralytics automatically passes
   `c1 = ch[f]` into `CBAM(c1, reduction, kernel_size)`.
2. We provide **layer-index remapped pretrained weight transfer** so our
   custom YOLO26+CBAM models start from the same COCO-pretrained knowledge
   as baseline YOLO26 — making the comparison scientifically fair!
"""

from pathlib import Path
import torch
import ultralytics.nn.modules as ul_modules
import ultralytics.nn.tasks as ul_tasks
from ultralytics import YOLO

from src.cbam import CBAM, ResCBAM

_REGISTERED = False

# Maps: target_layer_idx -> source_layer_idx in official yolo26.yaml
LAYER_MAPS = {
    "neck": {
        **{i: i for i in range(23)},  # layers 0..22 identical
        26: 23,                        # Detect shifted 23 -> 26
    },
    "resneck": {
        **{i: i for i in range(23)},  # layers 0..22 identical
        26: 23,                        # Detect shifted 23 -> 26
    },
    "full": {
        0: 0, 1: 1, 2: 2, 3: 3, 4: 4,
        # 5 is CBAM (backbone P3)
        6: 5, 7: 6,
        # 8 is CBAM (backbone P4)
        9: 7, 10: 8, 11: 9, 12: 10,
        # 13 is CBAM (backbone P5)
        14: 11, 15: 12, 16: 13, 17: 14, 18: 15, 19: 16,
        20: 17, 21: 18, 22: 19, 23: 20, 24: 21, 25: 22,
        # 26, 27, 28 are CBAM (neck P3, P4, P5)
        29: 23,  # Detect shifted 23 -> 29
    },
}


def register_cbam() -> None:
    """Registers CBAM into Ultralytics at runtime (idempotent)."""
    global _REGISTERED
    if _REGISTERED:
        return

    # Make CBAM & ResCBAM visible inside ultralytics namespaces
    setattr(ul_modules, "CBAM", CBAM)
    setattr(ul_modules, "ResCBAM", ResCBAM)
    setattr(ul_tasks, "CBAM", CBAM)
    setattr(ul_tasks, "ResCBAM", ResCBAM)

    # Also allow PyTorch safe unpickling when loading saved checkpoints
    if hasattr(torch.serialization, "add_safe_globals"):
        try:
            torch.serialization.add_safe_globals([CBAM, ResCBAM])
        except Exception:
            pass

    # Wrap `parse_model` once so any YAML row using CBAM automatically gets `ch[f]`
    orig_parse_model = ul_tasks.parse_model

    def patched_parse_model(d, ch, verbose=True):
        # Temporarily inject `ch[f]` into CBAM YAML rows by rewriting via a hook:
        # We run a tiny pre-pass? No, `ch` evolves per layer!
        # Instead, intercept CBAM creation via a tiny factory wrapper class that
        # records `c1`? Actually we can safely inspect `d`? No, we can execute a
        # tiny wrapper around `CBAM`? Wait: simplest reliable solution is to
        # execute the patched source of parse_model's else-branch by binding a
        # tiny subclass? Even better: compute exact `ch[f]` in a clean local pass
        # ONLY for standard YOLO scales, OR replace the 1-line `elif` in parse_model!
        import inspect, textwrap

        src = inspect.getsource(orig_parse_model)
        needle = "        elif m is torch.nn.BatchNorm2d:\n            args = [ch[f]]"
        replacement = (
            "        elif m in (CBAM, ResCBAM):\n"
            "            c2 = ch[f]\n"
            "            args = [c2, *args]\n"
            "        elif m is torch.nn.BatchNorm2d:\n"
            "            args = [ch[f]]"
        )
        if needle not in src:
            raise RuntimeError("Could not patch ultralytics.nn.tasks.parse_model for CBAM.")
        patched_src = src.replace(needle, replacement, 1)
        ns = dict(ul_tasks.__dict__)
        exec(textwrap.dedent(patched_src), ns)
        return ns["parse_model"](d, ch, verbose=verbose)

    ul_tasks.parse_model = patched_parse_model
    _REGISTERED = True


def _resolve_scale_yaml(yaml_path: str | Path, scale: str = "n") -> str:
    """
    Ultralytics chooses model scale from the YAML filename (e.g. `yolo26n_cbam_neck.yaml`
    uses scale `n`). This writes a cached copy whose filename encodes the chosen scale.
    """
    yaml_path = Path(yaml_path)
    out_dir = yaml_path.parent / "_scaled"
    out_dir.mkdir(exist_ok=True)
    # Replace leading `yolo26_` with `yolo26{scale}_` so Ultralytics detects the exact scale
    stem = yaml_path.stem.replace("yolo26_", f"yolo26{scale}_", 1)
    scaled_path = out_dir / f"{stem}.yaml"
    scaled_path.write_text(yaml_path.read_text(encoding="utf-8"), encoding="utf-8")
    return str(scaled_path)


def transfer_pretrained_weights(target_model: YOLO, pretrained_pt: str, variant: str, verbose: bool = True) -> dict:
    """
    Copies every matching tensor from official pretrained `yolo26{scale}.pt`
    into `target_model`, remapping layer indices to account for inserted CBAM blocks.

    Returns a stats dict summarizing transferred vs. newly initialized parameters.
    """
    if variant not in LAYER_MAPS:
        raise ValueError(f"Unknown variant '{variant}'. Expected one of {list(LAYER_MAPS.keys())}.")

    layer_map = LAYER_MAPS[variant]
    src_yolo = YOLO(pretrained_pt)
    src_sd = src_yolo.model.state_dict()
    tgt_sd = target_model.model.state_dict()

    transferred_keys = 0
    transferred_params = 0
    total_params = sum(v.numel() for v in tgt_sd.values())
    skipped_shape = []

    new_sd = {}
    # Build inverse map: src_idx -> tgt_idx
    inv_map = {src_i: tgt_i for tgt_i, src_i in layer_map.items()}

    for src_k, src_v in src_sd.items():
        if not src_k.startswith("model."):
            continue
        parts = src_k.split(".", 2)
        if len(parts) < 3 or not parts[1].isdigit():
            continue
        src_idx = int(parts[1])
        rest = parts[2]
        if src_idx not in inv_map:
            continue
        tgt_idx = inv_map[src_idx]
        tgt_k = f"model.{tgt_idx}.{rest}"
        if tgt_k in tgt_sd:
            if tgt_sd[tgt_k].shape == src_v.shape:
                new_sd[tgt_k] = src_v
                transferred_keys += 1
                transferred_params += src_v.numel()
            else:
                skipped_shape.append((tgt_k, tuple(src_v.shape), tuple(tgt_sd[tgt_k].shape)))

    # Apply transferred tensors while keeping CBAM & Detect class head initialized
    updated = dict(tgt_sd)
    updated.update(new_sd)
    target_model.model.load_state_dict(updated, strict=True)

    stats = {
        "pretrained": pretrained_pt,
        "variant": variant,
        "transferred_tensors": transferred_keys,
        "transferred_params": transferred_params,
        "total_params": total_params,
        "transfer_ratio_pct": round(100.0 * transferred_params / max(total_params, 1), 2),
        "skipped_shape_mismatches": len(skipped_shape),
    }
    if verbose:
        print(
            f"[Weight Transfer] {variant}: copied {transferred_keys} tensors "
            f"({transferred_params:,}/{total_params:,} params = {stats['transfer_ratio_pct']}%) "
            f"from {pretrained_pt} (shape skips={len(skipped_shape)})"
        )
    return stats


def build_yolo26_cbam(variant: str = "neck", scale: str = "n", pretrained: bool = True, verbose: bool = True) -> YOLO:
    """
    Constructs a YOLO26 + CBAM model ready for training on the aquarium dataset.

    Important: When `pretrained=True`, we save the weight-transferred model to
    `configs/_pretrained/yolo26{scale}_cbam_{variant}_init.pt` and reload it via
    `YOLO(ckpt_path)`. This guarantees `model.train()` preserves ALL transferred
    COCO weights instead of re-initializing from the YAML file.

    Args:
        variant: 'neck' (3 CBAM blocks before Detect) or 'full' (6 CBAM blocks: backbone + neck)
        scale:   'n', 's', 'm', 'l', or 'x'
        pretrained: If True, transfers matching COCO weights from `yolo26{scale}.pt`
    """
    register_cbam()
    root = Path(__file__).resolve().parent.parent
    yaml_map = {
        "neck": root / "configs" / "yolo26_cbam_neck.yaml",
        "resneck": root / "configs" / "yolo26_rescbam_neck.yaml",
        "full": root / "configs" / "yolo26_cbam_full.yaml",
    }
    if variant not in yaml_map:
        raise ValueError(f"variant must be one of {list(yaml_map.keys())}")

    scaled_yaml = _resolve_scale_yaml(yaml_map[variant], scale=scale)
    model = YOLO(scaled_yaml, task="detect")

    if pretrained:
        pretrained_pt = f"yolo26{scale}.pt"
        transfer_pretrained_weights(model, pretrained_pt, variant=variant, verbose=verbose)
        init_dir = root / "configs" / "_pretrained"
        init_dir.mkdir(parents=True, exist_ok=True)
        init_pt = init_dir / f"yolo26{scale}_cbam_{variant}_init.pt"
        torch.save({"model": model.model.half()}, init_pt)
        if verbose:
            print(f"[Init Checkpoint] Saved weight-transferred CBAM init to: {init_pt}")
        return YOLO(str(init_pt), task="detect")

    return model


def load_yolo_model(weights_path: str | Path) -> YOLO:
    """Loads any baseline YOLO26 or custom YOLO26+CBAM `.pt` checkpoint safely."""
    register_cbam()
    return YOLO(str(weights_path))
