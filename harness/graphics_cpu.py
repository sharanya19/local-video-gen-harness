"""Track B (CPU - Overlapped): Feathered alpha mask generation and overlay/caption staging."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from harness.schema import OverlayRegion, ProjectConfig


def write_feathered_mask(
    mask_path: Path,
    width: int,
    height: int,
    region: OverlayRegion,
) -> Path:
    """Create a grayscale alpha mask opaque inside [x0..x1, y0..y1] with linear edge feathering."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Mask dimensions must be positive (got {width}x{height})")
    if region.feather < 0:
        raise ValueError(f"Overlay feather must be >= 0 (got {region.feather})")

    xs = np.arange(width, dtype=np.float32)
    ys = np.arange(height, dtype=np.float32)

    if region.feather > 0:
        f = float(region.feather)
        alpha_x = np.clip(
            np.minimum((xs - (region.x0 - f)) / f, ((region.x1 + f) - xs) / f),
            0.0,
            1.0,
        )
        alpha_y = np.clip(
            np.minimum((ys - (region.y0 - f)) / f, ((region.y1 + f) - ys) / f),
            0.0,
            1.0,
        )
    else:
        alpha_x = ((xs >= region.x0) & (xs <= region.x1)).astype(np.float32)
        alpha_y = ((ys >= region.y0) & (ys <= region.y1)).astype(np.float32)

    mask = np.round(np.outer(alpha_y, alpha_x) * 255.0).astype(np.uint8)
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask).save(mask_path)
    return mask_path


def prepare_graphics_assets(
    cfg: ProjectConfig,
    work_dir: Path,
) -> dict[str, dict[str, Path]]:
    """Run Track B on CPU: pre-generate all feathered overlay masks and stage local captions."""
    masks_dir = work_dir / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)

    mask_map: dict[str, dict[str, Path]] = {}
    for shot in cfg.shots:
        shot_masks: dict[str, Path] = {}
        for idx, ov in enumerate(shot.overlays):
            mask_file = masks_dir / f"{shot.shot_id}_{idx:02d}_{ov.name}_mask.png"
            write_feathered_mask(mask_file, cfg.width, cfg.height, ov)
            shot_masks[ov.name] = mask_file
        if shot_masks:
            mask_map[shot.shot_id] = shot_masks

    if cfg.audio.captions_file:
        src_cap = cfg.resolve_path(cfg.audio.captions_file)
        if not src_cap.exists():
            raise FileNotFoundError(f"Captions file not found: {src_cap}")
        dst_cap = work_dir / src_cap.name
        if src_cap.resolve() != dst_cap.resolve():
            shutil.copy2(src_cap, dst_cap)

    print(
        f"[Track B / CPU] Prepared {sum(len(v) for v in mask_map.values())} feathered overlay mask(s) "
        f"in {masks_dir}"
    )
    return mask_map
