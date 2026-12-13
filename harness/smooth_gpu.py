"""Track A (GPU): Generic WanGP queue builder and headless CLI runner."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from harness.schema import PROMPT_PRESETS, ProjectConfig, ShotConfig


def _merged_prompt_presets(cfg: ProjectConfig, shot: ShotConfig) -> list[str]:
    """Return deduplicated ordered preset names from project defaults and shot overrides."""
    merged: list[str] = []
    seen: set[str] = set()
    for name in (*cfg.default_prompt_presets, *shot.prompt_presets):
        if name not in PROMPT_PRESETS:
            raise ValueError(
                f"{shot.shot_id}: unknown prompt preset '{name}' "
                f"(available: {sorted(PROMPT_PRESETS)})"
            )
        if name not in seen:
            seen.add(name)
            merged.append(name)
    return merged


def compose_prompt(cfg: ProjectConfig, shot: ShotConfig) -> str:
    """Compose a consistent prompt from style_bible, characters, motion_prompt, and presets."""
    parts: list[str] = []
    if cfg.style_bible.strip():
        parts.append(cfg.style_bible.strip())
    for char_id in shot.characters:
        desc = cfg.characters.get(char_id, "").strip()
        if desc:
            parts.append(desc)
    if shot.motion_prompt.strip():
        parts.append(shot.motion_prompt.strip())
    for preset in _merged_prompt_presets(cfg, shot):
        pos = PROMPT_PRESETS[preset]["positive"].strip()
        if pos and pos not in parts:
            parts.append(pos)
    return " ".join(parts)


def compose_negative_prompt(cfg: ProjectConfig, shot: ShotConfig) -> str:
    """Compose deduplicated negative prompt from project defaults, presets, and shot overrides."""
    raw_chunks = [cfg.negative_prompt]
    for preset in _merged_prompt_presets(cfg, shot):
        raw_chunks.append(PROMPT_PRESETS[preset]["negative"])
    raw_chunks.append(shot.extra_negative_prompt)

    deduped: list[str] = []
    seen: set[str] = set()
    for chunk in raw_chunks:
        for token in chunk.split(","):
            cleaned = token.strip()
            key = cleaned.lower()
            if cleaned and key not in seen:
                seen.add(key)
                deduped.append(cleaned)
    return ", ".join(deduped)


def build_wangp_task(
    cfg: ProjectConfig,
    shot: ShotConfig,
    seed_offset: int = 0,
) -> dict:
    """Build a single WanGP CLI queue task dict for an i2v or t2v shot."""
    wgp = cfg.wangp
    task: dict = {
        "model_type": wgp.model_type,
        "prompt": compose_prompt(cfg, shot),
        "negative_prompt": compose_negative_prompt(cfg, shot),
        "resolution": wgp.resolution,
        "video_length": shot.resolved_wan_length,
        "num_inference_steps": wgp.num_inference_steps,
        "guidance_scale": wgp.guidance_scale,
        "flow_shift": wgp.flow_shift,
        "seed": shot.seed + seed_offset,
        "output_filename": f"{shot.shot_id}.mp4",
    }
    if shot.mode == "i2v":
        if not shot.anchor_image:
            raise ValueError(f"{shot.shot_id}: mode 'i2v' requires anchor_image")
        anchor = cfg.resolve_path(shot.anchor_image)
        if not anchor.exists():
            raise FileNotFoundError(f"Anchor image not found for {shot.shot_id}: {anchor}")
        task["image_prompt_type"] = "S"
        task["image_start"] = str(anchor)
    return task


def write_wangp_queue(
    cfg: ProjectConfig,
    queue_path: Path,
    shot_filter: set[str] | None = None,
    seed_offset: int = 0,
) -> list[dict]:
    """Write a WanGP CLI queue JSON for all non-canonical (or filtered) shots."""
    if shot_filter is not None:
        known_ids = {s.shot_id for s in cfg.shots}
        unknown = sorted(shot_filter - known_ids)
        if unknown:
            raise ValueError(f"Unknown shot_id(s) in shot_filter: {unknown}")

    tasks: list[dict] = []
    for shot in cfg.shots:
        if shot.mode == "canonical":
            continue
        if shot_filter is not None and shot.shot_id not in shot_filter:
            continue
        tasks.append(build_wangp_task(cfg, shot, seed_offset=seed_offset))

    queue_path.parent.mkdir(parents=True, exist_ok=True)
    queue_path.write_text(json.dumps(tasks, indent=2), encoding="utf-8")
    return tasks


def build_wangp_env(cfg: ProjectConfig) -> dict[str, str]:
    """Build subprocess environment redirecting all AI caches onto cfg.wangp.cache_root."""
    cache = cfg.wangp.cache_root
    for sub in ("huggingface", "huggingface/hub", "torch", "triton", "gradio", "tmp", "uv"):
        (cache / sub).mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["HF_HOME"] = str(cache / "huggingface")
    env["HUGGINGFACE_HUB_CACHE"] = str(cache / "huggingface" / "hub")
    env["TORCH_HOME"] = str(cache / "torch")
    env["TRITON_CACHE_DIR"] = str(cache / "triton")
    env["GRADIO_TEMP_DIR"] = str(cache / "gradio")
    env["TMP"] = str(cache / "tmp")
    env["TEMP"] = str(cache / "tmp")
    env["UV_CACHE_DIR"] = str(cache / "uv")
    if cfg.wangp.disable_xet:
        env["HF_HUB_DISABLE_XET"] = "1"
    return env


def run_wangp_queue(
    cfg: ProjectConfig,
    queue_path: Path,
    shots_out_dir: Path,
    dry_run: bool = False,
) -> None:
    """Execute a prepared WanGP queue via wgp.py --process."""
    wgp = cfg.wangp
    if not queue_path.exists():
        raise FileNotFoundError(f"WanGP queue file not found: {queue_path}")
    if not wgp.python_exe.exists():
        raise FileNotFoundError(f"WanGP Python not found: {wgp.python_exe}")
    entry = wgp.root / "wgp.py"
    if not entry.exists():
        raise FileNotFoundError(f"WanGP entrypoint not found: {entry}")

    shots_out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(wgp.python_exe),
        str(entry),
        "--process",
        str(queue_path.resolve()),
        "--output-dir",
        str(shots_out_dir.resolve()),
        "--profile",
        str(wgp.profile),
        "--perc-reserved-mem-max",
        f"{wgp.max_reserved_ram_fraction:.2f}",
    ]
    if wgp.offline:
        cmd.append("--offline")
    if dry_run:
        cmd.append("--dry-run")

    print("[Track A / GPU] Running:", " ".join(cmd))
    res = subprocess.run(
        cmd,
        check=False,
        cwd=str(wgp.root),
        env=build_wangp_env(cfg),
    )
    if res.returncode != 0:
        raise RuntimeError(f"WanGP queue execution failed with exit code {res.returncode}")
