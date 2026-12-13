"""Project configuration schema and validation for the generic video smoothing harness."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def next_wan_frame_count(n_frames: int, minimum: int = 49) -> int:
    """Return the smallest Wan 2.2 valid frame count (4k + 1) >= max(n_frames, minimum)."""
    target = max(int(n_frames), int(minimum))
    rem = (target - 1) % 4
    return target if rem == 0 else target + (4 - rem)


@dataclass
class WanGPConfig:
    """Local WanGP runtime and model settings."""

    root: Path = Path(r"F:\Wan2GP")
    python_exe: Path = Path(r"F:\Wan2GP\env_uv\Scripts\python.exe")
    cache_root: Path = Path(r"F:\Wan2GP\.cache")
    model_type: str = "ti2v_2_2_fastwan"
    resolution: str = "480x832"
    num_inference_steps: int = 3
    guidance_scale: float = 1.0
    flow_shift: float = 3.0
    profile: str = "4"
    max_reserved_ram_fraction: float = 0.30
    offline: bool = True
    disable_xet: bool = True


@dataclass
class OverlayRegion:
    """Feathered rectangular region overlay composited on top of an AI-smoothed shot."""

    name: str
    source_type: str  # "image" | "frame_sequence" | "video"
    source_path: str
    x0: int
    y0: int
    x1: int
    y1: int
    feather: int = 8
    start_frame: int | None = None  # Required for frame_sequence


@dataclass
class ShotConfig:
    """Single shot definition in the generic timeline."""

    shot_id: str
    n_frames: int
    mode: str = "i2v"  # "i2v" | "t2v" | "canonical"
    anchor_image: str | None = None
    canonical_source_type: str | None = None  # "image" | "frame_sequence" | "video"
    canonical_source_path: str | None = None
    canonical_start_frame: int | None = None
    characters: list[str] = field(default_factory=list)
    motion_prompt: str = ""
    extra_negative_prompt: str = ""
    seed: int = 1000
    wan_video_length: int | None = None
    overlays: list[OverlayRegion] = field(default_factory=list)

    @property
    def resolved_wan_length(self) -> int:
        if self.wan_video_length is not None:
            return self.wan_video_length
        return next_wan_frame_count(self.n_frames)


@dataclass
class AudioConfig:
    """Optional master audio and subtitle files."""

    master_wav: str | None = None
    captions_file: str | None = None


@dataclass
class ProjectConfig:
    """Top-level generic project manifest."""

    project_id: str
    output_dir: Path
    width: int = 1080
    height: int = 1920
    fps: int = 24
    style_bible: str = ""
    negative_prompt: str = (
        "blurry, distorted hands, extra fingers, deformed face, text, letters, "
        "watermark, logo, held props, black bars, flicker, morphing"
    )
    characters: dict[str, str] = field(default_factory=dict)
    wangp: WanGPConfig = field(default_factory=WanGPConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    shots: list[ShotConfig] = field(default_factory=list)
    base_dir: Path = Path(".")

    def resolve_path(self, raw: str | Path) -> Path:
        p = Path(raw)
        return p if p.is_absolute() else (self.base_dir / p).resolve()


def _parse_overlay(raw: dict[str, Any]) -> OverlayRegion:
    return OverlayRegion(
        name=str(raw["name"]),
        source_type=str(raw["source_type"]),
        source_path=str(raw["source_path"]),
        x0=int(raw["x0"]),
        y0=int(raw["y0"]),
        x1=int(raw["x1"]),
        y1=int(raw["y1"]),
        feather=int(raw.get("feather", 8)),
        start_frame=int(raw["start_frame"]) if raw.get("start_frame") is not None else None,
    )


def _parse_shot(raw: dict[str, Any]) -> ShotConfig:
    return ShotConfig(
        shot_id=str(raw["shot_id"]),
        n_frames=int(raw["n_frames"]),
        mode=str(raw.get("mode", "i2v")),
        anchor_image=raw.get("anchor_image"),
        canonical_source_type=raw.get("canonical_source_type"),
        canonical_source_path=raw.get("canonical_source_path"),
        canonical_start_frame=(
            int(raw["canonical_start_frame"])
            if raw.get("canonical_start_frame") is not None
            else None
        ),
        characters=[str(c) for c in raw.get("characters", [])],
        motion_prompt=str(raw.get("motion_prompt", "")),
        extra_negative_prompt=str(raw.get("extra_negative_prompt", "")),
        seed=int(raw.get("seed", 1000)),
        wan_video_length=(
            int(raw["wan_video_length"]) if raw.get("wan_video_length") is not None else None
        ),
        overlays=[_parse_overlay(o) for o in raw.get("overlays", [])],
    )


def load_project(config_path: Path) -> ProjectConfig:
    """Load a ProjectConfig from a JSON file."""
    resolved = config_path.resolve()
    data = json.loads(resolved.read_text(encoding="utf-8"))

    base_dir = Path(data["base_dir"]).resolve() if data.get("base_dir") else resolved.parent
    out_raw = data.get("output_dir", f"outputs/{data['project_id']}")
    out_path = Path(out_raw)
    if not out_path.is_absolute():
        out_path = (base_dir / out_path).resolve()

    wgp_raw = data.get("wangp", {})
    wangp = WanGPConfig(
        root=Path(wgp_raw.get("root", r"F:\Wan2GP")),
        python_exe=Path(wgp_raw.get("python_exe", r"F:\Wan2GP\env_uv\Scripts\python.exe")),
        cache_root=Path(wgp_raw.get("cache_root", r"F:\Wan2GP\.cache")),
        model_type=str(wgp_raw.get("model_type", "ti2v_2_2_fastwan")),
        resolution=str(wgp_raw.get("resolution", "480x832")),
        num_inference_steps=int(wgp_raw.get("num_inference_steps", 3)),
        guidance_scale=float(wgp_raw.get("guidance_scale", 1.0)),
        flow_shift=float(wgp_raw.get("flow_shift", 3.0)),
        profile=str(wgp_raw.get("profile", "4")),
        max_reserved_ram_fraction=float(wgp_raw.get("max_reserved_ram_fraction", 0.30)),
        offline=bool(wgp_raw.get("offline", True)),
        disable_xet=bool(wgp_raw.get("disable_xet", True)),
    )

    audio_raw = data.get("audio", {})
    audio = AudioConfig(
        master_wav=audio_raw.get("master_wav"),
        captions_file=audio_raw.get("captions_file"),
    )

    shots = [_parse_shot(s) for s in data.get("shots", [])]
    return ProjectConfig(
        project_id=str(data["project_id"]),
        output_dir=out_path,
        width=int(data.get("width", 1080)),
        height=int(data.get("height", 1920)),
        fps=int(data.get("fps", 24)),
        style_bible=str(data.get("style_bible", "")),
        negative_prompt=str(data.get("negative_prompt", ProjectConfig.negative_prompt)),
        characters={str(k): str(v) for k, v in data.get("characters", {}).items()},
        wangp=wangp,
        audio=audio,
        shots=shots,
        base_dir=base_dir,
    )


def validate_project(cfg: ProjectConfig, check_files: bool = True) -> list[str]:
    """Validate project configuration and return a list of error strings (empty = valid)."""
    errors: list[str] = []
    if not cfg.project_id.strip():
        errors.append("project_id must be non-empty")
    if cfg.width <= 0 or cfg.height <= 0 or cfg.fps <= 0:
        errors.append(f"Invalid video geometry/fps: {cfg.width}x{cfg.height} @ {cfg.fps}fps")
    if not cfg.shots:
        errors.append("Project must contain at least one shot")
    if not (0.1 <= cfg.wangp.max_reserved_ram_fraction <= 0.7):
        errors.append(
            f"wangp.max_reserved_ram_fraction={cfg.wangp.max_reserved_ram_fraction} must be in [0.1, 0.7]"
        )

    seen_ids: set[str] = set()
    for shot in cfg.shots:
        if shot.shot_id in seen_ids:
            errors.append(f"Duplicate shot_id: {shot.shot_id}")
        seen_ids.add(shot.shot_id)

        if shot.n_frames <= 0:
            errors.append(f"{shot.shot_id}: n_frames must be positive (got {shot.n_frames})")
        if shot.mode not in {"i2v", "t2v", "canonical"}:
            errors.append(f"{shot.shot_id}: invalid mode '{shot.mode}'")

        for char_id in shot.characters:
            if char_id not in cfg.characters:
                errors.append(f"{shot.shot_id}: unknown character '{char_id}'")

        if shot.mode in {"i2v", "t2v"}:
            wan_len = shot.resolved_wan_length
            if wan_len < shot.n_frames:
                errors.append(
                    f"{shot.shot_id}: wan_video_length ({wan_len}) < n_frames ({shot.n_frames})"
                )
            if (wan_len - 1) % 4 != 0:
                errors.append(
                    f"{shot.shot_id}: wan_video_length ({wan_len}) violates Wan 2.2 4k+1 rule"
                )
            if shot.mode == "i2v":
                if not shot.anchor_image:
                    errors.append(f"{shot.shot_id}: mode 'i2v' requires anchor_image")
                elif check_files and not cfg.resolve_path(shot.anchor_image).exists():
                    errors.append(
                        f"{shot.shot_id}: anchor_image not found: {cfg.resolve_path(shot.anchor_image)}"
                    )
        elif shot.mode == "canonical":
            if shot.canonical_source_type not in {"image", "frame_sequence", "video"}:
                errors.append(
                    f"{shot.shot_id}: canonical mode requires canonical_source_type in image|frame_sequence|video"
                )
            if not shot.canonical_source_path:
                errors.append(f"{shot.shot_id}: canonical mode requires canonical_source_path")

        for ov in shot.overlays:
            if ov.source_type not in {"image", "frame_sequence", "video"}:
                errors.append(f"{shot.shot_id}/{ov.name}: invalid source_type '{ov.source_type}'")
            if not (0 <= ov.x0 < ov.x1 <= cfg.width and 0 <= ov.y0 < ov.y1 <= cfg.height):
                errors.append(
                    f"{shot.shot_id}/{ov.name}: region ({ov.x0},{ov.y0})-({ov.x1},{ov.y1}) "
                    f"out of bounds for {cfg.width}x{cfg.height}"
                )
            if ov.feather < 0:
                errors.append(f"{shot.shot_id}/{ov.name}: feather must be >= 0")

    if check_files:
        if cfg.audio.master_wav and not cfg.resolve_path(cfg.audio.master_wav).exists():
            errors.append(f"audio.master_wav not found: {cfg.resolve_path(cfg.audio.master_wav)}")
        if cfg.audio.captions_file and not cfg.resolve_path(cfg.audio.captions_file).exists():
            errors.append(
                f"audio.captions_file not found: {cfg.resolve_path(cfg.audio.captions_file)}"
            )

    return errors
