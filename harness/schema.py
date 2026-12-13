"""Project configuration schema, presets, and validation for the generic video smoothing harness."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_RESOLUTION_RE = re.compile(r"^([1-9]\d*)x([1-9]\d*)$")

# Reusable prompt guardrail presets derived from multi-episode Wan 2.2 TI2V production runs.
PROMPT_PRESETS: dict[str, dict[str, str]] = {
    "locked_framing": {
        "positive": (
            "Locked static tripod camera framing with constant subject scale "
            "and zero zoom-in from first frame to last frame."
        ),
        "negative": (
            "camera zoom, zoom in, dolly in, fast push-in, camera pushing in, "
            "face growing larger, extreme close-up, cropped hands, blurry foreground hand"
        ),
    },
    "eye_integrity": {
        "positive": (
            "Both eyes open, symmetrical, steady, and clearly aligned toward camera "
            "with natural occasional blinks."
        ),
        "negative": (
            "distorted eyes, asymmetric eyes, cross-eyed, wall-eyed, bulging eyes, "
            "misaligned pupils, deformed irises, winking, squinting, collapsed eye, "
            "eye color change, blue eyes, green eyes, purple eyes, rolling eyes"
        ),
    },
    "active_speaker": {
        "positive": (
            "Actively talking with clearly opening and closing mouth movement on every phrase."
        ),
        "negative": "closed mouth, silent lips, frozen mouth",
    },
    "eyewear_lock": {
        "positive": "Eyewear stays prominent, crisp, and consistently visible on every frame.",
        "negative": (
            "missing glasses, no glasses, glasses disappearing, glasses flickering, "
            "distorted eyes behind glasses"
        ),
    },
    "anti_ghosting": {
        "positive": "Keep head, hair, and silhouette crisp and solid throughout all frames.",
        "negative": (
            "double exposure, ghosting, translucent head, motion smear, "
            "duplicate eyebrows, hair smear"
        ),
    },
}

# Resolution-independent normalized [0..1] overlay region presets with safe bezel clearance.
OVERLAY_PRESETS: dict[str, dict[str, float | int]] = {
    "upper_monitor": {
        "rx0": 0.089,
        "ry0": 0.057,
        "rx1": 0.911,
        "ry1": 0.331,
        "feather": 10,
    },
    "lower_plaque": {
        "rx0": 0.194,
        "ry0": 0.642,
        "rx1": 0.806,
        "ry1": 0.740,
        "feather": 12,
    },
    "mid_backdrop_plaque": {
        "rx0": 0.206,
        "ry0": 0.361,
        "rx1": 0.794,
        "ry1": 0.428,
        "feather": 8,
    },
}


def default_wangp_root() -> Path:
    """Return WanGP root from WANGP_ROOT env var or local default."""
    return Path(os.environ.get("WANGP_ROOT") or r"F:\Wan2GP")


def default_wangp_python(root: Path | None = None) -> Path:
    """Return WanGP Python executable from WANGP_PYTHON env var or derived from root."""
    override = os.environ.get("WANGP_PYTHON")
    if override:
        return Path(override)
    base = root if root is not None else default_wangp_root()
    if os.name == "nt":
        return base / "env_uv" / "Scripts" / "python.exe"
    return base / "env_uv" / "bin" / "python"


def default_wangp_cache(root: Path | None = None) -> Path:
    """Return WanGP cache root from WANGP_CACHE_ROOT env var or derived from root."""
    override = os.environ.get("WANGP_CACHE_ROOT")
    if override:
        return Path(override)
    base = root if root is not None else default_wangp_root()
    return base / ".cache"


def next_wan_frame_count(n_frames: int, minimum: int = 49) -> int:
    """Return the smallest Wan 2.2 valid frame count (4k + 1) >= max(1, n_frames, minimum)."""
    target = max(1, int(n_frames), int(minimum))
    rem = (target - 1) % 4
    return target if rem == 0 else target + (4 - rem)


def resolve_overlay_preset(
    preset_name: str,
    width: int,
    height: int,
) -> tuple[int, int, int, int, int]:
    """Convert a named normalized overlay preset into pixel bounds (x0, y0, x1, y1, feather)."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Overlay preset target dimensions must be positive (got {width}x{height})")
    if preset_name not in OVERLAY_PRESETS:
        raise ValueError(
            f"Unknown overlay preset '{preset_name}'. Available: {sorted(OVERLAY_PRESETS)}"
        )
    spec = OVERLAY_PRESETS[preset_name]
    x0 = round(float(spec["rx0"]) * width)
    y0 = round(float(spec["ry0"]) * height)
    x1 = round(float(spec["rx1"]) * width)
    y1 = round(float(spec["ry1"]) * height)
    feather = int(spec["feather"])
    return x0, y0, x1, y1, feather


@dataclass
class WanGPConfig:
    """Local WanGP runtime and model settings."""

    root: Path = field(default_factory=default_wangp_root)
    python_exe: Path = field(default_factory=default_wangp_python)
    cache_root: Path = field(default_factory=default_wangp_cache)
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
    preset: str | None = None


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
    prompt_presets: list[str] = field(default_factory=list)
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
    default_prompt_presets: list[str] = field(default_factory=list)
    characters: dict[str, str] = field(default_factory=dict)
    wangp: WanGPConfig = field(default_factory=WanGPConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    shots: list[ShotConfig] = field(default_factory=list)
    base_dir: Path = Path(".")

    def resolve_path(self, raw: str | Path) -> Path:
        p = Path(raw)
        return p if p.is_absolute() else (self.base_dir / p).resolve()


def _opt_int(raw: dict[str, Any], key: str, default: int) -> int:
    val = raw.get(key)
    return default if val is None else int(val)


def _opt_float(raw: dict[str, Any], key: str, default: float) -> float:
    val = raw.get(key)
    return default if val is None else float(val)


def _opt_str(raw: dict[str, Any], key: str, default: str) -> str:
    val = raw.get(key)
    return default if val is None else str(val)


def _parse_overlay(raw: Any, width: int, height: int) -> OverlayRegion:
    if not isinstance(raw, dict):
        raise TypeError(f"Overlay entry must be a JSON object, got {type(raw).__name__}")
    preset_name = raw.get("preset")
    if preset_name is not None:
        px0, py0, px1, py1, pfeather = resolve_overlay_preset(str(preset_name), width, height)
        x0 = _opt_int(raw, "x0", px0)
        y0 = _opt_int(raw, "y0", py0)
        x1 = _opt_int(raw, "x1", px1)
        y1 = _opt_int(raw, "y1", py1)
        feather = _opt_int(raw, "feather", pfeather)
    else:
        x0 = int(raw["x0"])
        y0 = int(raw["y0"])
        x1 = int(raw["x1"])
        y1 = int(raw["y1"])
        feather = _opt_int(raw, "feather", 8)

    return OverlayRegion(
        name=str(raw["name"]),
        source_type=str(raw["source_type"]),
        source_path=str(raw["source_path"]),
        x0=x0,
        y0=y0,
        x1=x1,
        y1=y1,
        feather=feather,
        start_frame=int(raw["start_frame"]) if raw.get("start_frame") is not None else None,
        preset=str(preset_name) if preset_name is not None else None,
    )


def _parse_shot(raw: Any, width: int, height: int) -> ShotConfig:
    if not isinstance(raw, dict):
        raise TypeError(f"Shot entry must be a JSON object, got {type(raw).__name__}")
    return ShotConfig(
        shot_id=str(raw["shot_id"]),
        n_frames=int(raw["n_frames"]),
        mode=_opt_str(raw, "mode", "i2v"),
        anchor_image=raw.get("anchor_image"),
        canonical_source_type=raw.get("canonical_source_type"),
        canonical_source_path=raw.get("canonical_source_path"),
        canonical_start_frame=(
            int(raw["canonical_start_frame"])
            if raw.get("canonical_start_frame") is not None
            else None
        ),
        characters=[str(c) for c in (raw.get("characters") or [])],
        motion_prompt=_opt_str(raw, "motion_prompt", ""),
        extra_negative_prompt=_opt_str(raw, "extra_negative_prompt", ""),
        prompt_presets=[str(p) for p in (raw.get("prompt_presets") or [])],
        seed=_opt_int(raw, "seed", 1000),
        wan_video_length=(
            int(raw["wan_video_length"]) if raw.get("wan_video_length") is not None else None
        ),
        overlays=[_parse_overlay(o, width, height) for o in (raw.get("overlays") or [])],
    )


def load_project(config_path: Path) -> ProjectConfig:
    """Load a ProjectConfig from a JSON file."""
    resolved = config_path.resolve()
    data = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"Project config root must be a JSON object: {resolved}")
    if "project_id" not in data or data["project_id"] is None:
        raise ValueError(f"Project config missing required 'project_id': {resolved}")

    project_id = str(data["project_id"])
    base_dir = Path(data["base_dir"]).resolve() if data.get("base_dir") else resolved.parent
    out_raw = data.get("output_dir") or f"outputs/{project_id}"
    out_path = Path(out_raw)
    if not out_path.is_absolute():
        out_path = (base_dir / out_path).resolve()

    width = _opt_int(data, "width", 1080)
    height = _opt_int(data, "height", 1920)

    wgp_raw = data.get("wangp") or {}
    if not isinstance(wgp_raw, dict):
        raise TypeError("'wangp' section must be a JSON object")
    wgp_root = Path(wgp_raw["root"]) if wgp_raw.get("root") else default_wangp_root()
    wgp_python = (
        Path(wgp_raw["python_exe"])
        if wgp_raw.get("python_exe")
        else default_wangp_python(wgp_root)
    )
    wgp_cache = (
        Path(wgp_raw["cache_root"])
        if wgp_raw.get("cache_root")
        else default_wangp_cache(wgp_root)
    )
    wangp = WanGPConfig(
        root=wgp_root,
        python_exe=wgp_python,
        cache_root=wgp_cache,
        model_type=_opt_str(wgp_raw, "model_type", "ti2v_2_2_fastwan"),
        resolution=_opt_str(wgp_raw, "resolution", "480x832"),
        num_inference_steps=_opt_int(wgp_raw, "num_inference_steps", 3),
        guidance_scale=_opt_float(wgp_raw, "guidance_scale", 1.0),
        flow_shift=_opt_float(wgp_raw, "flow_shift", 3.0),
        profile=_opt_str(wgp_raw, "profile", "4"),
        max_reserved_ram_fraction=_opt_float(wgp_raw, "max_reserved_ram_fraction", 0.30),
        offline=True if wgp_raw.get("offline") is None else bool(wgp_raw["offline"]),
        disable_xet=True if wgp_raw.get("disable_xet") is None else bool(wgp_raw["disable_xet"]),
    )

    audio_raw = data.get("audio") or {}
    if not isinstance(audio_raw, dict):
        raise TypeError("'audio' section must be a JSON object")
    audio = AudioConfig(
        master_wav=audio_raw.get("master_wav"),
        captions_file=audio_raw.get("captions_file"),
    )

    chars_raw = data.get("characters") or {}
    if not isinstance(chars_raw, dict):
        raise TypeError("'characters' section must be a JSON object")

    shots_raw = data.get("shots") or []
    if not isinstance(shots_raw, list):
        raise TypeError("'shots' section must be a JSON array")
    shots = [_parse_shot(s, width, height) for s in shots_raw]

    return ProjectConfig(
        project_id=project_id,
        output_dir=out_path,
        width=width,
        height=height,
        fps=_opt_int(data, "fps", 24),
        style_bible=_opt_str(data, "style_bible", ""),
        negative_prompt=_opt_str(data, "negative_prompt", ProjectConfig.negative_prompt),
        default_prompt_presets=[str(p) for p in (data.get("default_prompt_presets") or [])],
        characters={str(k): str(v) for k, v in chars_raw.items()},
        wangp=wangp,
        audio=audio,
        shots=shots,
        base_dir=base_dir,
    )


def _check_source_exists(
    cfg: ProjectConfig,
    source_type: str,
    source_path: str,
    label: str,
    errors: list[str],
) -> None:
    resolved = cfg.resolve_path(source_path)
    if source_type == "frame_sequence":
        if not resolved.parent.exists():
            errors.append(f"{label}: frame_sequence directory not found: {resolved.parent}")
    elif not resolved.exists():
        errors.append(f"{label}: source file not found: {resolved}")


def validate_project(cfg: ProjectConfig, check_files: bool = True) -> list[str]:
    """Validate project configuration and return a list of error strings (empty = valid)."""
    errors: list[str] = []
    if not cfg.project_id.strip():
        errors.append("project_id must be non-empty")
    elif not _SAFE_ID_RE.match(cfg.project_id) or ".." in cfg.project_id:
        errors.append(
            f"project_id '{cfg.project_id}' contains unsafe path characters "
            "(allowed: alphanumerics, '.', '_', '-')"
        )
    if cfg.width <= 0 or cfg.height <= 0 or cfg.fps <= 0:
        errors.append(f"Invalid video geometry/fps: {cfg.width}x{cfg.height} @ {cfg.fps}fps")
    if not cfg.shots:
        errors.append("Project must contain at least one shot")
    if not (0.1 <= cfg.wangp.max_reserved_ram_fraction <= 0.7):
        errors.append(
            f"wangp.max_reserved_ram_fraction={cfg.wangp.max_reserved_ram_fraction} must be in [0.1, 0.7]"
        )
    if not _RESOLUTION_RE.match(cfg.wangp.resolution):
        errors.append(
            f"wangp.resolution '{cfg.wangp.resolution}' must be in 'WxH' positive integer format"
        )
    if cfg.wangp.num_inference_steps < 1:
        errors.append(
            f"wangp.num_inference_steps ({cfg.wangp.num_inference_steps}) must be >= 1"
        )
    if cfg.wangp.guidance_scale < 0:
        errors.append(f"wangp.guidance_scale ({cfg.wangp.guidance_scale}) must be >= 0")
    if cfg.wangp.flow_shift < 0:
        errors.append(f"wangp.flow_shift ({cfg.wangp.flow_shift}) must be >= 0")

    for preset in cfg.default_prompt_presets:
        if preset not in PROMPT_PRESETS:
            errors.append(
                f"default_prompt_presets: unknown preset '{preset}' "
                f"(available: {sorted(PROMPT_PRESETS)})"
            )

    seen_ids: set[str] = set()
    for shot in cfg.shots:
        if not shot.shot_id.strip():
            errors.append("shot_id must be non-empty")
        elif not _SAFE_ID_RE.match(shot.shot_id) or ".." in shot.shot_id:
            errors.append(
                f"shot_id '{shot.shot_id}' contains unsafe path characters "
                "(allowed: alphanumerics, '.', '_', '-')"
            )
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

        for preset in shot.prompt_presets:
            if preset not in PROMPT_PRESETS:
                errors.append(
                    f"{shot.shot_id}: unknown prompt preset '{preset}' "
                    f"(available: {sorted(PROMPT_PRESETS)})"
                )

        if shot.mode in {"i2v", "t2v"}:
            wan_len = shot.resolved_wan_length
            if wan_len <= 0:
                errors.append(f"{shot.shot_id}: wan_video_length ({wan_len}) must be positive")
            elif wan_len < shot.n_frames:
                errors.append(
                    f"{shot.shot_id}: wan_video_length ({wan_len}) < n_frames ({shot.n_frames})"
                )
            if wan_len > 0 and (wan_len - 1) % 4 != 0:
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
            else:
                if shot.canonical_source_type == "frame_sequence" and (
                    shot.canonical_start_frame is None or shot.canonical_start_frame < 0
                ):
                    errors.append(
                        f"{shot.shot_id}: canonical frame_sequence requires canonical_start_frame >= 0"
                    )
                if check_files and shot.canonical_source_type in {"image", "frame_sequence", "video"}:
                    _check_source_exists(
                        cfg,
                        shot.canonical_source_type,
                        shot.canonical_source_path,
                        f"{shot.shot_id} canonical",
                        errors,
                    )

        seen_ov_names: set[str] = set()
        for ov in shot.overlays:
            if not ov.name.strip():
                errors.append(f"{shot.shot_id}: overlay name must be non-empty")
            elif not _SAFE_ID_RE.match(ov.name) or ".." in ov.name:
                errors.append(f"{shot.shot_id}/{ov.name}: overlay name contains unsafe characters")
            if ov.name in seen_ov_names:
                errors.append(f"{shot.shot_id}: duplicate overlay name '{ov.name}'")
            seen_ov_names.add(ov.name)

            if ov.preset is not None and ov.preset not in OVERLAY_PRESETS:
                errors.append(f"{shot.shot_id}/{ov.name}: unknown overlay preset '{ov.preset}'")
            if ov.source_type not in {"image", "frame_sequence", "video"}:
                errors.append(f"{shot.shot_id}/{ov.name}: invalid source_type '{ov.source_type}'")
            if ov.source_type == "frame_sequence" and (
                ov.start_frame is None or ov.start_frame < 0
            ):
                errors.append(
                    f"{shot.shot_id}/{ov.name}: frame_sequence overlay requires start_frame >= 0"
                )
            if not (0 <= ov.x0 < ov.x1 <= cfg.width and 0 <= ov.y0 < ov.y1 <= cfg.height):
                errors.append(
                    f"{shot.shot_id}/{ov.name}: region ({ov.x0},{ov.y0})-({ov.x1},{ov.y1}) "
                    f"out of bounds for {cfg.width}x{cfg.height}"
                )
            if ov.feather < 0:
                errors.append(f"{shot.shot_id}/{ov.name}: feather must be >= 0")
            if check_files and ov.source_type in {"image", "frame_sequence", "video"}:
                _check_source_exists(
                    cfg,
                    ov.source_type,
                    ov.source_path,
                    f"{shot.shot_id}/{ov.name}",
                    errors,
                )

    if check_files:
        if cfg.audio.master_wav and not cfg.resolve_path(cfg.audio.master_wav).exists():
            errors.append(f"audio.master_wav not found: {cfg.resolve_path(cfg.audio.master_wav)}")
        if cfg.audio.captions_file and not cfg.resolve_path(cfg.audio.captions_file).exists():
            errors.append(
                f"audio.captions_file not found: {cfg.resolve_path(cfg.audio.captions_file)}"
            )

    return errors
