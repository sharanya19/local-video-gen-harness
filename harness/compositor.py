"""Deterministic FFmpeg multi-layer compositor with exact frame-count assertions."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

from harness.schema import ProjectConfig, ShotConfig


def run_ffmpeg(cmd: list[str], cwd: Path | None = None) -> None:
    res = subprocess.run(
        cmd,
        check=False,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"FFmpeg command failed (exit {res.returncode}): {' '.join(cmd)}\n{res.stderr.strip()}"
        )


def probe_frame_count(video_path: Path) -> int:
    """Return exact decoded video frame count via ffprobe."""
    res = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0 or not res.stdout.strip().isdigit():
        raise RuntimeError(f"Failed to probe frame count for {video_path}: {res.stderr.strip()}")
    return int(res.stdout.strip())


def find_rendered_shot(shots_dir: Path, shot_id: str) -> Path:
    """Return the newest .mp4 clip in shots_dir matching shot_id (exact first, then timestamp/seed-prefixed)."""
    escaped = re.escape(shot_id)
    exact_re = re.compile(rf"^{escaped}(?:\(\d+\))?$")
    prefixed_re = re.compile(rf"^(?:\d{{4}}[-_\w]*_|seed\d+_){escaped}(?:\(\d+\))?$")

    mp4s = list(shots_dir.glob("*.mp4"))
    exact = sorted(
        [p for p in mp4s if exact_re.match(p.stem)],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if exact:
        return exact[0]

    prefixed = sorted(
        [p for p in mp4s if prefixed_re.match(p.stem)],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if prefixed:
        return prefixed[0]

    raise FileNotFoundError(f"No rendered clip found for {shot_id} in {shots_dir}")


def _escape_concat_path(path: Path) -> str:
    return path.resolve().as_posix().replace("'", r"'\''")


def _escape_ffmpeg_filter_filename(filename: str) -> str:
    escaped = filename.replace("\\", r"\\")
    for ch in (":", "'", "[", "]", ",", ";"):
        escaped = escaped.replace(ch, f"\\{ch}")
    return escaped


def _input_args_for_source(
    cfg: ProjectConfig,
    source_type: str,
    source_path: str,
    start_frame: int | None,
    n_frames: int,
) -> list[str]:
    resolved = cfg.resolve_path(source_path)
    if source_type == "image":
        return [
            "-loop",
            "1",
            "-framerate",
            str(cfg.fps),
            "-t",
            f"{n_frames / cfg.fps:.4f}",
            "-i",
            str(resolved),
        ]
    if source_type == "frame_sequence":
        if start_frame is None:
            raise ValueError("frame_sequence source requires start_frame")
        return ["-framerate", str(cfg.fps), "-start_number", str(start_frame), "-i", str(resolved)]
    if source_type == "video":
        return ["-i", str(resolved)]
    raise ValueError(f"Unsupported source_type: {source_type}")


def _render_canonical_shot(cfg: ProjectConfig, shot: ShotConfig, dst: Path) -> None:
    if shot.canonical_source_type is None or shot.canonical_source_path is None:
        raise ValueError(
            f"{shot.shot_id}: canonical shot requires canonical_source_type and canonical_source_path"
        )
    in_args = _input_args_for_source(
        cfg,
        shot.canonical_source_type,
        shot.canonical_source_path,
        shot.canonical_start_frame,
        shot.n_frames,
    )
    scale_vf = (
        f"scale={cfg.width}:{cfg.height}:force_original_aspect_ratio=increase,"
        f"crop={cfg.width}:{cfg.height},fps={cfg.fps},setsar=1,format=yuv420p"
    )
    cmd = [
        "ffmpeg",
        "-y",
        *in_args,
        "-frames:v",
        str(shot.n_frames),
        "-vf",
        scale_vf,
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-an",
        str(dst),
    ]
    run_ffmpeg(cmd)


def _render_smoothed_shot(
    cfg: ProjectConfig,
    shot: ShotConfig,
    raw_clip: Path,
    shot_masks: dict[str, Path],
    dst: Path,
) -> None:
    base_scale = (
        f"scale={cfg.width}:{cfg.height}:flags=lanczos:force_original_aspect_ratio=increase,"
        f"crop={cfg.width}:{cfg.height},fps={cfg.fps},setsar=1"
    )
    if not shot.overlays:
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(raw_clip),
            "-vf",
            f"{base_scale},format=yuv420p",
            "-frames:v",
            str(shot.n_frames),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-an",
            str(dst),
        ]
        run_ffmpeg(cmd)
        return

    cmd = ["ffmpeg", "-y", "-i", str(raw_clip)]
    filter_parts = [f"[0:v]{base_scale},format=rgba[base0]"]
    input_idx = 1
    current_label = "base0"

    for ov_idx, ov in enumerate(shot.overlays):
        if ov.name not in shot_masks:
            raise KeyError(
                f"{shot.shot_id}: missing pre-generated mask for overlay '{ov.name}' "
                "(run prepare_graphics_assets first)"
            )
        ov_args = _input_args_for_source(
            cfg,
            ov.source_type,
            ov.source_path,
            ov.start_frame,
            shot.n_frames,
        )
        cmd.extend(ov_args)
        ov_stream = input_idx
        input_idx += 1

        mask_path = shot_masks[ov.name]
        cmd.extend(["-loop", "1", "-framerate", str(cfg.fps), "-i", str(mask_path)])
        mask_stream = input_idx
        input_idx += 1

        next_label = f"base{ov_idx + 1}"
        ov_scale = (
            f"scale={cfg.width}:{cfg.height}:flags=lanczos:force_original_aspect_ratio=increase,"
            f"crop={cfg.width}:{cfg.height},fps={cfg.fps},setsar=1,format=rgba"
        )
        filter_parts.append(f"[{ov_stream}:v]{ov_scale}[ov{ov_idx}]")
        filter_parts.append(f"[{mask_stream}:v]format=gray[m{ov_idx}]")
        filter_parts.append(f"[ov{ov_idx}][m{ov_idx}]alphamerge[ovm{ov_idx}]")
        filter_parts.append(
            f"[{current_label}][ovm{ov_idx}]overlay=0:0:shortest=1[{next_label}]"
        )
        current_label = next_label

    filter_parts.append(f"[{current_label}]format=yuv420p[vout]")
    cmd.extend(
        [
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[vout]",
            "-frames:v",
            str(shot.n_frames),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-an",
            str(dst),
        ]
    )
    run_ffmpeg(cmd)


def compose_project(
    cfg: ProjectConfig,
    shots_dir: Path,
    work_dir: Path,
    mask_map: dict[str, dict[str, Path]],
) -> dict[str, Path]:
    """Normalize, overlay, frame-verify, concatenate, mux audio, and burn optional captions."""
    out_dir = work_dir.resolve()
    norm_dir = out_dir / "normalized_shots"
    norm_dir.mkdir(parents=True, exist_ok=True)

    normalized_paths: list[Path] = []
    for shot in cfg.shots:
        dst = norm_dir / f"{shot.shot_id}_norm.mp4"
        if shot.mode == "canonical":
            _render_canonical_shot(cfg, shot, dst)
        else:
            raw_clip = find_rendered_shot(shots_dir.resolve(), shot.shot_id)
            _render_smoothed_shot(cfg, shot, raw_clip, mask_map.get(shot.shot_id, {}), dst)

        actual = probe_frame_count(dst)
        if actual != shot.n_frames:
            raise RuntimeError(
                f"Frame count mismatch for {shot.shot_id}: expected {shot.n_frames}, got {actual}"
            )
        normalized_paths.append(dst)

    concat_list = out_dir / "concat_list.txt"
    concat_lines = [f"file '{_escape_concat_path(p)}'" for p in normalized_paths]
    concat_list.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")

    video_only = out_dir / f"{cfg.project_id}_video_only.mp4"
    run_ffmpeg(
        [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c",
            "copy",
            str(video_only),
        ]
    )

    total_frames = sum(s.n_frames for s in cfg.shots)
    total_duration = total_frames / cfg.fps

    clean_mp4 = out_dir / f"{cfg.project_id}_clean.mp4"
    if cfg.audio.master_wav:
        wav_path = cfg.resolve_path(cfg.audio.master_wav)
        run_ffmpeg(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(video_only),
                "-i",
                str(wav_path),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-t",
                f"{total_duration:.6f}",
                str(clean_mp4),
            ]
        )
    else:
        run_ffmpeg(["ffmpeg", "-y", "-i", str(video_only), "-c", "copy", str(clean_mp4)])

    clean_frames = probe_frame_count(clean_mp4)
    if clean_frames != total_frames:
        raise RuntimeError(
            f"Final frame count mismatch in {clean_mp4.name}: expected {total_frames}, got {clean_frames}"
        )

    outputs: dict[str, Path] = {"clean": clean_mp4}
    if cfg.audio.captions_file:
        src_cap = cfg.resolve_path(cfg.audio.captions_file)
        if not src_cap.exists():
            raise FileNotFoundError(f"Captions file not found: {src_cap}")
        safe_slug = re.sub(r"[^A-Za-z0-9._-]", "_", cfg.project_id)
        ext = src_cap.suffix.lower() or ".ass"
        staged_cap = out_dir / f"{safe_slug}_captions{ext}"
        if src_cap.resolve() != staged_cap.resolve():
            shutil.copy2(src_cap, staged_cap)
        cap_name = _escape_ffmpeg_filter_filename(staged_cap.name)
        final_mp4 = out_dir / f"{cfg.project_id}_final.mp4"
        sub_filter = (
            f"ass={cap_name}" if ext == ".ass" else f"subtitles={cap_name}"
        )
        run_ffmpeg(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(clean_mp4),
                "-vf",
                sub_filter,
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "18",
                "-c:a",
                "copy",
                str(final_mp4),
            ],
            cwd=out_dir,
        )
        outputs["final"] = final_mp4

    return outputs
