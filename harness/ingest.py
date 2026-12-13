"""Generic raw 3D video ingestion: split video into shots, extract blink-free anchors, emit project.json."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from harness.qa import analyze_anchor_blink
from harness.schema import _SAFE_ID_RE, next_wan_frame_count


def _parse_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(str(value).strip())
    except ValueError:
        return None
    return parsed if parsed > 0 else None


def _parse_fps(raw_rate: str | None) -> int:
    if not raw_rate:
        return 24
    if "/" in raw_rate:
        num_s, den_s = raw_rate.split("/", 1)
        try:
            num, den = float(num_s), float(den_s)
            if den > 0 and num > 0:
                return max(1, round(num / den))
        except ValueError:
            return 24
        return 24
    parsed = _parse_float(raw_rate)
    return max(1, round(parsed)) if parsed else 24


def probe_video_info(video_path: Path) -> dict[str, float | int]:
    """Return width, height, fps, duration, and total frame count for a video via ffprobe."""
    res = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "format=duration:stream=width,height,r_frame_rate,nb_frames,duration",
            "-of",
            "json",
            str(video_path),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {video_path}: {res.stderr.strip()}")
    payload = json.loads(res.stdout)
    streams = payload.get("streams") or []
    if not streams:
        raise RuntimeError(f"No video stream found in {video_path}")
    stream = streams[0]
    fps = _parse_fps(stream.get("r_frame_rate"))
    nb_frames_raw = stream.get("nb_frames")
    nb_frames_parsed = (
        int(nb_frames_raw) if nb_frames_raw is not None and str(nb_frames_raw).isdigit() else None
    )
    duration = (
        _parse_float(stream.get("duration"))
        or _parse_float((payload.get("format") or {}).get("duration"))
        or ((nb_frames_parsed / fps) if nb_frames_parsed else 0.0)
    )
    nb_frames = nb_frames_parsed if nb_frames_parsed is not None else round(duration * fps)
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": fps,
        "duration": float(duration),
        "nb_frames": nb_frames,
    }


def detect_scene_cuts(video_path: Path, threshold: float = 0.35) -> list[float]:
    """Detect scene cut timestamps (seconds) using FFmpeg's scene filter."""
    res = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-i",
            str(video_path),
            "-vf",
            f"select='gt(scene,{threshold})',showinfo",
            "-f",
            "null",
            "-",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Scene detection failed for {video_path}: {res.stderr.strip()}")
    pts_matches = re.findall(r"pts_time:([0-9]+(?:\.[0-9]+)?)", res.stderr)
    return sorted({float(t) for t in pts_matches if float(t) > 0.2})


def extract_anchor_frame(video_path: Path, timestamp_sec: float, out_png: Path) -> Path:
    """Extract a single crisp PNG anchor frame at timestamp_sec."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-ss",
            f"{max(0.0, timestamp_sec):.3f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            str(out_png),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0 or not out_png.exists():
        raise RuntimeError(f"Failed to extract anchor at {timestamp_sec}s: {res.stderr.strip()}")
    return out_png


def extract_best_anchor_frame(
    video_path: Path,
    start_sec: float,
    end_sec: float,
    out_png: Path,
    avoid_blink: bool = True,
) -> Path:
    """Extract an anchor frame near start_sec, selecting the clearest open-eye candidate."""
    shot_dur = max(0.0, end_sec - start_sec)
    if not avoid_blink or shot_dur < 0.35:
        return extract_anchor_frame(video_path, start_sec + min(0.05, shot_dur * 0.1), out_png)

    offsets = [0.04, min(0.16, shot_dur * 0.3), min(0.28, shot_dur * 0.5)]
    best_score = -1.0
    best_path: Path | None = None

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for idx, off in enumerate(offsets):
            cand = tmp_dir / f"cand_{idx}.png"
            extract_anchor_frame(video_path, start_sec + off, cand)
            score = float(analyze_anchor_blink(cand)["min_openness_score"])
            if score > best_score:
                best_score = score
                best_path = cand

        out_png.parent.mkdir(parents=True, exist_ok=True)
        assert best_path is not None
        shutil.copy2(best_path, out_png)
    return out_png


def ingest_raw_video(
    video_path: Path,
    project_id: str,
    out_dir: Path,
    splits: list[float] | None = None,
    scene_threshold: float = 0.35,
    style_bible: str = "Clean stylized 3D animation, natural human-like motion, smooth lighting.",
    avoid_blink: bool = True,
) -> Path:
    """Split a raw 3D video into shots, extract anchor PNGs, and write a generic project.json."""
    if not project_id.strip() or not _SAFE_ID_RE.match(project_id) or ".." in project_id:
        raise ValueError(
            f"project_id '{project_id}' contains unsafe path characters "
            "(allowed: alphanumerics, '.', '_', '-')"
        )
    resolved_video = video_path.resolve()
    if not resolved_video.exists():
        raise FileNotFoundError(f"Input video not found: {resolved_video}")

    info = probe_video_info(resolved_video)
    width = int(info["width"])
    height = int(info["height"])
    fps = int(info["fps"])
    duration = float(info["duration"])
    if duration <= 0.0:
        raise ValueError(f"Input video has non-positive duration ({duration}s): {resolved_video}")

    if splits:
        boundaries = sorted({t for t in splits if 0.0 < t < duration})
    else:
        boundaries = detect_scene_cuts(resolved_video, threshold=scene_threshold)

    timestamps = [0.0, *boundaries, duration]
    out_resolved = out_dir.resolve()
    anchors_dir = out_resolved / "anchors"
    anchors_dir.mkdir(parents=True, exist_ok=True)

    wan_res = "480x832" if height >= width else "832x480"
    shots: list[dict] = []
    for idx in range(len(timestamps) - 1):
        t0, t1 = timestamps[idx], timestamps[idx + 1]
        n_frames = max(1, round((t1 - t0) * fps))
        shot_id = f"shot_{idx + 1:02d}"
        anchor_png = anchors_dir / f"{shot_id}_anchor.png"
        extract_best_anchor_frame(resolved_video, t0, t1, anchor_png, avoid_blink=avoid_blink)
        shots.append(
            {
                "shot_id": shot_id,
                "n_frames": n_frames,
                "mode": "i2v",
                "anchor_image": str(anchor_png),
                "characters": [],
                "motion_prompt": (
                    "Smooth, natural human-like motion, subtle blinks, gentle head movement, "
                    "fluid expressive gestures, consistent lighting and camera framing."
                ),
                "seed": 1000 + idx + 1,
                "wan_video_length": next_wan_frame_count(n_frames),
                "overlays": [],
            }
        )

    project_payload = {
        "project_id": project_id,
        "output_dir": str(out_resolved),
        "width": width,
        "height": height,
        "fps": fps,
        "style_bible": style_bible,
        "default_prompt_presets": ["locked_framing", "eye_integrity"],
        "characters": {},
        "wangp": {
            "model_type": "ti2v_2_2_fastwan",
            "resolution": wan_res,
            "num_inference_steps": 3,
            "profile": "4",
            "max_reserved_ram_fraction": 0.30,
            "offline": True,
        },
        "audio": {
            "master_wav": None,
            "captions_file": None,
        },
        "shots": shots,
    }

    config_out = out_resolved / f"{project_id}_project.json"
    config_out.write_text(json.dumps(project_payload, indent=2), encoding="utf-8")
    return config_out
