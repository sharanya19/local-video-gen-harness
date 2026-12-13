"""Adversarial QA utilities: probe video integrity and build per-shot contact sheets."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from harness.schema import ProjectConfig, load_project


def probe_video_metadata(video_path: Path) -> dict[str, Any]:
    """Return video & audio stream metadata via ffprobe."""
    res = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration,size:stream=codec_type,codec_name,width,height,r_frame_rate,nb_frames,sample_rate,channels",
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
    return json.loads(res.stdout)


def extract_shot_keyframes(
    cfg: ProjectConfig,
    video_path: Path,
    out_dir: Path,
    samples_per_shot: int = 6,
) -> list[tuple[str, list[Path]]]:
    """Extract evenly spaced frames (start/mid/end) for every shot in cfg from video_path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = probe_video_metadata(video_path)
    duration = float(meta.get("format", {}).get("duration", 0.0) or 0.0)
    max_ts = max(0.0, duration - (3.0 / cfg.fps)) if duration > 0 else None

    results: list[tuple[str, list[Path]]] = []
    cursor = 0

    for shot in cfg.shots:
        n = shot.n_frames
        if samples_per_shot <= 1:
            offsets = [n // 2]
        else:
            lo = min(2, max(0, n - 1))
            hi = max(lo, n - 4)
            offsets = [
                round(lo + (hi - lo) * i / (samples_per_shot - 1))
                for i in range(samples_per_shot)
            ]

        shot_paths: list[Path] = []
        for idx, off in enumerate(offsets):
            abs_frame = cursor + off
            ts = abs_frame / cfg.fps
            if max_ts is not None:
                ts = min(ts, max_ts)
            out_png = out_dir / f"{shot.shot_id}_s{idx}_f{abs_frame:04d}.png"
            cmd = [
                "ffmpeg",
                "-y",
                "-ss",
                f"{ts:.4f}",
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                str(out_png),
            ]
            res = subprocess.run(cmd, check=False, capture_output=True, text=True)
            if res.returncode != 0 or not out_png.exists():
                raise RuntimeError(f"Failed to extract frame {abs_frame} for {shot.shot_id}: {res.stderr}")
            shot_paths.append(out_png)

        results.append((shot.shot_id, shot_paths))
        cursor += n

    return results


def build_contact_sheets(
    shot_frames: list[tuple[str, list[Path]]],
    out_dir: Path,
    shots_per_sheet: int = 3,
    thumb_width: int = 360,
    prefix: str = "qa_sheet",
) -> list[Path]:
    """Assemble labeled multi-shot contact sheets (rows = shots, cols = sampled frames)."""
    if shots_per_sheet <= 0:
        raise ValueError("shots_per_sheet must be >= 1")
    if not shot_frames:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    sheet_paths: list[Path] = []

    for sheet_idx in range(0, len(shot_frames), shots_per_sheet):
        chunk = shot_frames[sheet_idx : sheet_idx + shots_per_sheet]
        cols = max(len(paths) for _, paths in chunk)
        rows = len(chunk)

        with Image.open(chunk[0][1][0]) as sample_img:
            aspect = sample_img.height / sample_img.width
        thumb_h = round(thumb_width * aspect)
        pad = 12
        header_h = 28

        canvas_w = cols * thumb_width + (cols + 1) * pad
        canvas_h = rows * (thumb_h + header_h) + (rows + 1) * pad
        canvas = Image.new("RGB", (canvas_w, canvas_h), (24, 24, 28))
        draw = ImageDraw.Draw(canvas)

        for r, (shot_id, paths) in enumerate(chunk):
            y0 = pad + r * (thumb_h + header_h + pad)
            draw.text((pad, y0 + 4), shot_id, fill=(255, 240, 120))
            for c, p in enumerate(paths):
                x0 = pad + c * (thumb_width + pad)
                with Image.open(p) as raw_im:
                    im = raw_im.convert("RGB").resize((thumb_width, thumb_h), Image.Resampling.LANCZOS)
                canvas.paste(im, (x0, y0 + header_h))
                draw.text((x0 + 6, y0 + header_h + 6), p.stem.split("_")[-1], fill=(255, 255, 255))

        out_sheet = out_dir / f"{prefix}_{sheet_idx // shots_per_sheet + 1:02d}.png"
        canvas.save(out_sheet)
        sheet_paths.append(out_sheet)

    return sheet_paths


def run_qa_audit(
    config_path: Path,
    video_path: Path,
    out_dir: Path,
    samples_per_shot: int = 6,
    prefix: str = "qa_sheet",
) -> dict[str, Any]:
    """Run technical ffprobe audit and generate visual contact sheets for adversarial review."""
    cfg = load_project(config_path)
    meta = probe_video_metadata(video_path)
    expected_frames = sum(s.n_frames for s in cfg.shots)
    v_stream = next((s for s in meta.get("streams", []) if s.get("codec_type") == "video"), {})
    raw_nb = v_stream.get("nb_frames")
    actual_frames = int(raw_nb) if isinstance(raw_nb, str) and raw_nb.isdigit() else None
    shot_frames = extract_shot_keyframes(cfg, video_path, out_dir / "frames", samples_per_shot=samples_per_shot)
    sheets = build_contact_sheets(shot_frames, out_dir, shots_per_sheet=3, prefix=prefix)
    return {
        "video": str(video_path),
        "expected_frames": expected_frames,
        "actual_frames": actual_frames,
        "frame_count_match": actual_frames == expected_frames,
        "expected_duration_sec": round(expected_frames / cfg.fps, 3),
        "metadata": meta,
        "sheets": [str(s) for s in sheets],
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate adversarial QA contact sheets and probe video.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--prefix", default="qa_sheet")
    args = parser.parse_args()

    report = run_qa_audit(args.config, args.video, args.out_dir, samples_per_shot=args.samples, prefix=args.prefix)
    print(json.dumps(report, indent=2))
